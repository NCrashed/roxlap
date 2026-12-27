//! Prepare an acquired frame, march terrain and visible sprites, then
//! composite scattering and resolve to the logical image for presentation.
use super::*;

mod bindings;
mod headless;
#[cfg(test)]
mod tests;
mod uniforms;
mod upload;

use bindings::SceneBindings;
pub(crate) use bindings::{BindGroupCache, SpriteBindings};
pub(crate) use uniforms::side_shades;
pub(crate) use upload::FramePackBuffers;
use upload::pack_cameras;

struct SceneView<'a> {
    camera: &'a Camera,
    size: (u32, u32),
    fov_y_rad: f32,
    max_outer_steps: u32,
}

struct VisibleSprites {
    visible: u32,
    tiles_x: u32,
    casters: Option<(wgpu::Buffer, u32)>,
}

impl GpuRenderer {
    /// March a multi-grid scene and defer presentation to [`Self::present`]
    /// or the HUD pass. Each camera is in its grid's local coordinates.
    /// Sprites and sky use the world-space `sprite_camera`, including when
    /// the first grid is transformed or the scene has no grids.
    ///
    /// # Panics
    /// If `cameras.len() != scene.grid_count`.
    pub fn render_scene(
        &mut self,
        scene: &GpuSceneResident,
        cameras: &[Camera],
        // XS.3 — per-grid world transforms (parallel to `cameras`) for
        // cross-grid shadows. Empty ⇒ identity (shadows stay intra-grid).
        grid_world: &[GridWorldTransform],
        sprite_camera: &Camera,
        fov_y_rad: f32,
        max_outer_steps: u32,
        // FW.4 — fog-of-war sprite hide (decision 8): `Some(f)` where
        // `f(world_center)` is true drops the sprite from the visible set
        // (Memory / Unseen cell). `fog_version` keys the cull skip cache.
        fog_sprite_hidden: Option<&dyn Fn([f32; 3]) -> bool>,
        fog_version: u64,
    ) {
        assert_eq!(
            cameras.len(),
            scene.grid_count as usize,
            "render_scene: {} cameras supplied, scene has {} grids",
            cameras.len(),
            scene.grid_count,
        );
        self.last_fov_y_rad = fov_y_rad; // cached for pixel_ray (picking)

        // Deferred present: drop any frame a prior render left
        // un-presented (a host that skipped present/paint_egui) so we
        // never hold two outstanding swapchain textures.
        self.pending_frame = None;
        let Some(surf_tex) = self.acquire_frame() else {
            return;
        };
        let surf_view = surf_tex
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let view = SceneView {
            camera: sprite_camera,
            size: self.render_dims(),
            fov_y_rad,
            max_outer_steps,
        };
        self.ensure_targets(view.size);
        let shadows = self.scene_lights.needs_shadows();
        let sprites =
            self.visible_sprites(&view, grid_world, fog_sprite_hidden, fog_version, shadows);
        let uniform = self.upload_scene(scene, &view, cameras, grid_world, sprites.as_ref());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("roxlap-gpu scene encoder"),
            });
        self.encode_scene(
            &mut encoder,
            scene,
            &uniform,
            sprites.as_ref(),
            shadows,
            &surf_view,
        );
        self.queue.submit([encoder.finish()]);
        self.dirty.scene_depth_valid = true;
        self.pending_frame = Some((surf_tex, surf_view));
        self.frame_count = self.frame_count.wrapping_add(1);
    }

    fn upload_scene(
        &mut self,
        scene: &GpuSceneResident,
        view: &SceneView<'_>,
        cameras: &[Camera],
        grid_world: &[GridWorldTransform],
        sprites: Option<&VisibleSprites>,
    ) -> SceneDdaUniform {
        let lights = &self.scene_lights;
        let pack = self
            .frame_pack
            .get_or_insert_with(|| FramePackBuffers::new(&self.device));
        let (sun_flags, point_count) = pack.upload(
            &self.device,
            &self.queue,
            &mut self.dirty,
            lights,
            cameras,
            grid_world,
            sprites.is_some(),
        );
        let casters = sprites.and_then(|pass| pass.casters.as_ref());
        let [r, g, b] = self.fog_color;
        SceneDdaUniform {
            fov_y_rad: view.fov_y_rad,
            max_outer_steps: view.max_outer_steps,
            screen_size: view.size.into(),
            fog_color: [r, g, b, self.fog_near],
            fog_far: self.fog_far,
            write_depth: 1,
            mip_scan_dist: self.scene_mip_scan_dist,
            terrain_map_count: self.scene_terrain_map.len() as u32,
            sprite_cast_count: casters.map_or(0, |(_, count)| *count),
            aerial: self.aerial,
            projected_sun: self.projected_sun.params,
            ..SceneDdaUniform::for_scene(
                scene,
                view.camera,
                lights,
                VolumetricLight::for_frame(self.volumetric_light, lights, scene.grid_count),
                self.scene_side_shades,
                self.view_cutout,
                sun_flags,
                point_count,
            )
        }
    }

    fn encode_scene(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &GpuSceneResident,
        uniform: &SceneDdaUniform,
        sprites: Option<&VisibleSprites>,
        shadows: bool,
        surface: &wgpu::TextureView,
    ) {
        let pack = self.frame_pack.as_mut().expect("frame uploaded");
        let size = uniform.screen_size.into();
        let casters = sprites.and_then(|pass| pass.casters.as_ref());
        let dda = self.scene_dda.as_mut().expect("targets prepared");
        let march = self.scene_march.get_or_insert_with(|| {
            MarchPipelines::scene(&self.device, self.sprite_shadows_capable)
        });
        self.queue
            .write_buffer(&dda.uniform_buf, 0, bytemuck::bytes_of(uniform));
        let group = pack.scene_group(
            &self.device,
            &march.bgl,
            scene,
            dda,
            &self.sky,
            &self.projected_sun.view,
            self.sprite_registry.as_ref(),
            casters.map(|(tree, _)| tree),
        );
        compute(
            encoder,
            "roxlap-gpu scene_dda compute",
            march.select(&self.device, shadows, self.scene_terrain_translucent),
            &group,
            size,
        );
        if let Some(pass) = sprites {
            let smd = self
                .sprite_model_dda
                .as_ref()
                .expect("visible sprites have a pipeline");
            let reg = self.sprite_registry.as_ref().expect("culled registry");
            let sprite_uniform = uniform.sprites(
                &self.scene_lights,
                pass,
                self.sprite_has_translucent,
                self.sprite_has_emissive,
            );
            self.queue
                .write_buffer(&smd.uniform_buf, 0, bytemuck::bytes_of(&sprite_uniform));
            let sprite_group = pack.sprite_group(
                &self.device,
                dda,
                smd,
                reg,
                self.sprite_shadows_capable.then_some(scene),
            );
            compute(
                encoder,
                "roxlap-gpu sprite_model_dda",
                smd.pipeline.unlayered(&self.device, shadows),
                sprite_group,
                size,
            );
        }
        march.scatter(
            &self.device,
            encoder,
            &group,
            uniform,
            self.sprite_shadows_capable,
        );
        dda.blit(
            &self.queue,
            encoder,
            surface,
            self.flip_x,
            self.posterize,
            self.tint,
        );
    }

    fn ensure_targets(&mut self, size: (u32, u32)) {
        let logical = self.logical_dims();
        if self
            .scene_dda
            .as_ref()
            .is_some_and(|dda| dda.storage_size == size && dda.logical_size == logical)
        {
            return;
        }
        // New targets start with a dummy fog mask. Invalidate the host's
        // upload key even when only the logical resolution changed.
        self.scene_dda_gen = self.scene_dda_gen.wrapping_add(1);
        self.scene_dda = Some(self.build_scene_dda(size, logical));
    }

    fn visible_sprites(
        &mut self,
        view: &SceneView<'_>,
        grid_world: &[GridWorldTransform],
        hidden: Option<&dyn Fn([f32; 3]) -> bool>,
        fog_version: u64,
        shadows: bool,
    ) -> Option<VisibleSprites> {
        let reg = self.sprite_registry.as_ref()?;
        if reg.instance_capacity == 0 {
            return None;
        }
        if self.sprite_model_dda.is_none() {
            self.sprite_model_dda = Some(self.build_sprite_model_dda());
        }
        let reg = self.sprite_registry.as_mut()?;
        let (width, height) = view.size;
        let frustum = uniforms::frustum(view.camera, view.size, view.fov_y_rad);
        let (visible, tiles_x, _) = reg.cull_bin_upload(
            &self.device,
            &self.queue,
            &frustum,
            width,
            height,
            SPRITE_TILE_SIZE,
            self.sprite_lod_px,
            &sprite_cutaway_clips(grid_world),
            hidden,
            fog_version,
        );
        if visible == 0 {
            return None;
        }
        let casters = if self.sprite_shadows_capable && shadows {
            reg.shadow_nodes(&self.device, &self.queue)
                .map(|(buffer, count)| (buffer.clone(), count))
        } else {
            None
        };
        Some(VisibleSprites {
            visible,
            tiles_x,
            casters,
        })
    }
}

/// Terrain, sprites and resolve use 8×8 workgroups.
fn compute(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    group: &wgpu::BindGroup,
    (w, h): (u32, u32),
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, group, &[]);
    pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
}

impl SceneDdaResources {
    fn blit(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        surface: &wgpu::TextureView,
        flip: bool,
        posterize: Option<PosterizeGpu>,
        tint: Option<(u32, u8)>,
    ) {
        // BlitDims starts with the fixed source and destination sizes.
        queue.write_buffer(&self.blit_dims, 16, bytemuck::bytes_of(&u32::from(flip)));
        self.resolved =
            self.storage_size != self.logical_size || posterize.is_some() || tint.is_some();
        let group = if self.resolved {
            // ResolveDims starts with both sizes and the SSAA factor.
            queue.write_buffer(
                &self.resolve_dims,
                20,
                bytemuck::bytes_of(&resolve_settings(posterize, tint)),
            );
            compute(
                encoder,
                "roxlap-gpu scene_dda resolve",
                &self.pipeline_resolve,
                &self.resolve_bg,
                self.logical_size,
            );
            &self.blit_bg
        } else {
            &self.blit_bg_direct
        };
        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("roxlap-gpu scene_dda blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: surface,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rpass.set_pipeline(&self.pipeline_blit);
        rpass.set_bind_group(0, group, &[]);
        rpass.draw(0..3, 0..1);
    }
}

fn resolve_settings(posterize: Option<PosterizeGpu>, tint: Option<(u32, u8)>) -> [u32; 6] {
    let PosterizeGpu {
        levels: [r, g, b],
        dither,
    } = posterize.unwrap_or(PosterizeGpu {
        levels: [1; 3],
        dither: 0,
    });
    let (rgb, strength) = tint.unwrap_or_default();
    [r, g, b, dither, rgb, u32::from(strength)]
}
