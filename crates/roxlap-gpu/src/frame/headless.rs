//! Offscreen rendering uses the same scene shader inputs as a window,
//! with one-shot storage uploads and blocking readback in place of blit.
use super::*;
use crate::readback::read_pixels;
use wgpu::util::DeviceExt;

impl HeadlessSceneRenderer {
    pub(crate) fn dispatch(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &GpuSceneResident,
        cameras: &[Camera],
        grid_world: &[GridWorldTransform],
        fov_y_rad: f32,
        max_outer_steps: u32,
        mip_scan_dist: f32,
        want_depth: bool,
    ) -> (Vec<u32>, Vec<f32>) {
        assert_eq!(
            cameras.len(),
            scene.grid_count as usize,
            "headless render: {} cameras for {} grids",
            cameras.len(),
            scene.grid_count,
        );

        let mut rows = Vec::new();
        pack_cameras(&mut rows, cameras, grid_world, &self.lights);
        let (points, flags, count) = pack_scene_lights(&self.lights, cameras.len());
        let volume =
            VolumetricLight::for_frame(self.volumetric_light, &self.lights, scene.grid_count);
        let sky_camera = cameras.first().copied().unwrap_or(Camera {
            position: [0.; 3],
            right: [1., 0., 0.],
            down: [0., 0., 1.],
            forward: [0., 1., 0.],
            fov_y_rad,
        });
        let uniform = SceneDdaUniform {
            fov_y_rad,
            max_outer_steps,
            screen_size: [self.width, self.height],
            fog_color: [0., 0., 0., 1.0e29],
            fog_far: 1.0e30,
            write_depth: u32::from(want_depth || volume.steps != 0),
            mip_scan_dist,
            terrain_map_count: self.terrain_map.len() as u32,
            projected_sun: self.projected_sun.params,
            ..SceneDdaUniform::for_scene(
                scene,
                &sky_camera,
                &self.lights,
                volume,
                self.side_shades,
                self.view_cutout,
                flags,
                count,
            )
        };
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniform));
        let group = SceneBindings {
            uniform: &self.uniform_buf,
            color: &self.framebuffer,
            depth: &self.depth_buffer,
            cameras: &storage(device, "roxlap-gpu scene_dda.grid_cameras", &rows),
            materials: &storage(
                device,
                "roxlap-gpu headless.materials_pal",
                self.terrain_materials.as_slice(),
            ),
            terrain_map: &storage(device, "roxlap-gpu headless.terrain_map", &self.terrain_map),
            points: &storage(device, "roxlap-gpu scene_dda.grid_point_lights", &points),
            fog: &storage(device, "roxlap-gpu headless.fog_mask", &self.fog_mask_words),
            sky: &self.sky,
            sun: &self.projected_sun.view,
        }
        .bind(device, &self.pipeline.bgl, scene, &[], None);
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        compute(
            &mut enc,
            "roxlap-gpu headless.pass",
            self.pipeline.select(
                device,
                self.lights.needs_shadows(),
                self.terrain_translucent,
            ),
            &group,
            (self.width, self.height),
        );
        self.pipeline
            .scatter(device, &mut enc, &group, &uniform, false);
        let bytes = u64::from(self.width) * u64::from(self.height) * 4;
        enc.copy_buffer_to_buffer(&self.framebuffer, 0, &self.readback, 0, bytes);
        if want_depth {
            enc.copy_buffer_to_buffer(&self.depth_buffer, 0, &self.depth_readback, 0, bytes);
        }
        queue.submit(Some(enc.finish()));

        let color =
            read_pixels(device, &self.readback, u32::from_le_bytes).expect("color readback");
        let depth = if want_depth {
            read_pixels(device, &self.depth_readback, f32::from_le_bytes).expect("depth readback")
        } else {
            Vec::new()
        };
        (color, depth)
    }
}

// wgpu requires a nonempty storage binding even when the shader sees zero rows.
fn storage<T: Pod>(device: &wgpu::Device, label: &str, values: &[T]) -> wgpu::Buffer {
    let zero = [T::zeroed()];
    let rows = if values.is_empty() { &zero } else { values };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(rows),
        usage: wgpu::BufferUsages::STORAGE,
    })
}
