//! Sprites: the resident registry, its per-frame cull, and the compute
//! pass that draws the visible ones over the terrain.

use crate::shader_loader::Shared;
use bytemuck::{Pod, Zeroable};

use crate::bindings::{
    BindGroupCache, Bindings, Bound, GrowBuffer, bgl_storage_entries, bgl_storage_entry,
    bgl_uniform_entry, bind_group_layout, shader, uniform_buffer,
};
use crate::frame::{SceneFrame, SceneView, with_w};
use crate::lights::LightCounts;
use crate::march::MarchPipelines;
use crate::materials::Palette;
use crate::scene_pass::MarchTarget;
use crate::shader_src::sprite_shader_source;
use crate::sprite_model::{
    SPRITE_TILE_SIZE, SpriteCutawayClip, SpriteFog, SpriteRegistryResident, SpriteView,
    ViewFrustum, VisibleSprites,
};
use crate::{GpuRenderer, GridWorldTransform, SpriteInstance, SpriteModelRegistry};

/// Composites sprites and an optional gas volume in the same depth order.
pub(crate) struct SpritePass {
    pub(crate) pipelines: Shared<MarchPipelines>,
    uniform: wgpu::Buffer,
    materials: GrowBuffer,
    pub(crate) lights: GrowBuffer,
    pub(crate) density: crate::density::DensityTexture,
    bind_group: BindGroupCache,
}

/// Per-frame uniform for the model-DDA pass. Mirrors `Uniform` in
/// `sprite_model_dda.wgsl` (std140). Per-model + per-instance data
/// now live in storage buffers; this holds only the camera, fog, and
/// instance count.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SpriteModelUniform {
    cam_pos: [f32; 3],
    _p0: f32,
    cam_right: [f32; 3],
    _p1: f32,
    cam_down: [f32; 3],
    _p2: f32,
    cam_forward: [f32; 3],
    _p3: f32,
    fog_color: [f32; 4],
    screen_size: [u32; 2],
    instance_count: u32,
    fog_far: f32,
    fov_y_rad: f32,
    tiles_x: u32,
    tile_size: u32,
    /// 1 if any palette material is translucent: gates the shader's
    /// accumulate path. 0 ⇒ the unchanged nearest-hit opaque path.
    has_translucent: u32,
    // ── DL.4 — dynamic lighting for sprites (world space; all-zero ⇒
    // unchanged flat-lit sprites). No sprite shadows (deferred). ──
    /// World-space unit direction TO the sun (xyz; w unused).
    sun_dir: [f32; 4],
    /// `rgb` = sun colour, `w` = sun intensity.
    sun_color: [f32; 4],
    /// `rgb` = ambient multiplier on the sprite's albedo, `w` unused.
    ambient_color: [f32; 4],
    /// bit0 = sun enabled, bit2 = dynamic lighting active (use the lit path).
    sun_flags: u32,
    point_light_count: u32,
    /// 1 if any palette material is emissive: gates the opaque
    /// marcher's per-hit material fetch (an emissive-free palette never
    /// touches the palette there).
    has_emissive: u32,
    volume_distance: f32,
    // ── DL.6 — stylized sprite lighting (cel + ramp + flat per voxel) ──
    /// `rgb` = cool unlit end of the sun ramp; `w` unused.
    shadow_tint: [f32; 4],
    /// Cel band count; 0 = smooth.
    style_bands: u32,
    // For shadows from terrain. `grid_march.wgsl` reads these fields by name
    // from the scene's uniform too.
    occ_num_pages: u32,
    occ_page_words: u32,
    grid_count: u32,
    max_outer_steps: u32,
    shadow_max_steps: u32,
    shadow_bias: f32,
    shadow_max_dist: f32,
    /// Fraction of a caster's light removed in shadow (`in_shadow = 1 - this`).
    shadow_strength: f32,
    mip_scan_dist: f32,
    _pad_xs: [u32; 2],
    caustics: [[f32; 4]; 2],
    aerial: [[f32; 4]; 6],
    density: [f32; 4],
}

impl SpritePass {
    /// `shadows` compiles in the terrain march for shadow rays, with its
    /// bindings from 16 up.
    pub(crate) fn pipelines(device: &wgpu::Device, shadows: bool) -> MarchPipelines {
        let mut entries = vec![bgl_uniform_entry(0)];
        entries.extend(bgl_storage_entries(1..=6)); // models, instances, depth
        entries.push(bgl_storage_entry(7, false)); // colour
        entries.extend(bgl_storage_entries(8..=13)); // tiles, shading, materials
        entries.push(bgl_storage_entry(15, true)); // lights
        entries.push(crate::bindings::bgl_texture_entry(
            14,
            wgpu::TextureSampleType::Float { filterable: true },
            wgpu::TextureViewDimension::D3,
        ));
        entries.push(crate::bindings::bgl_sampler_entry(25));
        if shadows {
            entries.extend(bgl_storage_entries(16..=24));
        }
        let bgl = bind_group_layout(device, "roxlap-gpu sprites", &entries);
        let module = shader(
            device,
            "sprite_model_dda.wgsl",
            &sprite_shader_source(shadows),
        );
        MarchPipelines::new(device, bgl, module, "march", shadows)
    }

    pub(crate) fn new(
        device: &wgpu::Device,
        palette: &Palette,
        pipelines: Shared<MarchPipelines>,
    ) -> Self {
        Self {
            pipelines,
            uniform: uniform_buffer::<SpriteModelUniform>(device, "roxlap-gpu sprites.uniform"),
            materials: GrowBuffer::storage(
                device,
                "roxlap-gpu sprites.materials",
                size_of_val(palette.rows.as_ref()) as u64,
            ),
            lights: GrowBuffer::storage(device, "roxlap-gpu sprites.lights", 4096),
            density: crate::density::DensityTexture::new(device),
            bind_group: BindGroupCache::default(),
        }
    }

    pub(crate) fn write_materials(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        palette: &Palette,
    ) {
        self.materials.write(device, queue, palette.rows.as_slice());
    }

    fn model_bindings(&self, registry: Option<&SpriteRegistryResident>) -> [(u32, Bound); 10] {
        let Some(registry) = registry else {
            // A field can render alone. With zero instances the shader never
            // reads the model data, so reuse a sufficiently large read-only buffer.
            return [1, 2, 3, 4, 5, 8, 9, 10, 11, 13].map(|i| (i, self.materials.get().into()));
        };
        [
            (1, (&registry.occupancy).into()),
            (2, (&registry.colors).into()),
            (3, (&registry.color_offsets).into()),
            (4, (&registry.model_meta).into()),
            (5, (&registry.instances).into()),
            (8, (&registry.tile_ranges).into()),
            (9, (&registry.tile_instances).into()),
            (10, (&registry.dirs).into()),
            (11, (&registry.colmul).into()),
            (13, (&registry.materials_vox).into()),
        ]
    }

    pub(crate) fn set_density(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        field: Option<crate::DensityField<'_>>,
    ) -> bool {
        if field.is_none() && self.density.active() {
            // There might never be another sprite frame to evict the old texture.
            self.bind_group = BindGroupCache::default();
        }
        self.density.upload(device, queue, field)
    }

    /// Write this frame's uniform and return the pass's bind group.
    /// `terrain` holds the shadow march's bindings, if it was compiled in.
    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniform: &SpriteModelUniform,
        registry: Option<&SpriteRegistryResident>,
        target: &MarchTarget,
        terrain: Bindings,
    ) -> wgpu::BindGroup {
        let mut uniform = *uniform;
        uniform.density = self.density.params;
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        let mut bindings = Bindings::with_capacity(17 + terrain.len());
        bindings.extend([
            (0, Bound::from(&self.uniform)),
            (6, (&target.depth).into()),
            (7, (&target.color).into()),
            (12, self.materials.get().into()),
            (15, self.lights.get().into()),
        ]);
        bindings.extend(self.model_bindings(registry));
        bindings.extend(self.density.bindings());
        bindings.extend(terrain);
        let layout = &self.pipelines.bgl;
        self.bind_group
            .get(device, "roxlap-gpu sprites", layout, bindings)
    }
}

pub(crate) fn sprite_uniform(
    frame: &SceneFrame,
    sprites: VisibleSprites,
    light_counts: LightCounts,
    palette: &Palette,
) -> SpriteModelUniform {
    let SceneFrame { view, lights, .. } = frame;
    let camera = view.world_camera;
    SpriteModelUniform {
        cam_pos: camera.position,
        cam_right: camera.right,
        cam_down: camera.down,
        cam_forward: camera.forward,
        fog_color: frame.fog.packed(),
        screen_size: frame.size.into(),
        instance_count: sprites.count,
        fog_far: frame.fog.far,
        fov_y_rad: view.fov_y_rad,
        tiles_x: sprites.tiles_x,
        tile_size: SPRITE_TILE_SIZE,
        has_translucent: palette.translucent.into(),
        sun_dir: with_w(lights.world_sun_dir, 0.0),
        sun_color: with_w(lights.sun_color, lights.sun_intensity),
        ambient_color: with_w(lights.ambient, 0.0),
        sun_flags: light_counts.sun_flags,
        point_light_count: light_counts.points,
        has_emissive: palette.emissive.into(),
        volume_distance: frame.volume.max_distance,
        shadow_tint: with_w(lights.shadow_tint, 0.0),
        style_bands: lights.style_bands,
        occ_num_pages: view.scene.occupancy_num_pages,
        occ_page_words: view.scene.occupancy_page_words,
        grid_count: view.scene.grid_count,
        max_outer_steps: view.max_outer_steps,
        shadow_max_steps: lights.shadow_max_steps,
        shadow_bias: lights.shadow_bias,
        shadow_max_dist: lights.shadow_max_dist,
        shadow_strength: lights.shadow_strength,
        mip_scan_dist: frame.mip_scan_dist,
        caustics: lights.caustics,
        aerial: frame.aerial,
        ..SpriteModelUniform::zeroed()
    }
}

/// The volumes a cutaway hides sprites in, one per clipped grid. They use
/// the footprint of all the grid's chunks as the host reports it, since
/// the resident ones are a moving subset while streaming. The CPU
/// renderer tests the same footprint.
fn cutaway_clips(grids: &[GridWorldTransform]) -> Vec<SpriteCutawayClip> {
    grids
        .iter()
        .filter_map(|t| {
            let (xy_lo, xy_hi) = t.cutaway_footprint?;
            Some(SpriteCutawayClip {
                origin: t.origin,
                // Rows of the inverse rotation are the rotation's columns.
                inv_rows: t.rot_cols,
                inv_vws: 1.0 / t.voxel_world_size,
                xy_lo,
                xy_hi,
                z_clip: t.z_clip? as f32,
            })
        })
        .collect()
}

impl GpuRenderer {
    /// Cull the sprites and sort them into screen tiles. `None` when none
    /// are in view.
    pub(crate) fn cull_sprites(
        &mut self,
        view: &SceneView,
        fog: Option<SpriteFog>,
    ) -> Option<VisibleSprites> {
        let (w, h) = self.render_dims();
        let registry = self.sprite_registry.as_mut()?;
        if registry.instance_capacity == 0 {
            return None;
        }
        let camera = view.world_camera;
        let half_h = (view.fov_y_rad * 0.5).tan();
        let frustum = ViewFrustum {
            pos: camera.position,
            right: camera.right,
            down: camera.down,
            forward: camera.forward,
            half_w: half_h * (w as f32 / h as f32),
            half_h,
            far: 1.0e9,
        };
        let view = SpriteView {
            frustum,
            screen: (w, h),
            lod_px: self.sprite_lod_px,
            clips: &cutaway_clips(view.grid_world),
            fog,
        };
        let visible = registry.cull_bin_upload(&self.device, &self.queue, &view);
        (visible.count > 0).then_some(visible)
    }

    /// Upload a sprite model registry + its instances for
    /// the DDA path. An empty instance slice clears all sprites.
    pub fn set_sprite_instances(
        &mut self,
        registry: &SpriteModelRegistry,
        instances: &[SpriteInstance],
    ) {
        if instances.is_empty() {
            self.sprite_registry = None;
            return;
        }
        self.sprite_registry = Some(SpriteRegistryResident::upload(
            &self.device,
            registry,
            instances,
        ));
    }

    /// Incrementally append sprite instances **without** rebuilding the
    /// registry — the cheap streaming-spawn path (asteroids, projectiles).
    /// Returns the index of the first appended instance (`[base, base+N)`).
    ///
    /// Every appended instance must reference a model already registered
    /// by the [`Self::set_sprite_instances`] that established residency
    /// (model volumes are not re-uploaded here — build the full
    /// `SpriteModelRegistry` up front and seed it once, then stream
    /// instances). If no registry is resident yet, this performs the
    /// initial full upload and returns `0`.
    ///
    /// Cost is amortised O(1) per instance (the GPU instance buffer grows
    /// by powers of two), versus the full volume + buffer rebuild of
    /// [`Self::set_sprite_instances`].
    pub fn append_sprite_instances(
        &mut self,
        registry: &SpriteModelRegistry,
        instances: &[SpriteInstance],
    ) -> u32 {
        match self.sprite_registry.as_mut() {
            Some(reg) => reg.append_instances(&self.device, registry, instances),
            None => {
                self.set_sprite_instances(registry, instances);
                0
            }
        }
    }

    /// Remove the sprite instance at `index` (swap-remove, O(1), no model
    /// re-upload). Returns `Some(old_last)` if a different instance was
    /// moved into `index` to fill the hole — its index changed from
    /// `old_last` to `index`, so a caller tracking instance handles must
    /// update that one. Returns `None` if `index` was the last element /
    /// out of range, or no registry is resident.
    pub fn remove_sprite_instance(&mut self, index: usize) -> Option<usize> {
        self.sprite_registry
            .as_mut()
            .and_then(|reg| reg.remove_instance(index))
    }

    /// Flush queued `write_buffer` uploads by submitting an empty command
    /// stream. wgpu stages `write_buffer` data and flushes it on the next
    /// `Queue::submit`; calling this between batches of uploads (e.g. a
    /// flipbook's frames in [`Self::add_sprite_model`]) recycles the device
    /// staging pool so a big one-shot batch can't exhaust it (which would
    /// then crash egui-wgpu's own `write_buffer`).
    pub fn flush_writes(&self) {
        self.queue.submit(std::iter::empty::<wgpu::CommandBuffer>());
    }

    /// Incrementally add model `chain_id` (its full LOD chain) from
    /// `registry` to the resident sprite registry **without**
    /// re-uploading the existing models — the streaming-in counterpart
    /// to [`Self::append_sprite_instances`]. Register the model on the
    /// CPU registry first (`add` / `add_lod`), then pass the returned
    /// `chain_id` here; afterwards instances may reference it.
    ///
    /// If no registry is resident yet, this instead performs the
    /// initial full upload of `registry` (all current models, zero
    /// instances) to establish residency. Cost is amortised O(new
    /// model voxels): the shared volume buffers carry slack and
    /// bump-append, rebuilding from the registry only on overflow.
    pub fn add_sprite_model(&mut self, registry: &SpriteModelRegistry, chain_id: u32) {
        debug_assert!(self.sprite_registry.is_none() || chain_id as usize + 1 == registry.len());
        self.add_sprite_models(registry);
    }

    /// Publish the complete suffix appended to the resident registry, or
    /// establish initial residency with zero instances on the first call.
    pub fn add_sprite_models(&mut self, registry: &SpriteModelRegistry) {
        match self.sprite_registry.as_mut() {
            Some(reg) => reg.add_models(&self.device, &self.queue, registry),
            None => {
                self.sprite_registry =
                    Some(SpriteRegistryResident::upload(&self.device, registry, &[]));
            }
        }
    }

    /// Remove a model (tombstone its LOD chain) from the resident sprite
    /// registry — the counterpart to [`Self::add_sprite_model`]. Frees its
    /// `colors`/`dirs` space for reuse by a later add; the smaller
    /// `occupancy`/`color_offsets` holes are reclaimed by
    /// [`Self::compact_sprite_models`]. Entry / chain ids stay stable, so
    /// other models' `chain_id`s remain valid.
    ///
    /// Instances of the removed model keep their slots but draw as nothing
    /// until the caller drops them via [`Self::remove_sprite_instance`].
    /// No-op if `chain_id` is unknown / already removed / no registry.
    pub fn remove_sprite_model(&mut self, chain_id: u32) {
        if let Some(reg) = self.sprite_registry.as_mut() {
            reg.remove_model(chain_id);
        }
    }

    /// Reclaim the holes left by [`Self::remove_sprite_model`] by rebuilding
    /// the shared volume buffers from the live models only. `registry` must
    /// be the resident one. Cost is O(live volume) — call it when
    /// [`Self::dead_sprite_model_count`] is high (e.g. exceeds the live
    /// count), not every frame. No-op if no registry is resident.
    pub fn compact_sprite_models(&mut self, registry: &SpriteModelRegistry) {
        if let Some(reg) = self.sprite_registry.as_mut() {
            reg.compact(&self.device, &self.queue, registry);
        }
    }

    /// Number of live (non-removed) sprite models (0 if none uploaded).
    #[must_use]
    pub fn sprite_model_count(&self) -> usize {
        self.sprite_registry
            .as_ref()
            .map_or(0, SpriteRegistryResident::live_model_count)
    }

    /// Number of removed-but-not-yet-compacted sprite models — the
    /// fragmentation signal for deciding when to call
    /// [`Self::compact_sprite_models`].
    #[must_use]
    pub fn dead_sprite_model_count(&self) -> usize {
        self.sprite_registry
            .as_ref()
            .map_or(0, SpriteRegistryResident::dead_model_count)
    }

    /// Number of resident sprite instances (0 if none uploaded).
    #[must_use]
    pub fn sprite_instance_count(&self) -> usize {
        self.sprite_registry
            .as_ref()
            .map_or(0, SpriteRegistryResident::instance_count)
    }

    /// Re-pose the already-resident sprite instances in place (no model
    /// volume re-upload) — the cheap per-frame path for animated KFA
    /// limbs. `instances` must match the last [`Self::set_sprite_instances`]
    /// in length + order. No-op if no sprite registry is resident.
    pub fn update_sprite_instance_transforms(&mut self, instances: &[SpriteInstance]) {
        if let Some(reg) = self.sprite_registry.as_mut() {
            reg.update_transforms(instances);
        }
    }

    /// GPU.12 incremental — re-upload only LOD chain `chain_id`'s entries
    /// after an in-place edit of `registry` (carve / recolour), without
    /// rebuilding the whole sprite registry. `registry` must be the one
    /// last passed to [`Self::set_sprite_instances`] with chain
    /// `chain_id` already edited. No-op if no registry is resident.
    pub fn update_sprite_model(&mut self, registry: &SpriteModelRegistry, chain_id: u32) {
        if let Some(reg) = self.sprite_registry.as_mut() {
            reg.update_model(&self.device, &self.queue, registry, chain_id);
        }
    }

    /// Repoint sprite instance `index` at LOD chain `chain_id`
    /// (the per-frame flipbook step for animated voxel clips). `registry`
    /// is the resident one; `chain_id`'s volume must already be uploaded
    /// (e.g. a clip's frames registered via [`Self::add_sprite_model`]).
    /// CPU-side rewrite picked up by the next frame's cull — no volume
    /// re-upload. No-op if no registry is resident.
    pub fn set_sprite_instance_model(
        &mut self,
        registry: &SpriteModelRegistry,
        index: usize,
        chain_id: u32,
    ) {
        if let Some(reg) = self.sprite_registry.as_mut() {
            reg.set_instance_model(registry, index, chain_id);
        }
    }

    /// Set the per-instance `kv6colmul[256]` lighting tables (voxlap's
    /// `update_reflects` output, e.g. via `roxlap_core::sprite::
    /// sprite_colmul`), in the same order/length as the last
    /// [`Self::set_sprite_instances`]. The GPU sprite pass modulates each
    /// voxel by its surface normal's entry — matching the CPU rasteriser.
    /// No-op if no sprite registry is resident.
    pub fn set_sprite_instance_colmul(&mut self, tables: &[[u64; 256]]) {
        if let Some(reg) = self.sprite_registry.as_mut() {
            reg.set_instance_colmul(tables);
        }
    }

    /// Set the LOD pixel threshold: a sprite steps to the
    /// next mip once a mip-0 voxel would project below `px` screen
    /// pixels. `1.0` is the natural "no sub-pixel voxels" default;
    /// larger values force LOD in closer (useful for inspection).
    /// Clamped to ≥ 0.25.
    pub fn set_sprite_lod_px(&mut self, px: f32) {
        self.sprite_lod_px = px.max(0.25);
    }

    /// Set the global voxel-material palette for the GPU sprite pass.
    /// Mirrors the renderer's [`MaterialTable`](roxlap_formats::material::MaterialTable):
    /// every sprite/clip instance's `material` id indexes it for opacity +
    /// blend mode. While every material is opaque the shader stays on the
    /// first-hit path.
    pub fn set_sprite_materials(&mut self, table: &roxlap_formats::material::MaterialTable) {
        self.sprite_palette = Palette::from(table);
        if let Some(pass) = &mut self.sprite_pass {
            pass.write_materials(&self.device, &self.queue, &self.sprite_palette);
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
