//! Per-frame data shared by the scene and sprite passes.
use super::*;

struct UploadBuffer {
    label: &'static str,
    buffer: wgpu::Buffer,
}

impl UploadBuffer {
    fn new(device: &wgpu::Device, label: &'static str, size: u64) -> Self {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { label, buffer }
    }

    // Only the prefix indexed by this frame's uniform needs to be written.
    fn write<T: Pod>(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, values: &[T]) {
        let bytes = bytemuck::cast_slice(values);
        let needed = bytes.len() as u64;
        if needed > self.buffer.size() {
            *self = Self::new(device, self.label, needed.next_power_of_two());
        }
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
    }
}

#[derive(Default)]
struct GridLightRows {
    grids: usize,
    sun_flags: u32,
    point_count: u32,
}

/// Keep light counts next to the buffers they describe. A grid-count
/// change invalidates the grid-major rows even if the light rig is static.
pub(crate) struct FramePackBuffers {
    cameras: UploadBuffer,
    points: UploadBuffer,
    sprite_points: UploadBuffer,
    camera_rows: Vec<SceneDdaPerGridCamera>,
    lights: GridLightRows,
    scene_group: BindGroupCache,
    sprite_group: BindGroupCache,
}

impl FramePackBuffers {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            cameras: UploadBuffer::new(
                device,
                "roxlap-gpu scene_dda.grid_cameras",
                4 * size_of::<SceneDdaPerGridCamera>() as u64,
            ),
            points: UploadBuffer::new(device, "roxlap-gpu scene_dda.grid_point_lights", 4096),
            sprite_points: UploadBuffer::new(
                device,
                "roxlap-gpu sprite_model_dda.point_lights",
                4096,
            ),
            camera_rows: Vec::new(),
            lights: GridLightRows::default(),
            scene_group: BindGroupCache::default(),
            sprite_group: BindGroupCache::default(),
        }
    }

    pub(super) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        dirty: &mut FrameDirty,
        lights: &SceneLights,
        cameras: &[Camera],
        grid_world: &[GridWorldTransform],
        sprites_visible: bool,
    ) -> (u32, u32) {
        pack_cameras(&mut self.camera_rows, cameras, grid_world, lights);
        self.cameras.write(device, queue, &self.camera_rows);
        if dirty.scene_lights || self.lights.grids != cameras.len() {
            let (points, flags, count) = pack_scene_lights(lights, cameras.len());
            self.points.write(device, queue, &points);
            self.lights = GridLightRows {
                grids: cameras.len(),
                sun_flags: flags,
                point_count: count,
            };
            dirty.scene_lights = false;
        }
        // A rig change while all sprites are hidden must survive until
        // the next visible sprite, independent of the terrain upload.
        if sprites_visible && dirty.sprite_lights {
            let points = lights.pack_sprite_lights();
            self.sprite_points.write(device, queue, &points);
            dirty.sprite_lights = false;
        }
        (self.lights.sun_flags, self.lights.point_count)
    }

    pub(super) fn scene_group(
        &mut self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        scene: &GpuSceneResident,
        dda: &SceneDdaResources,
        sky: &SkyPanorama,
        sun: &wgpu::TextureView,
        registry: Option<&SpriteRegistryResident>,
        tree: Option<&wgpu::Buffer>,
    ) -> wgpu::BindGroup {
        let shadows = dda.caster_bindings(registry, tree);
        SceneBindings {
            uniform: &dda.uniform_buf,
            color: &dda.framebuffer,
            depth: &dda.depth_buffer,
            cameras: &self.cameras.buffer,
            materials: &dda.materials_pal_buf,
            terrain_map: &dda.terrain_map_buf,
            points: &self.points.buffer,
            fog: &dda.fog_mask_buf,
            sky,
            sun,
        }
        .bind(
            device,
            layout,
            scene,
            shadows.as_slice().as_flattened(),
            Some(&mut self.scene_group),
        )
    }

    pub(super) fn sprite_group(
        &mut self,
        device: &wgpu::Device,
        dda: &SceneDdaResources,
        smd: &SpriteModelDdaResources,
        reg: &SpriteRegistryResident,
        terrain: Option<&GpuSceneResident>,
    ) -> &wgpu::BindGroup {
        SpriteBindings {
            uniform: &smd.uniform_buf,
            registry: reg,
            depth: &dda.depth_buffer,
            color: &dda.framebuffer,
            materials: &smd.materials_buf,
            points: &self.sprite_points.buffer,
        }
        .bind(
            &mut self.sprite_group,
            device,
            &smd.pipeline.bgl,
            terrain.map(|scene| (scene, &self.cameras.buffer)),
        )
    }
}

pub(super) fn pack_cameras(
    rows: &mut Vec<SceneDdaPerGridCamera>,
    cameras: &[Camera],
    grid_world: &[GridWorldTransform],
    lights: &SceneLights,
) {
    rows.clear();
    rows.extend(cameras.iter().map(SceneDdaPerGridCamera::from_camera));
    for (camera, transform) in rows.iter_mut().zip(grid_world) {
        camera.set_world_transform(transform);
    }
    inject_grid_sun_dirs(lights, rows);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn a_static_rig_repopulates_rows_when_more_grids_become_visible() {
        let Ok(gpu) = HeadlessGpu::new_blocking(GpuRendererSettings::default()) else {
            eprintln!("[skip] no GPU adapter reachable");
            return;
        };
        let mut pack = FramePackBuffers::new(&gpu.device);
        let mut dirty = FrameDirty::default();
        let lights = SceneLights {
            grid_point_lights: vec![vec![crate::lights::tests::point(false); MAX_POINT_LIGHTS]; 3],
            ..Default::default()
        };
        let cameras = [crate::frame::tests::CAMERA; 3];
        let mut upload = |pack: &mut FramePackBuffers, n: usize| {
            pack.upload(
                &gpu.device,
                &gpu.queue,
                &mut dirty,
                &lights,
                &cameras[..n],
                &[],
                false,
            )
        };
        upload(&mut pack, 1);
        let first = pack.points.buffer.clone();
        let (_, count) = upload(&mut pack, 3);
        assert_eq!(count as usize, MAX_POINT_LIGHTS);
        assert_ne!(first, pack.points.buffer);
        assert!(
            pack.points.buffer.size()
                >= (3 * MAX_POINT_LIGHTS * size_of::<crate::lights::GpuPointLight>()) as u64
        );
    }

    #[test]
    fn upload_reuses_exact_capacity_and_replaces_outgrown_storage() {
        let Ok(gpu) = HeadlessGpu::new_blocking(GpuRendererSettings::default()) else {
            eprintln!("[skip] no GPU adapter reachable");
            return;
        };
        let mut pack = FramePackBuffers::new(&gpu.device);
        let initial = pack.cameras.buffer.clone();
        let rows = [SceneDdaPerGridCamera::zeroed(); 5];
        pack.cameras.write(&gpu.device, &gpu.queue, &rows[..4]);
        assert_eq!(pack.cameras.buffer, initial);
        pack.cameras.write(&gpu.device, &gpu.queue, &rows);
        assert_ne!(pack.cameras.buffer, initial);
        let grown = pack.cameras.buffer.clone();
        pack.cameras.write(&gpu.device, &gpu.queue, &rows[..1]);
        assert_eq!(pack.cameras.buffer, grown);
    }
}
