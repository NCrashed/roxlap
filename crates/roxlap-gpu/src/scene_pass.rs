//! Buffers and bindings of the terrain pass, shared by both renderers.

use crate::bindings::{Bindings, Bound, GrowBuffer, buffer, uniform_buffer};
use crate::frame::{SceneDdaPerGridCamera, SceneDdaUniform};
use crate::lights::GpuPointLight;
use crate::materials::TerrainMaterials;
use crate::projected_sun::SunAtlas;
use crate::sky::SkyPanorama;
use crate::{GpuSceneResident, sprite_model::SpriteRegistryResident};

/// The bindings below name each occupancy page. Change them, the layout
/// and the shaders together with the page count.
const _: () = assert!(crate::scene::MAX_OCC_PAGES == 4);

/// Colour and depth written by the terrain and sprite passes. Plain
/// buffers, not storage textures: Chrome tiles texture writes in a way
/// that a later read disagrees with.
pub(crate) struct MarchTarget {
    pub(crate) size: (u32, u32),
    /// Packed `rgba8unorm`, tight rows.
    pub(crate) color: wgpu::Buffer,
    /// World distance along each pixel's ray, as `f32` bits.
    pub(crate) depth: wgpu::Buffer,
}

impl MarchTarget {
    pub(crate) fn new(device: &wgpu::Device, size: (u32, u32)) -> Self {
        Self {
            size,
            color: pixel_buffer(device, "roxlap-gpu scene.color", size),
            depth: pixel_buffer(device, "roxlap-gpu scene.depth", size),
        }
    }
}

/// One word per pixel, written by a shader and readable by the host.
pub(crate) fn pixel_buffer(device: &wgpu::Device, label: &str, (w, h): (u32, u32)) -> wgpu::Buffer {
    buffer(
        device,
        label,
        u64::from(w) * u64::from(h) * 4,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
    )
}

/// The pass's inputs that don't depend on the screen size.
pub(crate) struct SceneInputs {
    pub(crate) uniform: wgpu::Buffer,
    pub(crate) grid_cameras: GrowBuffer,
    pub(crate) point_lights: GrowBuffer,
    materials: GrowBuffer,
    terrain_map: GrowBuffer,
    pub(crate) fog_mask: GrowBuffer,
    /// Bound in place of sprite casters on a frame without any. Present
    /// only on devices whose layout has those bindings.
    no_casters: Option<wgpu::Buffer>,
}

/// Sprites that shadow the terrain, with the tree over their bounds.
pub(crate) struct SpriteCasters<'a> {
    pub(crate) registry: &'a SpriteRegistryResident,
    /// The tree's buffer and node count. `None` when nothing casts.
    pub(crate) nodes: Option<&'a (wgpu::Buffer, u32)>,
}

impl SceneInputs {
    pub(crate) fn new(device: &wgpu::Device, sprite_shadows: bool) -> Self {
        // Enough for a few grids and a few dozen lights without regrowing.
        let cameras = 4 * size_of::<SceneDdaPerGridCamera>() as u64;
        Self {
            uniform: uniform_buffer::<SceneDdaUniform>(device, "roxlap-gpu scene.uniform"),
            grid_cameras: GrowBuffer::storage(device, "roxlap-gpu scene.grid_cameras", cameras),
            point_lights: GrowBuffer::storage(device, "roxlap-gpu scene.point_lights", 4096),
            materials: GrowBuffer::storage(device, "roxlap-gpu scene.materials", 256 * 16),
            terrain_map: GrowBuffer::storage(device, "roxlap-gpu scene.terrain_map", 256 * 8),
            // All zero: fog of war is off.
            fog_mask: GrowBuffer::storage(device, "roxlap-gpu scene.fog_mask", 16),
            no_casters: sprite_shadows.then(|| {
                buffer(
                    device,
                    "roxlap-gpu scene.no_casters",
                    SpriteRegistryResident::STAND_IN_BYTES,
                    wgpu::BufferUsages::STORAGE,
                )
            }),
        }
    }

    pub(crate) fn write_materials(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        terrain: &TerrainMaterials,
    ) {
        self.materials
            .write(device, queue, terrain.palette.rows.as_slice());
        self.terrain_map.write(device, queue, &terrain.map_rows());
    }

    pub(crate) fn write_frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniform: &SceneDdaUniform,
        cameras: &[SceneDdaPerGridCamera],
    ) {
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(uniform));
        self.grid_cameras.write(device, queue, cameras);
    }

    pub(crate) fn write_lights(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        lights: &[GpuPointLight],
    ) {
        self.point_lights.write(device, queue, lights);
    }

    /// Must match the layout in [`crate::march::MarchPipelines::scene`].
    pub(crate) fn bindings(
        &self,
        scene: &GpuSceneResident,
        target: &MarchTarget,
        sky: &SkyPanorama,
        sun: &SunAtlas,
        casters: Option<&SpriteCasters>,
    ) -> Bindings {
        let mut out: Bindings = vec![
            (0, (&self.uniform).into()),
            (2, (&scene.all_color_offsets).into()),
            (3, (&scene.all_colors).into()),
            (4, (&scene.all_chunk_colors_base).into()),
            (5, (&scene.all_chunk_occupancy).into()),
            (6, (&scene.grid_static_meta).into()),
            (7, (&scene.all_slot_chunk_idx).into()),
            (8, (&target.color).into()),
            (9, (&sky.view).into()),
            (10, (&sky.sampler).into()),
            (11, (&target.depth).into()),
            (15, self.grid_cameras.get().into()),
            (16, self.materials.get().into()),
            (17, self.terrain_map.get().into()),
            (18, self.point_lights.get().into()),
            (22, self.fog_mask.get().into()),
            (24, (&sun.view).into()),
        ];
        out.extend([1, 12, 13, 14].into_iter().zip(occupancy_pages(scene)));
        if let Some(none) = &self.no_casters {
            let nodes = casters
                .and_then(|c| c.nodes)
                .map_or(none, |(nodes, _)| nodes);
            let (instances, models, occupancy) = casters.map_or((none, none, none), |c| {
                let r = c.registry;
                (&r.instances, &r.model_meta, &r.occupancy)
            });
            out.extend([
                (19, instances.into()),
                (20, models.into()),
                (21, occupancy.into()),
                (23, nodes.into()),
            ]);
        }
        out
    }

    /// What a sprite needs to march shadow rays through the terrain, for
    /// bindings 16 to 24 of the sprite pass.
    pub(crate) fn terrain_for_sprites(&self, scene: &GpuSceneResident) -> Bindings {
        (16..20)
            .zip(occupancy_pages(scene))
            .chain([
                (20, (&scene.all_chunk_occupancy).into()),
                (21, (&scene.all_slot_chunk_idx).into()),
                (22, (&scene.grid_static_meta).into()),
                (23, self.grid_cameras.get().into()),
                (24, self.fog_mask.get().into()),
            ])
            .collect()
    }
}

fn occupancy_pages(scene: &GpuSceneResident) -> impl Iterator<Item = Bound> + '_ {
    scene.occupancy_pages.iter().map(Bound::from)
}
