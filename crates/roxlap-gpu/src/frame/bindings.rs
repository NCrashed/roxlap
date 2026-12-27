//! Binding numbers mirror the WGSL layouts. Only the surface renderer
//! keeps groups across frames. Cache hits borrow the current handles.
use super::*;

type BufferSlot<'a> = (u32, &'a wgpu::Buffer);

#[derive(Default)]
struct Bindings<'a> {
    buffers: &'a [BufferSlot<'a>],
    shadows: &'a [BufferSlot<'a>],
    views: &'a [(u32, &'a wgpu::TextureView)],
    samplers: &'a [(u32, &'a wgpu::Sampler)],
}

#[derive(Default)]
pub(crate) struct BindGroupCache {
    current: Option<CachedBindGroup>,
}

struct CachedBindGroup {
    buffers: Vec<(u32, wgpu::Buffer)>,
    views: Vec<(u32, wgpu::TextureView)>,
    group: wgpu::BindGroup,
}

impl Bindings<'_> {
    fn buffers(&self) -> impl Iterator<Item = BufferSlot<'_>> {
        self.buffers.iter().chain(self.shadows).copied()
    }

    fn create(
        &self,
        device: &wgpu::Device,
        label: &str,
        layout: &wgpu::BindGroupLayout,
    ) -> wgpu::BindGroup {
        let mut entries: Vec<_> = self
            .buffers()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        entries.extend(
            self.views
                .iter()
                .map(|&(binding, view)| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(view),
                }),
        );
        entries.extend(
            self.samplers
                .iter()
                .map(|&(binding, sampler)| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::Sampler(sampler),
                }),
        );
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &entries,
        })
    }

    // Each cache has one fixed layout. The sky sampler lives for the
    // renderer's lifetime, even when its texture and view are replaced.
    fn cached<'a>(
        &self,
        slot: &'a mut BindGroupCache,
        device: &wgpu::Device,
        label: &str,
        layout: &wgpu::BindGroupLayout,
    ) -> &'a wgpu::BindGroup {
        let hit = slot.current.as_ref().is_some_and(|cached| {
            self.buffers()
                .eq(cached.buffers.iter().map(|(id, b)| (*id, b)))
                && self
                    .views
                    .iter()
                    .copied()
                    .eq(cached.views.iter().map(|(id, v)| (*id, v)))
        });
        if !hit {
            slot.current = Some(CachedBindGroup {
                buffers: self.buffers().map(|(id, b)| (id, b.clone())).collect(),
                views: self.views.iter().map(|&(id, v)| (id, v.clone())).collect(),
                group: self.create(device, label, layout),
            });
        }
        &slot.current.as_ref().expect("group just cached").group
    }
}

pub(super) struct SceneBindings<'a> {
    pub uniform: &'a wgpu::Buffer,
    pub color: &'a wgpu::Buffer,
    pub depth: &'a wgpu::Buffer,
    pub cameras: &'a wgpu::Buffer,
    pub materials: &'a wgpu::Buffer,
    pub terrain_map: &'a wgpu::Buffer,
    pub points: &'a wgpu::Buffer,
    pub fog: &'a wgpu::Buffer,
    pub sky: &'a SkyPanorama,
    pub sun: &'a wgpu::TextureView,
}

impl GpuSceneResident {
    // All four slots are bound even on single-page scenes. Both marchers
    // must use the same order, though their WGSL binding numbers differ.
    fn pages(&self) -> &[wgpu::Buffer; scene::MAX_OCC_PAGES] {
        self.occupancy_pages
            .first_chunk()
            .expect("resident occupancy pages")
    }
}

impl SceneBindings<'_> {
    pub(super) fn bind(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        scene: &GpuSceneResident,
        shadows: &[BufferSlot<'_>],
        cache: Option<&mut BindGroupCache>,
    ) -> wgpu::BindGroup {
        let [page0, page1, page2, page3] = scene.pages();
        let bindings = Bindings {
            buffers: &[
                (0, self.uniform),
                (1, page0),
                (2, &scene.all_color_offsets),
                (3, &scene.all_colors),
                (4, &scene.all_chunk_colors_base),
                (5, &scene.all_chunk_occupancy),
                (6, &scene.grid_static_meta),
                (7, &scene.all_slot_chunk_idx),
                (8, self.color),
                (11, self.depth),
                (12, page1),
                (13, page2),
                (14, page3),
                (15, self.cameras),
                (16, self.materials),
                (17, self.terrain_map),
                (18, self.points),
                (22, self.fog),
            ],
            shadows,
            views: &[(9, &self.sky.view), (24, self.sun)],
            samplers: &[(10, &self.sky.sampler)],
        };
        match cache {
            Some(slot) => bindings
                .cached(slot, device, "roxlap-gpu scene_dda.bg", layout)
                .clone(),
            None => bindings.create(device, "roxlap-gpu headless.bg", layout),
        }
    }
}

impl SceneDdaResources {
    /// Capable pipelines require valid bindings even with zero casters.
    pub(super) fn caster_bindings<'a>(
        &'a self,
        registry: Option<&'a SpriteRegistryResident>,
        tree: Option<&'a wgpu::Buffer>,
    ) -> Option<[BufferSlot<'a>; 4]> {
        let dummy = self.sprite_cast_dummy.as_ref()?;
        let (instances, models, occupancy) = match registry {
            Some(reg) => (&reg.instances, &reg.model_meta, &reg.occupancy),
            None => (dummy, dummy, dummy),
        };
        Some([
            (19, instances),
            (20, models),
            (21, occupancy),
            (23, tree.unwrap_or(dummy)),
        ])
    }
}

pub(crate) struct SpriteBindings<'a> {
    pub uniform: &'a wgpu::Buffer,
    pub registry: &'a SpriteRegistryResident,
    pub depth: &'a wgpu::Buffer,
    pub color: &'a wgpu::Buffer,
    pub materials: &'a wgpu::Buffer,
    pub points: &'a wgpu::Buffer,
}

impl SpriteBindings<'_> {
    fn buffers(&self) -> [BufferSlot<'_>; 15] {
        let reg = self.registry;
        [
            (0, self.uniform),
            (1, &reg.occupancy),
            (2, &reg.colors),
            (3, &reg.color_offsets),
            (4, &reg.model_meta),
            (5, &reg.instances),
            (6, self.depth),
            (7, self.color),
            (8, &reg.tile_ranges),
            (9, &reg.tile_instances),
            (10, &reg.dirs),
            (11, &reg.colmul),
            (12, self.materials),
            (13, &reg.materials_vox),
            (15, self.points),
        ]
    }

    pub(crate) fn bind<'a>(
        &self,
        cache: &'a mut BindGroupCache,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        terrain: Option<(&GpuSceneResident, &wgpu::Buffer)>,
    ) -> &'a wgpu::BindGroup {
        let shadows = terrain.map(|(scene, cameras)| {
            let [page0, page1, page2, page3] = scene.pages();
            [
                (16, page0),
                (17, page1),
                (18, page2),
                (19, page3),
                (20, &scene.all_chunk_occupancy),
                (21, &scene.all_slot_chunk_idx),
                (22, &scene.grid_static_meta),
                (23, cameras),
            ]
        });
        Bindings {
            buffers: &self.buffers(),
            shadows: shadows.as_slice().as_flattened(),
            ..Default::default()
        }
        .cached(cache, device, "roxlap-gpu sprite_model_dda.bg", layout)
    }
}
