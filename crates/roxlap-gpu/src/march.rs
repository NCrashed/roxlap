//! Compile only the terrain family in use. Opaque frames prewarm both
//! light settings so toggling shadows never needs a new pipeline. A
//! uniform branch alone can retain the shadow march's register footprint.

use crate::{bgl_storage_entry, bgl_uniform_entry, shader_src::scene_shader_source};
use std::sync::OnceLock;

// Only mapped materials within the uploaded prefix can require compositing.
// A glowing voxel still terminates its ray at the first occupied cell.
pub(super) fn terrain_mapping(
    table: &roxlap_formats::material::MaterialTable,
    map: &[(roxlap_formats::Rgb, u8)],
) -> (Vec<[u32; 2]>, bool) {
    let rows = &map[..map.len().min(256)];
    let layered = rows.iter().any(|&(_, m)| !table.get(m).is_opaque());
    let packed = rows
        .iter()
        .map(|&(c, m)| [c.0 & 0x00ff_ffff, u32::from(m)])
        .collect();
    (packed, layered)
}

struct Opaque {
    shadowed: wgpu::ComputePipeline,
    simple: wgpu::ComputePipeline,
}

pub(super) struct MarchPipelines {
    pub(super) bgl: wgpu::BindGroupLayout,
    pub(super) volume: OnceLock<wgpu::ComputePipeline>,
    layout: wgpu::PipelineLayout,
    module: wgpu::ShaderModule,
    entry: &'static str,
    specialize: bool,
    opaque: OnceLock<Opaque>,
    layered: OnceLock<wgpu::ComputePipeline>,
}

impl MarchPipelines {
    pub(super) fn new(
        device: &wgpu::Device,
        bgl: wgpu::BindGroupLayout,
        module: wgpu::ShaderModule,
        entry: &'static str,
        specialize: bool,
    ) -> Self {
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(entry),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        Self {
            bgl,
            module,
            layout,
            entry,
            specialize,
            opaque: OnceLock::new(),
            layered: OnceLock::new(),
            volume: OnceLock::new(),
        }
    }

    fn build(&self, device: &wgpu::Device, simple: bool, layered: bool) -> wgpu::ComputePipeline {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(self.entry),
            layout: Some(&self.layout),
            module: &self.module,
            entry_point: Some(self.entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[
                    ("SIMPLE_MARCH", f64::from(u8::from(simple))),
                    ("LAYERED_MARCH", f64::from(u8::from(layered))),
                ],
                ..Default::default()
            },
            cache: None,
        })
    }

    pub(super) fn scene(device: &wgpu::Device, capable: bool) -> Self {
        // XS.4.3 — on sprite-shadow-capable devices, splice the sprite-cast
        // snippet over the `sprites_occlude` stub (binds the sprite registry at
        // 19..21 and the sprite shadow BVH at 23).
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scene_dda.wgsl"),
            source: wgpu::ShaderSource::Wgsl(scene_shader_source(capable).into()),
        });
        let mut entries = vec![
            bgl_uniform_entry(0),
            bgl_storage_entry(1, true),
            bgl_storage_entry(2, true),
            bgl_storage_entry(3, true),
            bgl_storage_entry(4, true),
            bgl_storage_entry(5, true),
            bgl_storage_entry(6, true),
            bgl_storage_entry(7, true),
            // Framebuffer storage buffer (read-write; the scene +
            // sprite passes write packed pixels into it).
            bgl_storage_entry(8, false),
            // GPU.8 sky panorama + sampler.
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 10,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            // GPU.9 — read-write per-pixel depth buffer.
            bgl_storage_entry(11, false),
            // Occupancy pages 1..MAX_OCC_PAGES (page 0 is
            // binding 1). Unused pages bind a dummy buffer.
            bgl_storage_entry(12, true),
            bgl_storage_entry(13, true),
            bgl_storage_entry(14, true),
            // Per-grid cameras (runtime-sized; one per grid).
            bgl_storage_entry(15, true),
            // TV.6 — material palette + terrain colour→material map.
            bgl_storage_entry(16, true),
            bgl_storage_entry(17, true),
            // DL — per-grid point lights (18). Sun dir rides in
            // PerGridCamera (binding 15) to stay within the 16
            // storage-buffer limit.
            bgl_storage_entry(18, true),
        ];
        if capable {
            // XS.4.3 — sprite registry for the sprite-cast shadow march.
            entries.push(bgl_storage_entry(19, true)); // sprite_instances
            entries.push(bgl_storage_entry(20, true)); // sprite_models
            entries.push(bgl_storage_entry(21, true)); // sprite_occupancy
            entries.push(bgl_storage_entry(23, true)); // sprite shadow BVH
        }
        // FW.3 — fog-of-war mask (22, always present; clears the
        // conditional sprite-cast slots).
        entries.push(bgl_storage_entry(22, true));
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 24,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            count: None,
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("roxlap-gpu scene_dda.bgl"),
            entries: &entries,
        });
        Self::new(device, bgl, shader, "render_scene", true)
    }

    pub(super) fn select(
        &self,
        device: &wgpu::Device,
        shadows: bool,
        layered: bool,
    ) -> &wgpu::ComputePipeline {
        if layered {
            return self.layered.get_or_init(|| self.build(device, false, true));
        }
        self.unlayered(device, shadows)
    }

    /// The sprite shader only specializes shadow reception. It never uses
    /// the terrain shader's translucent-layer traversal.
    pub(super) fn unlayered(&self, device: &wgpu::Device, shadows: bool) -> &wgpu::ComputePipeline {
        let opaque = self.opaque.get_or_init(|| {
            let shadowed = self.build(device, false, false);
            // Lower-limit devices already use a stub for sprite shadows.
            let simple = if self.specialize {
                self.build(device, true, false)
            } else {
                shadowed.clone()
            };
            Opaque { shadowed, simple }
        });
        if shadows {
            &opaque.shadowed
        } else {
            &opaque.simple
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::{GpuRendererSettings, HeadlessGpu};

    #[test]
    fn only_uploaded_blend_modes_need_the_layered_march() {
        use roxlap_formats::{
            Rgb,
            material::{Material, MaterialTable},
        };
        let mut table = MaterialTable::new();
        table.set(1, Material::glow(175));
        table.set(2, Material::alpha_blend(120));
        let mut map = vec![(Rgb(0xab12_3456), 1); 256];
        map.push((Rgb(0), 2));
        let (packed, layered) = terrain_mapping(&table, &map);
        assert_eq!(packed, vec![[0x12_3456, 1]; 256]);
        assert!(!layered);
        map.swap(255, 256);
        assert!(terrain_mapping(&table, &map).1);
        assert_eq!(terrain_mapping(&table, &[]), (vec![], false));
    }

    // All variants should normally draw identical pixels. Use a one-word
    // shader to make an accidental fallback to the expensive one observable.
    #[test]
    fn march_specialization_tracks_each_frame() {
        let Ok(gpu) = HeadlessGpu::new_blocking(GpuRendererSettings::default()) else {
            return;
        };
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "override SIMPLE_MARCH: bool = false;
                 override LAYERED_MARCH: bool = false;
                 @group(0) @binding(0) var<storage, read_write> result: u32;
                 @compute @workgroup_size(1) fn probe() {
                     result = select(1u, 2u, SIMPLE_MARCH) + select(0u, 2u, LAYERED_MARCH);
                 }"
                .into(),
            ),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[bgl_storage_entry(0, false)],
        });
        let build = |specialize| {
            MarchPipelines::new(device, layout.clone(), module.clone(), "probe", specialize)
        };
        let terrain = build(true);
        let result = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: result.as_entire_binding(),
            }],
        });
        let run = |pipelines: &MarchPipelines, shadows, layered| {
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipelines.select(device, shadows, layered));
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            gpu.queue.submit([encoder.finish()]);
            let (tx, rx) = std::sync::mpsc::channel();
            wgpu::util::DownloadBuffer::read_buffer(
                device,
                &gpu.queue,
                &result.slice(..),
                move |r| {
                    tx.send(u32::from_ne_bytes(r.unwrap()[..].try_into().unwrap()))
                        .unwrap();
                },
            );
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            rx.recv().unwrap()
        };
        assert_eq!(run(&terrain, false, false), 2);
        assert_eq!(run(&terrain, true, false), 1);
        assert!(terrain.layered.get().is_none());
        assert_eq!(run(&terrain, false, true), 3);
        assert_eq!(run(&terrain, true, true), 3);
        assert!(terrain.layered.get().is_some());
        assert_eq!(run(&terrain, false, false), 2);

        let glass = build(true);
        assert_eq!(run(&glass, false, true), 3);
        assert!(glass.opaque.get().is_none());

        // No shadow bindings means both choices share the same stub.
        let stub = build(false);
        assert_eq!(run(&stub, false, false), 1);
        assert_eq!(run(&stub, true, false), 1);
    }
}
