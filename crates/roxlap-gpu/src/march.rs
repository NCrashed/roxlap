//! Compile both marchers up front. A uniform branch still leaves the
//! shadow DDA's register footprint in every invocation on some drivers.
//! Sharing the layout lets a light switch change just the pipeline.

use crate::{bgl_storage_entry, bgl_uniform_entry, shader_src::scene_shader_source};

pub(super) struct MarchPipelines {
    pub(super) bgl: wgpu::BindGroupLayout,
    pub(super) volume: std::sync::OnceLock<wgpu::ComputePipeline>,
    full: wgpu::ComputePipeline,
    simple: wgpu::ComputePipeline,
}

impl MarchPipelines {
    pub(super) fn new(
        device: &wgpu::Device,
        bgl: wgpu::BindGroupLayout,
        module: &wgpu::ShaderModule,
        entry: &str,
        specialize: bool,
    ) -> Self {
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(entry),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let build = |simple: bool| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("SIMPLE_MARCH", f64::from(u8::from(simple)))],
                    ..Default::default()
                },
                cache: None,
            })
        };
        let full = build(false);
        // The sprite shader on a lower-limit device already has a stub
        // for the shadow march, so a second pipeline would be identical.
        let simple = if specialize {
            build(true)
        } else {
            full.clone()
        };
        Self {
            bgl,
            full,
            simple,
            volume: std::sync::OnceLock::new(),
        }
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
        Self::new(device, bgl, &shader, "render_scene", true)
    }

    pub(super) fn select(&self, shadows: bool, terrain_materials: bool) -> &wgpu::ComputePipeline {
        if shadows || terrain_materials {
            &self.full
        } else {
            &self.simple
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::{GpuRendererSettings, HeadlessGpu};

    // Both variants should normally draw identical pixels. Use a one-word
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
                 @group(0) @binding(0) var<storage, read_write> result: u32;
                 @compute @workgroup_size(1) fn probe() { result = select(1u, 2u, SIMPLE_MARCH); }"
                    .into(),
            ),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[bgl_storage_entry(0, false)],
        });
        let pipelines = MarchPipelines::new(device, layout, &module, "probe", true);
        let result = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipelines.bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: result.as_entire_binding(),
            }],
        });
        let run = |shadows, materials| {
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(pipelines.select(shadows, materials));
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
        assert_eq!(run(false, false), 2);
        assert_eq!(run(true, false), 1);
        assert_eq!(run(false, true), 1);
        assert_eq!(run(true, true), 1);
        assert_eq!(run(false, false), 2);
    }
}
