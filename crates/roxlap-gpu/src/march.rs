//! Compile only the terrain family in use. Opaque frames prewarm both
//! light settings so toggling shadows never needs a new pipeline. A
//! uniform branch alone can retain the shadow march's register footprint.

use std::sync::OnceLock;

use crate::bindings::{
    bgl_sampler_entry, bgl_storage_entries, bgl_storage_entry, bgl_texture_entry,
    bgl_uniform_entry, bind_group_layout, pipeline_layout, shader,
};
use crate::shader_src::scene_shader_source;

/// A pass with and without its shadow rays.
struct Lighting {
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
    sun_only: OnceLock<wgpu::ComputePipeline>,
    shadowed: OnceLock<wgpu::ComputePipeline>,
    simple: OnceLock<wgpu::ComputePipeline>,
    layered: OnceLock<Lighting>,
}

impl MarchPipelines {
    pub(super) fn new(
        device: &wgpu::Device,
        bgl: wgpu::BindGroupLayout,
        module: wgpu::ShaderModule,
        entry: &'static str,
        specialize: bool,
    ) -> Self {
        let layout = pipeline_layout(device, entry, &bgl);
        Self {
            bgl,
            module,
            layout,
            entry,
            specialize,
            sun_only: OnceLock::new(),
            shadowed: OnceLock::new(),
            simple: OnceLock::new(),
            layered: OnceLock::new(),
            volume: OnceLock::new(),
        }
    }

    fn build(&self, device: &wgpu::Device, simple: bool, layered: bool) -> wgpu::ComputePipeline {
        self.compile(
            device,
            &[
                ("SIMPLE_MARCH", f64::from(u8::from(simple))),
                ("LAYERED_MARCH", f64::from(u8::from(layered))),
            ],
        )
    }

    pub(super) fn sun_only(&self, device: &wgpu::Device) -> &wgpu::ComputePipeline {
        // Keep a switch to unshadowed rendering free of shader compilation.
        self.opaque_variant(device, true);
        self.sun_only
            .get_or_init(|| self.compile(device, &[("SUN_ONLY", 1.0)]))
    }

    fn compile(&self, device: &wgpu::Device, constants: &[(&str, f64)]) -> wgpu::ComputePipeline {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(self.entry),
            layout: Some(&self.layout),
            module: &self.module,
            entry_point: Some(self.entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants,
                ..Default::default()
            },
            cache: None,
        })
    }

    /// The terrain marcher. `capable` adds the sprite registry and its
    /// shadow tree, for shadows cast by sprites.
    pub(super) fn scene(device: &wgpu::Device, capable: bool) -> Self {
        use wgpu::{TextureSampleType as Sample, TextureViewDimension as View};
        let module = shader(device, "scene_dda.wgsl", &scene_shader_source(capable));
        let mut entries = vec![bgl_uniform_entry(0)];
        entries.extend(bgl_storage_entries(1..=7)); // voxels and grids
        entries.push(bgl_storage_entry(8, false)); // colour
        entries.push(bgl_texture_entry(
            9,
            Sample::Float { filterable: true },
            View::D2,
        )); // sky
        entries.push(bgl_sampler_entry(10));
        entries.push(bgl_storage_entry(11, false)); // depth
        entries.extend(bgl_storage_entries(12..=14)); // occupancy pages 1 to 3
        entries.extend(bgl_storage_entries(15..=18)); // cameras, materials, lights
        entries.push(bgl_storage_entry(22, true)); // fog of war
        entries.push(bgl_texture_entry(24, Sample::Uint, View::D2Array)); // sun depths
        if capable {
            entries.extend(bgl_storage_entries(19..=21)); // sprites
            entries.push(bgl_storage_entry(23, true)); // sprite shadow tree
        }
        let bgl = bind_group_layout(device, "roxlap-gpu scene", &entries);
        Self::new(device, bgl, module, "render_scene", true)
    }

    pub(super) fn select(
        &self,
        device: &wgpu::Device,
        shadows: bool,
        layered: bool,
    ) -> &wgpu::ComputePipeline {
        if !layered {
            return self.unlayered(device, shadows);
        }
        // The loader prepares opaque variants separately. Layered terrain
        // compiles both shadow settings on its first frame.
        let lighting = self.layered.get_or_init(|| {
            let shadowed = self.build(device, false, layered);
            // Lower-limit devices already use a stub for sprite shadows.
            let simple = if self.specialize {
                self.build(device, true, layered)
            } else {
                shadowed.clone()
            };
            Lighting { shadowed, simple }
        });
        if shadows {
            &lighting.shadowed
        } else {
            &lighting.simple
        }
    }

    /// The sprite shader only specializes shadow reception. It never uses
    /// the terrain shader's translucent-layer traversal.
    pub(super) fn unlayered(&self, device: &wgpu::Device, shadows: bool) -> &wgpu::ComputePipeline {
        // Keep both variants ready even for callers without a loading screen.
        if !shadows && self.sun_only.get().is_some() {
            return self.opaque_variant(device, true);
        }
        let shadowed = self.opaque_variant(device, false);
        let simple = self.opaque_variant(device, true);
        if shadows { shadowed } else { simple }
    }

    pub(super) fn opaque_variant(
        &self,
        device: &wgpu::Device,
        simple: bool,
    ) -> &wgpu::ComputePipeline {
        // Lower-limit devices already use a stub for sprite shadows.
        let simple = simple && self.specialize;
        let slot = if simple { &self.simple } else { &self.shadowed };
        slot.get_or_init(|| self.build(device, simple, false))
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::{GpuRendererSettings, HeadlessGpu};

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
        assert_eq!(run(&terrain, false, true), 4);
        assert_eq!(run(&terrain, true, true), 3);
        assert!(terrain.layered.get().is_some());
        assert_eq!(run(&terrain, false, false), 2);

        let glass = build(true);
        assert_eq!(run(&glass, false, true), 4);
        assert!(glass.shadowed.get().is_none() && glass.simple.get().is_none());

        // No shadow bindings means both choices share the same stub.
        let stub = build(false);
        assert_eq!(run(&stub, false, false), 1);
        assert_eq!(run(&stub, true, false), 1);
    }

    #[test]
    fn worker_prepares_the_same_pipelines_as_the_first_opaque_frame() {
        use crate::{GpuRendererSettings, HeadlessGpu, ShaderLoader, ShaderStage::*};
        let Ok(gpu) = HeadlessGpu::new_blocking(GpuRendererSettings::default()) else {
            return;
        };
        let capable = gpu.device.limits().max_storage_buffers_per_shader_stage
            >= crate::device::SPRITE_SHADOW_MIN_STORAGE_BUFFERS;
        for shadows in [false, true].into_iter().filter(|s| !s || capable) {
            let loader = ShaderLoader::new(&gpu.device, wgpu::TextureFormat::Bgra8Unorm, shadows);
            let mut expected = vec![Terrain, TerrainSimple, Sprites];
            if shadows {
                expected.push(SpritesSimple);
            }
            expected.push(PostProcess);
            assert_eq!(loader.stages(), expected);
            let worker = loader.clone();
            let done = std::thread::spawn(move || {
                let mut events = Vec::new();
                worker.prepare(|stage| {
                    // A completion event must describe the pipeline ready *now*,
                    // even if the remaining stages are still compiling.
                    let pass = match stage {
                        Terrain | TerrainSimple => Some(worker.terrain()),
                        Sprites | SpritesSimple => Some(worker.sprites().as_ref()),
                        PostProcess => None,
                    };
                    if let Some(pass) = pass {
                        assert!(pass.shadowed.get().is_some());
                        assert_eq!(
                            pass.simple.get().is_some(),
                            matches!(stage, TerrainSimple | SpritesSimple)
                        );
                    }
                    events.push(stage);
                });
                events
            })
            .join()
            .unwrap();
            assert_eq!(done, expected);
            for (march, specialized) in [
                (loader.terrain(), true),
                (loader.sprites().as_ref(), shadows),
            ] {
                let full = march.shadowed.get().expect("ready before the first frame");
                assert_eq!(march.simple.get().is_some(), specialized);
                assert_eq!(march.unlayered(&gpu.device, true), full);
                assert_eq!(
                    march.unlayered(&gpu.device, false),
                    march.simple.get().unwrap_or(full)
                );
                assert!(march.layered.get().is_none() && march.volume.get().is_none());
            }
        }
    }
}
