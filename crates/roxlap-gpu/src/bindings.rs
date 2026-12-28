//! Small helpers over wgpu's buffer, bind group and pipeline descriptors.

use std::ops::RangeInclusive;

pub(crate) fn bgl_uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    compute_entry(
        binding,
        wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
    )
}

pub(crate) fn bgl_storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    compute_entry(
        binding,
        wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
    )
}

/// Read-only storage buffers at consecutive bindings.
pub(crate) fn bgl_storage_entries(
    bindings: RangeInclusive<u32>,
) -> impl Iterator<Item = wgpu::BindGroupLayoutEntry> {
    bindings.map(|b| bgl_storage_entry(b, true))
}

pub(crate) fn bgl_texture_entry(
    binding: u32,
    sample_type: wgpu::TextureSampleType,
    view_dimension: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    compute_entry(
        binding,
        wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        },
    )
}

pub(crate) fn bgl_sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    compute_entry(
        binding,
        wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
    )
}

fn compute_entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    }
}

/// The same entry for a render pass's fragment shader.
pub(crate) fn for_fragment(entry: wgpu::BindGroupLayoutEntry) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        visibility: wgpu::ShaderStages::FRAGMENT,
        ..entry
    }
}

pub(crate) fn bind_group_layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    })
}

pub(crate) fn shader(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

/// Pipeline layout for a pass with a single bind group.
pub(crate) fn pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    })
}

pub(crate) fn compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout(device, label, bgl)),
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

/// A `vs_main` / `fs_main` pipeline that draws onto the swapchain, with
/// no depth attachment and no culling.
pub(crate) fn screen_pipeline(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    module: &wgpu::ShaderModule,
    vertices: &[Option<wgpu::VertexBufferLayout<'_>>],
    target: wgpu::ColorTargetState,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout(device, label, bgl)),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: vertices,
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(target)],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

/// Begin a render pass on one colour target, without depth.
pub(crate) fn screen_pass<'e>(
    encoder: &'e mut wgpu::CommandEncoder,
    label: &str,
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
) -> wgpu::RenderPass<'e> {
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load,
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// Run one thread per pixel, in the 8×8 workgroups the shaders declare.
pub(crate) fn dispatch_pixels(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    (w, h): (u32, u32),
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
}

pub(crate) fn uniform_buffer<T>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    buffer(
        device,
        label,
        size_of::<T>() as u64,
        wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    )
}

pub(crate) fn buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

/// A buffer rewritten from its start each time, and replaced by a bigger
/// one when the data outgrows it. A fresh buffer is zero-filled; bytes
/// past the latest write are stale, so shaders need the current count.
pub(crate) struct GrowBuffer {
    buffer: wgpu::Buffer,
    label: &'static str,
}

impl GrowBuffer {
    pub(crate) fn new(
        device: &wgpu::Device,
        label: &'static str,
        capacity: u64,
        usage: wgpu::BufferUsages,
    ) -> Self {
        let usage = usage | wgpu::BufferUsages::COPY_DST;
        Self {
            buffer: buffer(device, label, capacity, usage),
            label,
        }
    }

    pub(crate) fn storage(device: &wgpu::Device, label: &'static str, capacity: u64) -> Self {
        Self::new(device, label, capacity, wgpu::BufferUsages::STORAGE)
    }

    pub(crate) fn write<T: bytemuck::Pod>(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[T],
    ) {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        self.reserve(device, bytes.len() as u64);
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
    }

    /// Returns true when the buffer was replaced, which drops its contents.
    pub(crate) fn reserve(&mut self, device: &wgpu::Device, bytes: u64) -> bool {
        let grow = bytes > self.buffer.size();
        if grow {
            let usage = self.buffer.usage();
            self.buffer = buffer(device, self.label, bytes.next_power_of_two(), usage);
        }
        grow
    }

    pub(crate) fn get(&self) -> &wgpu::Buffer {
        &self.buffer
    }
}

/// A resource held by a cached bind group. wgpu handles compare by
/// identity, so a replaced buffer or view misses the cache by itself.
#[derive(Clone, PartialEq)]
pub(crate) enum Bound {
    Buffer(wgpu::Buffer),
    View(wgpu::TextureView),
    Sampler(wgpu::Sampler),
}

impl From<&wgpu::Buffer> for Bound {
    fn from(b: &wgpu::Buffer) -> Self {
        Self::Buffer(b.clone())
    }
}

impl From<&wgpu::TextureView> for Bound {
    fn from(v: &wgpu::TextureView) -> Self {
        Self::View(v.clone())
    }
}

impl From<&wgpu::Sampler> for Bound {
    fn from(s: &wgpu::Sampler) -> Self {
        Self::Sampler(s.clone())
    }
}

pub(crate) type Bindings = Vec<(u32, Bound)>;

pub(crate) fn bind_group(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    bindings: &[(u32, Bound)],
) -> wgpu::BindGroup {
    let entries: Vec<_> = bindings
        .iter()
        .map(|(binding, bound)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: match bound {
                Bound::Buffer(b) => b.as_entire_binding(),
                Bound::View(v) => wgpu::BindingResource::TextureView(v),
                Bound::Sampler(s) => wgpu::BindingResource::Sampler(s),
            },
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

/// The last bind group built for a pass, reused while it would bind
/// exactly the same resources.
#[derive(Default)]
pub(crate) struct BindGroupCache(Option<(Bindings, wgpu::BindGroup)>);

impl BindGroupCache {
    pub(crate) fn get(
        &mut self,
        device: &wgpu::Device,
        label: &str,
        layout: &wgpu::BindGroupLayout,
        bindings: Bindings,
    ) -> wgpu::BindGroup {
        if let Some((held, group)) = &self.0
            && *held == bindings
        {
            return group.clone();
        }
        let group = bind_group(device, label, layout, &bindings);
        self.0 = Some((bindings, group.clone()));
        group
    }
}

/// Copy `bytes` out of `source` into a new mappable buffer.
pub(crate) fn stage(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    source: &wgpu::Buffer,
    offset: u64,
    bytes: u64,
) -> wgpu::Buffer {
    let staging = buffer(
        device,
        "roxlap-gpu readback",
        bytes,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_buffer_to_buffer(source, offset, &staging, 0, bytes);
    queue.submit([encoder.finish()]);
    staging
}

/// Copy out part of a buffer and wait for it. Blocks on the GPU, so not
/// for the browser, where waiting would hang the only thread.
pub(crate) fn read_words(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    source: &wgpu::Buffer,
    offset: u64,
    words: u64,
) -> Option<Vec<u32>> {
    let staging = stage(device, queue, source, offset, words * 4);
    finish_read(device, &staging)
}

// The copy belongs to the submitting thread. Mapping and waiting can be
// deferred to an encoder thread, even if the source is resized meanwhile.
pub(crate) fn finish_read(device: &wgpu::Device, staging: &wgpu::Buffer) -> Option<Vec<u32>> {
    let (tx, rx) = std::sync::mpsc::channel();
    staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
    rx.recv().ok()?.ok()?;
    mapped_words(staging)
}

/// The contents of a buffer from [`stage`], once it is mapped.
pub(crate) fn mapped_words(staging: &wgpu::Buffer) -> Option<Vec<u32>> {
    let data = staging.slice(..).get_mapped_range().ok()?;
    let (words, _) = data.as_chunks::<4>();
    Some(words.iter().map(|w| u32::from_le_bytes(*w)).collect())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::{GpuRendererSettings, HeadlessGpu};

    #[test]
    fn grow_buffer_reuses_exact_capacity_and_replaces_outgrown_storage() {
        let Ok(gpu) = HeadlessGpu::new_blocking(GpuRendererSettings::default()) else {
            eprintln!("[skip] no GPU adapter reachable");
            return;
        };
        let mut buffer = GrowBuffer::storage(&gpu.device, "test", 16);
        let initial = buffer.get().clone();
        buffer.write(&gpu.device, &gpu.queue, &[1u32; 4]);
        assert_eq!(*buffer.get(), initial);
        buffer.write(&gpu.device, &gpu.queue, &[1u32; 5]);
        assert_ne!(*buffer.get(), initial);
        let grown = buffer.get().clone();
        buffer.write(&gpu.device, &gpu.queue, &[1u32; 1]);
        assert_eq!(*buffer.get(), grown);
    }
}
