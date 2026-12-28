//! From the marched pixels to the window: supersampling, tint and
//! posterize at the logical size, then a nearest-neighbour upscale.

use bytemuck::{Pod, Zeroable};

use crate::PosterizeGpu;
use crate::bindings::{
    bgl_storage_entry, bgl_uniform_entry, bind_group, bind_group_layout, compute_pipeline,
    dispatch_pixels, for_fragment, screen_pass, screen_pipeline, shader, uniform_buffer,
};
use crate::scene_pass::{MarchTarget, pixel_buffer};

/// `Resolve` in `scene_resolve.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ResolveParams {
    src_size: [u32; 2],
    dst_size: [u32; 2],
    ssaa: u32,
    levels: [u32; 3],
    dither: u32,
    tint_rgb: u32,
    tint_strength: u32,
    _pad: u32,
}

/// `Dims` in `scene_blit.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BlitParams {
    src_size: [u32; 2],
    dst_size: [u32; 2],
    flip_x: u32,
    _pad: [u32; 3],
}

/// Colour grading for one frame.
#[derive(Clone, Copy, Default)]
pub(crate) struct Grade {
    pub(crate) posterize: Option<PosterizeGpu>,
    /// Packed `0x00RRGGBB` and a non-zero strength.
    pub(crate) tint: Option<(u32, u8)>,
}

/// Compiled once. Only the targets follow the window size.
pub(crate) struct PostPipelines {
    resolve: wgpu::ComputePipeline,
    resolve_bgl: wgpu::BindGroupLayout,
    blit: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
}

impl PostPipelines {
    pub(crate) fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let resolve_bgl = bind_group_layout(
            device,
            "roxlap-gpu resolve",
            &[
                bgl_storage_entry(0, true),
                bgl_storage_entry(1, false),
                bgl_uniform_entry(2),
            ],
        );
        let resolve_module = shader(
            device,
            "scene_resolve.wgsl",
            include_str!("../shaders/scene_resolve.wgsl"),
        );
        let blit_bgl = bind_group_layout(
            device,
            "roxlap-gpu blit",
            &[
                for_fragment(bgl_storage_entry(0, true)),
                for_fragment(bgl_uniform_entry(1)),
            ],
        );
        let blit_module = shader(
            device,
            "scene_blit.wgsl",
            include_str!("../shaders/scene_blit.wgsl"),
        );
        Self {
            resolve: compute_pipeline(
                device,
                "roxlap-gpu resolve",
                &resolve_bgl,
                &resolve_module,
                "main",
            ),
            resolve_bgl,
            blit: screen_pipeline(
                device,
                "roxlap-gpu blit",
                &blit_bgl,
                &blit_module,
                &[],
                surface_format.into(),
            ),
            blit_bgl,
        }
    }
}

/// Everything sized to the window, rebuilt when any of the sizes change.
pub(crate) struct FrameTargets {
    pub(crate) march: MarchTarget,
    pub(crate) logical_size: (u32, u32),
    surface_size: (u32, u32),
    resolved: wgpu::Buffer,
    resolve_params: wgpu::Buffer,
    resolve_bg: wgpu::BindGroup,
    blit_params: wgpu::Buffer,
    blit_resolved: wgpu::BindGroup,
    blit_marched: wgpu::BindGroup,
    /// Whether the last frame needed the resolve pass. A capture has to
    /// read the buffer that frame wrote, whatever has been set since.
    resolved_last: bool,
}

impl FrameTargets {
    pub(crate) fn new(
        device: &wgpu::Device,
        pipelines: &PostPipelines,
        march_size: (u32, u32),
        logical_size: (u32, u32),
        surface_size: (u32, u32),
    ) -> Self {
        let march = MarchTarget::new(device, march_size);
        let resolved = pixel_buffer(device, "roxlap-gpu resolved", logical_size);
        let resolve_params = uniform_buffer::<ResolveParams>(device, "roxlap-gpu resolve");
        let blit_params = uniform_buffer::<BlitParams>(device, "roxlap-gpu blit");
        let blit = |source: &wgpu::Buffer| {
            bind_group(
                device,
                "roxlap-gpu blit",
                &pipelines.blit_bgl,
                &[(0, source.into()), (1, (&blit_params).into())],
            )
        };
        Self {
            resolve_bg: bind_group(
                device,
                "roxlap-gpu resolve",
                &pipelines.resolve_bgl,
                &[
                    (0, (&march.color).into()),
                    (1, (&resolved).into()),
                    (2, (&resolve_params).into()),
                ],
            ),
            blit_resolved: blit(&resolved),
            blit_marched: blit(&march.color),
            march,
            logical_size,
            surface_size,
            resolved,
            resolve_params,
            blit_params,
            resolved_last: false,
        }
    }

    pub(crate) fn fits(&self, march: (u32, u32), logical: (u32, u32), surface: (u32, u32)) -> bool {
        (self.march.size, self.logical_size, self.surface_size) == (march, logical, surface)
    }

    /// Bring the marched pixels to `view`, skipping the resolve pass when
    /// it would only copy them.
    pub(crate) fn finish(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &PostPipelines,
        view: &wgpu::TextureView,
        grade: Grade,
        flip_x: bool,
    ) {
        self.resolved_last = self.march.size != self.logical_size
            || grade.posterize.is_some()
            || grade.tint.is_some();
        if self.resolved_last {
            let (tint_rgb, tint_strength) = grade.tint.unwrap_or_default();
            let params = ResolveParams {
                src_size: self.march.size.into(),
                dst_size: self.logical_size.into(),
                ssaa: self.march.size.0 / self.logical_size.0,
                levels: grade.posterize.map_or([1; 3], |p| p.levels),
                dither: grade.posterize.map_or(0, |p| p.dither),
                tint_rgb,
                tint_strength: tint_strength.into(),
                _pad: 0,
            };
            queue.write_buffer(&self.resolve_params, 0, bytemuck::bytes_of(&params));
            dispatch_pixels(
                encoder,
                "roxlap-gpu resolve",
                &pipelines.resolve,
                &self.resolve_bg,
                self.logical_size,
            );
        }
        self.blit(queue, encoder, pipelines, view, self.surface_size, flip_x);
    }

    pub(crate) fn blit(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pipelines: &PostPipelines,
        view: &wgpu::TextureView,
        size: (u32, u32),
        flip_x: bool,
    ) {
        let blit = BlitParams {
            src_size: self.logical_size.into(),
            dst_size: size.into(),
            flip_x: flip_x.into(),
            _pad: [0; 3],
        };
        queue.write_buffer(&self.blit_params, 0, bytemuck::bytes_of(&blit));
        let mut pass = screen_pass(
            encoder,
            "roxlap-gpu blit",
            view,
            wgpu::LoadOp::Clear(wgpu::Color::BLACK),
        );
        pass.set_pipeline(&pipelines.blit);
        let source = if self.resolved_last {
            &self.blit_resolved
        } else {
            &self.blit_marched
        };
        pass.set_bind_group(0, source, &[]);
        pass.draw(0..3, 0..1);
    }

    /// The last frame's pixels at the logical size, before the upscale.
    pub(crate) fn frame_pixels(&self) -> &wgpu::Buffer {
        if self.resolved_last {
            &self.resolved
        } else {
            &self.march.color
        }
    }
}
