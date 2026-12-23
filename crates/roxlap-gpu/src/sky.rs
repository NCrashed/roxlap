//! Keep the sampled view (and thus the cached scene bind group) across
//! animation frames. Queue writes are ordered after the previous submission.

pub(super) struct SkyPanorama {
    pub(super) view: wgpu::TextureView,
    pub(super) sampler: wgpu::Sampler,
}

impl SkyPanorama {
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue, pixel: [u8; 4]) -> Self {
        let view = Self::allocate(device, 1, 1);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("roxlap-gpu sky_sampler"),
            // Voxlap stores elevation along U and wrapping azimuth along V.
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let mut sky = Self { view, sampler };
        sky.upload(device, queue, &pixel, 1, 1);
        sky
    }

    fn allocate(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
        device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("roxlap-gpu sky_texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor::default())
    }

    pub(super) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        rgba: &[u8],
        width: u32,
        height: u32,
    ) {
        assert_eq!(
            rgba.len(),
            (width as usize) * (height as usize) * 4,
            "set_sky_panorama: expected w*h*4 bytes, got {}",
            rgba.len(),
        );
        let size = self.view.texture().size();
        if (width, height) != (size.width, size.height) {
            self.view = Self::allocate(device, width, height);
        }
        let texture = self.view.texture();
        queue.write_texture(
            texture.as_image_copy(),
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            texture.size(),
        );
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use crate::{
        GpuRendererSettings, GpuSceneResident, HeadlessGpu, HeadlessSceneRenderer, SceneUpload,
    };

    #[test]
    fn sky_animation_keeps_the_view_and_uploads_fresh_pixels() {
        let Ok(gpu) = HeadlessGpu::new_blocking(GpuRendererSettings::default()) else {
            return;
        };
        let scene = GpuSceneResident::upload(&gpu.device, &SceneUpload { grids: vec![] });
        let mut renderer = HeadlessSceneRenderer::new(&gpu.device, &gpu.queue, 4, 4);
        let draw = |r: &HeadlessSceneRenderer| {
            r.render(&gpu.device, &gpu.queue, &scene, &[], 1.0, 64, 64.)
        };
        let first = renderer.sky.view.clone();
        let red = [255, 0, 0, 255].repeat(6);
        let blue = [0, 0, 255, 255].repeat(6);
        renderer.sky.upload(&gpu.device, &gpu.queue, &red, 3, 2);
        let view = renderer.sky.view.clone();
        assert_ne!(first, view);
        assert_eq!(draw(&renderer), vec![0xff00_00ff; 16]);
        renderer.sky.upload(&gpu.device, &gpu.queue, &blue, 3, 2);
        assert_eq!(view, renderer.sky.view);
        assert_eq!(draw(&renderer), vec![0xffff_0000; 16]);
        renderer.sky.upload(&gpu.device, &gpu.queue, &red, 2, 3);
        assert_ne!(view, renderer.sky.view);
        assert_eq!(draw(&renderer), vec![0xff00_00ff; 16]);
    }
}
