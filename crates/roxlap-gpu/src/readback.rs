//! Reading back what was drawn: depth picking, frame capture, and the
//! pixel-to-ray projection that goes with a pick.

use std::sync::{Arc, Mutex};

use glam::DVec3;

use crate::GpuRenderer;
use crate::bindings::{mapped_words, read_words, stage};

/// A pixel's distance, or `None` for the sky, which the shaders store
/// as `1e30`.
fn hit_distance(bits: u32) -> Option<f32> {
    Some(f32::from_bits(bits)).filter(|t| t.is_finite() && *t < 1.0e29)
}

/// Owned copy of one logical frame. Finish the read on a worker thread.
/// The source may be reused as soon as the copy has been submitted.
pub struct FrameReadback {
    device: wgpu::Device,
    staging: wgpu::Buffer,
    size: (u32, u32),
    stride: u32,
    bgra: bool,
}

impl FrameReadback {
    /// Wait for this copy and return packed `0x00RRGGBB` pixels and dimensions.
    /// Returns None on a mapping failure. Native only in practice, since
    /// blocking a browser thread prevents its GPU callbacks from running.
    #[must_use]
    pub fn read(self) -> Option<(Vec<u32>, u32, u32)> {
        let mut pixels = crate::bindings::finish_read(&self.device, &self.staging)?;
        let (w, h) = self.size;
        if self.stride != w {
            for y in 1..h as usize {
                let start = y * self.stride as usize;
                pixels.copy_within(start..start + w as usize, y * w as usize);
            }
            pixels.truncate(w as usize * h as usize);
        }
        for pixel in &mut pixels {
            *pixel = if self.bgra {
                *pixel & 0x00ff_ffff
            } else {
                pixel.swap_bytes() >> 8
            };
        }
        Some((pixels, self.size.0, self.size.1))
    }
}

impl GpuRenderer {
    /// The depth buffer and the byte offset of a marched pixel.
    fn depth_at(&self, x: u32, y: u32) -> Option<(&wgpu::Buffer, u64)> {
        let march = &self.targets.as_ref()?.march;
        let (w, h) = march.size;
        (x < w && y < h).then(|| {
            let pixel = u64::from(y) * u64::from(w) + u64::from(x);
            (&march.depth, pixel * 4)
        })
    }

    /// The distance `t` from the camera to the terrain at marched pixel
    /// `(x, y)` of the last frame, so the hit is at
    /// `cam.pos + t * normalize(ray)` with the ray from
    /// [`Self::pixel_ray`]. `None` for the sky, outside the image, or
    /// before the first scene. Sprites don't write depth and are ignored.
    ///
    /// Blocks until the GPU is done, so use it for clicks and not every
    /// frame. In the browser it would hang the only thread: call
    /// [`Self::read_depth_pixel_async`] there.
    #[must_use]
    pub fn read_depth_pixel(&self, x: u32, y: u32) -> Option<f32> {
        let (depth, offset) = self.depth_at(x, y)?;
        let words = read_words(&self.device, &self.queue, depth, offset, 1)?;
        hit_distance(words[0])
    }

    /// [`Self::read_depth_pixel`] for the browser, one call behind. Each
    /// call collects the previous readback if it is ready, starts one for
    /// its own pixel if none is in flight, and returns the latest result.
    /// That is usually `None` the first time, and may belong to the pixel
    /// of an earlier call.
    ///
    /// Works natively too, but only if something polls the device between
    /// calls.
    ///
    /// # Panics
    /// If another thread panicked during a pick.
    #[must_use]
    pub fn read_depth_pixel_async(&self, x: u32, y: u32) -> Option<f32> {
        let mut st = self.async_pick.lock().expect("async-pick lock");
        let resolved = st.map_result.lock().expect("map-result lock").take();
        if let Some(result) = resolved {
            let staging = st.staging.take();
            let words = result.ok().and(staging).and_then(|b| mapped_words(&b));
            st.pending.complete(words.and_then(|w| hit_distance(w[0])));
        }

        if let Some((depth, offset)) = self.depth_at(x, y)
            && st.pending.request(x, y)
        {
            // Copied now, so a resize before the result arrives is fine.
            let staging = stage(&self.device, &self.queue, depth, offset, 4);
            let cell = Arc::new(Mutex::new(None));
            let done = Arc::clone(&cell);
            staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                *done.lock().expect("map-result lock") = Some(r);
            });
            st.map_result = cell;
            st.staging = Some(staging);
        }
        st.pending.latest().and_then(|(_pixel, depth)| depth)
    }

    /// The last frame as `0x00RRGGBB` pixels with its width and height, at
    /// the logical resolution: after supersampling, tint and posterize,
    /// before the upscale. Overlays aren't included. `None` before the
    /// first scene.
    ///
    /// Blocks, so it is for screenshots, and not for the browser.
    #[must_use]
    pub fn read_frame_pixels(&self) -> Option<(Vec<u32>, u32, u32)> {
        self.stage_frame_pixels()?.read()
    }

    /// Enqueue a copy of the pre-upscale scene without waiting for the GPU.
    /// Retain only a bounded number of outstanding copies.
    #[must_use]
    pub fn stage_frame_pixels(&self) -> Option<FrameReadback> {
        let targets = self.targets.as_ref()?;
        let (w, h) = targets.logical_size;
        let staging = stage(
            &self.device,
            &self.queue,
            targets.frame_pixels(),
            0,
            u64::from(w) * u64::from(h) * 4,
        );
        Some(FrameReadback {
            device: self.device.clone(),
            staging,
            size: (w, h),
            stride: w,
            bgra: false,
        })
    }

    /// Enqueue a logical scene capture including a batch of world-space
    /// images. Reuse the scene depth and keep debug lines and UI out.
    /// This does not change the cached scene or the pending surface.
    /// On surfaces other than linear BGRA8/RGBA8, or with no valid depth,
    /// fall back to the ordinary scene capture without the image batch.
    #[must_use]
    pub fn stage_frame_with_images(
        &mut self,
        camera: &crate::GpuLineCamera,
        images: &[crate::GpuImageQuad],
    ) -> Option<FrameReadback> {
        use wgpu::TextureFormat::{Bgra8Unorm, Rgba8Unorm};
        let format = self.surface_config.format;
        if images.is_empty()
            || !self.scene_depth_valid
            || !matches!(format, Bgra8Unorm | Rgba8Unorm)
        {
            return self.stage_frame_pixels();
        }
        let targets = self.targets.as_ref()?;
        let (width, height) = targets.logical_size;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("roxlap-gpu world capture"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        targets.blit(
            &self.queue,
            &mut encoder,
            self.shader_loader().post(),
            &view,
            targets.logical_size,
            false,
        );
        self.queue.submit([encoder.finish()]);
        self.capture_images(&view, camera, images);
        Some(self.stage_texture(&texture, format == Bgra8Unorm))
    }

    fn stage_texture(&self, texture: &wgpu::Texture, bgra: bool) -> FrameReadback {
        let size = texture.size();
        let pitch = (size.width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let staging = crate::bindings::buffer(
            &self.device,
            "roxlap-gpu image readback",
            u64::from(pitch) * u64::from(size.height),
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    bytes_per_row: Some(pitch),
                    ..Default::default()
                },
            },
            size,
        );
        self.queue.submit([encoder.finish()]);
        FrameReadback {
            device: self.device.clone(),
            staging,
            size: (size.width, size.height),
            stride: pitch / 4,
            bgra,
        }
    }

    /// World-space direction of the ray through marched pixel `(x, y)` of
    /// the last frame, not normalised. `None` before the first scene.
    #[must_use]
    pub fn pixel_ray(
        &self,
        right: [f64; 3],
        down: [f64; 3],
        forward: [f64; 3],
        x: f64,
        y: f64,
    ) -> Option<[f64; 3]> {
        let (w, h) = self.targets.as_ref()?.march.size;
        let fov = f64::from(self.last_fov_y_rad);
        (fov > 0.0).then(|| pinhole_pixel_ray(right, down, forward, x, y, w.into(), h.into(), fov))
    }
}

/// World-space view-ray direction (un-normalised) for window pixel
/// `(x, y)` under a vertical-FOV pinhole — the projection
/// `scene_dda.wgsl`'s `render_scene` uses. Shared by
/// [`GpuRenderer::pixel_ray`]; standalone so it's unit-testable without
/// a device. `right`/`down`/`forward` are the camera basis.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn pinhole_pixel_ray(
    right: [f64; 3],
    down: [f64; 3],
    forward: [f64; 3],
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    fov_y_rad: f64,
) -> [f64; 3] {
    let half_h = (fov_y_rad * 0.5).tan();
    let half_w = half_h * (w / h);
    let ndc_x = (x + 0.5) / w * 2.0 - 1.0;
    let ndc_y_top = 1.0 - (y + 0.5) / h * 2.0;
    let (kx, ky) = (ndc_x * half_w, ndc_y_top * half_h);
    (DVec3::from_array(forward) + kx * DVec3::from_array(right) - ky * DVec3::from_array(down))
        .to_array()
}

#[cfg(test)]
mod pixel_ray_tests {
    use super::pinhole_pixel_ray;

    const RIGHT: [f64; 3] = [1.0, 0.0, 0.0];
    const DOWN: [f64; 3] = [0.0, 1.0, 0.0];
    const FWD: [f64; 3] = [0.0, 0.0, 1.0]; // voxlap z-down "look down"

    // Frame centre (NDC 0,0) points straight along `forward`.
    #[test]
    fn centre_pixel_is_forward() {
        let d = pinhole_pixel_ray(
            RIGHT,
            DOWN,
            FWD,
            639.5,
            359.5,
            1280.0,
            720.0,
            60_f64.to_radians(),
        );
        assert!(
            d[0].abs() < 1e-9 && d[1].abs() < 1e-9,
            "centre ≈ forward, got {d:?}"
        );
        assert!((d[2] - 1.0).abs() < 1e-9);
    }

    // Right edge pixel tilts +right by tan(hfov/2); the lateral
    // component equals half_w = tan(fov_y/2)*aspect at the very edge.
    #[test]
    fn right_edge_tilts_by_half_w() {
        let fov = 60_f64.to_radians();
        let d = pinhole_pixel_ray(RIGHT, DOWN, FWD, 1279.5, 359.5, 1280.0, 720.0, fov);
        let half_w = (fov * 0.5).tan() * (1280.0 / 720.0);
        assert!((d[0] - half_w).abs() < 1e-6, "x={}, half_w={half_w}", d[0]);
        assert!(d[0] > 0.0, "right edge tilts +right");
    }
}
