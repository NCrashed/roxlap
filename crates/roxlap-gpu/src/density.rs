//! Dense participating media share one filtered texture, independent of sprite count.

use crate::bindings::Bound;

/// One axis-aligned volume of smoke, steam or other coloured gas.
///
/// Texels are premultiplied RGBA8 in the renderer's colour space. Alpha
/// describes opacity over one cell length. Use transparent black for air.
/// The marcher interpolates between cell centres and stops at opaque depth.
/// Long segments are limited to 192 samples, so use a local field.
#[derive(Clone, Copy, Debug)]
pub struct DensityField<'a> {
    /// Minimum world-space corner, half a cell below the first centre on each axis.
    pub origin: [f32; 3],
    /// Side of a cubic cell in world units.
    pub cell_size: f32,
    /// Number of cells along the positive world X, Y and Z axes.
    pub dimensions: [u32; 3],
    /// One texel per cell, X fastest, then Y, then Z.
    pub voxels: &'a [[u8; 4]],
}

impl DensityField<'_> {
    fn valid(&self, limit: u32) -> bool {
        let s = self.cell_size;
        let mut len = 1usize;
        for (min, n) in self.origin.into_iter().zip(self.dimensions) {
            let max = min + s * n as f32;
            if n > limit || !max.is_finite() || max <= min {
                return false;
            }
            let Some(size) = len.checked_mul(n as usize) else {
                return false;
            };
            len = size;
        }
        s.recip().is_finite() && len == self.voxels.len()
    }
}

pub(crate) struct DensityTexture {
    pub(crate) params: [f32; 4],
    view: wgpu::TextureView,
    sampler: wgpu::Sampler,
}

fn texture(device: &wgpu::Device, size: wgpu::Extent3d) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("roxlap-gpu density"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

impl DensityTexture {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self {
            params: [0.; 4],
            view: texture(device, wgpu::Extent3d::default()),
            sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("roxlap-gpu density"),
                min_filter: wgpu::FilterMode::Linear,
                mag_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
        }
    }

    pub(crate) fn active(&self) -> bool {
        self.params[3] > 0.
    }

    pub(crate) fn bindings(&self) -> [(u32, Bound); 2] {
        [(14, (&self.view).into()), (25, (&self.sampler).into())]
    }

    pub(crate) fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        field: Option<DensityField<'_>>,
    ) -> bool {
        let Some(field) = field else {
            if self.active() {
                self.params = [0.; 4];
                self.view = texture(device, wgpu::Extent3d::default());
            }
            return true;
        };
        if !field.valid(device.limits().max_texture_dimension_3d) {
            return false;
        }
        let [width, height, depth_or_array_layers] = field.dimensions;
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers,
        };
        if self.view.texture().size() != size {
            self.view = texture(device, size);
        }
        queue.write_texture(
            self.view.texture().as_image_copy(),
            bytemuck::cast_slice(field.voxels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            size,
        );
        let [x, y, z] = field.origin;
        self.params = [x, y, z, field.cell_size];
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_unrepresentable_extents() {
        let f = DensityField {
            origin: [0.; 3],
            cell_size: 1.,
            dimensions: [1; 3],
            voxels: &[[0; 4]],
        };
        assert!(
            !DensityField {
                origin: [1e20; 3],
                ..f
            }
            .valid(3)
        );
        assert!(
            !DensityField {
                cell_size: f32::from_bits(1),
                ..f
            }
            .valid(3)
        );
        assert!(
            !DensityField {
                dimensions: [0; 3],
                voxels: &[],
                ..f
            }
            .valid(3)
        );
    }

    #[test]
    fn rejects_bad_layouts_before_gpu_upload() {
        let f = DensityField {
            origin: [-1., 0., 1.],
            cell_size: 1.,
            dimensions: [1, 2, 3],
            voxels: &[[0; 4]; 6],
        };
        assert!(f.valid(3));
        assert!(!f.valid(2));
        for cell_size in [0., -1., f32::NAN, f32::INFINITY, f32::MAX] {
            assert!(!DensityField { cell_size, ..f }.valid(3));
        }
        for dimensions in [[1, 1, 1], [0, 2, 3], [u32::MAX; 3]] {
            assert!(!DensityField { dimensions, ..f }.valid(u32::MAX));
        }
        assert!(
            !DensityField {
                origin: [0., f32::NAN, 0.],
                ..f
            }
            .valid(3)
        );
    }
}
