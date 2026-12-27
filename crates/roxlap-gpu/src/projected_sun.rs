//! Two persistent layers. As the sun moves, only the older layer is replaced.
use std::sync::Arc;

pub(super) struct SunAtlas {
    texture: wgpu::Texture,
    pub(super) view: wgpu::TextureView,
    pub(super) params: [[f32; 4]; 9],
    layers: [Option<Arc<[u16]>>; 2],
}

impl SunAtlas {
    pub(super) fn new(device: &wgpu::Device, side: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("roxlap-gpu solar depths"),
            size: wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture,
            view,
            params: [[0.; 4]; 9],
            layers: [None, None],
        }
    }

    fn upload(&mut self, queue: &wgpu::Queue, layer: usize, pixels: &Arc<[u16]>) {
        if self.layers[layer]
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(p, pixels))
        {
            return;
        }
        let mut dest = self.texture.as_image_copy();
        dest.origin.z = layer as u32;
        let side = self.texture.width();
        assert_eq!(pixels.len(), side as usize * side as usize);
        queue.write_texture(
            dest,
            bytemuck::cast_slice(pixels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(side * 2),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: side,
                height: side,
                depth_or_array_layers: 1,
            },
        );
        self.layers[layer] = Some(Arc::clone(pixels));
    }
}

type SolarFrame<'a> = ([[f32; 4]; 9], u16, [&'a Arc<[u16]>; 2]);

impl crate::GpuRenderer {
    /// Set the terrain projection from two immutable, square depth images and
    /// their shader rows. Pass `None` to skip this step entirely in the marcher.
    pub fn set_projected_sun(&mut self, frame: Option<SolarFrame<'_>>) {
        self.projected_sun.update(&self.device, &self.queue, frame);
    }
}

impl SunAtlas {
    fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: Option<SolarFrame<'_>>,
    ) {
        let Some((mut params, side, mut pixels)) = frame else {
            self.params[6][3] = 0.;
            return;
        };
        if self.texture.width() != u32::from(side) {
            *self = SunAtlas::new(device, u32::from(side));
        }
        if self.layers[1]
            .as_ref()
            .is_some_and(|p| Arc::ptr_eq(p, pixels[0]))
        {
            pixels.swap(0, 1);
            params[..6].rotate_left(3);
            params[7][3] = 1. - params[7][3];
        }
        self.upload(queue, 0, pixels[0]);
        self.upload(queue, 1, pixels[1]);
        self.params = params;
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn the_retained_layer_keeps_its_transform_and_weight() {
    let Ok(gpu) = crate::HeadlessGpu::new_blocking(crate::GpuRendererSettings::default()) else {
        return;
    };
    let mut atlas = SunAtlas::new(&gpu.device, 1);
    let [a, b, c] = [1, 2, 3].map(|n| Arc::<[u16]>::from([n; 16]));
    let mut params = [[0.; 4]; 9];
    params[0][0] = 11.;
    params[3][0] = 22.;
    params[6][3] = 1.;
    params[7][3] = 0.25;
    atlas.update(&gpu.device, &gpu.queue, Some((params, 4, [&a, &b])));
    let view = atlas.view.clone();
    assert_eq!(atlas.params, params);
    params[0][0] = 22.;
    params[3][0] = 33.;
    atlas.update(&gpu.device, &gpu.queue, Some((params, 4, [&b, &c])));
    assert_eq!(view, atlas.view);
    assert!(Arc::ptr_eq(atlas.layers[1].as_ref().unwrap(), &b));
    assert!(Arc::ptr_eq(atlas.layers[0].as_ref().unwrap(), &c));
    assert_eq!(atlas.params[0][0], 33.);
    assert_eq!(atlas.params[3][0], 22.);
    assert_eq!(atlas.params[7][3], 0.75);
    atlas.update(&gpu.device, &gpu.queue, None);
    assert_eq!(atlas.params[6][3], 0.);
}
