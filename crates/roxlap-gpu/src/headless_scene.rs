//! The scene renderer without a window, for tests and offline images.

use roxlap_formats::Rgb;
use roxlap_formats::material::MaterialTable;

use crate::bindings::{bind_group, dispatch_pixels, read_words};
use crate::frame::{DistanceFog, SceneFrame, grid_cameras, pack_side_shades};
use crate::lights::pack_scene_lights;
use crate::march::MarchPipelines;
use crate::materials::TerrainMaterials;
use crate::projected_sun::SunAtlas;
use crate::scene_pass::{MarchTarget, SceneInputs};
use crate::sky::SkyPanorama;
use crate::{
    Camera, GpuSceneResident, GpuViewCutout, GridWorldTransform, SceneLights, SceneView,
    VolumetricLight,
};

/// Renders a [`GpuSceneResident`] into memory through the same terrain
/// pass as [`GpuRenderer`](crate::GpuRenderer), with no window, sprites
/// or distance fog.
pub struct HeadlessSceneRenderer {
    target: MarchTarget,
    pub(crate) sky: SkyPanorama,
    projected_sun: SunAtlas,
    pipelines: MarchPipelines,
    side_shades: [[i32; 4]; 2],
    pub(crate) lights: SceneLights,
    pub(crate) volumetric_light: Option<VolumetricLight>,
    terrain: TerrainMaterials,
    view_cutout: Option<GpuViewCutout>,
    fog_mask: Vec<u32>,
}

impl HeadlessSceneRenderer {
    /// A renderer for `width × height` images.
    #[must_use]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, width: u32, height: u32) -> Self {
        Self {
            target: MarchTarget::new(device, (width, height)),
            sky: SkyPanorama::new(device, queue, [120, 150, 220, 255]),
            projected_sun: SunAtlas::new(device, 1),
            pipelines: MarchPipelines::scene(device, false),
            side_shades: [[0; 4]; 2],
            lights: SceneLights::default(),
            volumetric_light: None,
            terrain: TerrainMaterials::default(),
            view_cutout: None,
            fog_mask: Vec::new(),
        }
    }

    /// As [`GpuRenderer::set_fog_mask`](crate::GpuRenderer::set_fog_mask).
    pub fn set_fog_mask(&mut self, words: &[u32]) {
        self.fog_mask = words.to_vec();
    }

    /// As [`GpuRenderer::set_scene_terrain_materials`](crate::GpuRenderer::set_scene_terrain_materials).
    pub fn set_terrain_materials(&mut self, table: &MaterialTable, map: &[(Rgb, u8)]) {
        self.terrain = TerrainMaterials::new(table, map);
    }

    /// As [`GpuRenderer::set_scene_side_shades`](crate::GpuRenderer::set_scene_side_shades).
    pub fn set_side_shades(&mut self, s: [i8; 6]) {
        self.side_shades = pack_side_shades(s);
    }

    /// As [`GpuRenderer::set_view_cutout`](crate::GpuRenderer::set_view_cutout).
    /// The focus goes into [`Self::render_with_transforms`]'s transforms.
    pub fn set_view_cutout(&mut self, cutout: Option<GpuViewCutout>) {
        self.view_cutout = cutout;
    }

    /// Render `scene` from `cameras` (one per grid) and read back
    /// `width * height` pixels as `0xAABBGGRR` (R in the low byte).
    /// `mip_scan_dist` drives the terrain LOD (`0` = always mip-0).
    /// Every grid counts as untransformed in the world. Blocks.
    ///
    /// # Panics
    /// If there isn't exactly one camera per grid.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &GpuSceneResident,
        cameras: &[Camera],
        fov_y_rad: f32,
        max_outer_steps: u32,
        mip_scan_dist: f32,
    ) -> Vec<u32> {
        self.render_with_transforms(
            device,
            queue,
            scene,
            cameras,
            &[],
            fov_y_rad,
            max_outer_steps,
            mip_scan_dist,
        )
    }

    /// As [`Self::render`], with each grid's place in the world, for
    /// shadows between grids. Missing entries count as untransformed.
    ///
    /// # Panics
    /// As [`Self::render`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_transforms(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &GpuSceneResident,
        cameras: &[Camera],
        grid_world: &[GridWorldTransform],
        fov_y_rad: f32,
        max_outer_steps: u32,
        mip_scan_dist: f32,
    ) -> Vec<u32> {
        self.draw(
            device,
            queue,
            &view(scene, cameras, grid_world, fov_y_rad, max_outer_steps),
            mip_scan_dist,
        );
        read(device, queue, &self.target.color)
    }

    /// As [`Self::render_with_transforms`], but returns the world distance
    /// along each pixel's ray, `1e30` where it hit nothing.
    ///
    /// # Panics
    /// As [`Self::render`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn render_depth_with_transforms(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &GpuSceneResident,
        cameras: &[Camera],
        grid_world: &[GridWorldTransform],
        fov_y_rad: f32,
        max_outer_steps: u32,
        mip_scan_dist: f32,
    ) -> Vec<f32> {
        self.draw(
            device,
            queue,
            &view(scene, cameras, grid_world, fov_y_rad, max_outer_steps),
            mip_scan_dist,
        );
        let bits = read(device, queue, &self.target.depth);
        bits.into_iter().map(f32::from_bits).collect()
    }

    fn draw(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        view: &SceneView,
        mip_scan_dist: f32,
    ) {
        let grids = view.scene.grid_count;
        let (lights, light_counts) = pack_scene_lights(&self.lights, grids);
        let uniform = SceneFrame {
            view: *view,
            size: self.target.size,
            fog: DistanceFog::OFF,
            aerial: [[0.; 4]; 6],
            mip_scan_dist,
            mapped_colours: self.terrain.mapped_colours(),
            side_shades: self.side_shades,
            lights: &self.lights,
            light_counts,
            volume: VolumetricLight::for_frame(self.volumetric_light, &self.lights, grids),
            cutout: self.view_cutout,
            sprite_cast_count: 0,
            projected_sun: self.projected_sun.params,
        }
        .uniform();
        let mut inputs = SceneInputs::new(device, false);
        inputs.write_frame(device, queue, &uniform, &grid_cameras(view, &self.lights));
        inputs.write_materials(device, queue, &self.terrain);
        inputs.write_lights(device, queue, &lights);
        inputs.fog_mask.write(device, queue, &self.fog_mask);

        let group = bind_group(
            device,
            "roxlap-gpu headless",
            &self.pipelines.bgl,
            &inputs.bindings(
                view.scene,
                &self.target,
                &self.sky,
                &self.projected_sun,
                None,
            ),
        );
        let shadows = self.lights.needs_shadows();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        dispatch_pixels(
            &mut encoder,
            "roxlap-gpu headless",
            self.pipelines
                .select(device, shadows, self.terrain.translucent),
            &group,
            self.target.size,
        );
        self.pipelines
            .scatter(device, &mut encoder, &group, &uniform, false);
        queue.submit([encoder.finish()]);
    }
}

fn read(device: &wgpu::Device, queue: &wgpu::Queue, pixels: &wgpu::Buffer) -> Vec<u32> {
    read_words(device, queue, pixels, 0, pixels.size() / 4).expect("the device is lost")
}

/// The sky follows the first camera, or a level one with no grids.
fn view<'a>(
    scene: &'a GpuSceneResident,
    cameras: &'a [Camera],
    grid_world: &'a [GridWorldTransform],
    fov_y_rad: f32,
    max_outer_steps: u32,
) -> SceneView<'a> {
    const LEVEL: &Camera = &Camera::LEVEL;
    SceneView {
        scene,
        cameras,
        grid_world,
        world_camera: cameras.first().unwrap_or(LEVEL),
        fov_y_rad,
        max_outer_steps,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{GpuRendererSettings, GridUpload, HeadlessGpu, SceneUpload, decompress_chunk};
    use roxlap_formats::{VoxColor, vxl::Vxl};

    pub(crate) const CAMERA: Camera = Camera {
        position: [16., 16., 4.],
        right: [1., 0., 0.],
        down: [0., 1., 0.],
        forward: [0., 0., 1.],
        fov_y_rad: 1.0,
    };

    /// `grids` copies of a floor at z = 20.
    pub(crate) fn floor(device: &wgpu::Device, grids: usize) -> GpuSceneResident {
        let vxl = Vxl::from_dense(32, |_, _, z| (z >= 20).then_some(VoxColor(0x80_b0_50_18)));
        let grid = || GridUpload {
            vsid: 32,
            origin_chunk: [0; 3],
            chunks_dims: [1; 3],
            pool_dims: [1; 3],
            chunks: vec![([0; 3], decompress_chunk(&vxl))],
        };
        let grids = (0..grids).map(|_| grid()).collect();
        GpuSceneResident::upload(device, &SceneUpload { grids })
    }

    #[test]
    fn headless_frame_reads_color_and_depth_at_odd_sizes() {
        let Ok(gpu) = HeadlessGpu::new_blocking(GpuRendererSettings::default()) else {
            eprintln!("[skip] no GPU adapter reachable");
            return;
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let scene = floor(device, 1);
        let new = || HeadlessSceneRenderer::new(device, queue, 17, 13);
        let render = |renderer: &HeadlessSceneRenderer, camera: Camera| {
            renderer.render(device, queue, &scene, &[camera], CAMERA.fov_y_rad, 64, 0.)
        };
        let mut renderer = new();
        let plain = render(&renderer, CAMERA);
        let center = 6 * 17 + 8;
        assert_eq!(plain.len(), 17 * 13);
        assert_eq!(plain[center] & 0x00ff_ffff, 0x18_50_b0);
        let depth = renderer.render_depth_with_transforms(
            device,
            queue,
            &scene,
            &[CAMERA],
            &[GridWorldTransform::default()],
            CAMERA.fov_y_rad,
            64,
            0.,
        );
        assert_eq!(depth.len(), plain.len());
        assert!((depth[center] - 16.).abs() < 0.01, "{}", depth[center]);

        renderer.set_side_shades([0, 32, 0, 0, 0, 0]);
        assert_ne!(render(&renderer, CAMERA)[center], plain[center]);
        let light = |renderer: &mut HeadlessSceneRenderer| {
            renderer.set_side_shades([0, 32, 0, 0, 0, 0]);
            renderer.set_scene_lights(SceneLights {
                enabled: true,
                grid_sun_dirs: vec![[0., 0., -1.]],
                sun_color: [1.; 3],
                sun_intensity: 0.6,
                sun_casts_shadow: true,
                shadow_max_dist: 100.,
                shadow_max_steps: 64,
                ..Default::default()
            });
        };
        let scatter = |renderer: &mut HeadlessSceneRenderer| {
            renderer.set_volumetric_light(Some(VolumetricLight {
                steps: 1,
                density: 0.1,
                max_distance: 32.,
            }));
        };
        light(&mut renderer);
        let near = Camera {
            position: [16., 16., 12.],
            ..CAMERA
        };
        let lit = render(&renderer, near);
        // Scattering must use this frame's depth, not an earlier one's.
        render(&renderer, CAMERA);
        scatter(&mut renderer);
        let scattered = render(&renderer, near);
        let mut fresh = new();
        light(&mut fresh);
        scatter(&mut fresh);
        assert_ne!(scattered, lit);
        assert_eq!(scattered, render(&fresh, near));
    }
}
