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
    use roxlap_formats::{VoxColor, material::Material, vxl::Vxl};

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

    const GLASS: VoxColor = VoxColor(0x80_10_a0_30);
    const WALL: VoxColor = VoxColor(0x80_f0_20_10);

    /// Looking along +x through the middle of a grid.
    const ALONG_X: Camera = Camera {
        position: [4., 16.5, 100.5],
        right: [0., 1., 0.],
        down: [0., 0., 1.],
        forward: [1., 0., 0.],
        fov_y_rad: 0.2,
    };

    pub(crate) fn grid(voxel: impl Fn(u32, u32, u32) -> Option<VoxColor>) -> GridUpload {
        GridUpload {
            vsid: 32,
            origin_chunk: [0; 3],
            chunks_dims: [1; 3],
            pool_dims: [1; 3],
            chunks: vec![([0; 3], decompress_chunk(&Vxl::from_dense(32, voxel)))],
        }
    }

    /// Planes across the view at the given x.
    fn planes(at: &[(u32, VoxColor)]) -> GridUpload {
        grid(|x, _, _| at.iter().find(|p| p.0 == x).map(|p| p.1))
    }

    /// One pixel, with [`GLASS`] made of `glass`.
    struct Pixel {
        gpu: HeadlessGpu,
        renderer: HeadlessSceneRenderer,
    }

    impl Pixel {
        fn new(glass: Material) -> Option<Self> {
            let Ok(gpu) = HeadlessGpu::new_blocking(GpuRendererSettings::default()) else {
                eprintln!("[skip] no GPU adapter reachable");
                return None;
            };
            let mut renderer = HeadlessSceneRenderer::new(&gpu.device, &gpu.queue, 1, 1);
            let mut table = MaterialTable::new();
            table.set(1, glass);
            renderer.set_terrain_materials(&table, &[(Rgb(GLASS.0 & 0x00ff_ffff), 1)]);
            Some(Self { gpu, renderer })
        }

        fn draw(&self, grids: Vec<GridUpload>, cameras: &[Camera]) -> ([u8; 3], f32) {
            let (device, queue) = (&self.gpu.device, &self.gpu.queue);
            let scene = GpuSceneResident::upload(device, &SceneUpload { grids });
            self.renderer
                .draw(device, queue, &view(&scene, cameras, &[], 0.2, 64), 0.);
            let target = &self.renderer.target;
            let [r, g, b, _] = read(device, queue, &target.color)[0].to_le_bytes();
            let depth = f32::from_bits(read(device, queue, &target.depth)[0]);
            ([r, g, b], depth)
        }

        /// The same view of every grid.
        fn along_x(&self, grids: Vec<GridUpload>) -> ([u8; 3], f32) {
            let cameras = vec![ALONG_X; grids.len()];
            self.draw(grids, &cameras)
        }
    }

    fn assert_close(a: [u8; 3], b: [u8; 3], what: &str) {
        let close = a.iter().zip(b).all(|(&a, b)| a.abs_diff(b) <= 1);
        assert!(close, "{what}: {a:?}, expected {b:?}");
    }

    #[test]
    fn layers_of_several_grids_blend_like_one_grid() {
        for glass in [
            Material::alpha_blend(100),
            Material::additive(100),
            Material::volumetric(100),
        ] {
            let Some(pixel) = Pixel::new(glass) else {
                return;
            };
            let pane = |x| (x, GLASS);
            let one = |at: &[(u32, VoxColor)]| pixel.along_x(vec![planes(at)]);
            // In front of a wall, behind it, and on both sides.
            for panes in [&[12][..], &[24], &[12, 24]] {
                let glass: Vec<_> = panes.iter().map(|&x| pane(x)).collect();
                let mut all = vec![(18, WALL)];
                all.extend(&glass);
                let (expected, depth) = one(&all);
                for wall_first in [false, true] {
                    let mut grids = vec![planes(&glass), planes(&[(18, WALL)])];
                    if wall_first {
                        grids.reverse();
                    }
                    let (color, t) = pixel.along_x(grids);
                    assert_close(
                        color,
                        expected,
                        &format!("{glass:?}, wall first: {wall_first}"),
                    );
                    assert_eq!(t, depth);
                }
            }
            // More grids than the shader keeps apart, over the sky.
            let xs = [8, 11, 14, 17, 20, 23];
            let (expected, depth) = one(&xs.map(pane));
            let mut grids: Vec<_> = xs.iter().map(|&x| planes(&[pane(x)])).collect();
            for order in ["near to far", "far to near"] {
                let (color, t) = pixel.along_x(std::mem::take(&mut grids));
                assert_close(color, expected, order);
                assert_eq!(t, depth);
                grids = xs.iter().rev().map(|&x| planes(&[pane(x)])).collect();
            }
        }
    }

    #[test]
    fn a_dense_volume_counts_as_a_surface() {
        let Some(pixel) = Pixel::new(Material::volumetric(250)) else {
            return;
        };
        let volume = || grid(|x, _, _| (10..20).contains(&x).then_some(GLASS));
        let (color, depth) = pixel.along_x(vec![planes(&[(25, WALL)]), volume()]);
        assert_close(color, [0x10, 0xa0, 0x30], "volume");
        assert!((6. ..10.).contains(&depth), "{depth}");
    }

    #[test]
    fn dense_volumes_of_several_grids_count_as_a_surface() {
        let Some(pixel) = Pixel::new(Material::volumetric(240)) else {
            return;
        };
        // Neither pane is dense enough alone.
        let (near, far) = ((10, GLASS), (14, GLASS));
        let one = pixel.along_x(vec![planes(&[near, far])]);
        assert!(one.1 < 1e3, "{}", one.1);
        for panes in [[near, far], [far, near]] {
            let (color, depth) = pixel.along_x(panes.map(|p| planes(&[p])).into());
            assert_close(color, one.0, "two grids");
            assert_eq!(depth, one.1);
        }
        assert!(pixel.along_x(vec![planes(&[near])]).1 > 1e28);
    }

    /// The far grid goes on after the pane that makes both too dense.
    #[test]
    fn dense_volumes_end_at_the_same_pane_in_one_grid_or_several() {
        let Some(pixel) = Pixel::new(Material::volumetric(240)) else {
            return;
        };
        let panes = |at: &[u32]| planes(&at.iter().map(|&x| (x, GLASS)).collect::<Vec<_>>());
        let depth = |grids: &[&[u32]]| pixel.along_x(grids.iter().map(|g| panes(g)).collect()).1;
        let one = depth(&[&[10, 14, 20]]);
        assert!((one - 10.0).abs() < 0.01, "{one}");
        for grids in [
            &[&[10][..], &[14, 20]][..],
            &[&[14, 20], &[10]],
            &[&[10], &[14], &[20]],
            &[&[20], &[14], &[10]],
            &[&[10, 14], &[20]],
        ] {
            assert_eq!(depth(grids), one, "{grids:?}");
        }
    }

    #[test]
    fn an_opaque_voxel_around_the_camera_hides_glass_there() {
        for glass in [Material::alpha_blend(100), Material::volumetric(100)] {
            let Some(pixel) = Pixel::new(glass) else {
                return;
            };
            let inside = Camera {
                position: [12.5, ALONG_X.position[1], ALONG_X.position[2]],
                ..ALONG_X
            };
            let draw = |colors: [VoxColor; 2]| {
                let grids = colors.map(|c| planes(&[(12, c)])).into();
                pixel.draw(grids, &[inside, inside])
            };
            assert_eq!(draw([GLASS, WALL]), draw([WALL, GLASS]), "{glass:?}");
        }
    }

    #[test]
    fn a_pane_across_a_chunk_border_is_one_layer() {
        let Some(pixel) = Pixel::new(Material::alpha_blend(100)) else {
            return;
        };
        let slab = |from: u32, to: u32| {
            decompress_chunk(&Vxl::from_dense(32, move |x, _, _| {
                (from..to).contains(&x).then_some(GLASS)
            }))
        };
        let row = |chunks| GridUpload {
            chunks_dims: [2, 1, 1],
            pool_dims: [2, 1, 1],
            chunks,
            ..planes(&[])
        };
        let within = row(vec![([0; 3], slab(20, 28)), ([1, 0, 0], slab(0, 0))]);
        let across = row(vec![([0; 3], slab(28, 32)), ([1, 0, 0], slab(0, 4))]);
        let [within, across] = [within, across].map(|g| pixel.along_x(vec![g]).0);
        assert_eq!(across, within);
    }

    #[test]
    fn sky_behind_glass_does_not_turn_with_the_grid() {
        let Some(mut pixel) = Pixel::new(Material::alpha_blend(100)) else {
            return;
        };
        let (device, queue) = (&pixel.gpu.device, &pixel.gpu.queue);
        // One colour per quarter turn, blended between.
        let sky = [[250, 0, 0, 255], [0, 250, 0, 255], [0, 0, 250, 255], [0; 4]];
        pixel
            .renderer
            .sky
            .upload(device, queue, sky.as_flattened(), 1, 4);
        // The first camera is the world's. Its own grid is out of view and
        // the second grid is turned against it by a quarter.
        let world = Camera {
            position: [500.5, 500.5, 100.5],
            right: [-1., 0., 0.],
            forward: [0., 1., 0.],
            ..ALONG_X
        };
        let draw = |pane| {
            let grids = vec![planes(&[(9, WALL)]), planes(&[(pane, GLASS)])];
            pixel.draw(grids, &[world, ALONG_X]).0
        };
        let (bare, through) = (draw(1), draw(20));
        let alpha = 100. / 255.;
        let expected = std::array::from_fn(|i| {
            let glass = f32::from([0x10u8, 0xa0, 0x30][i]);
            (glass * alpha + f32::from(bare[i]) * (1. - alpha)).round() as u8
        });
        assert_close(through, expected, "sky through glass");
    }

    /// The coarse solid mips only say where a ray may skip ahead, so filling
    /// them in must not change a pixel. At 45 degrees rays keep meeting
    /// several voxel boundaries at once.
    #[test]
    fn skipping_empty_blocks_does_not_change_the_image() {
        let Ok(gpu) = HeadlessGpu::new_blocking(GpuRendererSettings::default()) else {
            eprintln!("[skip] no GPU adapter reachable");
            return;
        };
        let (device, queue) = (&gpu.device, &gpu.queue);
        let mut renderer = HeadlessSceneRenderer::new(device, queue, 128, 128);
        type Shape = fn(u32, u32, u32) -> bool;
        let shapes: [(&str, Shape); 3] = [
            ("wall 32", |x, y, z| x + y == 32 && (90..120).contains(&z)),
            ("wall 31", |x, y, z| x + y == 31 && (90..120).contains(&z)),
            ("dust", |x, y, z| {
                let hash = x * 7349 + y * 9151 + z * 6151 + x * y * 31 + y * z * 17;
                (60..120).contains(&z) && hash % 97 == 0
            }),
        ];
        let from_above = Camera {
            position: [16., 16., 40.],
            ..CAMERA
        };
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let diagonal = Camera {
            position: [-20., -20., 100.],
            right: [-half, half, 0.],
            down: [0., 0., 1.],
            forward: [half, half, 0.],
            ..CAMERA
        };
        for (name, shape) in shapes {
            let [skipping, plain] = [false, true].map(|filled| {
                let mut grid = grid(|x, y, z| (z == 120 || shape(x, y, z)).then_some(WALL));
                for mip in grid.chunks[0].1.mips.iter_mut().skip(2) {
                    if filled {
                        mip.solid_occupancy.fill(!0);
                    }
                }
                GpuSceneResident::upload(device, &SceneUpload { grids: vec![grid] })
            });
            let suns = [
                [1., 1., -0.5],
                [1., 1., -1.],
                [-1., 1., -1.],
                [0.7, 0.31, -0.5],
            ];
            let mut unshadowed = Vec::new();
            for sun in std::iter::once(None).chain(suns.map(Some)) {
                let dir = glam::Vec3::from(sun.unwrap_or([0., 0., -1.])).normalize();
                renderer.set_side_shades([10, 20, 30, 40, 50, 60]);
                renderer.set_scene_lights(SceneLights {
                    enabled: sun.is_some(),
                    grid_sun_dirs: vec![dir.to_array()],
                    sun_color: [1.; 3],
                    sun_intensity: 1.,
                    sun_casts_shadow: true,
                    ambient: [0.2; 3],
                    shadow_strength: 1.,
                    shadow_bias: 1.5,
                    shadow_max_dist: 512.,
                    shadow_max_steps: 100_000,
                    ..Default::default()
                });
                for camera in [from_above, diagonal] {
                    let [a, b] = [&skipping, &plain]
                        .map(|scene| renderer.render(device, queue, scene, &[camera], 0.8, 64, 0.));
                    let differ = a.iter().zip(&b).filter(|(a, b)| a != b).count();
                    assert_eq!(differ, 0, "{name}, sun {sun:?}, from {:?}", camera.position);
                    if sun.is_none() {
                        unshadowed.push(a);
                    } else {
                        assert!(!unshadowed.contains(&a), "the sun changed nothing");
                    }
                }
            }
        }
    }

    #[test]
    fn sky_poles_do_not_mix() {
        let Some(mut pixel) = Pixel::new(Material::OPAQUE) else {
            return;
        };
        let (device, queue) = (&pixel.gpu.device, &pixel.gpu.queue);
        // Zenith red, nadir blue.
        let sky = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
        pixel
            .renderer
            .sky
            .upload(device, queue, sky.as_flattened(), 3, 1);
        for (z, expected) in [(-1., [255, 0, 0]), (1., [0, 0, 255])] {
            let camera = Camera {
                position: [500.5, 500.5, 100.5],
                right: [1., 0., 0.],
                down: [0., -z, 0.],
                forward: [0., 0., z],
                ..ALONG_X
            };
            assert_eq!(
                pixel.draw(vec![planes(&[(9, WALL)])], &[camera]).0,
                expected
            );
        }
    }
}
