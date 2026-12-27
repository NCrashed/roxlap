use super::*;

use roxlap_formats::{VoxColor, vxl::Vxl};

#[cfg(target_os = "linux")]
mod surface;

pub(super) const CAMERA: Camera = Camera {
    position: [16., 16., 4.],
    right: [1., 0., 0.],
    down: [0., 1., 0.],
    forward: [0., 0., 1.],
    fov_y_rad: 1.0,
};

#[test]
fn culling_uses_the_march_aspect_and_shared_vertical_fov() {
    let frustum = uniforms::frustum(&CAMERA, (160, 80), std::f32::consts::FRAC_PI_2);
    assert!((frustum.half_h - 1.).abs() < 1e-6);
    assert!((frustum.half_w - 2.).abs() < 1e-6);
}

#[test]
fn camera_rows_reset_transforms_and_sun_directions_between_frames() {
    let mut rows = Vec::new();
    let transform = GridWorldTransform {
        origin: [4., 5., 6.],
        voxel_world_size: 2.,
        z_clip: Some(19),
        ..Default::default()
    };
    let lights = SceneLights {
        grid_sun_dirs: vec![[0., 0., -1.]],
        ..Default::default()
    };
    pack_cameras(&mut rows, &[CAMERA, CAMERA], &[transform], &lights);
    assert_eq!(rows[0].world_origin, [4., 5., 6., 2.]);
    assert_eq!(rows[0].z_clip, 19);
    assert_eq!(rows[0].sun_dir, [0., 0., -1., 0.]);
    let identity = SceneDdaPerGridCamera::from_camera(&CAMERA);
    assert_eq!(bytemuck::bytes_of(&rows[1]), bytemuck::bytes_of(&identity));
    pack_cameras(&mut rows, &[CAMERA], &[], &SceneLights::default());
    assert_eq!(rows.len(), 1);
    assert_eq!(bytemuck::bytes_of(&rows[0]), bytemuck::bytes_of(&identity));
}

#[test]
fn sprite_lighting_uses_the_world_sun_even_without_grid_cameras() {
    let scene = SceneDdaUniform::zeroed();
    let pass = VisibleSprites {
        visible: 2,
        tiles_x: 3,
        casters: None,
    };
    let mut lights = SceneLights {
        enabled: true,
        sun_casts_shadow: true,
        ..Default::default()
    };
    let sprites = scene.sprites(&lights, &pass, true, false);
    assert_eq!(sprites.sun_flags, 0b110);
    lights.world_sun_dir = [0., 1., 0.];
    let sprites = scene.sprites(&lights, &pass, false, true);
    assert_eq!(sprites.sun_flags, 0b111);
    assert_eq!(sprites.sun_dir, [0., 1., 0., 0.]);
    assert_eq!((sprites.instance_count, sprites.tiles_x), (2, 3));
    assert_eq!((sprites.has_translucent, sprites.has_emissive), (0, 1));
}

#[test]
fn shader_inputs_keep_the_channel_order_and_disabled_defaults() {
    assert_eq!(
        side_shades([1, 2, 3, -1, 5, -2]),
        [[1, 2, 3, 255], [5, 254, 0, 0]]
    );
    assert_eq!(resolve_settings(None, None), [1, 1, 1, 0, 0, 0]);
    let posterize = PosterizeGpu {
        levels: [2, 4, 6],
        dither: 1,
    };
    assert_eq!(
        resolve_settings(Some(posterize), Some((0x12_34_56, 90))),
        [2, 4, 6, 1, 0x12_34_56, 90]
    );
}

fn floor(device: &wgpu::Device) -> GpuSceneResident {
    let vxl = Vxl::from_dense(32, |_, _, z| (z >= 20).then_some(VoxColor(0x80_b0_50_18)));
    let grid = GridUpload {
        vsid: 32,
        origin_chunk: [0; 3],
        chunks_dims: [1; 3],
        pool_dims: [1; 3],
        chunks: vec![([0; 3], decompress_chunk(&vxl))],
    };
    GpuSceneResident::upload(device, &SceneUpload { grids: vec![grid] })
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn headless_frame_reads_color_and_depth_at_odd_sizes() {
    let Ok(gpu) = HeadlessGpu::new_blocking(GpuRendererSettings::default()) else {
        eprintln!("[skip] no GPU adapter reachable");
        return;
    };
    let (device, queue) = (&gpu.device, &gpu.queue);
    let scene = floor(device);
    let mut renderer = HeadlessSceneRenderer::new(device, queue, 17, 13);
    let render = |renderer: &HeadlessSceneRenderer| {
        renderer.render(device, queue, &scene, &[CAMERA], CAMERA.fov_y_rad, 64, 0.)
    };
    let plain = render(&renderer);
    let center = 6 * 17 + 8;
    assert_eq!(plain.len(), 17 * 13);
    assert_eq!(plain[center] & 0x00ff_ffff, 0x18_50_b0);
    renderer.set_side_shades([0, 32, 0, 0, 0, 0]);
    assert_ne!(render(&renderer)[center], plain[center]);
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
    let lit = render(&renderer);
    // A color-only render must still write depth for scattering. Compare
    // against a depth-writing dispatch after moving closer to the floor.
    renderer.set_volumetric_light(Some(VolumetricLight {
        steps: 1,
        density: 0.1,
        max_distance: 32.,
    }));
    let near = Camera {
        position: [16., 16., 12.],
        ..CAMERA
    };
    let scattered = renderer.render(device, queue, &scene, &[near], CAMERA.fov_y_rad, 64, 0.);
    let (reference, _) = renderer.dispatch(
        device,
        queue,
        &scene,
        &[near],
        &[],
        CAMERA.fov_y_rad,
        64,
        0.,
        true,
    );
    assert_ne!(scattered, lit);
    assert_eq!(scattered, reference);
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
}
