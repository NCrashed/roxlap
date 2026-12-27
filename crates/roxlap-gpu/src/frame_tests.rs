//! Exercise the actual swapchain and capture path on an X11 display (Xvfb works).
use super::*;
use roxlap_formats::{VoxColor, kv6::Kv6, vxl::Vxl};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    platform::{run_on_demand::EventLoopExtRunOnDemand, x11::EventLoopBuilderExtX11},
    window::{Window, WindowId},
};

const SIZE: (u32, u32) = (48, 32);
const CAMERA: Camera = Camera {
    position: [16., 16., 4.],
    right: [1., 0., 0.],
    down: [0., 1., 0.],
    forward: [0., 0., 1.],
    fov_y_rad: 1.0,
};

struct Host;

impl ApplicationHandler for Host {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        let window = events
            .create_window(
                Window::default_attributes().with_inner_size(PhysicalSize::new(SIZE.0, SIZE.1)),
            )
            .unwrap();
        let mut renderer =
            GpuRenderer::new_blocking(Arc::new(window), SIZE, GpuRendererSettings::default())
                .unwrap();
        eprintln!(
            "{} (sprite shadows: {})",
            renderer.adapter_info(),
            renderer.sprite_shadows_capable()
        );
        exercise_frame(&mut renderer);
        events.exit();
    }

    fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, _: WindowEvent) {}
}

#[test]
#[ignore = "requires an X11 display and a Vulkan adapter"]
fn surface_frame() {
    EventLoop::builder()
        .with_x11()
        .with_any_thread(true)
        .build()
        .unwrap()
        .run_app_on_demand(&mut Host)
        .unwrap();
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

fn draw(gpu: &mut GpuRenderer, scene: &GpuSceneResident) -> Vec<u32> {
    let count = gpu.frame_count;
    let cameras = vec![CAMERA; scene.grid_count as usize];
    gpu.render_scene(scene, &cameras, &[], &CAMERA, CAMERA.fov_y_rad, 64, None, 0);
    assert_eq!(gpu.frame_count, count + 1);
    assert!(gpu.dirty.scene_depth_valid);
    assert!(gpu.pending_frame.is_some());
    let (frame, w, h) = gpu.read_frame_pixels().unwrap();
    assert_eq!((w, h), gpu.logical_dims());
    gpu.present();
    frame
}

fn exercise_frame(gpu: &mut GpuRenderer) {
    let scene = floor(gpu.device());
    assert!(gpu.read_frame_pixels().is_none());
    let plain = draw(gpu, &scene);
    let center = (SIZE.1 / 2 * SIZE.0 + SIZE.0 / 2) as usize;
    assert_eq!(plain[center], 0xb0_50_18);
    assert_eq!(gpu.scene_dda_generation(), 1);
    assert!(gpu.read_depth_pixel(24, 16).unwrap().is_finite());
    gpu.set_tint(Some((0x12_34_56, 255)));
    let tinted = draw(gpu, &scene);
    assert!(tinted.iter().all(|&pixel| pixel == 0x12_34_56));
    assert_eq!(gpu.scene_dda_generation(), 1);
    gpu.set_tint(None);
    assert_eq!(
        gpu.read_frame_pixels().unwrap().0[center],
        tinted[center],
        "changing the next frame's tint must not change capture of the last frame"
    );
    assert_eq!(draw(gpu, &scene), plain);
    gpu.set_posterize(Some(PosterizeGpu {
        levels: [2; 3],
        dither: 0,
    }));
    assert_eq!(gpu.read_frame_pixels().unwrap().0[center], plain[center]);
    assert_ne!(draw(gpu, &scene), plain);
    gpu.set_posterize(None);
    gpu.set_ssaa(2);
    let ssaa = draw(gpu, &scene);
    assert_eq!(ssaa[center], plain[center]);
    assert_eq!(gpu.scene_dda_generation(), 2);
    gpu.set_render_resolution(RenderResolution::Fixed { w: 24, h: 16 });
    assert_eq!(draw(gpu, &scene).len(), 24 * 16);
    assert_eq!(gpu.scene_dda_generation(), 3);
    // Same march size, new logical image. Both dimensions key the targets.
    gpu.set_ssaa(1);
    gpu.set_render_resolution(RenderResolution::Fixed { w: 48, h: 32 });
    assert_eq!(draw(gpu, &scene), plain);
    assert_eq!(gpu.scene_dda_generation(), 4);
    let point = GpuLight {
        position: [14., 16., 6.],
        radius: 32.,
        color: [0.2, 0.6, 1.],
        intensity: 1.,
        casts_shadow: true,
        spot_dir: [0.; 3],
        cos_inner: 1.,
        cos_outer: -1.,
    };
    gpu.set_scene_lights(SceneLights {
        enabled: true,
        grid_sun_dirs: vec![[0., 0., -1.]],
        world_sun_dir: [0., 0., -1.],
        sun_color: [1.; 3],
        sun_intensity: 0.4,
        sun_casts_shadow: true,
        shadow_strength: 0.75,
        shadow_max_steps: 64,
        shadow_max_dist: 100.,
        world_points: vec![point],
        grid_point_lights: vec![vec![point]],
        ..Default::default()
    });
    let lit = draw(gpu, &scene);
    assert_ne!(lit, plain);
    assert_eq!(draw(gpu, &scene), lit);
    assert!(!gpu.dirty.scene_lights);
    assert!(gpu.dirty.sprite_lights);

    let empty = GpuSceneResident::upload(gpu.device(), &SceneUpload { grids: vec![] });
    let sky = draw(gpu, &empty);
    assert!(sky.iter().all(|&p| p == sky[0]));
    let kv6 = Kv6::from_fn(4, 4, 4, |_, _, _| Some(VoxColor(0x80_20_60_cf)));
    let mut models = SpriteModelRegistry::new();
    let id = models.add(build_sprite_model(&kv6));
    let sprite = SpriteInstance::new(
        id,
        SpriteInstanceTransform {
            inv_rot: [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
            pos: [16., 16., 12.],
            max_scale: 1.,
        },
    );
    gpu.set_sprite_instances(&models, &[sprite]);
    let with_sprite = draw(gpu, &empty);
    assert_ne!(with_sprite, sky);
    assert!(!gpu.dirty.sprite_lights);
    assert_eq!(draw(gpu, &empty), with_sprite);
    gpu.render_scene(
        &empty,
        &[],
        &[],
        &CAMERA,
        CAMERA.fov_y_rad,
        64,
        Some(&|_| true),
        1,
    );
    assert_eq!(gpu.read_frame_pixels().unwrap().0, sky);
    gpu.present();
    gpu.set_volumetric_light(Some(VolumetricLight {
        steps: 4,
        density: 0.1,
        max_distance: 32.,
    }));
    gpu.set_fog([0.2, 0.4, 0.6], 5., 25.);
    let foggy = draw(gpu, &scene);
    assert_ne!(foggy, lit);
    gpu.set_volumetric_light(None);
    gpu.set_sprite_instances(&models, &[]);
    assert_eq!(draw(gpu, &empty), sky);
    gpu.render_clear_deferred();
    assert!(!gpu.dirty.scene_depth_valid);
    gpu.present();
}
