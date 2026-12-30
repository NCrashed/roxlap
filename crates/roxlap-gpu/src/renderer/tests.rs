//! Exercise the actual swapchain and capture path on an X11 display (Xvfb works).
use super::*;
use crate::bindings::mapped_words;
use crate::headless_scene::tests::{CAMERA, floor};
use crate::{
    GpuLight, GpuSceneResident, SceneUpload, SpriteInstance, SpriteInstanceTransform,
    SpriteModelRegistry, build_sprite_model,
};
use roxlap_formats::{VoxColor, kv6::Kv6};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    platform::{run_on_demand::EventLoopExtRunOnDemand, x11::EventLoopBuilderExtX11},
    window::{Window, WindowId},
};

const SIZE: (u32, u32) = (48, 32);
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
        let kind = renderer.device().adapter_info().device_type;
        assert_eq!(
            renderer.is_software_adapter(),
            kind == wgpu::DeviceType::Cpu
        );
        assert_eq!(renderer.low_power(), kind != wgpu::DeviceType::DiscreteGpu);
        exercise_frame(&mut renderer);
        #[cfg(feature = "hud")]
        check_hud_unwind(&mut renderer);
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

/// Check the blit itself. The public capture API reads the logical image
/// before it has been drawn to the swapchain.
fn check_surface_pixel(gpu: &GpuRenderer) {
    let (frame, _) = gpu.pending_frame.as_ref().unwrap();
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test surface pixel"),
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    encoder.copy_texture_to_buffer(
        frame.texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout::default(),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit([encoder.finish()]);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |r| r.unwrap());
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let pixel = mapped_words(&buffer).unwrap()[0];
    assert_ne!(pixel & 0x00ff_ffff, 0, "blit left the surface clear");
}

fn view<'a>(scene: &'a GpuSceneResident, cameras: &'a [crate::Camera]) -> SceneView<'a> {
    SceneView {
        scene,
        cameras,
        grid_world: &[],
        world_camera: &CAMERA,
        fov_y_rad: CAMERA.fov_y_rad,
        max_outer_steps: 64,
    }
}

/// Whether the last frame went through the resolve pass.
fn resolved(gpu: &GpuRenderer) -> bool {
    let targets = gpu.targets.as_ref().unwrap();
    targets.frame_pixels() != &targets.march.color
}

fn draw(gpu: &mut GpuRenderer, scene: &GpuSceneResident) -> Vec<u32> {
    let first = gpu.targets.is_none();
    let cameras = vec![CAMERA; scene.grid_count as usize];
    gpu.render_scene(&view(scene, &cameras), None);
    assert!(gpu.scene_depth_valid);
    assert!(gpu.pending_frame.is_some());
    if first {
        check_surface_pixel(gpu);
    }
    let (frame, w, h) = gpu.read_frame_pixels().unwrap();
    assert_eq!((w, h), gpu.logical_dims());
    gpu.present();
    frame
}

fn check_sun_variant(gpu: &mut GpuRenderer, scene: &GpuSceneResident) {
    let cameras = [CAMERA];
    let view = view(scene, &cameras);
    let original = gpu.scene_lights.clone();
    assert!(!gpu.sun_only(&view), "point shadows require a full march");
    let mut lights = original.clone();
    lights.grid_point_lights[0][0].casts_shadow = false;
    lights.world_points[0].casts_shadow = false;
    gpu.set_scene_lights(lights);
    assert!(gpu.sun_only(&view));
    let sun = draw(gpu, scene);
    // With no focus plane the cone has no effect, but forces the full shader.
    gpu.set_view_cutout(Some(GpuViewCutout {
        tan_outer: 1.,
        tan_inner: 0.5,
        margin: 0.,
    }));
    assert!(!gpu.sun_only(&view));
    assert_eq!(draw(gpu, scene), sun);
    gpu.set_view_cutout(None);
    gpu.set_fog_mask(&[1, 0, 0, 0]);
    assert!(!gpu.sun_only(&view));
    gpu.set_fog_mask(&[]);
    assert!(gpu.sun_only(&view));
    gpu.terrain.translucent = true;
    assert!(!gpu.sun_only(&view));
    gpu.terrain.translucent = false;
    gpu.set_scene_lights(original);
}

fn check_captured_images(gpu: &mut GpuRenderer, plain: &[u32]) {
    let image = gpu.upload_image(&[253, 1, 2, 255], 1, 1).unwrap();
    let camera = crate::GpuLineCamera {
        pos: CAMERA.position,
        right: CAMERA.right,
        down: CAMERA.down,
        forward: CAMERA.forward,
    };
    let quad = |z| crate::GpuImageQuad {
        corners: [[15., 15., z], [17., 15., z], [15., 17., z], [17., 17., z]],
        image,
        tint: [1.; 4],
        depth_test: true,
        alpha_cutoff: 0.,
    };
    // A non-aligned row, distinct R/B, and one image behind the floor.
    let hidden = gpu.stage_frame_with_images(&camera, &[quad(24.)]).unwrap();
    let visible = gpu.stage_frame_with_images(&camera, &[quad(8.)]).unwrap();
    gpu.drop_image(image);
    let (frame, w, h) = visible.read().unwrap();
    assert_eq!((w, h), SIZE);
    assert_eq!(frame.len(), plain.len());
    assert_eq!(frame[((h / 2) * w + w / 2) as usize], 0xfd_01_02);
    assert_eq!(frame[0], plain[0]);
    assert_eq!(hidden.read().unwrap().0, plain);
    assert_eq!(gpu.read_frame_pixels().unwrap().0, plain);
}

fn exercise_frame(gpu: &mut GpuRenderer) {
    gpu.surface_config.usage |= wgpu::TextureUsages::COPY_SRC;
    gpu.surface.configure(&gpu.device, &gpu.surface_config);
    let scene = floor(gpu.device(), 1);
    assert!(gpu.read_frame_pixels().is_none());
    assert!(!gpu.redraw_last_scene());
    let plain = draw(gpu, &scene);
    assert!(gpu.redraw_last_scene());
    check_surface_pixel(gpu);
    check_captured_images(gpu, &plain);
    assert_eq!(gpu.read_frame_pixels().unwrap().0, plain);
    gpu.present();
    gpu.render_clear_deferred();
    gpu.present();
    assert!(!gpu.redraw_last_scene());
    assert_eq!(draw(gpu, &scene), plain);
    let center = (SIZE.1 / 2 * SIZE.0 + SIZE.0 / 2) as usize;
    assert_eq!(plain[center], 0xb0_50_18);
    assert!(!resolved(gpu));
    assert!((gpu.read_depth_pixel(24, 16).unwrap() - 16.).abs() < 0.02);
    gpu.set_tint(Some((0x12_34_56, 255)));
    assert!(gpu.redraw_last_scene());
    let tinted = gpu.read_frame_pixels().unwrap().0;
    gpu.present();
    assert!(tinted.iter().all(|&pixel| pixel == 0x12_34_56));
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
    assert!(resolved(gpu));
    assert_eq!(ssaa[center], plain[center]);
    gpu.set_render_resolution(RenderResolution::Fixed { w: 24, h: 16 });
    assert!(!gpu.redraw_last_scene());
    assert_eq!(draw(gpu, &scene).len(), 24 * 16);
    // Same march size, new logical image. Both dimensions key the targets.
    gpu.set_ssaa(1);
    gpu.set_render_resolution(RenderResolution::Fixed { w: 48, h: 32 });
    assert!(!gpu.redraw_last_scene());
    assert_eq!(draw(gpu, &scene), plain);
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
    check_sun_variant(gpu, &scene);
    let lit = draw(gpu, &scene);
    assert_ne!(lit, plain);
    assert_eq!(draw(gpu, &scene), lit);
    assert!(gpu.scene_light_counts.is_some());
    assert!(gpu.sprite_light_counts.is_none(), "no sprite pass ran yet");
    // The same rig needs a row per grid once more grids are visible.
    draw(gpu, &floor(gpu.device(), 3));
    assert_eq!(gpu.scene_light_counts.unwrap().0, 3);
    assert_eq!(draw(gpu, &scene), lit);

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
    // A registry with models and no instances is legal before the first append.
    gpu.add_sprite_models(&models);
    gpu.render_scene(&view(&empty, &[]), None);
    assert_eq!(gpu.read_frame_pixels().unwrap().0, sky);
    gpu.present();
    gpu.append_sprite_instances(&models, &[sprite]);
    let with_sprite = draw(gpu, &empty);
    assert_ne!(with_sprite, sky);
    assert!(gpu.sprite_light_counts.is_some());
    assert_eq!(draw(gpu, &empty), with_sprite);
    let hide = SpriteFog {
        hidden: &|_| true,
        version: 1,
    };
    gpu.render_scene(&view(&empty, &[]), Some(hide));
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
    assert!(!gpu.scene_depth_valid);
    gpu.present();
}

// A partial update to an unknown texture aborts the upload before drawing.
// Observe the unwind while the renderer and swapchain are still alive.
#[cfg(feature = "hud")]
fn check_hud_unwind(gpu: &mut GpuRenderer) {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    let mut textures = egui::TexturesDelta::default();
    let patch = egui::epaint::ImageDelta::partial(
        [0, 0],
        egui::ColorImage::filled([1, 1], egui::Color32::WHITE),
        egui::TextureOptions::NEAREST,
    );
    textures.push(egui::TextureId::Managed(123), patch);
    gpu.render_clear_deferred();
    assert!(gpu.pending_frame.is_some());
    let result = catch_unwind(AssertUnwindSafe(|| gpu.paint_egui(&[], &textures, 1.0)));
    textures.clear();
    assert!(result.is_err());
    assert!(
        gpu.pending_frame.take().is_none(),
        "HUD retained the acquired frame"
    );
    gpu.render_clear_deferred();
    assert!(gpu.pending_frame.is_some());
    gpu.paint_egui(&[], &textures, 1.0);
    assert!(gpu.pending_frame.is_none());
}
