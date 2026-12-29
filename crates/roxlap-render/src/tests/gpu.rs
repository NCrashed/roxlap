//! The same calls on a real GPU backend. Needs an X11 display (Xvfb works)
//! and a Vulkan adapter:
//! `cargo test -p roxlap-render --lib -- --ignored gpu_backend`.
use super::*;
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    platform::{run_on_demand::EventLoopExtRunOnDemand, x11::EventLoopBuilderExtX11},
    window::{Window, WindowId},
};

struct Host(Vec<String>);

impl ApplicationHandler for Host {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        let size = PhysicalSize::new(SIZE, SIZE);
        let attributes = Window::default_attributes().with_inner_size(size);
        let window = Arc::new(events.create_window(attributes).unwrap());
        check_fallback_reporting(&window);
        let options = RenderOptions {
            backend: BackendPreference::RequireGpu,
            ..Default::default()
        };
        let mut r = SceneRenderer::try_new(window, (SIZE, SIZE), &options).unwrap();
        for (name, check) in CHECKS {
            r.clear_sprites();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check(&mut r)));
            if result.is_err() {
                self.0.push((*name).to_string());
            }
        }
        events.exit();
    }

    fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, _: WindowEvent) {}
}

fn check_fallback_reporting(window: &Arc<Window>) {
    use BackendPreference::{Cpu, PreferGpu, RequireGpu};
    for backend in [Cpu, PreferGpu, RequireGpu] {
        let options = RenderOptions {
            backend,
            ..Default::default()
        };
        let mut stages = Vec::new();
        let mut fallback = None;
        // DX12 cannot create a surface on Linux, even with working Vulkan.
        let result = SceneRenderer::try_new_with_diagnostics(
            window.clone(),
            (SIZE, SIZE),
            &options,
            GpuBackends::DX12,
            |stage| stages.push(stage),
            |error| fallback = Some(error.to_string()),
        );
        assert_eq!(stages.is_empty(), backend == Cpu);
        assert_eq!(fallback.is_some(), backend == PreferGpu);
        if backend == RequireGpu {
            assert!(matches!(result, Err(RenderError::GpuInit(_))));
        } else {
            let renderer = result.unwrap();
            assert!(renderer.adapter_info().is_none());
            assert!(!renderer.is_software_adapter());
        }
    }
}

type Check = (&'static str, fn(&mut SceneRenderer));
const CHECKS: &[Check] = &[
    ("skeletons are replaced", skeletons_are_replaced),
    (
        "removed model and skeletons",
        skeletons_after_a_removed_model,
    ),
    ("limb settings", limb_settings_follow_the_pose),
    ("materials", a_refresh_keeps_the_materials),
    ("set_sprites materials", set_sprites_keeps_the_materials),
    ("removed clip", an_instance_moves_on_from_a_removed_clip),
    ("removed streaming clip", a_removed_streaming_clip),
    ("frame past the end", a_frame_past_the_end),
    ("stale handles", stale_handles),
    ("picking", picking),
    ("world image capture", world_image_capture),
    ("static sprite", a_static_sprite_is_placed),
    ("removed carve model", carving_a_removed_model),
];

#[test]
#[ignore = "requires an X11 display and a Vulkan adapter"]
fn gpu_backend() {
    let mut host = Host(Vec::new());
    EventLoop::builder()
        .with_x11()
        .with_any_thread(true)
        .build()
        .unwrap()
        .run_app_on_demand(&mut host)
        .unwrap();
    assert!(host.0.is_empty(), "failed: {:?}", host.0);
}

fn color(r: &mut SceneRenderer) -> u32 {
    r.resize(SIZE, SIZE);
    centre(r)
}

fn is(r: &mut SceneRenderer, want: VoxColor) {
    let got = color(r);
    let near = |s: u32| ((got >> s) & 255).abs_diff((want.0 >> s) & 255) < 8;
    assert!(near(16) && near(8) && near(0), "{got:06x}, not {want:?}");
}

fn skeleton(color: VoxColor, pos: [f32; 3]) -> KfaSprite {
    let limb = Sprite::axis_aligned(Kv6::solid_cube(8, color), pos);
    KfaSprite::new(vec![limb], vec![root_hinge()], pos)
}

fn skeletons_are_replaced(r: &mut SceneRenderer) {
    let sky = color(r);
    let model = r.add_sprite_model(&Kv6::solid_cube(8, BLUE));
    r.set_kfa_sprites(&mut [skeleton(RED, POS)]);
    is(r, RED);
    let inst = r
        .add_sprite_instance_posed(model, at([32., 32., 10.]))
        .unwrap();
    is(r, BLUE);
    // The new skeleton is off screen, and the old one must be gone.
    r.set_kfa_sprites(&mut [skeleton(GREEN, [500.; 3])]);
    is(r, BLUE);
    r.set_sprite_instance_transform(inst, at([500.; 3]));
    assert_eq!(color(r), sky);
    r.update_kfa_poses(&mut [skeleton(GREEN, POS)]);
    is(r, GREEN);
    // Another number of limbs registers the sprites again.
    r.update_kfa_poses(&mut [skeleton(RED, [500.; 3]), skeleton(RED, POS)]);
    is(r, RED);
    r.set_sprite_instance_transform(inst, at([32., 32., 10.]));
    is(r, BLUE);
}

fn skeletons_after_a_removed_model(r: &mut SceneRenderer) {
    let model = r.add_sprite_model(&Kv6::solid_cube(8, BLUE));
    r.add_sprite_instance_posed(model, at(POS)).unwrap();
    r.remove_sprite_model(model);
    r.set_kfa_sprites(&mut [skeleton(RED, POS)]);
    is(r, RED);
}

fn carving_a_removed_model(r: &mut SceneRenderer) {
    let models = r.set_sprites(&SpriteSet {
        carve_model: Some(0),
        ..one_model(RED)
    });
    assert!(r.carve_active_sprite() > 0);
    r.remove_sprite_model(models[0]);
    assert_eq!(r.carve_active_sprite(), 0);
}

fn limb_settings_follow_the_pose(r: &mut SceneRenderer) {
    let mut kfa = [skeleton(VoxColor(0x80ff_ffff), POS)];
    r.set_kfa_sprites(&mut kfa);
    kfa[0].limbs[0].tint = 0x00ff_0000;
    r.update_kfa_poses(&mut kfa);
    is(r, VoxColor(0x80ff_0000));
}

/// Material 1 is invisible, so the sky shows through.
fn invisible(r: &mut SceneRenderer) {
    r.define_material(1, roxlap_formats::material::Material::alpha_blend(0));
}

fn a_refresh_keeps_the_materials(r: &mut SceneRenderer) {
    let sky = color(r);
    invisible(r);
    let kv6 = Kv6::solid_cube(8, RED);
    let model = r.add_sprite_model_with_materials(&kv6, &[(RED.rgb_part(), 1)]);
    r.add_sprite_instance_posed(model, at(POS)).unwrap();
    assert_eq!(color(r), sky);
    r.refresh_sprite_model(model, &kv6);
    assert_eq!(color(r), sky);
    r.refresh_sprite_model_with_materials(model, &kv6, &[]);
    is(r, RED);
}

fn set_sprites_keeps_the_materials(r: &mut SceneRenderer) {
    let sky = color(r);
    invisible(r);
    let mut set = one_model(RED);
    set.models[0].material_map = vec![(RED.rgb_part(), 1)];
    set.instances = vec![SpriteInstanceDesc { model: 0, pos: POS }];
    r.set_sprites(&set);
    assert_eq!(color(r), sky);
}

fn an_instance_moves_on_from_a_removed_clip(r: &mut SceneRenderer) {
    let sky = color(r);
    let red = r.add_voxel_clip(&clip(&[RED]).decode().unwrap());
    let green = r.add_voxel_clip(&clip(&[GREEN]).decode().unwrap());
    let inst = r.add_clip_instance_posed(red, at(POS)).unwrap();
    is(r, RED);
    r.remove_voxel_clip(red);
    assert_eq!(color(r), sky);
    assert!(r.set_clip_instance_clip(inst, green));
    is(r, GREEN);
}

fn a_removed_streaming_clip(r: &mut SceneRenderer) {
    let sky = color(r);
    let id = r.add_streaming_clip(&clip(&[RED])).unwrap();
    r.add_streaming_clip_instance(id, at(POS)).unwrap();
    is(r, RED);
    r.remove_streaming_clip(id);
    assert_eq!(color(r), sky);
}

fn a_frame_past_the_end(r: &mut SceneRenderer) {
    let id = r.add_voxel_clip(&clip(&[RED, GREEN]).decode().unwrap());
    let inst = r.add_clip_instance_posed(id, at(POS)).unwrap();
    r.set_clip_instance_frame(inst, 9);
    is(r, GREEN);
}

fn stale_handles(r: &mut SceneRenderer) {
    let model = r.set_sprites(&one_model(RED))[0];
    let old = r.add_sprite_instance_posed(model, at(POS)).unwrap();
    r.clear_sprites();
    let model = r.set_sprites(&one_model(GREEN))[0];
    r.add_sprite_instance_posed(model, at(POS)).unwrap();
    assert!(!r.remove_sprite_instance(old));
    is(r, GREEN);
}

fn a_static_sprite_is_placed(r: &mut SceneRenderer) {
    let mut set = one_model(RED);
    set.models[0].p = [900.; 3];
    set.models[0].tint = 0x0000_ff00;
    set.instances = vec![SpriteInstanceDesc { model: 0, pos: POS }];
    r.set_sprites(&set);
    is(r, VoxColor(0x8000_2000));
}

fn picking(r: &mut SceneRenderer) {
    let mut scene = floor();
    r.resize(SIZE, SIZE);
    draw(r, &mut scene);
    for (x, y) in [(24, 24), (2, 24), (45, 3), (1, 46)] {
        let hit = r.pick(&scene, &CAMERA, x, y).expect("floor");
        assert!((hit.world[2] - 20.).abs() < 0.05, "{x},{y}: {hit:?}");
    }
    assert_eq!(r.pick_depth(48, 0), None);
    r.present();
}

fn world_image_capture(r: &mut SceneRenderer) {
    let mut scene = floor();
    r.resize(SIZE, SIZE);
    let image = r.upload_image(&[255; 4], 1, 1).unwrap();
    let quad = |color| ImageSprite {
        image,
        origin: [30., 30., 10.],
        facing: ImageFacing::World {
            u: [1., 0., 0.],
            v: [0., 1., 0.],
        },
        size: [4., 4.],
        tint: OverlayColor(color),
        alpha_cutoff: 0.,
        double_sided: true,
        depth_test: true,
    };
    r.request_capture();
    draw(r, &mut scene);
    r.draw_scene_images(&CAMERA, &[quad(0xff_11_22_33)]);
    r.draw_scene_images(&CAMERA, &[quad(0xff_cc_55_11)]);
    r.draw_images(&CAMERA, &[quad(0xff_00_ff_00)]);
    r.present();
    let pending = r.defer_capture().unwrap();
    assert!(r.defer_capture().is_none());
    r.drop_image(image);
    // The following frame must neither overwrite nor inherit the batch.
    r.request_capture();
    draw(r, &mut scene);
    r.present();
    let next = r.take_capture().unwrap().0;
    let centre = (SIZE * (SIZE / 2) + SIZE / 2) as usize;
    assert_ne!(next[centre], 0xcc_55_11);
    assert_eq!(pending.read().unwrap().0[centre], 0xcc_55_11);
}
