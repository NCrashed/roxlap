//! Drives whole frames through [`SceneRenderer`] without a window.

#[cfg(target_os = "linux")]
mod gpu;
mod tiled;

use super::*;
use crate::cpu::Shown;
use glam::IVec3;
use roxlap_formats::kfa::{Hinge, Point3, Seq};
use roxlap_formats::xform::BoneXform;
use roxlap_scene::GridTransform;

const SIZE: u32 = 48;
const RED: VoxColor = VoxColor(0x80_f0_20_10);
const GREEN: VoxColor = VoxColor(0x80_10_f0_20);
const BLUE: VoxColor = VoxColor(0x80_10_20_f0);
const POS: [f32; 3] = [32., 32., 20.];
/// Looks straight down (+z).
const CAMERA: Camera = Camera {
    pos: [32., 32., 0.],
    right: [1., 0., 0.],
    down: [0., 1., 0.],
    forward: [0., 0., 1.],
};

fn root_hinge() -> Hinge {
    Hinge {
        parent: -1,
        p: [Point3 {
            x: 0.,
            y: 0.,
            z: 0.,
        }; 2],
        v: [Point3 {
            x: 1.,
            y: 0.,
            z: 0.,
        }; 2],
        vmin: 0,
        vmax: 0,
        htype: 0,
        filler: [0; 7],
    }
}

fn renderer() -> (SceneRenderer, Shown) {
    let shown = Shown::default();
    let cpu = CpuBackend::assemble(
        Box::new(shown.clone()),
        (SIZE, SIZE),
        &RenderOptions::default(),
    );
    let inner = BackendImpl::Cpu(Box::new(cpu));
    (SceneRenderer::from_backend(inner), shown)
}

fn at(pos: [f32; 3]) -> DynSpriteTransform {
    DynSpriteTransform {
        pos,
        ..Default::default()
    }
}

fn clip(colors: &[VoxColor]) -> VoxelClip {
    let frames: Vec<_> = colors.iter().map(|&c| Kv6::solid_cube(8, c)).collect();
    VoxelClip::from_kv6_frames(&frames, 1., LoopMode::Loop, &[], 100, 0).unwrap()
}

fn one_model(color: VoxColor) -> SpriteSet {
    SpriteSet {
        models: vec![Sprite::axis_aligned(Kv6::solid_cube(8, color), POS)],
        instances: Vec::new(),
        carve_model: None,
    }
}

/// Render a frame of only sprites and return the centre pixel.
fn centre(r: &mut SceneRenderer) -> u32 {
    // The GPU captures nothing without a scene, so put a voxel behind us.
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let voxel = IVec3::new(32, 32, -50);
    scene.grid_mut(id).unwrap().set_voxel(voxel, Some(RED));
    draw(r, &mut scene);
    r.request_capture();
    r.present();
    let (pixels, w, h) = r.take_capture().unwrap();
    pixels[(h / 2 * w + w / 2) as usize] & 0x00ff_ffff
}

fn draw(r: &mut SceneRenderer, scene: &mut Scene) {
    let settings = OpticastSettings::for_oracle_framebuffer(SIZE, SIZE);
    r.render(scene, &CAMERA, &FrameParams::new(&settings));
}

fn floor() -> Scene {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).unwrap();
    grid.set_rect(IVec3::new(0, 0, 20), IVec3::new(127, 127, 22), Some(GREEN));
    scene
}

#[test]
fn picking_near_the_edge_hits_the_surface() {
    let (mut r, _) = renderer();
    let mut scene = floor();
    draw(&mut r, &mut scene);
    for (x, y) in [(24, 24), (2, 24), (45, 3), (1, 46)] {
        let hit = r.pick(&scene, &CAMERA, x, y).expect("floor");
        assert!((hit.world[2] - 20.).abs() < 0.01, "{x},{y}: {hit:?}");
        assert_eq!(hit.voxel.z, 20);
        let t = r.pick_depth(x, y).unwrap();
        let ray = r.view_ray(&CAMERA, x.into(), y.into()).unwrap();
        assert!(
            (ray.dir.z * f64::from(t) - 20.).abs() < 0.01,
            "{x},{y}: {t}"
        );
    }
}

#[test]
fn image_behind_a_wall_seen_at_an_angle_is_not_picked() {
    let (mut r, _) = renderer();
    draw(&mut r, &mut floor());
    let image = r.upload_image(&[255; 4], 1, 1).unwrap();
    let mut quad = ImageSprite {
        image,
        origin: [-200., -200., 19.],
        facing: ImageFacing::World {
            u: [1., 0., 0.],
            v: [0., 1., 0.],
        },
        size: [400., 400.],
        tint: OverlayColor(0xffff_ffff),
        alpha_cutoff: 0.,
        depth_test: true,
        double_sided: true,
    };
    assert!(r.pick_image(&CAMERA, 2., 2., &[quad]).is_some());
    assert!(
        r.pick_image(&CAMERA, -20., 24., &[quad]).is_none(),
        "off screen"
    );
    quad.origin[2] = 23.;
    assert!(r.pick_image(&CAMERA, 2., 2., &[quad]).is_none());
}

#[test]
fn characters_animate_at_the_same_speed_at_any_frame_rate() {
    let hinge = root_hinge();
    for fps in [30., 144., 2000.] {
        let (mut r, _) = renderer();
        let limb = Sprite::axis_aligned(Kv6::solid_cube(1, RED), [0.; 3]);
        let mut skeleton = KfaSprite::new(vec![limb], vec![hinge], [0.; 3]);
        let key = |x| {
            vec![BoneXform {
                t: [x, 0., 0.],
                ..BoneXform::IDENTITY
            }]
        };
        let seq = vec![Seq { tim: 0, frm: 0 }, Seq { tim: 5000, frm: 1 }];
        skeleton.set_animation(vec![key(0.), key(10.)], seq);
        let id = r.characters.insert(CharInstance::bare(skeleton));
        for _ in 0..(2. * fps) as u32 {
            r.advance_character(id, 1. / fps);
        }
        let time = r.characters.get(id).unwrap().time();
        assert!((1998..=2001).contains(&time), "{fps} fps: {time}");
    }
}

#[test]
fn a_reset_makes_every_old_handle_stale() {
    let (mut r, _) = renderer();
    let old_model = r.set_sprites(&one_model(RED))[0];
    let old = r.add_sprite_instance_posed(old_model, at(POS)).unwrap();
    r.clear_sprites();
    let model = r.set_sprites(&one_model(GREEN))[0];
    let new = r.add_sprite_instance_posed(model, at(POS)).unwrap();
    assert_ne!(old, new);
    assert!(!r.remove_sprite_instance(old));
    r.set_sprite_instance_transform(old, at([900.; 3]));
    assert_eq!(centre(&mut r), GREEN.0 & 0x00ff_ffff);
    assert!(r.add_sprite_instance_posed(old_model, at(POS)).is_none());
    assert!(!r.remove_sprite_model(old_model));
}

#[test]
fn a_reset_drops_registered_skeletons() {
    let (mut r, _) = renderer();
    let limb = Sprite::axis_aligned(Kv6::solid_cube(8, RED), POS);
    let hinge = root_hinge();
    r.set_kfa_sprites(&mut [KfaSprite::new(vec![limb], vec![hinge], POS)]);
    assert_eq!(centre(&mut r), RED.0 & 0x00ff_ffff);
    r.clear_sprites();
    assert_ne!(centre(&mut r), RED.0 & 0x00ff_ffff);
}

#[test]
fn playing_a_streaming_clip_again_restarts_it() {
    let (mut r, _) = renderer();
    let id = r.add_streaming_clip(&clip(&[RED, GREEN, BLUE])).unwrap();
    r.add_streaming_clip_instance(id, at(POS)).unwrap();
    r.play_streaming_clip(id, 1., 0);
    r.play_streaming_clip(id, 1., 100);
    assert_eq!(r.clip_players.len(), 1);
    r.advance_voxel_clips(0.);
    assert_eq!(centre(&mut r), GREEN.0 & 0x00ff_ffff);
}

#[test]
fn instances_of_a_removed_streaming_clip_draw_nothing() {
    let (mut r, _) = renderer();
    let sky = centre(&mut r);
    let id = r.add_streaming_clip(&clip(&[RED])).unwrap();
    let inst = r.add_streaming_clip_instance(id, at(POS)).unwrap();
    assert_eq!(centre(&mut r), RED.0 & 0x00ff_ffff);
    assert!(r.remove_streaming_clip(id));
    assert_eq!(centre(&mut r), sky);
    assert!(r.remove_streaming_instance(inst));
}

#[test]
fn a_frame_past_the_end_shows_the_last_one() {
    let (mut r, _) = renderer();
    let id = r.add_voxel_clip(&clip(&[RED, GREEN]).decode().unwrap());
    let inst = r.add_clip_instance_posed(id, at(POS)).unwrap();
    r.set_clip_instance_frame(inst, 9);
    assert_eq!(r.clip_instance_frame(inst), Some(1));
    assert_eq!(centre(&mut r), GREEN.0 & 0x00ff_ffff);
}

#[test]
fn instance_settings_reach_the_picture() {
    use roxlap_formats::material::Material;
    let (mut r, _) = renderer();
    let sky = centre(&mut r);
    let model = r.add_sprite_model(&Kv6::solid_cube(8, VoxColor(0x80ff_ffff)));
    let inst = r.add_sprite_instance_posed(model, at(POS)).unwrap();
    assert_eq!(centre(&mut r), 0x00ff_ffff);
    r.set_sprite_instance_tint(inst, Rgb(0x00ff_0000));
    assert_eq!(centre(&mut r), 0x00ff_0000);
    r.define_material(1, Material::alpha_blend(255));
    r.set_sprite_instance_material(inst, 1);
    r.set_sprite_instance_alpha(inst, 0);
    assert_eq!(centre(&mut r), sky);
    r.set_sprite_instance_alpha(inst, 255);
    assert_ne!(centre(&mut r), sky);
}

#[test]
fn an_instance_can_move_on_from_a_removed_clip() {
    let (mut r, _) = renderer();
    let red = r.add_voxel_clip(&clip(&[RED]).decode().unwrap());
    let green = r.add_voxel_clip(&clip(&[GREEN]).decode().unwrap());
    let inst = r.add_clip_instance_posed(red, at(POS)).unwrap();
    let sky = {
        assert!(r.remove_voxel_clip(red));
        centre(&mut r)
    };
    assert_ne!(sky, RED.0 & 0x00ff_ffff);
    assert!(r.set_clip_instance_clip(inst, green));
    assert_eq!(centre(&mut r), GREEN.0 & 0x00ff_ffff);
}

#[test]
fn picking_outside_a_scaled_window_misses() {
    let (mut r, _) = renderer();
    r.set_render_resolution(RenderResolution::Scale(0.5));
    draw(&mut r, &mut floor());
    assert!(r.pick_depth(47, 47).is_some());
    for (x, y) in [(48, 0), (0, 48), (u32::MAX, 0), (0, u32::MAX)] {
        assert_eq!(r.pick_depth(x, y), None, "{x},{y}");
    }
}

/// The host may resize between the two calls, so stretch the frame that was
/// drawn to the new window.
#[test]
fn a_resize_before_present_stretches_the_drawn_frame() {
    for scale in [RenderResolution::Native, RenderResolution::Scale(0.5)] {
        for (w, h) in [(24, 48), (96, 60), (48, 48)] {
            let (mut r, shown) = renderer();
            r.set_render_resolution(scale);
            draw(&mut r, &mut Scene::new());
            let BackendImpl::Cpu(cpu) = &mut r.inner else {
                unreachable!()
            };
            let (lw, lh) = scale.logical_for((SIZE, SIZE));
            // Red on the left, green on the right.
            cpu.paint_test_columns(lw, lh, |x| if x < lw / 2 { 1 } else { 2 });
            r.resize(w, h);
            r.present();
            let (pixels, sw, sh) = shown.frame();
            assert_eq!((sw, sh), (w, h));
            for (i, &p) in pixels.iter().enumerate() {
                let want = if i as u32 % w < w / 2 { 1 } else { 2 };
                assert_eq!(p, want, "{scale:?} {w}x{h} pixel {i}");
            }
        }
    }
}

#[test]
fn a_mirrored_frame_can_be_presented_twice() {
    let (mut r, shown) = renderer();
    draw(&mut r, &mut Scene::new());
    let BackendImpl::Cpu(cpu) = &mut r.inner else {
        unreachable!()
    };
    cpu.paint_test_columns(SIZE, SIZE, |x| x);
    for flip in [true, true, false, true] {
        r.set_flip_x(flip);
        r.present();
        let want = if flip { SIZE - 1 } else { 0 };
        assert_eq!(shown.frame().0[0], want, "flip {flip}");
    }
}

#[test]
fn supersampling_can_change_before_present() {
    for (from, to) in [(2, 1), (1, 3)] {
        let (mut r, shown) = renderer();
        r.set_ssaa(from);
        draw(&mut r, &mut Scene::new());
        let BackendImpl::Cpu(cpu) = &mut r.inner else {
            unreachable!()
        };
        let w = SIZE * u32::from(from);
        cpu.paint_test_columns(w, w, |x| if x < w / 2 { 1 } else { 2 });
        r.set_ssaa(to);
        r.present();
        let (pixels, ..) = shown.frame();
        for (i, &p) in pixels.iter().enumerate() {
            let left = (i as u32) % SIZE < SIZE / 2;
            assert_eq!(p, if left { 1 } else { 2 }, "{from} to {to}, pixel {i}");
        }
    }
}

#[cfg(feature = "hud")]
#[test]
fn the_ui_survives_a_resize_before_painting() {
    for size in [(96, 96), (10, 10)] {
        let (mut r, shown) = renderer();
        draw(&mut r, &mut Scene::new());
        r.resize(size.0, size.1);
        r.paint_egui(&[], &egui::TexturesDelta::default(), 1.);
        let (_, w, h) = shown.frame();
        assert_eq!((w, h), size);
    }
}

#[test]
fn a_line_running_off_the_screen_is_cheap() {
    let (mut r, _) = renderer();
    draw(&mut r, &mut Scene::new());
    let line = Line3 {
        a: [32., 32., 8.],
        b: [1.0e7, 32., -1.],
        color: OverlayColor(0xffff_ffff),
        width_px: 3.,
        depth_test: false,
    };
    let start = std::time::Instant::now();
    r.draw_lines(&CAMERA, &[line; 20]);
    let took = start.elapsed();
    assert!(took.as_millis() < 100, "{took:?}");
}

#[test]
fn translucent_quads_blend_every_pixel_once() {
    let (mut r, _) = renderer();
    let image = r.upload_image(&[255; 4], 1, 1).unwrap();
    draw(&mut r, &mut Scene::new());
    let sky = {
        let BackendImpl::Cpu(cpu) = &mut r.inner else {
            unreachable!()
        };
        cpu.paint_test_columns(SIZE, SIZE, |_| 0);
        0
    };
    r.draw_images(
        &CAMERA,
        &[ImageSprite {
            image,
            origin: [26., 26., 10.],
            facing: ImageFacing::World {
                u: [1., 0., 0.],
                v: [0., 1., 0.],
            },
            size: [12., 12.],
            tint: OverlayColor(0x80ff_ffff),
            alpha_cutoff: 0.,
            depth_test: false,
            double_sided: true,
        }],
    );
    r.request_capture();
    r.present();
    let (pixels, ..) = r.take_capture().unwrap();
    let mut colors: Vec<_> = pixels.into_iter().filter(|&p| p != sky).collect();
    assert!(colors.len() > 100);
    colors.dedup();
    assert_eq!(colors, [0x0080_8080]);
}

#[test]
fn world_volume_ignores_the_partition_of_a_stretched_water_column() {
    let (mut r, _) = renderer();
    let sky = centre(&mut r);
    r.define_material(1, Material::volumetric(32));
    let model = r.add_sprite_model(&Kv6::solid_cube(1, BLUE));
    let add = |r: &mut SceneRenderer, z, depth| {
        let mut pose = at([32., 32., z]);
        pose.right[0] = 4.;
        pose.up[1] = 4.;
        pose.forward[2] = depth;
        let id = r.add_sprite_instance_posed(model, pose).unwrap();
        r.set_sprite_instance_material(id, 1);
        id
    };
    let whole = add(&mut r, 20., 12.);
    let local = centre(&mut r);
    r.set_sprite_instance_volume_units(whole, VolumeUnits::World);
    let joined = centre(&mut r);
    assert_ne!(joined, sky);
    assert_ne!(joined, local);
    r.set_sprite_instance_volume_units(whole, VolumeUnits::Model);
    assert_eq!(centre(&mut r), local);
    assert!(r.remove_sprite_instance(whole));
    for z in [24., 16., 20.] {
        let id = add(&mut r, z, 4.);
        r.set_sprite_instance_volume_units(id, VolumeUnits::World);
    }
    assert_eq!(centre(&mut r), joined);
}

#[test]
fn world_volume_counts_a_parallel_ray_on_a_shared_face_once() {
    let (mut r, _) = renderer();
    r.define_material(1, Material::volumetric(32));
    let model = r.add_sprite_model(&Kv6::solid_cube(1, BLUE));
    let add = |r: &mut SceneRenderer, x, width| {
        let mut pose = at([x, 32., 20.]);
        pose.right[0] = width;
        pose.up[1] = 8.;
        pose.forward[2] = 8.;
        let id = r.add_sprite_instance_posed(model, pose).unwrap();
        r.set_sprite_instance_material(id, 1);
        r.set_sprite_instance_volume_units(id, VolumeUnits::World);
        id
    };
    let whole = add(&mut r, 32., 8.);
    let joined = centre(&mut r);
    assert!(r.remove_sprite_instance(whole));
    add(&mut r, 30., 4.);
    add(&mut r, 34., 4.);
    assert_eq!(centre(&mut r), joined);
}
