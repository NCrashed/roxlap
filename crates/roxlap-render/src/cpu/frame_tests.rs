//! Exercise the CPU frame before the platform-specific presentation step.
use super::{CpuBackend, FrameParams, RenderOptions, SpriteSet};
use crate::{
    AerialFog, DirectionalLight, DynSpriteTransform, LightRig, LoopMode, PointLight,
    RenderResolution, Rgb, SceneState, SpotLight, SpriteInstanceDesc, Tint, ViewCutout, VoxelClip,
};
use glam::IVec3;
use roxlap_core::{Camera, opticast::OpticastSettings, sky::Sky};
use roxlap_formats::{VoxColor, kv6::Kv6, sprite::Sprite};
use roxlap_scene::{DeckBand, FogOfWar, GridTransform, Scene, VisionConfig};

const SIZE: u32 = 48;
const MID: usize = 24 * 48 + 24;
const RED: VoxColor = VoxColor(0x80_f0_20_10);
const GREEN: VoxColor = VoxColor(0x80_10_f0_20);
const POS: [f32; 3] = [32., 32., 20.];
const CAMERA: Camera = Camera {
    pos: [32., 32., 0.],
    right: [1., 0., 0.],
    down: [0., 1., 0.],
    forward: [0., 0., 1.],
};

fn backend() -> CpuBackend<()> {
    CpuBackend::assemble((), (SIZE, SIZE), &RenderOptions::default())
}

fn sprite_set() -> SpriteSet {
    SpriteSet {
        models: vec![Sprite::axis_aligned(Kv6::solid_cube(8, RED), POS)],
        instances: vec![SpriteInstanceDesc { model: 0, pos: POS }],
        carve_model: None,
    }
}

fn floor() -> (Scene, roxlap_scene::GridId) {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    scene
        .grid_mut(id)
        .unwrap()
        .set_rect(IVec3::new(4, 4, 40), IVec3::new(60, 60, 42), Some(GREEN));
    (scene, id)
}

#[test]
fn sprite_depth_overrides_terrain_and_clears_on_the_next_frame() {
    let mut cpu = backend();
    let (mut scene, _) = floor();
    let settings = OpticastSettings::for_oracle_framebuffer(SIZE, SIZE);
    let mut frame = FrameParams::new(&settings);
    let shared = SceneState::default();
    cpu.set_sprites(&sprite_set());
    cpu.render(&mut scene, &CAMERA, &frame, &shared);
    assert_eq!(cpu.framebuffer[MID], RED.0);
    assert!((cpu.pick_depth(24, 24).unwrap() - 16.).abs() < 0.001);

    frame.draw_sprites = false;
    cpu.render(&mut scene, &CAMERA, &frame, &shared);
    assert!((cpu.pick_depth(24, 24).unwrap() - 40.).abs() < 0.001);
    assert_eq!(cpu.framebuffer[MID] & 0x00ff_ffff, GREEN.0 & 0x00ff_ffff);

    cpu.render(&mut Scene::new(), &CAMERA, &frame, &shared);
    assert!(cpu.framebuffer.iter().all(|&p| p == cpu.clear_sky));
    assert!(cpu.zbuffer.iter().all(|z| z.is_infinite()));
}

#[test]
fn scaled_projection_preserves_the_vertical_field_of_view_and_window_picking() {
    let mut cpu = backend();
    cpu.set_render_resolution(RenderResolution::Fixed { w: 16, h: 12 });
    cpu.set_ssaa(3);
    cpu.set_sprites(&sprite_set());
    let settings = OpticastSettings::for_oracle_framebuffer(96, 48);
    let mut frame = FrameParams::new(&settings);
    frame.tint = Some(Tint {
        color: Rgb(0x0012_3456),
        strength: 0.5,
    });
    cpu.render(&mut Scene::new(), &CAMERA, &frame, &SceneState::default());
    assert_eq!(cpu.last_dims, (48, 36));
    assert_eq!(cpu.last_hxyz, (24., 18., 36.));
    assert_eq!(cpu.tint, Some((0x0012_3456, 128)));
    assert!((cpu.pick_depth(24, 24).unwrap() - 16.).abs() < 0.001);
    assert_eq!(cpu.pick_depth(0, 0), None);
}

#[test]
fn dynamic_model_and_selected_clip_frame_share_the_depth_buffer() {
    let mut cpu = backend();
    let mut shared = SceneState::default();
    let settings = OpticastSettings::for_oracle_framebuffer(SIZE, SIZE);
    let frame = FrameParams::new(&settings);
    let model = cpu.add_model(&Kv6::solid_cube(8, RED));
    let pose = DynSpriteTransform {
        pos: POS,
        ..Default::default()
    };
    cpu.add_dyn_instance_posed(model, pose).unwrap();
    shared.dyn_clip.push(None);
    let frames = [Kv6::solid_cube(4, RED), Kv6::solid_cube(4, GREEN)];
    let clip = VoxelClip::from_kv6_frames(&frames, 1., LoopMode::Loop, &[], 33, 0)
        .unwrap()
        .decode()
        .unwrap();
    let book = cpu.add_voxel_clip_with_materials(&clip, &[]);
    cpu.add_clip_instance(
        book,
        DynSpriteTransform {
            pos: [32., 32., 10.],
            ..pose
        },
    )
    .unwrap();
    shared.dyn_clip.push(Some((book, 1)));
    cpu.render(&mut Scene::new(), &CAMERA, &frame, &shared);
    assert_eq!(cpu.framebuffer[MID], GREEN.0);
    assert!((cpu.zbuffer[MID] - 8.).abs() < 0.001);

    cpu.remove_voxel_clip(book);
    cpu.render(&mut Scene::new(), &CAMERA, &frame, &shared);
    assert_eq!(cpu.framebuffer[MID], RED.0);
    assert!((cpu.zbuffer[MID] - 16.).abs() < 0.001);
}

#[test]
fn cutaway_uses_actor_roots_and_fog_hides_all_sprite_kinds() {
    let mut cpu = backend();
    let (mut scene, id) = floor();
    scene.set_grid_z_clip(id, Some(25));
    let mut shared = SceneState::default();
    let settings = OpticastSettings::for_oracle_framebuffer(SIZE, SIZE);
    let mut frame = FrameParams::new(&settings);
    cpu.set_sprites(&sprite_set());
    cpu.add_dyn_instance_posed(
        0,
        DynSpriteTransform {
            pos: POS,
            ..Default::default()
        },
    )
    .unwrap();
    shared.dyn_clip.push(None);
    cpu.kfa_limbs
        .push(Sprite::axis_aligned(Kv6::solid_cube(6, RED), POS));
    cpu.kfa_limb_root.push([32., 32., 30.]);
    cpu.render(&mut scene, &CAMERA, &frame, &shared);
    assert!(
        (cpu.zbuffer[MID] - 17.).abs() < 0.001,
        "only the limb survives the cut"
    );
    cpu.kfa_limb_root[0] = POS;
    cpu.render(&mut scene, &CAMERA, &frame, &shared);
    assert!((cpu.zbuffer[MID] - 40.).abs() < 0.001);

    scene.set_grid_z_clip(id, None);
    let fog = FogOfWar::new(VisionConfig::for_decks(vec![DeckBand {
        z_top: 0,
        z_bottom: 42,
    }]));
    frame.fow = Some((id, &fog));
    cpu.render(&mut scene, &CAMERA, &frame, &shared);
    assert!(cpu.zbuffer[MID] > 30.);
}

#[test]
fn panorama_and_aerial_fog_respect_final_sprite_depth() {
    let mut cpu = backend();
    cpu.set_sprites(&sprite_set());
    let settings = OpticastSettings::for_oracle_framebuffer(SIZE, SIZE);
    let mut frame = FrameParams::new(&settings);
    let sky = Sky::from_pixels(vec![0x0012_3456; 16], 4, 4);
    frame.sky = Some(&sky);
    frame.fog_color = Rgb(0x0033_2211);
    frame.aerial_fog = Some(AerialFog {
        sky: [frame.fog_color; 4],
        base_z: 0.,
        layer_height: 1.,
        extra_density: 0.,
        light_dir: [0.; 3],
        light_color: Rgb(0),
        glow: 0.,
    });
    let shared = SceneState::default();
    cpu.render(&mut Scene::new(), &CAMERA, &frame, &shared);
    assert_eq!(cpu.framebuffer[MID], RED.0);
    assert_eq!(cpu.framebuffer[0] & 0x00ff_ffff, 0x0012_3456);
    frame.fog_max_scan_dist = 8;
    cpu.render(&mut Scene::new(), &CAMERA, &frame, &shared);
    assert_eq!(cpu.framebuffer[MID] & 0x00ff_ffff, frame.fog_color.0);
    assert_eq!(cpu.framebuffer[0] & 0x00ff_ffff, 0x0012_3456);
}

#[test]
fn shadow_budget_counts_the_sun_points_and_spots_and_resets() {
    let mut cpu = backend();
    let (mut scene, _) = floor();
    cpu.set_sprites(&sprite_set());
    let settings = OpticastSettings::for_oracle_framebuffer(SIZE, SIZE);
    let mut frame = FrameParams::new(&settings);
    let points = [PointLight {
        casts_shadow: true,
        ..Default::default()
    }; roxlap_gpu::MAX_SHADOW_CASTERS];
    let spots = [SpotLight {
        casts_shadow: true,
        ..Default::default()
    }];
    frame.lights = Some(LightRig {
        sun: Some(DirectionalLight {
            casts_shadow: true,
            ..Default::default()
        }),
        points: &points,
        spots: &spots,
        ..Default::default()
    });
    frame.view_cutout = Some(ViewCutout::new([32., 32., -1.]));
    let shared = SceneState::default();
    cpu.render(&mut scene, &CAMERA, &frame, &shared);
    assert_eq!(cpu.shadow_demote_warned, 2);
    assert!((cpu.zbuffer[MID] - 16.).abs() < 0.001);
    frame.lights = Some(LightRig {
        spots: &spots,
        ..Default::default()
    });
    frame.view_cutout = Some(ViewCutout::new([32., 32., 35.]));
    cpu.render(&mut scene, &CAMERA, &frame, &shared);
    assert_eq!(cpu.shadow_demote_warned, 0);
}

#[test]
fn disabling_casting_removes_the_sprite_shadow_but_keeps_the_sprite() {
    use roxlap_formats::sprite::{SPRITE_FLAG_INVISIBLE, SPRITE_FLAG_NO_SHADOW_CAST};

    let mut cpu = backend();
    let (mut scene, _) = floor();
    cpu.set_sprites(&sprite_set());
    let settings = OpticastSettings::for_oracle_framebuffer(SIZE, SIZE);
    let mut frame = FrameParams::new(&settings);
    frame.lights = Some(LightRig {
        sun: Some(DirectionalLight {
            direction: [-1., 0., 1.],
            casts_shadow: true,
            ..Default::default()
        }),
        ambient: [0.1; 3],
        ..Default::default()
    });
    let shared = SceneState::default();
    cpu.render(&mut scene, &CAMERA, &frame, &shared);
    let shadow = cpu.framebuffer.clone();
    cpu.sprites[0].flags |= SPRITE_FLAG_NO_SHADOW_CAST;
    cpu.render(&mut scene, &CAMERA, &frame, &shared);
    assert_eq!(cpu.framebuffer[MID], shadow[MID]);
    // The light travels towards -x. Only the terrain left of the
    // sprite should brighten when the caster is removed.
    let left = MID - 12;
    let lit = cpu.framebuffer[left];
    assert!(lit & 0xff00 > shadow[left] & 0xff00);
    assert_eq!(cpu.framebuffer[MID + 12], shadow[MID + 12]);
    cpu.sprites[0].flags = SPRITE_FLAG_INVISIBLE;
    cpu.render(&mut scene, &CAMERA, &frame, &shared);
    assert_eq!(cpu.framebuffer[left], lit);
    assert!((cpu.zbuffer[MID] - 40.).abs() < 0.001);
}
