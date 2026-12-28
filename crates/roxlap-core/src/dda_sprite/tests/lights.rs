use std::sync::Arc;

use glam::DVec3;

use super::super::shade::shade_dynamic_mode;
use super::*;
use crate::color::f32_to_rgb;
use crate::dda::{WorldOccluder, emissive_shade};

#[test]
fn light_modes_pick_the_normal_and_the_lights() {
    let up = Vec3::NEG_Z;
    let lights = CpuLights {
        ambient: [0.2; 3],
        sun_intensity: 0.5,
        ..sun(up.to_array())
    };
    for (mode, normal, want) in [
        (SpriteLightMode::FaceNormal, up, 0.7),
        (SpriteLightMode::FaceNormal, Vec3::X, 0.2),
        (SpriteLightMode::WorldUp, Vec3::X, 0.7),
        (SpriteLightMode::AmbientOnly, up, 0.2),
        (SpriteLightMode::FullBright, Vec3::X, 1.0),
    ] {
        let got = shade_dynamic_mode(mode, Vec3::ONE, normal, Vec3::ZERO, 0.0, &lights, None);
        assert_color(got, Vec3::splat(want), "light mode");
    }
}

/// The face a ray enters the sprite's box through is lit like any other,
/// whatever the sprite's scale, and the sprite never shadows it itself.
#[test]
fn front_face_gets_full_sun_at_any_scale() {
    let table = MaterialTable::new();
    for scale in [0.25, 1.0, 4.0] {
        let dense = cube(8, COPPER).with_voxel_world_size(scale);
        let mut itself = SpriteOccluder::new();
        let [s, h, f] = IDENTITY;
        itself.push(Arc::new(dense.clone()), [0.0, 40.0, 0.0], s, h, f);
        for shadow in [None, Some(&itself as &dyn WorldOccluder)] {
            let shade = SpriteShade {
                lights: sun([0.0, -1.0, 0.0]),
                shadow,
                ..shade_with(&table, 0)
            };
            let mut frame = Frame::new(0, f32::INFINITY);
            frame.draw(&dense, 40.0, shade);
            let what = format!("scale {scale}, shadows {}", shadow.is_some());
            assert_color(frame.fb[CENTRE], rgb_to_f32(COPPER.0), &what);
        }
    }
}

#[test]
fn sprite_occluder_blocks_rays_through_its_voxels() {
    let mut occ = SpriteOccluder::new();
    assert!(occ.is_empty());
    let [s, h, f] = IDENTITY;
    // Spans -4..4 on every axis.
    occ.push(Arc::new(cube(8, COPPER)), [0.0; 3], s, h, f);
    assert!(!occ.is_empty());
    let blocked = |x, max_t| occ.occluded_world(DVec3::new(x, 0.0, -50.0), Vec3::Z, max_t);
    assert!(blocked(0.0, 100.0), "through the cube");
    assert!(!blocked(50.0, 100.0), "past its side");
    assert!(!blocked(0.0, 10.0), "ends before the cube");
}

#[test]
fn sprite_receives_a_shadow() {
    let table = MaterialTable::new();
    let mut blocker = SpriteOccluder::new();
    let [s, h, f] = IDENTITY;
    blocker.push(Arc::new(cube(8, COPPER)), [0.0, 25.0, 0.0], s, h, f);
    let centre = |shadow| {
        let shade = SpriteShade {
            lights: CpuLights {
                ambient: [0.3; 3],
                sun_intensity: 0.6,
                shadow_strength: 0.75,
                ..sun([0.0, -1.0, 0.0])
            },
            shadow,
            ..shade_with(&table, 0)
        };
        let mut frame = Frame::new(0, f32::INFINITY);
        frame.draw(&cube(8, COPPER), 40.0, shade);
        frame.fb[CENTRE]
    };
    let albedo = rgb_to_f32(COPPER.0);
    assert_color(centre(None), albedo * 0.9, "lit");
    assert_color(centre(Some(&blocker)), albedo * 0.45, "in shadow");
}

#[test]
fn dynamic_lights_apply_to_all_but_emissive_voxels() {
    let dim = CpuLights {
        enabled: true,
        ambient: [0.3; 3],
        ..CpuLights::default()
    };
    let centre = |material, lights| {
        let table = palette(material);
        let shade = SpriteShade {
            lights,
            ..shade_with(&table, 1)
        };
        let mut frame = Frame::new(GREY, f32::INFINITY);
        frame.draw(&pane(COPPER), 40.0, shade);
        frame.fb[CENTRE]
    };
    let dimmed = f32_to_rgb(rgb_to_f32(COPPER.0) * 0.3);
    let solid = centre(Material::OPAQUE, dim);
    assert_color(solid, rgb_to_f32(dimmed), "opaque");
    let glass = centre(Material::alpha_blend(160), dim);
    assert_color(glass, mix(GREY, dimmed, 160.0 / 255.0), "translucent");

    let glowing = Material::OPAQUE.with_emissive(255);
    let want = emissive_shade(COPPER.0, 255);
    assert_eq!(centre(glowing, dim), want, "emissive ignores the lights");
    assert_eq!(centre(glowing, CpuLights::default()), want);
}
