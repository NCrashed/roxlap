use roxlap_formats::Rgb;

use super::clip::{clip_frame, two_frame_clip};
use super::*;
use crate::dda::emissive_shade;

#[test]
fn translucent_sprites_blend_with_what_is_behind() {
    let dense = pane(COPPER);
    let centre = |material, alpha_mul| {
        let table = palette(material);
        let shade = SpriteShade {
            alpha_mul,
            ..shade_with(&table, 1)
        };
        let mut frame = Frame::new(GREY, f32::INFINITY);
        frame.draw(&dense, 40.0, shade);
        assert_eq!(frame.zb[CENTRE], f32::INFINITY, "glass writes no depth");
        frame.fb[CENTRE]
    };
    let glow = rgb_to_f32(GREY) + rgb_to_f32(COPPER.0);
    assert_color(centre(Material::additive(255), 255), glow, "additive");
    let half = mix(GREY, COPPER.0, 128.0 / 255.0);
    assert_color(centre(Material::alpha_blend(128), 255), half, "alpha");
    let faded = mix(GREY, COPPER.0, 64.0 / 255.0);
    assert_color(centre(Material::alpha_blend(255), 64), faded, "alpha_mul");
    // An emissive layer glows, but lets as much through.
    let bright = mix(GREY, emissive_shade(COPPER.0, 255), 128.0 / 255.0);
    let material = Material::alpha_blend(128).with_emissive(255);
    assert_color(centre(material, 255), bright, "emissive glass");
}

/// Glass over something opaque gives the same colour whether that is
/// another sprite or the back half of the same model, and only the opaque
/// part writes depth.
#[test]
fn glass_tints_the_opaque_voxels_behind_it() {
    let (red, cyan) = (VoxColor(0x80_FF_00_00), VoxColor(0x80_00_FF_FF));
    let glass = palette(Material::alpha_blend(128));
    let want = mix(red.0, cyan.0, 128.0 / 255.0);

    let mut two = Frame::new(GREY, f32::INFINITY);
    two.draw(&cube(12, red), 80.0, shade_with(&glass, 0));
    two.draw(&pane(cyan), 40.0, shade_with(&glass, 1));
    assert_color(two.fb[CENTRE], want, "two sprites");
    assert!((two.zb[CENTRE] - 74.0).abs() < 1e-3, "front of the red one");

    let halves = Kv6::from_fn(8, 8, 8, |_, y, _| Some(if y < 4 { cyan } else { red }));
    let model = SpriteDense::from_kv6_with_materials(&halves, &[(cyan.rgb_part(), 1)]);
    let mut one = Frame::new(GREY, f32::INFINITY);
    one.draw_posed(&model, 40.0, IDENTITY, 0, Some(shade_with(&glass, 0)));
    let edge = (0..one.fb.len())
        .find(|&i| one.zb[i].is_finite())
        .expect("some rays pass the glass and reach the red half");
    assert_color(one.fb[edge], want, "one model");
    assert!(one.zb[edge] >= 40.0 - 1e-3, "depth of the red half");
}

/// Alpha blending counts a run of touching voxels as one layer, so a wall
/// looks the same however thick it is.
#[test]
fn alpha_blend_ignores_thickness() {
    let glass = palette(Material::alpha_blend(128));
    let centre = |thickness| {
        let slab = SpriteDense::from_kv6(&Kv6::solid_box(8, thickness, 8, COPPER));
        let mut frame = Frame::new(GREY, f32::INFINITY);
        frame.draw(&slab, 40.0, shade_with(&glass, 1));
        frame.fb[CENTRE]
    };
    assert_ne!(centre(1), GREY);
    assert_eq!(centre(1), centre(2));
}

/// Volumetric opacity follows the ray's path through the volume, and only
/// the part in front of the terrain counts.
#[test]
fn volumetric_opacity_follows_the_visible_depth() {
    let smoke = palette(Material::volumetric(40));
    // `from_fn` would drop the inside.
    let filled = Kv6::from_fn_keep_interior(8, 8, 8, |_, _, _| Some(COPPER), |_| true);
    let dense = SpriteDense::from_kv6(&filled);
    for depth in [0.1, 0.5, 1.0, 1.5, 5.0, 8.0, 20.0] {
        // The volume spans depths 36..44.
        let mut frame = Frame::new(GREY, 36.0 + depth);
        frame.draw(&dense, 40.0, shade_with(&smoke, 1));
        let opacity = 1.0 - (1.0f32 - 40.0 / 255.0).powf(depth.min(8.0));
        let want = mix(GREY, COPPER.0, opacity);
        assert_color(frame.fb[CENTRE], want, &format!("depth {depth}"));
    }
}

/// An opaque material draws exactly what no material at all does.
#[test]
fn opaque_shade_ctx_matches_plain_path() {
    let table = MaterialTable::new();
    let draw = |shade| {
        let mut frame = Frame::new(0, f32::INFINITY);
        frame.draw_posed(&cube(8, COPPER), 40.0, IDENTITY, 0, shade);
        frame
    };
    assert_eq!(draw(None), draw(Some(shade_with(&table, 0))));
}

#[test]
fn material_map_assigns_ids_by_colour() {
    let glass = Rgb(0x00AA_BBCC);
    let dims = [6, 6, 6];
    let layer = |solid: std::ops::Range<u32>| {
        clip_frame(dims, move |_, _, z| {
            solid.contains(&z).then_some(0x80AA_BBCC)
        })
    };
    let clip = two_frame_clip(dims, layer(0..3), layer(3..6));
    let kv6 = Kv6::solid_cube(6, VoxColor(0x80_AA_BB_CC));
    let check = |dense: &SpriteDense, id: u8| {
        assert_eq!(dense.mat.len(), dense.col.len());
        assert!(dense.occ.iter().any(|&o| o));
        for (&solid, &mat) in dense.occ.iter().zip(&dense.mat) {
            assert!(!solid || mat == id, "material {mat}, want {id}");
        }
    };
    let other = Rgb(0x0012_3456);
    for (map, id) in [([(glass, 2)], 2), ([(other, 5)], 0)] {
        check(&SpriteDense::from_kv6_with_materials(&kv6, &map), id);
        let book = ClipFlipbook::from_decoded_with_materials(&clip, &map);
        assert_eq!(book.frame_count(), 2);
        for frame in 0..2 {
            check(book.frame(frame).unwrap(), id);
        }
    }
    // No map, no per-voxel ids.
    assert!(
        SpriteDense::from_kv6_with_materials(&kv6, &[])
            .mat
            .is_empty()
    );
    let book = ClipFlipbook::from_decoded_with_materials(&clip, &[]);
    assert!(book.frame(0).unwrap().mat.is_empty());
}

/// Per-voxel ids win over the sprite's own material.
#[test]
fn per_voxel_material_overrides_the_uniform_one() {
    let glass = palette(Material::alpha_blend(120));
    let kv6 = Kv6::solid_cube(10, COPPER);
    let draw = |dense: &SpriteDense, material| {
        let mut frame = Frame::new(GREY, f32::INFINITY);
        frame.draw(dense, 40.0, shade_with(&glass, material));
        frame
    };
    let mapped = SpriteDense::from_kv6_with_materials(&kv6, &[(COPPER.rgb_part(), 1)]);
    let uniform = draw(&SpriteDense::from_kv6(&kv6), 1);
    assert_ne!(uniform.fb[CENTRE], GREY);
    assert_eq!(draw(&mapped, 0), uniform);
}

#[test]
fn tint_multiplies_the_colour() {
    let table = MaterialTable::new();
    for (tint, want) in [(0x00FF_FFFF, COPPER.0), (0x0080_FF00, 0x80_60_40_00)] {
        let shade = SpriteShade {
            tint,
            ..shade_with(&table, 0)
        };
        let mut frame = Frame::new(0, f32::INFINITY);
        frame.draw(&cube(8, COPPER), 40.0, shade);
        assert_color(frame.fb[CENTRE], rgb_to_f32(want), &format!("{tint:06x}"));
    }
}
