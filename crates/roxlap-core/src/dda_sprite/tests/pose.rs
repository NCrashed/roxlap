use std::sync::Arc;

use glam::DVec3;

use super::*;
use crate::dda::WorldOccluder;

/// The length of the `s/h/f` columns is the sprite's scale. The bounds are
/// loose: the front face of a scaled cube also moves nearer or farther.
#[test]
fn scaled_basis_scales_drawn_extent() {
    let pixels = |k: f32| {
        let mut sprite = Sprite::axis_aligned(Kv6::solid_cube(8, COPPER), [0.0, 40.0, 0.0]);
        for column in [&mut sprite.s, &mut sprite.h, &mut sprite.f] {
            *column = column.map(|v| v * k);
        }
        f64::from(Frame::new(0, f32::INFINITY).draw_sprite(&sprite))
    };
    let unit = pixels(1.0);
    assert!(unit > 0.0);
    let (double, half) = (pixels(2.0) / unit, pixels(0.5) / unit);
    assert!((3.0..8.0).contains(&double), "twice the size: x{double:.2}");
    assert!((0.08..0.5).contains(&half), "half the size: x{half:.2}");
}

/// Swapping two axes of a wide box's pose makes it tall on screen.
#[test]
fn posed_basis_reorients_silhouette() {
    // Width minus height of what was drawn, in pixels.
    let wider_by = |sprite: &Sprite| {
        let mut frame = Frame::new(0, f32::INFINITY);
        frame.draw_sprite(sprite);
        let drawn = |i: &usize| frame.fb[*i] != 0;
        let row = SIZE as usize;
        let columns = (0..row).filter(|x| (0..row).any(|y| drawn(&(y * row + x))));
        let rows = (0..row).filter(|y| (0..row).any(|x| drawn(&(y * row + x))));
        columns.count() as i32 - rows.count() as i32
    };
    let wide = Sprite::axis_aligned(Kv6::solid_box(16, 4, 4, COPPER), [0.0, 40.0, 0.0]);
    let mut tall = wide.clone();
    (tall.s, tall.f) = (wide.f, wide.s);
    let (wide, tall) = (wider_by(&wide), wider_by(&tall));
    assert!(wide > 4 && tall < -4, "wide {wide}, tall {tall}");
}

/// `voxel_world_size = k` is the same as a basis scaled by `k`, for the
/// pixels and for the shadow a sprite casts.
#[test]
fn voxel_world_size_matches_scaled_basis() {
    let unit = cube(8, COPPER);
    let scaled = unit.clone().with_voxel_world_size(2.0);
    let basis = |k: f32| IDENTITY.map(|column| column.map(|v| v * k));
    let draw = |dense: &SpriteDense, k: f32| {
        let mut frame = Frame::new(GREY, f32::INFINITY);
        assert!(frame.draw_posed(dense, 40.0, basis(k), 0, None) > 0);
        frame
    };
    assert_eq!(draw(&scaled, 1.0), draw(&unit, 2.0));

    let occludes = |dense: &SpriteDense, k: f32| {
        let mut occ = SpriteOccluder::new();
        let [s, h, f] = basis(k);
        occ.push(Arc::new(dense.clone()), [0.0, 40.0, 0.0], s, h, f);
        // 6 units to the side: outside the unit cube (half size 4) but
        // inside the doubled one.
        occ.occluded_world(DVec3::X * 6.0, Vec3::Y, 100.0)
    };
    assert!(occludes(&scaled, 1.0) && occludes(&unit, 2.0));
    assert!(!occludes(&unit, 1.0));
}
