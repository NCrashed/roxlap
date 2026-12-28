use super::super::ray::first_solid;
use super::clip::clip_frame;
use super::*;

#[test]
fn first_solid_finds_the_voxel_and_its_face() {
    // Air in front of the solid part, so the ray has to step to it.
    let half = SpriteDense::from_kv6(&Kv6::from_fn(8, 8, 8, |_, _, z| (z >= 4).then_some(COPPER)));
    let walk = first_solid(&half, [4.0, 4.0, -5.0], [0.0, 0.0, 1.0]).unwrap();
    assert_eq!((walk.cell, walk.normal()), ([4, 4, 4], [0.0, 0.0, -1.0]));

    // Directions get longer with resolution and smaller voxels; the
    // outer voxel layer must be hit all the same.
    let full = cube(8, COPPER);
    for length in [1.0, 1e3, 1e4, 1e5] {
        let walk = first_solid(&full, [4.3, -50.0, 4.2], [0.0, length, 0.0]).unwrap();
        assert_eq!(walk.cell, [4, 0, 4], "direction length {length}");
        assert_eq!(walk.normal(), [0.0, -1.0, 0.0]);
    }
}

/// The high byte of a sprite colour is voxlap's `dir` slot, not a
/// brightness, so 0 must not turn the sprite black.
#[test]
fn cube_renders_with_its_colour_and_depth() {
    for high_byte in [0x80_00_00_00, 0] {
        let color = VoxColor(high_byte | (COPPER.0 & 0x00FF_FFFF));
        let mut frame = Frame::new(0, f32::INFINITY);
        let sprite = Sprite::axis_aligned(Kv6::solid_cube(8, color), [0.0, 40.0, 0.0]);
        let wrote = frame.draw_sprite(&sprite);
        let drawn = frame.fb.iter().filter(|&&p| p != 0).count();
        assert!(wrote > 20 && wrote as usize == drawn, "{wrote} vs {drawn}");
        assert_eq!(frame.fb[CENTRE], COPPER.0, "high byte {high_byte:08x}");
        // The cube spans y = 36..44.
        assert!((frame.zb[CENTRE] - 36.0).abs() < 1e-3);
    }
}

#[test]
fn nothing_is_drawn_for_hidden_or_flattened_sprites() {
    let sprite = Sprite::axis_aligned(Kv6::solid_cube(8, COPPER), [0.0, 40.0, 0.0]);
    let mut hidden = sprite.clone();
    hidden.flags |= SPRITE_FLAG_INVISIBLE;
    let mut flattened = sprite;
    flattened.f = flattened.s; // no inverse
    for sprite in [&hidden, &flattened] {
        let mut frame = Frame::new(GREY, f32::INFINITY);
        assert_eq!(frame.draw_sprite(sprite), 0);
        assert_eq!(frame, Frame::new(GREY, f32::INFINITY));
    }

    let [s, h, f] = IDENTITY;
    let dense = cube(8, COPPER);
    let mut frame = Frame::new(GREY, f32::INFINITY);
    for (x, flags) in [(0.0, SPRITE_FLAG_INVISIBLE), (100.0, 0)] {
        let written = draw_sprite_dense(
            &mut frame.fb,
            &mut frame.zb,
            SIZE as usize,
            SIZE,
            SIZE,
            &cam_looking_y(),
            &settings(),
            &dense,
            [x, 40.0, 0.0],
            s,
            h,
            f,
            flags,
        );
        assert_eq!(written, 0);
    }
    assert_eq!(frame, Frame::new(GREY, f32::INFINITY));
}

#[test]
fn padded_sprite_uses_the_same_screen_rectangle_as_its_solid_part() {
    let small = cube(2, COPPER);
    let inside = |x: u32, y: u32, z: u32| {
        (4..6).contains(&x) && (20..22).contains(&y) && (18..20).contains(&z)
    };
    let padded = SpriteDense::from_kv6(&Kv6::from_fn(32, 32, 32, |x, y, z| {
        inside(x, y, z).then_some(COPPER)
    }));
    let clip = SpriteDense::from_voxel_frame(
        &clip_frame([32; 3], |x, y, z| inside(x, y, z).then_some(COPPER.0)),
        [32; 3],
        [16.; 3],
    );
    let rect = |dense: &SpriteDense, pos: [f32; 3]| {
        let cam = cam_looking_y();
        project_screen_rect(
            dense,
            pos.into(),
            Mat3::IDENTITY,
            &cam,
            &settings(),
            SIZE,
            SIZE,
        )
    };
    let precise = rect(&small, [0., 40., 0.]);
    assert_eq!(precise, Some((30..34, 30..34)));
    // A single voxel at the model origin must still cover its far edges.
    assert_eq!(rect(&cube(1, COPPER), [0., 40., 0.]), precise);
    for dense in [&padded, &clip] {
        assert_eq!(rect(dense, [11., 35., -3.]), precise);
    }
    let empty = SpriteDense::from_kv6(&Kv6::from_fn(4, 4, 4, |_, _, _| None));
    assert_eq!(rect(&empty, [0., 40., 0.]), None);
}
