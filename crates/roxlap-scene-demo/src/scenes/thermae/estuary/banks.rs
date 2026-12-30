//! A narrow lock cut through a Roman orchard. Z increases downwards.
use super::super::hall::{BRASS, COPPER, GOLD, IRON, TEAL, paint};
use roxlap_scene::{Grid, GridTransform, Scene};

const MARBLE: u32 = 0xff_e6_bd;
const SAND: u32 = 0xd4_9b_6a;
const SHADE: u32 = 0x9c_5e_42;

fn stone(g: &mut Grid, a: [i32; 3], b: [i32; 3], rgb: u32) {
    g.set_rect(a.into(), b.into(), Some(paint(rgb)));
}

pub(super) fn build() -> Scene {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    stone(g, [-110, -66, 158], [206, 89, 182], SAND);
    for (a, b) in [(-66, 3), (28, 89)] {
        stone(g, [-110, a, 148], [206, b, 157], SHADE);
        stone(g, [-110, a, 146], [206, b, 147], 0x76_97_49);
    }
    for (a, b) in [(-110, -61), (157, 206)] {
        stone(g, [a, 4, 146], [b, 27, 157], SAND);
    }
    for x in (-110..200).step_by(6) {
        let t = (x + 110) / 6;
        let tint = [0xe9_bc_89, 0xe2_ab_77, 0xec_c6_97, 0xd3_98_6c][(t * 7 % 4) as usize];
        for y in [0, 28] {
            stone(g, [x, y, 146], [x + 5, y + 3, 157], tint);
            stone(g, [x, y, 145], [x + 4, y + 3, 145], MARBLE);
        }
        stone(g, [x, 4, 158], [x + 5, 27, 158], tint);
    }
    for (x, y, w) in [(12, 11, 19), (45, 19, 23), (79, 8, 17), (114, 16, 19)] {
        stone(g, [x, y, 153], [x + w, y + 3, 157], SHADE);
        stone(g, [x, y, 152], [x + w, y + 3, 152], 0x9d_ad_56);
    }
    lock(g);
    for x in [57, 127] {
        bridge(g, x);
    }
    orchard(g);
    promenade(g);
    g.compact_chunks();
    scene
}

fn orchard(g: &mut Grid) {
    for (x, y) in [
        (-73, -17),
        (-31, -22),
        (13, -28),
        (74, -18),
        (143, -26),
        (181, 55),
    ] {
        villa(g, x, y);
    }
    for x in (-94..185i32).step_by(14) {
        let h = (x * 23).rem_euclid(9);
        cypress(g, x, -6 - h / 3, h);
        if x.abs() > 68 {
            cypress(g, x + 5, 44 + h, h / 2);
        }
    }
}

// Flagstones and flower beds mark the edge of the editable embankment.
fn promenade(g: &mut Grid) {
    for x in (-89..182i32).step_by(5) {
        let tile = [0xdc_af_80, 0xe3_bd_93, 0xe6_c5_9a, 0xd7_ab_84][x.rem_euclid(4) as usize];
        for y in [33, -5] {
            stone(g, [x, y, 145], [x + 4, y + 3, 145], tile);
        }
    }
    for x in (-81..182i32).step_by(12) {
        if (x - 57).abs() <= 8 || (x - 127).abs() <= 8 {
            continue;
        }
        stone(g, [x, 39, 144], [x + 8, 42, 145], 0x41_73_3d);
        for (i, color) in [(0, 0xec_86_38), (3, 0xff_cf_60), (6, 0xc3_74_82)] {
            stone(g, [x + i, 40, 143], [x + i + 1, 41, 143], color);
        }
    }
}

fn lock(g: &mut Grid) {
    stone(g, [-2, 4, 146], [1, 27, 157], COPPER);
    for z in [147, 152, 156] {
        stone(g, [2, 5, z], [2, 26, z], BRASS);
    }
    for y in [3, 28] {
        stone(g, [-4, y - 3, 136], [3, y + 3, 157], SAND);
        for z in [135, 140, 145] {
            stone(g, [-5, y - 4, z], [4, y + 4, z], MARBLE);
        }
        stone(g, [4, y - 3, 137], [4, y + 3, 138], TEAL);
        for r in 0..=4 {
            stone(g, [-1 - r, y - r, 130 + r], [r, y + r, 130 + r], COPPER);
        }
        stone(g, [-1, y, 128], [0, y, 130], GOLD);
    }
    stone(g, [-1, 7, 138], [0, 24, 139], IRON);
    for y in [9, 22] {
        stone(g, [-1, y, 140], [0, y, 145], BRASS);
    }
}
fn bridge(g: &mut Grid, x: i32) {
    for y in 0..32i32 {
        let d = (y - 16).abs();
        let bottom = 155 - ((169 - d * d).max(0) as u32).isqrt() as i32;
        stone(g, [x - 3, y, 140], [x + 3, y, bottom], SAND);
        stone(g, [x - 4, y, 139], [x + 4, y, 140], MARBLE);
        for a in [x - 4, x + 4] {
            stone(g, [a, y, bottom - 1], [a, y, bottom], MARBLE);
        }
    }
    for i in 1..=6 {
        for y in [-i, 31 + i] {
            stone(g, [x - 4, y, 139 + i], [x + 4, y, 146], SAND);
        }
    }
}
fn villa(g: &mut Grid, x: i32, y: i32) {
    stone(g, [x - 11, y - 7, 133], [x + 11, y + 7, 146], MARBLE);
    for dx in [-7, 0, 7] {
        stone(g, [x + dx - 1, y + 8, 137], [x + dx + 1, y + 8, 142], TEAL);
        stone(g, [x + dx - 2, y + 8, 143], [x + dx + 2, y + 8, 143], SAND);
    }
    for i in 0..=8 {
        stone(
            g,
            [x - 13, y - i, 128 + i / 2],
            [x + 13, y + i, 128 + i / 2],
            if i % 2 == 0 { COPPER } else { 0xd9_65_32_u32 },
        );
    }
}
fn cypress(g: &mut Grid, x: i32, y: i32, h: i32) {
    stone(g, [x, y, 135 - h], [x, y, 146], SHADE);
    for (r, top, bottom, rgb) in [
        (3, 134, 141, 0x23_54_44),
        (2, 128, 134, 0x30_68_49),
        (1, 125, 128, 0x45_80_4a),
    ] {
        stone(g, [x - r, y - r, top - h], [x + r, y + r, bottom - h], rgb);
    }
}
