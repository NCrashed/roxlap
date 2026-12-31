//! Furnishings in the open section, below the smoke layer.
use super::{
    hall::{BRASS, GOLD, IRON, TEAL, block, drum},
    house::{CLAY, IVORY, OAK, SHADE, STONE, WOOD},
};
use roxlap_scene::Grid;
const STEEL: u32 = 0x77_94_aa;

pub fn furnish(g: &mut Grid) {
    firebox(g);
    anvil(g);
    shield(g);
    for x in [-47, -41, 45, 50] {
        sword(g, x);
    }
    for (x, y) in [(-46, 12), (-39, 16), (49, 13), (45, -8)] {
        jug(g, x, y);
    }
    tub(g);
    for y in [-12, -7, -2] {
        for h in [5, 8, 11] {
            block(g, [11, y, h], [17, y + 2, h + 2], WOOD);
            block(g, [11, y + 3, h], [17, y + 3, h], OAK);
        }
    }
}

fn tub(g: &mut Grid) {
    block(g, [26, 2, 4], [39, 15, 9], WOOD);
    for h in 4..=13 {
        let c = match h {
            5 | 10 => IRON,
            13 => BRASS,
            _ => OAK,
        };
        for x in [25, 40] {
            block(g, [x, 1, h], [x, 16, h], c);
        }
        for y in [1, 16] {
            block(g, [26, y, h], [39, y, h], c);
        }
    }
    for x in (26..40).step_by(3) {
        block(g, [x, 17, 5], [x, 17, 12], WOOD);
    }
    block(g, [25, 17, 10], [40, 18, 10], BRASS);
}

fn firebox(g: &mut Grid) {
    block(g, [-28, -16, 4], [-9, 2, 15], SHADE);
    for i in 0..3 {
        for j in 0..4 {
            let x = -28 + j * 5;
            let h = 4 + i * 3;
            block(
                g,
                [x, 3, h],
                [x + 3, 3, h + 2],
                if (i + j) % 3 == 0 { CLAY } else { OAK },
            );
        }
    }
    block(g, [-23, 4, 4], [-14, 4, 11], IRON);
    for x in (-22..=-14).step_by(2) {
        block(g, [x, 5, 5], [x, 5, 10], 0x8c_41_28);
    }
    block(g, [-29, -16, 13], [-8, 4, 14], STONE);
    block(g, [-28, -15, 15], [-9, 3, 15], IRON);
    for x in (-26..-10).step_by(2) {
        block(g, [x, -13, 16], [x, 0, 16], SHADE);
    }
    block(g, [-33, -12, 28], [-32, -11, 42], IRON);
    block(g, [-33, -10, 28], [-32, -9, 32], BRASS);
    // Twin skin bellows and bronze tuyère.
    block(g, [-45, -8, 4], [-36, -2, 10], WOOD);
    block(g, [-40, -6, 14], [-27, -4, 16], BRASS);
    for i in 0..12 {
        let w = (12 - i).min(i + 4) / 2;
        for (h, k, c) in [
            (10, 11, OAK),
            (12, 16, 0x93_32_25),
            (14, 14, SHADE),
            (17, 18, OAK),
        ] {
            block(g, [-46 + i, -5 - w, h], [-46 + i, -5 + w, k], c);
        }
    }
    for h in [11, 17] {
        block(g, [-52, -6, h], [-44, -4, h], BRASS);
    }
}

fn anvil(g: &mut Grid) {
    for (r, h, k, c) in [
        (6, 4, 5, WOOD),
        (6, 7, 9, WOOD),
        (6, 6, 6, IRON),
        (6, 10, 10, IRON),
        (5, 11, 11, OAK),
    ] {
        drum(g, (2, 11), r, h, k, c);
    }
    for (w, d, h, k, c) in [
        (5, 4, 12, 13, IRON),
        (3, 3, 14, 16, IRON),
        (5, 3, 17, 19, IRON),
        (6, 3, 20, 20, STEEL),
    ] {
        block(g, [2 - w, 11 - d, h], [2 + w, 11 + d, k], c);
    }
    for j in 0..6 {
        let r = (5 - j) / 2;
        block(g, [9 + j, 11 - r, 20 - r], [9 + j, 11 + r, 20], STEEL);
    }
    block(g, [-7, 12, 21], [0, 12, 21], WOOD);
    block(g, [-1, 11, 21], [0, 13, 21], GOLD);
    block(g, [1, 12, 21], [9, 12, 21], 0xa8_bd_c9);
    block(g, [11, 16, 4], [19, 16, 5], WOOD);
    block(g, [17, 14, 4], [20, 18, 7], IRON);
    block(g, [17, 14, 7], [20, 18, 7], STEEL);
}

fn shield(g: &mut Grid) {
    for dx in -9i32..=9 {
        for dh in -9i32..=9 {
            let r = dx * dx + dh * dh;
            if r > 86 {
                continue;
            }
            let ray = dx * dh == 0 || dx.abs() == dh.abs();
            let c = match r {
                0..=7 | 71.. => GOLD,
                8..=12 | 54..=70 => BRASS,
                _ if ray => IVORY,
                _ => TEAL,
            };
            block(
                g,
                [8 + dx, -21, 31 + dh],
                [8 + dx, -17 - r / 40, 31 + dh],
                c,
            );
        }
    }
}
fn sword(g: &mut Grid, x: i32) {
    block(g, [x, -19, 20], [x, -19, 39], BRASS);
    block(g, [x - 1, -20, 22], [x, -19, 32], STEEL);
    block(g, [x, -18, 20], [x, -18, 32], IVORY);
    block(g, [x - 2, -19, 33], [x + 2, -17, 34], GOLD);
    block(g, [x, -19, 35], [x, -18, 37], WOOD);
}
fn jug(g: &mut Grid, x: i32, y: i32) {
    for (r, h, k, c) in [
        (2, 4, 5, CLAY),
        (3, 6, 10, CLAY),
        (3, 7, 8, IRON),
        (3, 9, 9, BRASS),
        (2, 11, 11, OAK),
        (1, 12, 13, CLAY),
        (2, 14, 14, BRASS),
        (1, 14, 14, SHADE),
    ] {
        drum(g, (x, y), r, h, k, c);
    }
    for d in [-1, 1] {
        block(g, [x + d * 3, y, 10], [x + d * 3, y, 13], CLAY);
    }
}
