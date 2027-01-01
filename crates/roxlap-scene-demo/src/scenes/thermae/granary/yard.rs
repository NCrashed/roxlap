//! Two painted timber grain stores on a stone threshing floor.
use super::{
    super::hall::{self, BRASS, COPPER, GOLD, IRON, TEAL, block},
    latch::CENTRES,
};
use roxlap_scene::{Grid, Scene};

pub const JADE: u32 = 0x13_46_4e;
pub const RED: u32 = 0x91_32_25;
pub const BEAM: u32 = 0x55_2c_24;
pub const IVORY: u32 = 0xff_e8_b3;
const STONE: u32 = 0xc9_94_63;

fn pier(g: &mut Grid, x: i32, y: i32) {
    for (r, lo, hi, rgb) in [
        (4, 1, 3, STONE),
        (3, 4, 5, IVORY),
        (2, 6, 36, BEAM),
        (3, 35, 37, BRASS),
        (2, 38, 81, BEAM),
        (3, 77, 79, BRASS),
        (3, 80, 82, IRON),
    ] {
        block(g, [x - r, y - r, lo], [x + r, y + r, hi], rgb);
    }
    for h in [7, 11, 30, 34, 41, 59, 75] {
        block(g, [x - 2, y + 3, h], [x + 2, y + 3, h], BRASS);
    }
}

fn pediment(g: &mut Grid, x: i32, colour: u32) {
    for dx in -27i32..=27 {
        let h = 96 - dx.abs() / 2;
        block(g, [x + dx, -17, 82], [x + dx, 17, h], colour);
        let rib = if dx.abs() % 4 == 0 {
            0xeb_7a_43
        } else {
            COPPER
        };
        block(g, [x + dx, -20, h + 1], [x + dx, 20, h + 2], rib);
        block(g, [x + dx, 18, h], [x + dx, 19, h], GOLD);
    }
    block(g, [x - 28, -19, 80], [x + 28, 19, 81], IVORY);
    block(g, [x - 26, 18, 79], [x + 26, 19, 79], BRASS);
    for a in -5..=5 {
        block(g, [x + 4 * a - 1, 18, 77], [x + 4 * a, 19, 78], colour);
    }
    block(g, [x - 1, -21, 97], [x + 1, 21, 99], BRASS);
    for h in 83..=93 {
        let width = (h - 88i32).abs();
        let k = if colour == TEAL {
            (h - 83) % 3 + 1
        } else {
            5 - width
        };
        block(g, [x - k, 18, h], [x + k, 18, h], GOLD);
    }
}

fn boards(g: &mut Grid, x: i32) {
    // Split the bottom around the actual five by three cell throat.
    for (x0, y0, x1, y1) in [
        (-23, -16, 23, -4),
        (-23, 3, 23, 16),
        (-23, -3, -6, 2),
        (5, -3, 23, 2),
    ] {
        block(g, [x + x0, y0, 39], [x + x1, y1, 40], BEAM);
    }
    for h in 41..80 {
        let c = match h % 5 {
            0 => BEAM,
            1 => 0x0099_5132,
            _ => 0xb4_68_3b,
        };
        block(g, [x - 20, -15, h], [x + 20, -14, h], c);
        for dx in [-21, 19] {
            block(g, [x + dx, -14, h], [x + dx + 1, 14, h], c);
        }
    }
}

fn shell(g: &mut Grid, x: i32, colour: u32) {
    boards(g, x);
    for h in [39, 59, 76] {
        for dx in [-22, 21] {
            block(g, [x + dx, -14, h], [x + dx + 1, 14, h + 2], colour);
        }
    }
    for dx in [-22, 22] {
        for y in [-14, 14] {
            pier(g, x + dx, y);
        }
        for i in 0..10 {
            let at = x + dx - dx.signum() * i;
            block(g, [at, -15, 28 + i], [at, -13, 30 + i], BRASS);
        }
    }
    for y in [-9, 9] {
        block(g, [x - 17, y, 1], [x + 17, y, 1], IRON);
    }
    pediment(g, x, colour);
}

pub fn build() -> Scene {
    let mut scene = hall::courtyard();
    let id = scene.grids().next().unwrap().0;
    let g = scene.grid_mut(id).unwrap();
    for (x, colour) in CENTRES.into_iter().zip([TEAL, RED]) {
        shell(g, x, colour);
        for dx in [-32, 32] {
            block(g, [x + dx, -20, 1], [x + dx, 50, 3], STONE);
        }
        block(g, [x - 32, 49, 1], [x + 32, 50, 3], colour);
        block(g, [x - 32, -21, 1], [x + 32, -20, 3], STONE);
    }
    scene
}
