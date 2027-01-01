//! A plastered header tank between two striped arcades.
use super::{
    super::{
        desert::*,
        hall::{FLOOR, block, drum, paint},
    },
    land::{SIZE, X, Y, height},
    wadi::{H, TANK, W, Wadi},
};
use glam::IVec3;
use roxlap_scene::{ColumnSpan, Grid, GridId, GridTransform, Scene};

pub const SILL: i32 = 70;
const CLAY: u32 = 0xc9_6c_3c;
const LIMESTONE: u32 = 0xf2_c9_8a;
const HALF: i32 = TANK[0] * SIZE / 2;
const BACK: i32 = Y - TANK[1] * SIZE;
fn cistern(g: &mut Grid) {
    block(g, [-HALF - 6, BACK - 6, 1], [HALF + 5, Y - 1, SILL], CLAY);
    for x in [-HALF - 6, HALF] {
        block(g, [x, BACK, SILL + 1], [x + 5, Y - 1, 96], LIMESTONE);
    }
    block(
        g,
        [-HALF - 6, BACK - 6, SILL + 1],
        [HALF + 5, BACK - 1, 96],
        LIMESTONE,
    );
    for x in [-HALF - 6, 8] {
        let end = if x < 0 { -9 } else { HALF + 5 };
        block(g, [x, Y - 4, SILL + 1], [end, Y - 1, 96], LIMESTONE);
        for (h, c) in [(75, RED), (79, BLUE), (92, BLUE), (94, GOLD), (96, WHITE)] {
            block(g, [x, Y - 5, h], [end, Y, h + 1], c);
        }
        for u in (x + 4..end - 1).step_by(7) {
            block(g, [u, Y - 1, 82], [u + 2, Y, 89], WHITE);
            block(g, [u + 1, Y, 84], [u + 1, Y, 87], RED);
        }
    }
    for x in [-11, 8] {
        block(g, [x, Y - 4, 61], [x + 2, Y + 1, 113], NAVY);
        block(g, [x - 1, Y - 5, 110], [x + 3, Y + 2, 112], GOLD);
    }
    block(g, [-12, Y - 4, 113], [11, Y, 115], RED);
    for x in [-51, 51] {
        tower(g, x);
    }
}
fn tower(g: &mut Grid, x: i32) {
    let y = Y - 10;
    block(g, [x - 11, y - 11, 1], [x + 11, y + 11, 115], CLAY);
    for (h, c) in [(82, WHITE), (85, BLUE), (111, BLUE), (114, WHITE)] {
        block(g, [x - 12, y - 12, h], [x + 12, y + 12, h + 2], c);
    }
    for k in [-6, 0, 6] {
        block(g, [x + k - 1, y + 11, 93], [x + k + 1, y + 12, 106], NAVY);
    }
    for h in 0..=10 {
        drum(
            g,
            (x, y),
            ((100 - h * h) as u32).isqrt() as i32,
            117 + h,
            117 + h,
            BLUE,
        );
    }
    drum(g, (x, y), 2, 127, 131, GOLD);
}
pub fn gate(g: &mut Grid, open: bool) {
    g.set_rect(
        IVec3::new(-8, Y - 4, FLOOR - 110),
        IVec3::new(7, Y, FLOOR - SILL - 1),
        None,
    );
    let h = SILL + 1 + if open { 15 } else { 0 };
    block(g, [-8, Y - 4, h], [7, Y - 1, h + 23], RED);
    for stripe in [0, 5, 21] {
        block(g, [-8, Y, h + stripe], [7, Y, h + stripe + 1], GOLD);
    }
}

fn banks(g: &mut Grid, w: &Wadi) {
    let mut spans = Vec::new();
    for (u, side) in [(0, -1), (W - 1, 1)] {
        for dy in 0..H as i32 * SIZE {
            let y = Y + dy;
            let h = height(
                w.cells[dy as usize / SIZE as usize * W + u]
                    .surface()
                    .floor(),
            );
            for k in 0..120 {
                let x = if side < 0 { X - 1 - k } else { -X + k };
                let rise = 0.36 * k as f32 * (0.5 + (y as f32 * 0.04).sin() * 0.43);
                let top = (h + rise - (k - 27).max(0) as f32 * 1.35).max(0.) as i32;
                let rgb = match (k + dy / 20) % 16 {
                    0..=2 => 0xe6_90_42,
                    3 => 0xff_ca_77,
                    _ => 0xf2_a9_54,
                };
                spans.push(ColumnSpan {
                    x,
                    y,
                    z0: FLOOR - top,
                    z1: FLOOR,
                    color: paint(rgb),
                });
            }
        }
    }
    g.set_columns(&spans);
}
pub fn build(w: &Wadi) -> (Scene, GridId) {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    block(g, [-480, -449, -10], [479, 441, 0], 0x00ea_ab64);
    horizon(g);
    dunes(g);
    outskirts(g);
    passage(g, -101, -146);
    passage(g, 101, -146);
    banks(g, w);
    block(
        g,
        [X - 14, Y + H as i32 * SIZE, 1],
        [-X + 14, 225, 26],
        0xf1_ab_57,
    );
    for (x, y) in [
        (-125, -84),
        (118, -55),
        (-130, 44),
        (-117, 74),
        (-143, 80),
        (119, 102),
        (134, 117),
        (-83, 196),
        (141, -211),
        (-132, -233),
    ] {
        palm(g, x, y, x + y);
    }
    gardens(g);
    cistern(g);
    gate(g, w.gate);
    (scene, id)
}

fn dunes(g: &mut Grid) {
    let mut spans = Vec::new();
    for x in [-420i32, 420] {
        for y in -428..426 {
            let t = y as f32;
            let ridge =
                (98. + 57. * (t * 0.034).cos() + 18. * (t * 0.067).sin() + 14. * (t * 0.012).cos())
                    as i32;
            for k in 0..32 {
                spans.push(ColumnSpan {
                    x: x - k * x.signum(),
                    y,
                    z0: FLOOR - ridge + k,
                    z1: FLOOR,
                    color: paint(0xce_81_56),
                });
            }
        }
    }
    g.set_columns(&spans);
}

fn gardens(g: &mut Grid) {
    for s in [-1, 1] {
        let x = 119 * s;
        for i in 0..28 {
            let y = 13 - i * 5;
            let h = 30 + 2 * i;
            block(g, [x - 9, y, 1], [x + 9, y + 4, h], CLAY);
            block(
                g,
                [x - 9, y, h + 1],
                [x + 9, y + 4, h + 1],
                if i % 4 == 0 { WHITE } else { LIMESTONE },
            );
            block(g, [x - 4, y, h + 2], [x + 4, y + 4, h + 2], BLUE);
        }
        for y in [62, 102, 136] {
            for k in -7i32..=7 {
                let r = (k * 43 + y).rem_euclid(5) + 6;
                let centre = (x + s * (k * 2).abs(), y + 2 * k);
                let shade = if k % 3 == 0 { 0x66_9a_3a } else { 0x3e_76_3d };
                drum(g, centre, r, 21, 32 + r, shade);
                drum(g, centre, r - 3, 33 + r, 35 + r, 0x93_b7_4d);
            }
        }
    }
    for i in -5..=5 {
        let x = i * 15;
        let y = 192 + (i * 53i32).rem_euclid(17);
        drum(g, (x, y), 11, 23, 29, 0x58_86_3f);
        drum(g, (x, y), 8, 30, 31, 0x94_b2_45);
    }
}
