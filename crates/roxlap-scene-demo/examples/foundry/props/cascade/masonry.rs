//! Seven freestanding piers and six independent spans of the solar aqueduct.
use super::{CAP, FOOT, PIERS, X, center};
use crate::architecture::{EMBER, GOLD, IRON, JADE, TEAL, bank, block, paint};
use glam::IVec3;
use roxlap_scene::{Grid, GridTransform, Scene, SpanOp};

const LIMESTONE: u32 = 0xed_b8_79;
const OCHRE: u32 = 0xbb_68_3e;

fn pier(g: &mut Grid, i: usize) {
    let y = center(i);
    let stone = if i == PIERS / 2 { OCHRE } else { LIMESTONE };
    g.set_rect_with_colfunc(
        IVec3::new(X - 3, y - 3, CAP + 5),
        IVec3::new(X + 2, y + 3, FOOT - 1),
        SpanOp::Insert,
        |x, v, z| {
            let d = (v - y).abs();
            let fleck = (x * 31 + v * 3 + z * 17).rem_euclid(11) as u32;
            paint(match (z, d) {
                (116 | 149, _) => TEAL,
                (117 | 148, _) | (135, 1..=2) => GOLD,
                (134..=136, 0) => EMBER,
                (_, 3) => stone - 0x22_1c_18,
                (_, _) if z % 7 == 0 => stone - 0x30_23_19,
                _ => stone + fleck * 0x01_01_01,
            })
        },
    );
    for (z, h, color) in [
        (CAP, 1, GOLD),
        (CAP + 1, 2, TEAL),
        (CAP + 3, 1, GOLD),
        (CAP + 4, 1, OCHRE),
        (FOOT, 2, GOLD),
        (FOOT + 2, 4, TEAL),
        (FOOT + 6, 2, IRON),
    ] {
        block(g, [X - 6, y - 5, z], [X + 5, y + 5, z + h - 1], color);
    }
}

// One-cell joints between spans keep a falling bay independent of its neighbours.
fn span(g: &mut Grid, y: i32) {
    for (z, h, w, color) in [
        (100, 1, 7, GOLD),
        (101, 1, 7, IRON),
        (102, 5, 6, TEAL),
        (107, 1, 6, GOLD),
    ] {
        block(g, [X - w, y - 9, z], [X + w - 1, y + 9, z + h - 1], color);
    }
    for x in [X - 6, X + 4] {
        block(g, [x, y - 9, 97], [x + 1, y + 9, 99], OCHRE);
        for d in [-8, 8] {
            block(g, [x, y + d - 1, 93], [x + 1, y + d + 1, 96], IRON);
            block(g, [x, y + d - 1, 93], [x + 1, y + d + 1, 93], GOLD);
        }
    }
    sun(g, y);
    for d in -8_i32..=8 {
        let z = 103 + (d.abs() % 4 - 2).abs();
        block(
            g,
            [X - 7, y + d, z],
            [X - 7, y + d, z],
            if d % 4 == 0 { JADE } else { GOLD },
        );
    }
}

fn sun(g: &mut Grid, y: i32) {
    // A bronze sun in a lapis field. Keep it attached to the deck.
    for d in -6_i32..=6 {
        let h = 6 - d.abs();
        block(g, [X - 2, y + d, 93 - h], [X + 1, y + d, 99], IRON);
        block(g, [X - 3, y + d, 93 - h], [X + 2, y + d, 93 - h], GOLD);
        for v in -h..=h {
            let r = d * d + v * v;
            let color = match r {
                0..=5 => EMBER,
                6..=11 => GOLD,
                12..=16 => TEAL,
                _ if d.abs() + v.abs() == 6 => GOLD,
                _ => IRON,
            };
            block(g, [X - 4, y + d, 93 + v], [X - 3, y + d, 93 + v], color);
        }
    }
}

pub(super) fn build() -> Scene {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    bank(g, -160, -35);
    for i in 0..PIERS {
        pier(g, i);
        if i > 0 {
            span(g, center(i) - 10);
        }
    }
    // Brass sight lines in the paving stop short of the foundations.
    for i in 0..PIERS {
        let y = center(i);
        block(g, [X - 28, y, 160], [X - 9, y, 160], GOLD);
        block(g, [X - 25, y - 1, 160], [X - 24, y + 1, 160], TEAL);
    }
    scene
}
