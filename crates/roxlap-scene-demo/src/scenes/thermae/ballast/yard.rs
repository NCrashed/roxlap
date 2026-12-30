//! Cutaway side of the measuring tank. The front wall is implicit.
use super::super::{
    hall::{self, BRASS, COPPER, FLOOR, GOLD, IRON, TEAL, block, drum},
    parts::{model, pose, spawn},
};
use super::tank::GUIDE;
use roxlap_render::{Kv6, SceneRenderer, SpriteInstanceId};
use roxlap_scene::{Grid, Scene};

pub fn build() -> Scene {
    let mut scene = hall::courtyard();
    let id = scene.grids().next().unwrap().0;
    let g = scene.grid_mut(id).unwrap();
    block(g, [-52, -23, 0], [51, 23, 0], IRON);
    for x in (-48..48).step_by(4) {
        let color = if x % 8 == 0 { 0x13_51_60 } else { 0x19_67_70 };
        block(g, [x, -23, 1], [x + 3, -21, 55], color);
    }
    block(g, [-51, -24, 56], [50, -21, 58], BRASS);
    for x in [-52, 48] {
        block(g, [x, -23, 1], [x + 3, 22, 55], IRON);
        block(g, [x, -24, 56], [x + 3, 23, 58], BRASS);
        for h in (4..56).step_by(4) {
            let span = if h % 8 == 0 { 3 } else { 1 };
            block(g, [x, 23, h], [x + span, 23, h], GOLD);
        }
    }
    for (lo, hi, rgb) in [(1, 4, 0x68_32_25), (5, 6, BRASS), (7, 7, GOLD)] {
        block(g, [-53, 20, lo], [52, 24, hi], rgb);
    }
    gauges(g);
    press(g);
    scene
}

fn gauges(g: &mut Grid) {
    for y in [-20, 21] {
        block(g, [3, y, 1], [7, y, 55], IRON);
        for h in (8..=52).step_by(2) {
            let span = if h % 8 == 0 { 4 } else { 1 };
            block(g, [3, y + 1, h], [3 + span, y + 1, h], GOLD);
        }
        block(g, [2, y + 1, 28], [8, y + 1, 29], 0xee_52_35);
        block(g, [2, y + 1, 55], [8, y + 1, 56], BRASS);
    }
}

fn press(g: &mut Grid) {
    for x in [-51, 1] {
        for (r, lo, hi, rgb) in [
            (5, 1, 7, IRON),
            (4, 8, 10, BRASS),
            (3, 11, 101, TEAL),
            (4, 102, 105, BRASS),
        ] {
            drum(g, (x, -28), r, lo, hi, rgb);
        }
        block(g, [x - 3, -31, 106], [x + 3, 4, 111], IRON);
        block(g, [x - 3, -31, 112], [x + 3, 4, 112], BRASS);
    }
    block(g, [-55, -4, 105], [5, 4, 111], TEAL);
    block(g, [-55, -4, 112], [5, 4, 113], GOLD);
    for x in [-33, -15] {
        drum(g, (x, 0), 5, 101, 117, BRASS);
    }
}

fn plunger() -> Kv6 {
    model([32, 32, 46], |x, y, h| {
        let face = (2 * x + 1).abs().min((2 * y + 1).abs()) / 2;
        let edge = face.max((h - 1).abs());
        Some(match h {
            -22..=-20 | -16..=-15 | 18..=19 | 22..=23 => IRON,
            -19..=-17 | 15..=17 | 20..=21 => BRASS,
            _ if edge >= 13 => COPPER,
            _ if face + (h - 1).abs() == 10 => GOLD,
            _ if face.max((h - 1).abs()) <= 2 => BRASS,
            _ if face % 7 == 0 => 0x87_33_23,
            _ => 0xcd_56_2b,
        })
    })
}
fn crate_model() -> Kv6 {
    model([20; 3], |x, y, z| {
        let mut d = [2 * x + 1, 2 * y + 1, 2 * z - 1].map(i32::abs);
        d.sort_unstable();
        let [a, b, _] = d;
        Some(match (a, b) {
            (17.., _) => BRASS,
            (_, 17..) => IRON,
            (_, 15) => 0x90_46_1e,
            _ if b - a <= 2 => 0xff_cd_71,
            _ if (x + y - z).rem_euclid(5) == 0 => 0x99_4b_24,
            _ => 0xe3_8b_3d,
        })
    })
}

pub struct Rig {
    piston: SpriteInstanceId,
    rods: [SpriteInstanceId; 2],
    cargo: SpriteInstanceId,
}
impl Rig {
    pub fn new(r: &mut SceneRenderer) -> Self {
        let xf = pose(0., 0., 0., 0.);
        let rod = model([6, 6, 72], |x, y, z| {
            let rr = (2 * x + 1).pow(2) + (2 * y + 1).pow(2);
            (rr <= 34).then_some(if z.abs() > 32 { BRASS } else { 0x9b_af_b2 })
        });
        let id = r.add_sprite_model(&rod);
        Self {
            piston: spawn(r, &plunger(), xf),
            rods: std::array::from_fn(|_| r.add_sprite_instance_posed(id, xf).unwrap()),
            cargo: spawn(r, &crate_model(), xf),
        }
    }
    pub fn show(&self, r: &mut SceneRenderer, piston_z: f32, crate_z: f32) {
        let h = FLOOR as f32 - piston_z;
        r.set_sprite_instance_transform(self.piston, pose(-24., 0., h + 23., 0.));
        for (id, x) in self.rods.into_iter().zip([-33., -15.]) {
            let top = h + 46.;
            let mut rod = pose(x, 0., f32::midpoint(top, 105.), 0.);
            rod.forward[2] = (105. - top) / 72.;
            r.set_sprite_instance_transform(id, rod);
        }
        r.set_sprite_instance_transform(
            self.cargo,
            pose(GUIDE.x as f32, GUIDE.y as f32, FLOOR as f32 - crate_z, 0.),
        );
    }
}
