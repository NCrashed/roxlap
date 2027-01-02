//! Loads and a jointed walker, posed from the same contacts as the HUD.
use super::{
    super::{
        desert::{GOLD, NAVY, WHITE},
        hall::FLOOR,
        parts::{model, pose, spawn},
        pool::Pool,
    },
    pit::{CARGO, METRE, Person, Pit},
};
use roxlap_render::{
    DynSpriteTransform as Pose, Kv6, Material, SceneRenderer, SpriteInstanceId as Part,
};

fn crate_model() -> Kv6 {
    model([13, 13, 16], |x, y, z| {
        if z == 8 {
            return Some(lid(x, y));
        }
        let u = if x.abs() == 6 { y } else { x };
        let c = if u.abs() == 5 || z.abs() >= 7 {
            NAVY
        } else if u.abs() == 4 || (u - z * 2 / 3).abs() <= 1 {
            GOLD
        } else if u % 3 == 0 {
            0x93_44_25
        } else {
            0xd5_73_36
        };
        Some(c)
    })
}
fn lid(x: i32, y: i32) -> u32 {
    match x.abs().max(y.abs()) {
        6 => NAVY,
        5 => GOLD,
        _ if y % 3 == 0 => 0x94_4a_2d,
        _ => 0xee_9a_48,
    }
}

fn stele() -> Kv6 {
    model([13, 13, 21], |x, y, z| {
        let k = x.abs().max(y.abs());
        if k > 6 - (z - 5).max(0) {
            return None;
        }
        Some(match z {
            -10..=-8 | 5 => 0x74_90_94,
            -7 | 4 | 9.. => GOLD,
            _ if x.abs() + z.abs() == 3 && y == 6 => GOLD,
            _ if k == 6 => 0x46_58_65,
            _ => NAVY,
        })
    })
}
fn head(x: i32, y: i32, z: i32, r: i32) -> Option<u32> {
    let c = match z {
        8.. if r < 10 => GOLD,
        5..=7 if r < 17 => WHITE,
        4 if r < 16 => 0xd9_52_24,
        3 if y == -2 && x.abs() == 1 => NAVY,
        1..=3 if r < 11 => 0x83_42_2c,
        _ => return None,
    };
    Some(c)
}

fn tunic(x: i32, y: i32) -> Option<u32> {
    match (x.abs(), y) {
        (0..=1, 2) => Some(0xf3_66_24),
        (0..=3, -2..=2) => Some(0x0f_71_81),
        _ => None,
    }
}

fn robe() -> Kv6 {
    model([11, 9, 19], |x, y, z| {
        let r = x * x + y * y;
        match z {
            1.. => head(x, y, z, r),
            0 if r < 17 => Some(GOLD),
            -5..=-1 => tunic(x, y),
            -6 if r < 14 => Some(GOLD),
            -9..=-7 if r < 17 => Some(if x.abs() == 3 { WHITE } else { 0x19_92_9e }),
            _ => None,
        }
    })
}

pub(super) struct Walker {
    body: Part,
    arms: [Part; 2],
    legs: [Part; 2],
}

fn turn([x, y, z]: [f32; 3], yaw: f32) -> [f32; 3] {
    let (s, c) = yaw.sin_cos();
    [x * c - y * s, x * s + y * c, z]
}
fn limb(p: &Person, side: f32, arm: bool) -> Pose {
    let swing = side * p.action * p.phase.sin() * if arm { -0.75 } else { 0.6 };
    let (s, c) = swing.sin_cos();
    let outward = if arm {
        side * (0.14 + p.reach * 1.35 + p.depth * 1.45).min(1.55)
    } else {
        0.
    };
    let (a, b) = outward.sin_cos();
    let down = turn([a, -s * b, c * b], p.yaw);
    let pivot = turn(
        if arm {
            [side * 4., 0., -17.]
        } else {
            [side * 2., 0., -10.]
        },
        p.yaw,
    );
    let center = [p.pos[0], p.pos[1], FLOOR as f32 + p.depth * METRE];
    Pose {
        pos: std::array::from_fn(|k| center[k] + pivot[k] + 4.5 * down[k]),
        right: turn([b, s * a, -c * a], p.yaw),
        up: turn([0., c, s], p.yaw),
        forward: down,
    }
}
impl Walker {
    pub(super) fn new(r: &mut SceneRenderer) -> Self {
        let start = Pose::default();
        let arm = model([3, 3, 10], |_, _, z| {
            Some(match z {
                ..=-2 => 0x009b_5332,
                -1 => GOLD,
                _ => 0x21_98_9f,
            })
        });
        let leg = model([3, 4, 10], |_, _, z| {
            Some(if z < 0 { 0x62_31_28 } else { WHITE })
        });
        Self {
            body: spawn(r, &robe(), start),
            arms: std::array::from_fn(|_| spawn(r, &arm, start)),
            legs: std::array::from_fn(|_| spawn(r, &leg, start)),
        }
    }
    pub(super) fn sync(&self, r: &mut SceneRenderer, p: &Person, surface: f32) {
        let bob = p.phase.sin().abs() * p.action * 0.8;
        let mut torso = pose(
            p.pos[0],
            p.pos[1],
            surface + 18. + bob - p.depth * METRE,
            0.,
        );
        torso.right = turn(torso.right, p.yaw);
        torso.up = turn(torso.up, p.yaw);
        r.set_sprite_instance_transform(self.body, torso);
        for (i, s) in [-1., 1.].into_iter().enumerate() {
            for (id, arm) in [(self.arms[i], true), (self.legs[i], false)] {
                let mut part = limb(p, s, arm);
                part.pos[2] -= surface;
                r.set_sprite_instance_transform(id, part);
            }
        }
    }
}

pub struct Display {
    cargo: [Part; 3],
    rope: Part,
    walker: Walker,
    wet: Pool,
    foam: Pool,
}

impl Display {
    pub fn new(r: &mut SceneRenderer) -> Self {
        let board = model([33, 21, 2], |x, y, _| {
            Some(if x.abs() == 13 {
                NAVY
            } else if y.rem_euclid(5) == 0 {
                0x7f_40_25
            } else {
                0xe0_97_43
            })
        });
        spawn(r, &board, pose(CARGO[1][0], CARGO[1][1], 1., 0.));
        let wood = crate_model();
        let init = Pose::default();
        Self {
            cargo: [
                spawn(r, &wood, init),
                spawn(r, &wood, init),
                spawn(r, &stele(), init),
            ],
            rope: spawn(r, &model([1; 3], |_, _, _| Some(0x52_32_25)), init),
            walker: Walker::new(r),
            wet: Pool::layered(r, 0x68_35_26, 7, Material::alpha_blend(255)),
            foam: Pool::new(r, [1; 3], 0xff_d8_85),
        }
    }
    pub fn sync(&mut self, r: &mut SceneRenderer, p: &Pit) {
        self.walker.sync(r, &p.person, 0.);
        for (i, [x, y]) in CARGO.into_iter().enumerate() {
            let h = [8., 10., 10.5][i] - p.sunk[i] * METRE;
            r.set_sprite_instance_transform(self.cargo[i], pose(x, y, h, 0.));
        }
        let bottom = 15. - p.sunk[0] * METRE;
        let mut cord = pose(CARGO[0][0], CARGO[0][1], f32::midpoint(bottom, 34.), 0.);
        cord.forward[2] = 34. - bottom;
        r.set_sprite_instance_transform(self.rope, cord);
        self.surface(r, p);
    }

    fn surface(&mut self, r: &mut SceneRenderer, p: &Pit) {
        for (i, site) in p.sites.iter().enumerate() {
            let q = site.sand.pressure();
            if q < 0.03 {
                continue;
            }
            let [x, y] = site.pos;
            // Keep the top above the bed, with almost no side wall at shared edges.
            let mut film = pose(x, y, 0.06, 0.);
            film.right[0] = 4.;
            film.up[1] = 4.;
            film.forward[2] = 0.012;
            self.wet.put(r, film, (q * 146.) as u8);
            let hash = (i as u32).wrapping_mul(0x9e37_79b9);
            let phase =
                (p.tick as f32 / (56. + (hash >> 27) as f32) + (hash % 103) as f32 / 103.).fract();
            if phase < 0.32 * q && i % 3 != 0 {
                let t = phase / (0.32 * q);
                let a = x + ((hash >> 8) & 255) as f32 / 80. - 1.6;
                let b = y + ((hash >> 16) & 255) as f32 / 80. - 1.6;
                let mut bubble = pose(a, b, 0.21 + q * 0.38 * (1. - t), 0.);
                bubble.right[0] = 0.35 + 2.2 * t;
                bubble.up[1] = 0.6;
                bubble.forward[2] = 0.13 + 0.6 * (1. - t);
                self.foam.put(r, bubble, 255);
            }
        }
        self.wet.finish(r);
        self.foam.finish(r);
    }
}

#[test]
fn the_hands_stay_attached_while_turning_and_sinking() {
    let mut p = Pit::new().person;
    p.pos = [-12., 7.];
    p.depth = 0.4;
    p.action = 0.75;
    p.phase = 1.2;
    p.reach = 0.25;
    p.yaw = std::f32::consts::FRAC_PI_3;
    let arm = limb(&p, 1., true);
    let dot = |a: [f32; 3], b: [f32; 3]| glam::Vec3::from(a).dot(b.into());
    assert!(dot(arm.forward, arm.up).abs() < 1e-5);
    assert!(dot(arm.forward, arm.right).abs() < 1e-5);
    assert!(dot(arm.up, arm.right).abs() < 1e-5);
    assert!((dot(arm.forward, arm.forward) - 1.).abs() < 1e-5);
    let shoulder = glam::Vec3::from(arm.pos) - glam::Vec3::from(arm.forward) * 4.5;
    let expected = glam::Vec3::new(-10., 10.464_102, FLOOR as f32 - 10.6);
    assert!(shoulder.distance(expected) < 1e-4);
    let leg = limb(&p, 1., false);
    let hip = glam::Vec3::from(leg.pos) - glam::Vec3::from(leg.forward) * 4.5;
    let expected = glam::Vec3::new(-11., 8.732_051, FLOOR as f32 - 3.6);
    assert!(hip.distance(expected) < 1e-4);
    // Opposite strides, the hand reaching out about sixty degrees.
    let lateral = dot(arm.forward, turn([1., 0., 0.], p.yaw));
    assert!((0.85..0.9).contains(&lateral));
    assert!((-0.51..-0.49).contains(&arm.up[2]));
    assert!((0.39..0.43).contains(&leg.up[2]));
    assert!(dot(arm.forward, leg.up) > 0.);
    assert!(arm.forward[2] < leg.forward[2]);
    assert!(arm.right[2] < 0.);
}
