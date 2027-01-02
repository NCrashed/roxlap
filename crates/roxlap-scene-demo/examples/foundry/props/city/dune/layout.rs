//! Tanit, a caravan town. A stepped western bluff looks onto the pass.
use super::{
    super::{
        TIMBER,
        coast::{grain, paving, span},
        plan::{
            Design::{Adobe, Cistern, Fountain, Rampart, Silo, Stoa, Temple},
            Mason, Plot,
        },
    },
    BED,
};
use glam::IVec3;
use roxlap_scene::ColumnSpan;

pub(super) const SITES: [Plot; 23] = [
    Plot::new(Rampart(true), [228, 0, BED], 0),
    Plot::new(Rampart(false), [228, 128, BED], 0),
    Plot::new(Rampart(false), [228, -128, BED], 0),
    Plot::new(Cistern, [-17, 94, BED], 0),
    Plot::new(Silo, [-17, -94, BED], 0),
    Plot::new(Stoa, [110, -95, BED], -1),
    Plot::new(Stoa, [110, 95, BED], 1),
    Plot::new(Silo, [-219, 143, BED], 0),
    Plot::new(Adobe(2), [-219, -143, BED], -1),
    Plot::new(Adobe(0), [166, -145, BED], -1),
    Plot::new(Adobe(1), [166, 145, BED], 1),
    Plot::new(Adobe(2), [94, -145, BED], -1),
    Plot::new(Adobe(3), [94, 145, BED], 1),
    Plot::new(Adobe(4), [20, -145, BED], -1),
    Plot::new(Adobe(5), [20, 145, BED], 1),
    Plot::new(Adobe(6), [-118, -145, BED], -1),
    Plot::new(Adobe(7), [-118, 145, BED], 1),
    Plot::new(Adobe(8), [110, -40, BED], 0),
    Plot::new(Adobe(9), [110, 40, BED], 0),
    Plot::new(Adobe(10), [-99, -59, BED], 2),
    Plot::new(Adobe(11), [-99, 59, BED], 2),
    Plot::new(Temple, [-193, 0, BED], 2),
    Plot::new(Fountain, [33, 0, BED], 0),
];

const LAPIS: u32 = 0x13_78_86;
const MILK: u32 = 0xff_e5_a9;
const CLAY: u32 = 0xc6_68_3b;

pub(super) fn arch(y: i32) -> i32 {
    41 - y * y / 40
}

impl Mason<'_> {
    pub(in crate::props::city) fn terrace(&mut self, h: i32, wall: u32, trim: u32) {
        self.block([-22, -26, h + 2], [22, 26, h + 4], MILK);
        for s in [-1, 1] {
            self.block([-21, s * 25 - 1, h + 5], [21, s * 25 + 1, h + 9], wall);
            self.block([s * 21 - 1, -26, h + 5], [s * 21 + 1, 26, h + 9], wall);
            for y in (-24..=24).step_by(8) {
                self.block([s * 22 - 1, y, h], [s * 22 + 1, y + 1, h + 1], 0x67_32_25);
            }
        }
        // Striped shade stretched over the back half of the roof.
        for x in [2, 17] {
            self.block([x, -16, h + 14], [x, 16, h + 15], 0x63_38_21);
            for y in [-16, 16] {
                self.block([x, y, h + 5], [x, y, h + 17], 0x63_38_21);
            }
        }
        for y in -17i32..=17 {
            let z = h + 15 + y.abs() / 6;
            self.block(
                [1, y, z],
                [18, y, z + 1],
                if y.rem_euclid(9) < 3 { MILK } else { trim },
            );
        }
    }

    pub(in crate::props::city) fn rampart(&mut self, gate: bool) {
        let top = if gate { 47 } else { 26 };
        self.curtain(gate, top);
        if gate {
            self.block([-2, -20, 1], [2, 20, 40], 0x75_39_20);
            self.tag([-2, -20, 1], [2, 20, 40], TIMBER);
            for y in (-20..=20).step_by(5) {
                self.block([-3, y, 1], [3, y, 39], 0xaf_59_28);
            }
            for h in [5, 23, 29] {
                self.block([-3, -20, h], [3, 20, h + 1], 0xec_ad_44);
            }
        }
        let h = if gate { 82 } else { 49 };
        for y in [-35, 35] {
            self.tower(y, h);
        }
    }

    fn curtain(&mut self, gate: bool, top: i32) {
        for y in -63i32..=63 {
            let bottom = if gate && y.abs() < 21 { arch(y) } else { 1 };
            self.block([-4, y, bottom], [4, y, top], 0xe9_a2_62);
            self.block([-5, y, top - 4], [5, y, top - 2], CLAY);
            self.block([-5, y, top], [5, y, top + 1], MILK);
            if y.rem_euclid(12) < 6 {
                self.block([-3, y, top + 2], [3, y, top + 7], 0xf3_bb_7a);
            }
        }
    }

    fn tower(&mut self, y: i32, h: i32) {
        for z in 1..=h {
            let a = 12 - z / 20;
            let rgb = match h - z {
                0..=3 => MILK,
                4..=7 | 13..=15 => LAPIS,
                8..=12 => 0xf2_a9_36,
                _ => 0xdf_8f_57,
            };
            self.block([-a, y - a, z], [a, y + a, z], rgb);
        }
        self.block([-12, y - 12, h], [12, y + 12, h + 3], MILK);
        for v in [-9, 9] {
            for x in [-9, 9] {
                self.block([x - 2, y + v - 2, h + 4], [x + 2, y + v + 2, h + 8], CLAY);
            }
        }
    }

    pub(in crate::props::city) fn silo(&mut self) {
        for x in -21i32..=21 {
            for y in -21i32..=21 {
                let r = ((x * x + y * y) as f32).sqrt();
                if r > 21. {
                    continue;
                }
                if r >= 18. && (x > 0 || y.abs() > 6) {
                    self.block([x, y, 1], [x, y, 26], 0xe7_9d_60);
                }
                if r >= 18. {
                    self.block([x, y, 27], [x, y, 52], 0xf7_b9_74);
                    for h in [37, 49] {
                        self.block([x, y, h], [x, y, h + 2], LAPIS);
                    }
                }
                let h = 53. + (441. - r * r).max(0.).sqrt() * 0.8;
                self.block([x, y, h as i32 - 4], [x, y, h as i32], MILK);
            }
        }
    }
}

fn elevation(x: i32, y: i32) -> i32 {
    let rim = (y.abs() - 224).max(-320 - x).max(x - 896).max(0);
    let wave = (x as f32 * 0.024 + y as f32 * 0.011).sin() * 25. + (y as f32 * 0.06).cos() * 11.;
    let ridge = (rim * 4 / 5).min(48 + wave as i32 + rim / 6);
    let terrace = ((x + 305).abs().max((y + 250).abs()) - 22).max(0);
    let bluff = if y < -223 {
        (141 - terrace * 2).max(0)
    } else {
        0
    };
    BED - ridge.max(bluff).min(155)
}
pub(super) fn ground(p: IVec3) -> bool {
    p.z >= elevation(p.x, p.y) && p.z <= 228
}

fn colour(x: i32, y: i32, z: i32) -> u32 {
    let n = grain(x.div_euclid(6), y.div_euclid(6)) % 16;
    if z != BED {
        return if (z + x / 19).rem_euclid(26) < 4 {
            0xa8_56_3d
        } else {
            0xbf_73_4b + n * 0x02_02_01
        };
    }
    if x < 225 && x > -262 && y.abs() < 185 {
        return street(x, y, n);
    }
    0xe7_b0_72 + n * 0x01_02_02
}

fn street(x: i32, y: i32, n: u32) -> u32 {
    if [22, 24].contains(&y.abs()) || x.abs() == 59 {
        return LAPIS;
    }
    if y.abs() < 26 || x.abs() < 55 || (y.abs() - 83).abs() < 22 || x < -149 {
        return paving(x, y);
    }
    0x85_91_4b + n * 0x02_02_01
}

fn palm(c: &mut Vec<ColumnSpan>, x: i32, y: i32) {
    let h = 52 + (grain(x, y) % 22) as i32;
    for z in 1..=h {
        let u = x + z * z / 520;
        let rgb = if z % 5 == 1 { 0x6a_3a_1e } else { 0x95_58_2f };
        for a in -2..=2 {
            for b in -2..=2 {
                span(c, u + a, y + b, BED - z, BED - z, rgb);
            }
        }
    }
    crown(c, x + h * h / 520, y, h);
}

fn crown(c: &mut Vec<ColumnSpan>, x: i32, y: i32, h: i32) {
    for k in 0..15 {
        let angle = k as f32 * 2.4;
        let (s, t) = angle.sin_cos();
        let size = 22 + k % 4 * 3;
        let rgb = [0x26_72_55, 0x52_90_39, 0x89_ad_3c, 0x22_5f_42][k as usize % 4];
        for i in 0..=size {
            let lift = i * (size - i) / 17 - (i * i) / (35 + (k % 4) * 19);
            let half = 1 + i.min(size - i) / 3;
            for j in -half..=half {
                let a = x + (t * i as f32 - s * j as f32) as i32;
                let b = y + (s * i as f32 + t * j as f32) as i32;
                let z = BED - h - lift + j.abs() / 2;
                // Keep fronds outside every independent masonry registration.
                if SITES.iter().any(|p| p.contains(IVec3::new(a, b, BED))) {
                    continue;
                }
                span(c, a, b, z - 1, z + 1, if j == 0 { 0xb6_c1_44 } else { rgb });
            }
        }
    }
}

pub(super) fn desert() -> Vec<ColumnSpan> {
    let mut c = Vec::with_capacity(2_050_000);
    for x in -456..960 {
        for y in -360..360 {
            let z = elevation(x, y);
            span(&mut c, x, y, z + 1, 228, 0xbc_73_4c);
            span(&mut c, x, y, z, z, colour(x, y, z));
        }
    }
    for sign in [-1, 1] {
        for (x, y) in [
            (-264, 58),
            (-151, 91),
            (-64, 125),
            (-57, 48),
            (48, 42),
            (160, 40),
            (193, 63),
            (201, 147),
            (60, 186),
            (-73, 186),
        ] {
            palm(&mut c, x, y * sign);
        }
    }
    c
}
