//! Low port, twin upland watercourses and the headwall of the gorge.
use super::{
    super::{
        coast::{grain, paving, span},
        plan::{
            Design::{Cistern, Conduit, Dam, Fountain, House, Temple},
            Mason, Plot,
        },
    },
    BED,
};
use glam::IVec3;
use roxlap_scene::ColumnSpan;

pub(super) const SITES: [Plot; 23] = [
    Plot::new(Dam, [229, 0, BED], 0),
    Plot::new(Dam, [229, 128, BED], 0),
    Plot::new(Dam, [229, -128, BED], 0),
    Plot::new(Cistern, [-17, -88, BED], 0),
    Plot::new(Cistern, [-17, 88, BED], 0),
    Plot::new(Conduit, [60, -88, BED], 0),
    Plot::new(Conduit, [164, -88, BED], 0),
    Plot::new(Conduit, [60, 88, BED], 0),
    Plot::new(Conduit, [164, 88, BED], 0),
    Plot::new(House(0), [166, -145, BED], -1),
    Plot::new(House(1), [166, 145, BED], 1),
    Plot::new(House(2), [94, -145, BED], -1),
    Plot::new(House(3), [94, 145, BED], 1),
    Plot::new(House(4), [20, -145, BED], -1),
    Plot::new(House(5), [20, 145, BED], 1),
    Plot::new(House(6), [-118, -145, BED], -1),
    Plot::new(House(7), [-118, 145, BED], 1),
    Plot::new(House(8), [110, -40, BED], 0),
    Plot::new(House(9), [110, 40, BED], 0),
    Plot::new(House(10), [-99, -59, BED], 2),
    Plot::new(House(11), [-99, 59, BED], 2),
    Plot::new(Temple, [-193, 0, BED], 2),
    Plot::new(Fountain, [33, 0, BED], 0),
];
const CREAM: u32 = 0xff_e8_b6;
const GOLD: u32 = 0xff_b4_34;
const BLUE: u32 = 0x16_70_88;
const RED: u32 = 0xbf_47_28;

fn peak(x: i32, y: i32) -> i32 {
    let a = f64::from(x);
    let b = f64::from(y);
    let variation = (a * 0.037 + b * 0.031).sin() * 12. + (a * 0.019 - b * 0.07).cos() * 8.;
    let ridge = (y.abs() - 191).max((x - 479) * 2).clamp(0, 90);
    let rim = if x >= 219 {
        127 + (variation as i32 / 2).max(-6)
    } else {
        (x - 140).clamp(0, 79) * 128 / 79
    };
    let knoll = (ridge * 2 + variation as i32).clamp(0, 145);
    BED - knoll.max(rim)
}

pub(super) fn height(x: i32, y: i32) -> i32 {
    if y.abs() < 192 && x < 480 {
        return BED + (-288 - x).clamp(0, 38);
    }
    let mountain = peak(x, y);
    let shore = ((x + 435).min(580 - x).min(361 - y.abs()) * 3).clamp(0, 210);
    // Flat viewing terrace on the seaward end of the south ridge.
    let terrace = (x + 301).abs().max((y + 209).abs());
    let rise = 47 + (terrace - 22).max(0) * 2;
    let rise = if y <= -192 { rise } else { BED };
    mountain.min(rise).max(212 - shore)
}

pub(super) fn ground(p: IVec3) -> bool {
    p.z >= height(p.x, p.y) && p.z <= 228
}

fn colour(x: i32, y: i32, z: i32) -> u32 {
    if z > 200 {
        return 0xf6_da_98;
    }
    let n = grain(x.div_euclid(5), y.div_euclid(5)) % 17;
    if z == BED {
        return plaza(x, y, n);
    }
    if z < 60 + (n as i32) || (z + x.div_euclid(21) + (n / 3) as i32).rem_euclid(37) < 7 {
        0x64_93_4d + n * 0x02_02_01
    } else {
        0xc8_96_67 + n * 0x02_02_02
    }
}

fn plaza(x: i32, y: i32, n: u32) -> u32 {
    if x > 235 {
        return 0x58_92_88;
    }
    if [22, 24].contains(&y.abs()) || (x + 17).abs() == 30 {
        return 0x30_8b_98;
    }
    if y.abs() <= 25 || (x + 17).abs() < 32 || x < -149 || (y.abs() - 88).abs() < 20 {
        return paving(x, y);
    }
    0x8c_b9_60 + n * 0x01_02_01
}

pub(super) fn shore() -> Vec<ColumnSpan> {
    let mut c = Vec::new();
    for x in -435..=580 {
        for y in -361..=361 {
            let z = height(x, y);
            if z >= 212 {
                continue;
            }
            let n = grain(x.div_euclid(8), y.div_euclid(8)) % 24;
            span(&mut c, x, y, z + 1, 228, 0xae_79_53 + n * 0x01_01_01);
            span(&mut c, x, y, z, z, colour(x, y, z));
        }
    }
    for y in [-192, -64, 64, 192] {
        for x in 224..236 {
            span(&mut c, x, y, 43, BED, CREAM);
        }
    }
    for i in 0..35 {
        cypress(
            &mut c,
            492 + (grain(1, i) % 26) as i32,
            grain(i, 2) as i32 * 2 - 240,
        );
    }
    for i in 0..165 {
        let x = grain(i, 67) as i32 * 3 - 276;
        let y = (217 + grain(46, i) as i32 % 87) * if i % 2 == 0 { 1 } else { -1 };
        cypress(&mut c, x, y);
    }
    c
}

fn cypress(c: &mut Vec<ColumnSpan>, x: i32, y: i32) {
    let h = height(x, y);
    let n = grain(x, y) % 15;
    span(c, x, y, h - 36, h, 0x6a_40_26);
    for a in -5..=5 {
        for b in -5..=5 {
            let d = a * a + b * b;
            if d < 25 {
                let tint = grain(x + a, y + b) % 24;
                span(
                    c,
                    x + a,
                    y + b,
                    h - 45 - n as i32 + d,
                    h - 7 - d / 3,
                    0x19_5e_42 + tint * 0x01_02_01,
                );
            }
        }
    }
}

impl Mason<'_> {
    pub(in crate::props::city) fn dam(&mut self) {
        for y in -63i32..=63 {
            for h in (1..=128).step_by(8) {
                let n = grain((y + h % 16).div_euclid(18), h) % 21;
                self.block([-5, y, h], [6, y, h + 7], 0xc1_93_69 + n * 0x01_02_02);
            }
            if (y + 15).rem_euclid(32) < 6 {
                self.block([-10, y, 1], [-6, y, 131], CREAM);
                self.block([-10, y, 92], [-6, y, 96], GOLD);
            }
        }
        for (h, col) in [
            (7, CREAM),
            (98, BLUE),
            (102, GOLD),
            (123, BLUE),
            (127, CREAM),
            (131, GOLD),
        ] {
            self.block([-8, -63, h], [7, 63, h + 2], col);
        }
        if self.plot.centre.y != 0 {
            let y = -40 * self.plot.centre.y.signum();
            self.block([-10, y - 8, 97], [-6, y + 8, 98], BLUE);

            for edge in [y - 8, y + 6] {
                self.block([-10, edge, 99], [-6, edge + 1, 109], CREAM);
            }
        }
        for y in (-60..=60).step_by(12) {
            self.block([-8, y - 2, 134], [-5, y + 2, 138], CREAM);
            self.block([-9, y - 3, 139], [-4, y + 3, 140], RED);
        }
        self.sun_disc();
    }

    fn sun_disc(&mut self) {
        for a in -21..=21 {
            for b in -21..=21 {
                let d = a * a + b * b;
                if d <= 441 {
                    let col = match d {
                        0..=64 | 360..=441 => GOLD,
                        _ if crate::architecture::sun_ray(a, b, 0) => CREAM,
                        _ => BLUE,
                    };
                    self.block([-10, a, 67 + b], [-6, a, 67 + b], col);
                }
            }
        }
    }

    pub(in crate::props::city) fn conduit(&mut self) {
        for x in -51i32..=51 {
            // Each span is solved independently. Its end piers must carry
            // the offset crown even when the neighbouring span is gone.
            let d = if x.abs() >= 44 {
                21
            } else {
                ((x + 51) % 51 - 25).abs()
            };
            let stone = 0xd6_ac_7e + (grain(x.div_euclid(4), 17) % 19) * 0x01_01_01;
            for h in [0, 48] {
                let spring = if d >= 21 {
                    0
                } else {
                    18 + ((441 - d * d) as f64).sqrt() as i32
                };
                self.block([x, -5, h + spring], [x, 5, h + 48], stone);
                self.block([x, -6, h + 46], [x, 6, h + 48], CREAM);
                if d >= 20 {
                    self.block([x, -6, h + 22], [x, 6, h + 25], GOLD);
                }
                if d < 21 {
                    self.block([x, -6, h + spring], [x, 6, h + spring + 2], CREAM);
                }
            }
        }
        let [a, b] = self.plot.channel_span();
        self.block([a, -8, 97], [b, 8, 98], BLUE);
        for y in [-7, 6] {
            self.block([a, y, 99], [b, y + 1, 107], CREAM);
            self.block([a, y, 108], [b, y + 1, 109], RED);
        }
    }

    pub(in crate::props::city) fn cistern(&mut self) {
        for x in [-15, 15] {
            for y in [-15, 15] {
                self.block([x - 5, y - 5, 1], [x + 5, y + 5, 7], CREAM);
                self.block([x - 3, y - 3, 8], [x + 3, y + 3, 80], 0xe8_c7_92);
                for h in [10, 40, 75] {
                    self.block([x - 4, y - 4, h], [x + 4, y + 4, h + 3], BLUE);
                }
                self.block([x - 5, y - 5, 80], [x + 5, y + 5, 84], GOLD);
            }
        }
        for h in [42, 82] {
            self.block([-20, -20, h], [20, 20, h + 2], CREAM);
        }
        self.tank();
    }

    fn tank(&mut self) {
        self.block([-23, -23, 85], [23, 23, 88], BLUE);
        for y in -23..=23 {
            let col = if y % 8 == 0 { GOLD } else { CREAM };
            for x in [-23, 21] {
                self.block([x, y, 89], [x + 2, y, 109], col);
            }
        }
        for y in [-23, 21] {
            self.block([-20, y, 89], [20, y + 2, 109], CREAM);
        }
        for y in [-23, 23] {
            self.block([-24, y - 1, 107], [24, y + 1, 110], RED);
        }
        for x in [-23, 23] {
            self.block([x - 1, -21, 107], [x + 1, 21, 110], RED);
        }
    }
}
