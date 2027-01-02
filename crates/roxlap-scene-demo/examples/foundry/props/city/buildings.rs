//! Limewash, ridged terracotta, painted timber and carved limestone.
use super::{
    CERAMIC, GLASS, TIMBER,
    plan::{Design, Mason},
};
use crate::architecture::sun_ray;

const IVORY: u32 = 0xff_ed_c4;
const STONE: u32 = 0xd7_b8_8c;
const GOLD: u32 = 0xf6_b3_3d;
const BLUE: u32 = 0x1b_67_90;
const RED: u32 = 0xb4_3e_2d;
const WOOD: u32 = 0x72_3e_2a;

fn mosaic(u: i32, v: i32, trim: u32) -> u32 {
    let edge = (18 - u.abs()).min(22 - v.abs());
    let diamond = u.abs() + v.abs();
    match (edge, diamond) {
        (_, 0..=2) => GOLD,
        (_, 3 | 8) | (2, _) => trim,
        (_, 4..=7) if sun_ray(u, v, 0) => RED,
        (3, _) => IVORY,
        _ => super::coast::paving(u + 4, v + 3),
    }
}

impl Mason<'_> {
    pub fn build(&mut self) {
        match self.plot.design {
            Design::House(i) => self.house(i, false),
            Design::Adobe(i) => self.house(i, true),
            Design::Rampart(gate) => self.rampart(gate),
            Design::Silo => self.silo(),
            Design::Temple => self.temple(49, 44, 55),
            Design::Shrine => self.temple(36, 31, 42),
            Design::Stoa => self.stoa(),
            Design::Fountain => self.fountain(),
            Design::Dam => self.dam(),
            Design::Conduit => self.conduit(),
            Design::Cistern => self.cistern(),
            Design::Arena => self.amphitheatre(),
        }
    }

    fn timber(&mut self, a: [i32; 3], b: [i32; 3], rgb: u32) {
        self.block(a, b, rgb);
        self.tag(a, b, TIMBER);
    }

    fn roof(&mut self, length: i32, width: i32, base: i32, tone: u32) {
        for y in -width..=width {
            let z = base + (width - y.abs()) / 3;
            let col = tone
                + match y.rem_euclid(3) {
                    0 => 0x1d_13_0a,
                    1 => 0x08_04_04,
                    _ => 0,
                };
            self.block([-length, y, z], [length, y, z + 1], col);
            // One material span per step, including the narrower ridge.
            if (width - y.abs()) % 3 == 0 {
                let edge = y.signum() * (y.abs() - 2).max(0);
                self.tag([-length, y, z], [length, edge, z + 1], CERAMIC);
            }
            for x in (-length..=length).step_by(5) {
                self.dot([x, y, z + 1], tone);
            }
        }
        let top = base + width / 3;
        self.tag(
            [-length - 1, -1, top + 1],
            [length + 1, 1, top + 3],
            CERAMIC,
        );
        self.block(
            [-length - 1, -1, top + 1],
            [length + 1, 1, top + 3],
            0xde_6d_3c,
        );
    }

    fn house(&mut self, i: u8, flat: bool) {
        let wall = [0xf1_d6_a5, 0xff_eb_b9, 0xe9_aa_72, 0xf4_dd_bd, 0xec_a7_74][usize::from(i) % 5];
        let trim = [BLUE, 0x21_78_6e, RED, 0x43_84_9a][usize::from(i) % 4];
        let tall = matches!(i, 2 | 5 | 6 | 8 | 9);
        let height = if tall { 62 } else { 35 };
        for side in [-1, 1] {
            self.facade(side, height, wall, trim);
            let y = side * 24;
            self.block([-19, y - 1, 1], [19, y + 1, height], wall);
            for z in [4, height - 2] {
                self.block([-21, y - 2, z], [21, y + 2, z + 1], trim);
            }
        }
        if tall {
            self.timber([-21, -24, 31], [21, 24, 32], WOOD);
            self.block([-25, -22, 31], [-21, 22, 32], STONE);
            for y in (-22..=22).step_by(4) {
                self.timber([-25, y, 33], [-25, y, 39], WOOD);
            }
            self.timber([-25, -22, 39], [-25, 22, 40], WOOD);
        }
        self.timber([-22, -26, height], [22, 26, height + 1], WOOD);
        if flat {
            self.terrace(height, wall, trim);
        } else {
            for x in [-20, 20] {
                for y in -23i32..=23 {
                    self.block(
                        [x, y, height + 2],
                        [x, y, height + 2 + (28 - y.abs()) / 3],
                        wall,
                    );
                }
            }
            let roof = [0xb4_48_2b, 0xcd_58_30, 0x9d_3b_25][usize::from(i) % 3];
            self.roof(23, 28, height + 2, roof);
        }
        self.awning(trim);
        self.flask();
        self.interior(trim, i);
    }

    fn interior(&mut self, trim: u32, i: u8) {
        // Lay the mosaic flush with the terrace, including both thresholds.
        for u in -21i32..=21 {
            for v in -22i32..=22 {
                self.dot([u, v, 0], mosaic(u, v, trim));
            }
        }
        self.furniture(trim, i);
    }

    fn furniture(&mut self, trim: u32, i: u8) {
        // Keep the entire door-to-door passage clear. Each piece stands
        // on its own legs and participates in the house's support model.
        for (y, half, top) in [(15, 11, 11), (-15, 14, 6)] {
            for x in [1 - half, half - 2] {
                for v in [y - 4, y + 3] {
                    self.timber([x, v, 1], [x + 1, v + 1, top - 1], WOOD);
                }
            }
            self.timber([-half, y - 5, top - 1], [half, y + 5, top], 0x96_53_30);
        }
        self.block([-14, -20, 7], [14, -10, 8], IVORY);
        self.block([-13, -20, 9], [-9, -10, 10], 0xff_dc_ab);
        self.block([1, -21, 7], [13, -9, 9], trim);
        for x in [3, 10] {
            self.block([x, -21, 9], [x + 1, -9, 9], GOLD);
        }
        let x = if i.is_multiple_of(2) { -5 } else { 5 };
        self.pitcher(x, 15, trim);
        self.tag([-x - 3, 13, 12], [-x + 3, 17, 12], CERAMIC);
        self.block([-x - 3, 13, 12], [-x + 3, 17, 12], IVORY);
        for (u, v, color) in [(-1, 0, RED), (1, 1, GOLD), (1, -1, 0x87_98_38)] {
            self.dot([u - x, 15 + v, 13], color);
        }
    }

    fn pitcher(&mut self, x: i32, y: i32, trim: u32) {
        self.tag([x - 3, y - 3, 12], [x + 3, y + 3, 18], CERAMIC);
        for (h, r) in [
            (12, 1),
            (13, 2),
            (14, 3),
            (15, 3),
            (16, 2),
            (17, 1),
            (18, 2),
        ] {
            for u in -r..=r {
                for v in -r..=r {
                    let d = u * u + v * v;
                    if d <= r * r + 1 && (h != 18 || d > 1) {
                        let c = if h == 15 || h == 18 {
                            trim
                        } else {
                            0xd5_65_32_u32
                        };
                        self.dot([x + u, y + v, h], c);
                    }
                }
            }
        }
    }

    fn flask(&mut self) {
        // Sea-green glass with a narrow neck and a glint on the street side.
        // Leave the wooden mullion and the opposite window clear.
        self.tag([-23, 17, 12], [-21, 19, 19], GLASS);
        self.block([-23, 17, 12], [-21, 19, 15], 0x28_96_91);
        self.block([-22, 18, 16], [-22, 18, 18], 0x58_c6_b9);
        self.block([-22, 17, 19], [-22, 19, 19], 0x99_e6_cf);
        self.block([-23, 17, 13], [-23, 17, 15], 0xa8_fa_e4);
        self.dot([-23, 18, 15], 0xe9_ff_f3);
    }

    fn awning(&mut self, trim: u32) {
        // A pair of timber uprights supports the striped shop awning.
        for y in [-12, 12] {
            self.timber([-25, y, 1], [-25, y, 30], WOOD);
        }
        for y in -13i32..=13 {
            let c = if (y + 13) / 4 % 2 == 0 { trim } else { IVORY };
            self.block([-25, y, 31], [-21, y, 32], c);
            self.block([-26, y, 30], [-24, y, 31], c);
        }
    }

    fn facade(&mut self, sign: i32, height: i32, wall: u32, trim: u32) {
        let x = 20 * sign;
        for y in -24i32..=24 {
            for (lo, hi) in [
                (1, 10),
                (11, 24),
                (25, 30),
                (31, 40),
                (41, 54),
                (55, height),
            ] {
                let door = y.abs() <= 7 && hi <= 30;
                let window = (13..=19).contains(&y.abs()) && matches!(lo, 11 | 41);
                if lo <= height && !door && !window {
                    self.block([x - 1, y, lo], [x + 1, y, hi.min(height)], wall);
                }
            }
        }
        self.trim_openings(x, sign, height, trim);
    }

    fn trim_openings(&mut self, x: i32, sign: i32, height: i32, trim: u32) {
        let edge = x + 2 * sign;
        for y in [-8, 8] {
            self.timber([edge, y, 1], [edge, y, 31], WOOD);
        }
        self.timber([edge, -9, 31], [edge, 9, 32], WOOD);
        for z in [10, 40] {
            if z >= height {
                continue;
            }
            for y in [-16, 16] {
                self.block([edge, y - 5, z], [edge, y + 5, z + 1], STONE);
                for dy in [-5, -4, 4, 5] {
                    self.block([edge, y + dy, z + 1], [edge, y + dy, z + 14], trim);
                }
                self.timber([x, y, z], [x, y, z + 15], WOOD);
            }
        }
    }

    fn column(&mut self, x: i32, y: i32, base: i32, height: i32) {
        self.block([x - 4, y - 4, base], [x + 4, y + 4, base + 2], STONE);
        let top = base + height;
        for a in -3i32..=3 {
            let r = if a.abs() == 3 { 2 } else { 3 };
            let c = if a % 2 == 0 { IVORY } else { 0xee_d6_aa };
            self.block([x + a, y - r, base + 3], [x + a, y + r, top - 4], c);
        }
        self.block([x - 4, y - 4, top - 3], [x + 4, y + 4, top - 2], GOLD);
        self.block([x - 5, y - 5, top - 1], [x + 5, y + 5, top], IVORY);
    }

    fn temple(&mut self, l: i32, w: i32, h: i32) {
        // Six shallow risers, then an open peristyle and painted inner hall.
        for z in 1..=super::plan::TEMPLE_STEPS {
            let edge = z - 1;
            self.block(
                [-l + edge, -w + edge, z],
                [l - edge, w - edge, z],
                if z % 2 == 0 { IVORY } else { STONE },
            );
        }
        let a = l - 10;
        let b = w - 10;
        let bays = if w > 35 { 5 } else { 3 };
        for side in [-1, 1] {
            for j in 0..=bays {
                let offset = 2 * b * j / bays - b;
                let v = offset.signum() * offset.abs().max(11);
                self.column(side * a, v, 7, h);
            }
            for j in 1..=bays {
                self.column(2 * a * j / (bays + 1) - a, side * b, 7, h);
            }
            let y = side * (b - 10);
            self.block([-a + 16, y - 1, 7], [a - 10, y + 1, h + 7], 0xea_c2_8b);
            self.block([-a + 14, y - 2, 7], [-a + 16, y + 2, h + 6], RED);
        }
        let top = h + 8;
        self.block([a - 11, 10 - b, 7], [a - 9, b - 10, top], BLUE);
        self.sun_disk(a - 11, h / 2 + 8);
        self.block([a - 19, -7, 7], [a - 12, 7, 10], STONE);
        self.block([a - 18, -5, 11], [a - 13, 5, 16], RED);
        self.block([a - 19, -6, 17], [a - 12, 6, 18], GOLD);
        self.block([-a - 5, -b - 5, top], [a + 5, b + 5, top + 2], IVORY);
        self.block([-a - 4, -b - 4, top + 3], [a + 4, b + 4, top + 5], BLUE);
        for y in (-b - 4..=b + 4).step_by(5) {
            self.block([-a - 5, y, top + 3], [-a - 4, y + 1, top + 5], GOLD);
        }
        self.block([-a - 6, -b - 6, top + 6], [a + 6, b + 6, top + 7], IVORY);
        for side in [-1, 1] {
            self.pediment(side * (a + 5), b + 7, top + 8);
        }
        self.roof(a + 7, b + 7, top + 8, 0xc3_53_31);
    }

    fn sun_disk(&mut self, wall: i32, height: i32) {
        for y in -9i32..=9 {
            for z in -9i32..=9 {
                let r = y * y + z * z;
                if r <= 23 || (sun_ray(y, z, 0) && r <= 81) || (73..=84).contains(&r) {
                    self.dot([wall, y, height + z], if r < 11 { IVORY } else { GOLD });
                }
            }
        }
    }

    fn pediment(&mut self, x: i32, w: i32, h: i32) {
        for y in -w..=w {
            let z = h + (w - y.abs()) / 3;
            self.block([x, y, h], [x, y, z], RED);
            let face = x + x.signum();
            self.block([face, y, z], [face, y, z + 1], IVORY);
            let r = 4 - y.abs();
            if r >= 0 {
                self.block([face, y, h + 4 - r], [face, y, h + 4 + r], GOLD);
            }
        }
        self.block([x, -1, h + w / 3], [x, 1, h + w / 3 + 5], GOLD);
    }

    fn stoa(&mut self) {
        self.block([-14, -64, 1], [14, 64, 2], STONE);
        self.block([10, -60, 3], [12, 60, 37], 0xeb_c2_91);
        for y in (-55..=55).step_by(22) {
            self.column(-9, y, 3, 33);
            self.block([9, y - 1, 4], [9, y + 1, 34], RED);
        }
        for y in [-44i32, -22, 22, 44] {
            self.market(y, if y.abs() == 22 { BLUE } else { RED });
        }
        self.block([-14, -62, 37], [14, 62, 40], IVORY);
        self.block([-15, -63, 41], [15, 63, 42], RED);
        for x in -16i32..=16 {
            let z = 43 + (16 - x.abs()) / 3;
            self.tag([x, -64, z], [x, 64, z + 1], CERAMIC);
            self.block(
                [x, -64, z],
                [x, 64, z + 1],
                if x % 3 == 0 { 0xe0_78_40 } else { 0xb6_4c_2e },
            );
        }
    }

    fn market(&mut self, y: i32, dye: u32) {
        // Leave the central bay open as a through passage.
        self.timber([-9, y - 7, 3], [-4, y + 7, 11], WOOD);
        self.block([-10, y - 8, 12], [-3, y + 8, 13], STONE);
        for (i, c) in [0xcf_38_20, 0xff_ac_20, 0x69_93_2c].into_iter().enumerate() {
            let at = y + 5 * (i as i32 - 1);
            self.timber([-9, at - 2, 14], [-4, at + 2, 14], 0x96_58_37);
            self.block([-8, at - 1, 15], [-5, at + 1, 15], c);
            self.dot([-7, at, 16], c);
        }
        for v in -9..=9 {
            let c = if (v + 9) / 3 % 2 == 0 { IVORY } else { dye };
            self.block([-16, y + v, 30], [-11, y + v, 31], c);
            self.block([-13, y + v, 31], [-9, y + v, 32], c);
        }
    }

    fn fountain(&mut self) {
        for x in -16i32..=16 {
            for y in -16i32..=16 {
                let d = x * x + y * y;
                if d <= 256 {
                    let (h, c) = if d >= 190 {
                        (6, IVORY)
                    } else {
                        (4, 0x22_b3_ca)
                    };
                    self.block([x, y, 1], [x, y, h], c);
                }
            }
        }
        for (r, lo, hi, col) in [
            (6, 5, 7, STONE),
            (4, 8, 11, IVORY),
            (2, 12, 22, BLUE),
            (3, 23, 25, GOLD),
        ] {
            self.block([-r, -r, lo], [r, r, hi], col);
        }
    }
}

#[test]
fn temple_sun_has_single_cell_rays_and_a_gold_rim() {
    let plot = super::plan::PLOTS[0];
    let mut cols = Vec::new();
    Mason {
        plot,
        cols: &mut cols,
        materials: None,
    }
    .sun_disk(0, 20);
    let at = |y, z| {
        let p = plot.at(0, y, 20 + z);
        cols.iter()
            .find(|c| (c.x, c.y, c.z0) == (p.x, p.y, p.z))
            .map(|c| c.color)
    };
    assert_eq!(at(0, 0), Some(crate::architecture::paint(IVORY)));
    assert_eq!(at(6, -6), Some(crate::architecture::paint(GOLD)));
    assert_eq!(at(1, 7), None);
    assert_eq!(at(7, 7), None);
    assert_eq!(at(8, 0), Some(crate::architecture::paint(GOLD)));
    assert_eq!(at(8, 4), Some(crate::architecture::paint(GOLD)));
}
