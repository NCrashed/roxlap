//! Limewash, a glazed arch and a sun mosaic. The structural courses are
//! stamped from the same footprint and cuts as the sand boundary.
use super::{
    super::hall::{FLOOR, block, paint},
    plot::*,
};
use glam::IVec3;
use roxlap_scene::{Grid, SpanOp};

pub const WHITE: u32 = 0xff_e8_bb;
pub const RED: u32 = 0xac_42_26;
pub const BLUE: u32 = 0x16_74_82;
pub const NAVY: u32 = 0x17_39_55;
pub const GOLD: u32 = 0xff_be_55;
const CLAY: u32 = 0xd4_70_3b;

fn door(x: i32, h: i32) -> u32 {
    let u = x.abs();
    if (u - 5).pow(2) + (h - 19).pow(2) < 6 {
        return GOLD;
    }
    if u == 0 || u == 17 || h == 2 {
        return NAVY;
    }
    if [6, 25, 32].contains(&h) {
        return if u % 6 == 2 { GOLD } else { NAVY };
    }
    [0x12_5a_6c, BLUE, 0x24_93_93, BLUE][u as usize % 4]
}
fn arch(x: i32, h: i32) -> u32 {
    let u = x.abs();
    let r = u * u + (h - 32).max(0).pow(2);
    if r < 21 * 21 {
        return NAVY;
    }
    if r < 26 * 26 {
        let angle = (h - 32).max(0) as f32;
        let part = if h <= 32 {
            h / 4
        } else {
            (angle.atan2(u as f32) * 15.) as i32
        };
        return if part % 2 == 0 { RED } else { WHITE };
    }
    GOLD
}
fn shutter(x: i32, h: i32) -> u32 {
    match (x.abs(), h) {
        (8, _) | (_, 0 | 19) => WHITE,
        (7, _) | (_, 1 | 18) => RED,
        (0, _) | (_, 3 | 15) => NAVY,
        _ if h % 3 == 0 => 0x35_a6_a4,
        _ => BLUE,
    }
}
fn plaster(x: i32, h: i32) -> u32 {
    match h {
        0..=4 => 0x99_4a_30,
        5 | 13 | 53 | 58 => GOLD,
        6..=12 => CLAY,
        54..=57 => {
            if (x - h).rem_euclid(5) < 2 {
                BLUE
            } else {
                WHITE
            }
        }
        59.. => RED,
        _ => [0xff_d8_98, 0xff_dc_a1, 0xfb_d3_90, 0xff_d8_98]
            [(x.div_euclid(9) + h / 6).rem_euclid(4) as usize],
    }
}

fn facade(x: i32, h: i32) -> u32 {
    let cell = x.div_euclid(PITCH);
    let u = x - (CENTRE * PITCH + 2);
    if (cell - CENTRE).abs() <= 4 && h <= PITCH * opening(cell) {
        return door(u, h);
    }
    if u * u + (h - 32).max(0).pow(2) <= 27 * 27 {
        return arch(u, h);
    }
    for centre in [-57, 32] {
        if (x - centre).abs() <= 8 && (25..=44).contains(&h) {
            return shutter(x - centre, h - 25);
        }
    }
    plaster(x, h)
}

pub fn stamp(g: &mut Grid, plan: Shell) {
    let face = (FRONT + 1) * PITCH - 1;
    g.set_rect_with_colfunc(
        IVec3::new(LEFT * PITCH, BACK * PITCH, FLOOR - ROOF * PITCH),
        IVec3::new((RIGHT + 1) * PITCH - 1, face, FLOOR - 1),
        SpanOp::Insert,
        |x, y, z| {
            paint(if y == face {
                facade(x, FLOOR - z)
            } else {
                plaster(x + y, FLOOR - z)
            })
        },
    );
    g.set_rect_with_colfunc(
        IVec3::new(
            (LEFT + 1) * PITCH,
            (BACK + 1) * PITCH,
            FLOOR - (ROOF - 1) * PITCH,
        ),
        IVec3::new(RIGHT * PITCH - 1, FRONT * PITCH - 1, FLOOR - 1),
        SpanOp::Carve,
        |x, y, z| {
            paint(if z >= FLOOR {
                paving(x, y)
            } else if y == FRONT * PITCH {
                facade(x, FLOOR - z)
            } else {
                plaster(x + y, FLOOR - z)
            })
        },
    );
    let mut holes = Vec::new();
    for [x, y, z] in house().filter(|&p| plan.missing(p)) {
        for u in 0..PITCH {
            for v in 0..PITCH {
                for w in 0..PITCH {
                    holes.push(IVec3::new(
                        x * PITCH + u,
                        y * PITCH + v,
                        FLOOR + z * PITCH + w,
                    ));
                }
            }
        }
    }
    g.carve_cells_with_colfunc(&holes, |p| {
        paint(if p.z >= FLOOR {
            paving(p.x, p.y)
        } else {
            WHITE
        })
    });
    trim(g);
}

fn trim(g: &mut Grid) {
    for (h, w, c) in [(52, 1, RED), (53, 2, GOLD), (58, 2, BLUE), (60, 3, WHITE)] {
        block(g, [-76 - w, -28, h], [55 + w, -24 + w, h], c);
        block(g, [-76 - w, -116 - w, h], [55 + w, -113, h], c);
    }
    for x in [-74, 53] {
        for y in [-114, -26] {
            block(g, [x - 2, y - 2, 60], [x + 2, y + 2, 67], CLAY);
            block(g, [x - 3, y - 3, 67], [x + 3, y + 3, 68], WHITE);
        }
    }
    for x in (-72..52).step_by(8) {
        block(g, [x, -24, 49], [x + 2, -20, 51], 0x64_33_23);
    }
    for x in [-57, 32] {
        block(g, [x - 10, -24, 45], [x + 10, -20, 46], WHITE);
    }
}

fn rosette(dx: i32, dy: i32) -> u32 {
    let x = dx.abs();
    let y = dy.abs();
    let ray = (x.max(y) * 5).min((x + y) * 7 / 2);
    let r = x * x + y * y;
    match r {
        0..=24 => GOLD,
        25..=47 => RED,
        48..=550 if ray <= 67 => WHITE,
        48..=550 if ray <= 77 => GOLD,
        48..=550 => BLUE,
        551..=658 => NAVY,
        659..=804 => [CLAY, GOLD][((x + y) % 6 / 3) as usize],
        _ => WHITE,
    }
}
pub fn paving(x: i32, y: i32) -> u32 {
    let dx = x + 14;
    let dy = if y < -24 { y + 72 } else { y - 21 };
    let rim = dx.abs().max(dy.abs());
    match rim {
        0..=28 => rosette(dx, dy),
        29 | 35 => NAVY,
        30..=34 => {
            if (dx + dy).rem_euclid(7) < 3 {
                BLUE
            } else {
                WHITE
            }
        }
        _ if x.rem_euclid(12) == 0 || y.rem_euclid(12) == 0 => 0xbe_80_57,
        _ => [0xe9_b9_82, 0xed_c3_8b, 0xf5_cd_97, 0xe4_b3_7c]
            [(x.div_euclid(12) + y.div_euclid(12) * 7).rem_euclid(4) as usize],
    }
}
