//! The garden terraces, processional steps and limestone headland.
use super::plan::PLOTS;
use crate::architecture::paint;
use glam::IVec3;
use roxlap_scene::ColumnSpan;

pub(super) fn grain(x: i32, y: i32) -> u32 {
    let n = (x as u32).wrapping_mul(0x9e37_79b9) ^ (y as u32).wrapping_mul(0x85eb_ca77);
    (n ^ (n >> 15)).wrapping_mul(0xc2b2_ae3d) >> 24
}

// Grade the side streets towards the closest terrace. Every foundation
// (including its fixed bottom course) is level across the whole plot.
fn height(x: i32, y: i32) -> i32 {
    let stair = 70 + (x + 220).clamp(0, 168) / 2;
    if y.abs() <= 25 {
        return stair;
    }
    let mut z = stair;
    let mut best = 50;
    for plot in PLOTS {
        let [lo, hi] = plot.bounds();
        let d = (x - x.clamp(lo.x, hi.x))
            .abs()
            .max((y - y.clamp(lo.y, hi.y)).abs());
        if d < best {
            best = d;
            let ramp = y.abs() - 25;
            let terrace = plot.centre.z + (stair - plot.centre.z).clamp(-d, d);
            z = terrace.clamp(stair - ramp, stair + ramp);
            if d == 0 {
                break;
            }
        }
    }
    z
}

pub(super) fn ground(p: IVec3) -> bool {
    p.z >= height(p.x, p.y) && p.z <= 225
}

fn paving(x: i32, y: i32) -> u32 {
    let joint = x.rem_euclid(10) == 0 || (y + 5 * x.div_euclid(10)).rem_euclid(13) == 0;
    let n = grain(x.div_euclid(10), y.div_euclid(13)) % 13;
    if joint {
        0xc8_ad_85
    } else {
        0xe8_cd_a2 + n * 0x01_01_01
    }
}

fn forum(x: i32, y: i32) -> u32 {
    let r = ((x - 2).pow(2) + y * y) as f64;
    let border = (67 - y.abs()).min(71 - (x - 12).abs());
    let ring = r.sqrt() as i32;
    match (border, ring) {
        (3 | 7, _) | (_, 20 | 31) => 0x99_3c_25,
        (4..=6, _) | (_, 22..=24) => 0x16_67_80,
        (_, 25..=30) if (x + y).rem_euclid(9) < 4 => 0xdb_82_3b,
        _ => paving(x, y),
    }
}

fn surface(x: i32, y: i32) -> u32 {
    let v = y.abs();
    if (-59..=83).contains(&x) && v <= 67 {
        return forum(x, y);
    }
    if x < -59 && v <= 21 {
        return stair(x, y);
    }
    if street(x, y) {
        return paving(x, y);
    }
    let patch = grain(x.div_euclid(6), y.div_euclid(6));
    let n = grain(x, y);
    if n < 3 {
        0xf5_c2_4d
    } else {
        0x51_83_34 + ((patch / 12 + n / 14) * 0x01_01_00)
    }
}

fn span(cols: &mut Vec<ColumnSpan>, x: i32, y: i32, z0: i32, z1: i32, c: u32) {
    cols.push(ColumnSpan {
        x,
        y,
        z0,
        z1,
        color: paint(c),
    });
}

fn cypress(cols: &mut Vec<ColumnSpan>, x: i32, y: i32) {
    let z = height(x, y);
    let h = 37 + (grain(x, y) % 19) as i32;
    span(cols, x, y, z - h + 2, z, 0x6d_48_2b);
    for a in -5i32..=5 {
        for b in -5i32..=5 {
            let d = a * a + b * b;
            if d > 26 {
                continue;
            }
            let n = grain(x + a, y + b);
            let top = h - d - (n % 4) as i32;
            let bottom = 6 + d / 5;
            if top >= bottom {
                span(
                    cols,
                    x + a,
                    y + b,
                    z - top,
                    z - bottom,
                    0x16_52_38 + (n % 26) * 0x01_01_00,
                );
            }
        }
    }
}

fn headland(cols: &mut Vec<ColumnSpan>, x: i32, y: i32) {
    let z = height(x, y);
    let edge = (230 - x).min(212 - y.abs()).min(x + 287);
    let noise = grain(x.div_euclid(5), y.div_euclid(5)) as i32;
    let bank = edge - (noise / 31) - ((x + y) as f64 * 0.069).sin().mul_add(6., 6.) as i32;
    if bank < 0 {
        return;
    }
    let lip = (15 - bank).max(0);
    let top = z + lip * 4;
    let rock = 0xbc_94_72 + (noise as u32 % 32) * 0x01_01_01;
    span(cols, x, y, top + 1, 228, rock);
    span(
        cols,
        x,
        y,
        top,
        top,
        if lip == 0 {
            surface(x, y)
        } else {
            rock + 0x15_15_15
        },
    );
}

pub(super) fn landscape() -> Vec<ColumnSpan> {
    let mut cols = Vec::new();
    for x in -287..=230 {
        for y in -212..=212 {
            headland(&mut cols, x, y);
        }
    }
    for side in [-1, 1] {
        for (x, y) in [
            (-209, 57),
            (-192, 94),
            (-190, 115),
            (-173, 39),
            (-110, 38),
            (-89, 42),
            (-35, 43),
            (68, 47),
            (80, 66),
            (109, 87),
            (182, 63),
            (199, 43),
            (196, 169),
        ] {
            cypress(&mut cols, x, y * side);
        }
    }
    cols
}

fn stair(x: i32, y: i32) -> u32 {
    match y.abs() {
        16 | 21 => 0x9c_46_30,
        17..=20 if x.rem_euclid(8) < 4 => 0xde_9e_4b,
        _ if x.rem_euclid(2) == 0 => 0xf2_da_b0,
        _ => paving(x, y),
    }
}

fn street(x: i32, y: i32) -> bool {
    // Centre line, half width and longitudinal span of each cross street.
    let v = y.abs();
    (v <= 20 && x < 185)
        || (v - 113).abs() < 7
        || (v - 44).abs() < 9 && x < 0
        || [
            (-146, 10, -212, 212),
            (78, 8, 26, 212),
            (108, 9, 51, 212),
            (108, 9, -212, -51),
            (-73, 7, -212, -1),
        ]
        .iter()
        .any(|&(mid, w, start, end)| (x - mid).abs() <= w && (start..=end).contains(&y))
}
