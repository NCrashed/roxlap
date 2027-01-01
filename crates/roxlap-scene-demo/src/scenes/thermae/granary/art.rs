//! Surface reconstruction uses the solver's actual masks for the boards
//! and the cart. Only the falling grains animate their dappled colour.
use super::{
    super::{
        hall::{BRASS, GOLD, IRON, TEAL, paint},
        parts::model,
    },
    bin::*,
    yard::*,
};
use roxlap_fluids::granular::{Bulk, FULL};
use roxlap_render::Kv6;

fn kernel(bulk: Bulk, x: u32, y: u32, z: u32) -> u32 {
    let hash = ((x * 9437) ^ (y * 2347) ^ z.wrapping_mul(7919)).wrapping_mul(0x9e37_79b9) >> 29;
    let shades = match bulk {
        Bulk::Wheat => [
            0xd7_82_21, 0xff_ca_3b, 0xff_e6_8c, 0xed_aa_29, 0xff_c4_46, 0xff_d1_5d, 0xf5_b3_33,
            0xea_9c_28,
        ],
        Bulk::Sand => [
            0xd0_5a_30, 0xed_84_48, 0xfb_b5_75, 0xe3_75_3b, 0xe9_80_44, 0xf1_91_50, 0xf1_91_50,
            0xf1_91_50,
        ],
    };
    shades[hash as usize]
}

const W: usize = (2 * HALF + 1) as usize;
const D: usize = (END - BACK + 1) as usize;
const H: usize = (-TOP) as usize;

pub fn contents(b: &Bin) -> Kv6 {
    let mut q = vec![0; W * D * H];
    for ([x, y, z], amount) in b.bed.occupied() {
        q[((x + HALF) as usize * D + (y - BACK) as usize) * H + (z - TOP) as usize] = amount;
    }
    Kv6::from_fn(2 * W as u32, 2 * D as u32, 2 * H as u32, |x, y, z| {
        let i = (x as usize / 2 * D + y as usize / 2) * H + z as usize / 2;
        let fill = q[i];
        if fill == 0 {
            return None;
        }
        let sub = (x % 2) * 2 + y % 2 + 4 * (1 - z % 2);
        let visible = ((8 * fill + FULL / 2) / FULL).max(1);
        let falling = (40..66).contains(&z)
            && (q[i + 1] < FULL || (x.abs_diff(W as u32) <= 5 && y.abs_diff(19) <= 3));
        let phase = if falling {
            z.wrapping_sub(b.tick.wrapping_mul(2))
        } else {
            z
        };
        (sub < visible).then(|| paint(kernel(b.bulk, x, y, phase)))
    })
}

fn planks(x: i32, h: i32, colour: u32) -> u32 {
    let u = x.abs();
    if u >= 16 || (h + 20) % 19 == 0 {
        return if u == 17 && h % 5 == 1 { GOLD } else { colour };
    }
    grain(x, h)
}
fn grain(x: i32, h: i32) -> u32 {
    let u = x.abs();
    if u == 14 || h == 2 {
        return BEAM;
    }
    if h < 0 && (u - (h + 10).abs()).abs() < 2 {
        return BRASS;
    }
    match (h + 20) % 5 {
        0 => 0x6d_34_25,
        1 => 0xe3_9b_56,
        _ if (x * 7 + h * 11).rem_euclid(23) < 3 => 0xbc_6b_36,
        _ => 0xcd_7d_42,
    }
}

pub fn facade(b: &Bin) -> Kv6 {
    let colour = if b.bulk == Bulk::Wheat { TEAL } else { RED };
    model([38, 2, 40], |x, _, h| {
        let p = [(x + 1).div_euclid(2), FRONT, (-60 - h).div_euclid(2)];
        if b.bed.sample(p).is_some() {
            return None;
        }
        if (4..16).contains(&h) && x.abs() < 13 && x.abs() % 7 != 0 {
            return None;
        }
        Some(planks(x, h, colour))
    })
}

pub fn tray(tip: i32) -> Kv6 {
    let mask = wagon(tip);
    model([34, 26, 38], |x, y, h| {
        let [u, v, w] = [
            (x + 1).div_euclid(2),
            (y + 1).div_euclid(2),
            (-19 - h).div_euclid(2),
        ];
        if !mask.contains(&[u, v, w]) {
            return None;
        }
        let layer = deck(v, tip) - w;
        Some(match layer {
            0 => BEAM,
            3 => GOLD,
            _ if x.abs() % 8 < 2 => JADE,
            _ => 0xb3_55_2f,
        })
    })
}

pub fn wheel() -> Kv6 {
    model([3, 13, 13], |x, y, h| {
        let rr = y * y + h * h;
        match rr {
            0..=4 => Some(GOLD),
            26..=39 => Some(if x == 0 { IRON } else { BEAM }),
            5..=25 if x == 0 && (y * h == 0 || y.abs() == h.abs()) => Some(BRASS),
            _ => None,
        }
    })
}

pub fn dial() -> Kv6 {
    model([21, 3, 21], |x, y, h| {
        let r = x * x + h * h;
        match r {
            37..=63 if h >= 0 && (6. * (x as f32).atan2(h as f32)).sin().abs() < 0.45 => Some(IRON),
            0..=63 => Some(IVORY),
            64..=83 => Some(if y == 1 { BRASS } else { BEAM }),
            84..=106 => Some(JADE),
            _ => None,
        }
    })
}
