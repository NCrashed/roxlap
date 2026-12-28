//! Face forward along X. The eyes, brow and nose follow the oval of the face.
use super::{BRONZE, CLOTH, GOLD, Kv6, LINEN, carve};
use glam::Vec3;

const INK: u32 = 0x29_19_23;
const HAIR: [u32; 6] = [
    0x51_2e_21, 0x2d_20_25, 0x7d_3a_1d, 0x32_20_15, 0x99_51_26, 0xe6_c4_92,
];

fn oval(p: Vec3, radii: [f32; 3]) -> bool {
    (p / Vec3::from_array(radii)).length_squared() <= 1.
}

fn features(p: Vec3, skin: u32) -> u32 {
    let y = p.y.abs();
    let lid = p.z + 0.13 - 0.38 * (y - 0.94).powi(2);
    let eye = ((y - 0.94) / 0.61).hypot(lid / 0.32);
    if eye < 1. {
        return if y < 1.22 { INK } else { LINEN };
    }
    if (0.44..1.55).contains(&y) && (lid + 0.57 - 0.17 * y).abs() < 0.15 {
        return INK;
    }
    if y < 0.68 && (p.z - 1.44 + 0.38 * y * y).abs() < 0.14 {
        return 0x90_3e_32_u32;
    }
    skin
}

fn hair(p: Vec3, k: usize) -> Option<u32> {
    let colour = HAIR[k];
    let curls = (p.y * 4. + p.x).cos() * 0.14 + (p.x * 4.).sin() * 0.12;
    let edge = p.z + p.x * 0.82 + curls;
    let cap = oval(p + Vec3::new(0.39, 0., 0.56), [2.91, 2.64 + curls, 2.92]);
    if cap && edge < 0.92 {
        return Some(if (edge + 0.32).abs() < 0.19 {
            GOLD
        } else {
            colour
        });
    }
    let bun = oval(p + Vec3::new(3., 0., 1.25), [1.32, 1.48, 1.46]);
    (k % 2 == 1 && bun).then_some(colour)
}

fn helm(p: Vec3, k: usize) -> Option<u32> {
    let r = (p.x + 0.7).hypot(p.z + 1.45);
    if (2.1..5.5).contains(&r) && p.z < -2.7 + p.x * 0.55 && p.y.abs() < 0.69 {
        return Some(if r < 3.2 { GOLD } else { CLOTH[k] });
    }
    if !oval(p + Vec3::new(0.24, 0., 0.42), [3.04, 2.77, 3.28]) {
        return None;
    }
    let rim = p.z + 0.95 - (-p.x).max(0.) * 0.92;
    match rim {
        ..-0.5 => Some(BRONZE),
        ..0.1 => Some(GOLD),
        _ => visor(p),
    }
}

fn visor(p: Vec3) -> Option<u32> {
    match p.y.abs() {
        1.96.. if p.z < 1.9 => Some(BRONZE),
        ..0.24 if p.z < 0.55 => Some(GOLD),
        _ => None,
    }
}

fn profile(p: Vec3, k: usize, skin: u32) -> Option<u32> {
    let cap = if k >= 6 { helm(p, k) } else { hair(p, k) };
    if cap.is_some() {
        return cap;
    }
    let jaw = p.z.max(0.);
    if oval(p - Vec3::new(0.12, 0., 0.), [2.51, 2.31 - jaw * 0.15, 2.99]) {
        return Some(if p.x > 1. { features(p, skin) } else { skin });
    }
    let ear = Vec3::new(p.x, p.y.abs() - 2.21, p.z - 0.24);
    if oval(ear, [0.46, 0.43, 0.76]) {
        return Some(if ear.z > 0.32 { GOLD } else { skin });
    }
    oval(p - Vec3::new(2.48, 0., 0.38), [0.67, 0.38, 0.63]).then_some(skin)
}

pub(super) fn head(k: usize, skin: u32) -> Kv6 {
    let mut m = carve([40, 25, 44], |p| {
        profile(p + Vec3::new(-1., 0., -2.), k, skin)
    });
    m.xpiv += 4.;
    m.zpiv += 8.;
    m
}
