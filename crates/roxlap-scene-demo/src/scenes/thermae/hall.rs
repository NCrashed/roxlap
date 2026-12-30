//! Sunlit baths above the sea. Builders use height above the mosaic pavement.
use glam::IVec3;
use roxlap_scene::{Grid, GridTransform, Scene, SpanOp, VoxColor};

pub use roxlap_scene_demo::pond::FLOOR;
pub const IRON: u32 = 0x20_31_44;
pub const BRASS: u32 = 0xe6_a2_4b;
pub const GOLD: u32 = 0xff_db_82;
pub const TEAL: u32 = 0x13_76_77;
pub const COPPER: u32 = 0xb7_4a_27;
const STONE: u32 = 0xe8_c9_9a;
const SHADE: u32 = 0xa6_66_4a;
const WHITE: u32 = 0xff_eb_bc;

pub fn paint(rgb: u32) -> VoxColor {
    VoxColor(0x8000_0000 | rgb)
}
pub(super) fn block(g: &mut Grid, [x, y, h]: [i32; 3], [a, b, c]: [i32; 3], rgb: u32) {
    g.set_rect(
        IVec3::new(x, y, FLOOR - c),
        IVec3::new(a, b, FLOOR - h),
        Some(paint(rgb)),
    );
}

pub(super) fn drum(g: &mut Grid, (x, y): (i32, i32), r: i32, h: i32, top: i32, rgb: u32) {
    for dy in -r..=r {
        let w = ((r * r - dy * dy) as u32).isqrt() as i32;
        block(g, [x - w, y + dy, h], [x + w, y + dy, top], rgb);
    }
}

fn paving(x: i32, y: i32) -> u32 {
    let edge = (x.abs() - 95).max((y - 10).abs() - 38);
    match edge {
        0 | 3 | 10 => BRASS,
        1..=9 if (x + y).rem_euclid(8) < 3 => TEAL,
        1..=9 => IRON,
        _ if x.rem_euclid(16) == 0 || y.rem_euclid(16) == 0 => 0xb5_82_64_u32,
        _ => [0xe3_bc_8c, 0xec_cb_a3, 0xf6_d8_ad, 0xe6_c5_98]
            [((x >> 4) * 17 + (y >> 4) * 7).rem_euclid(4) as usize],
    }
}

fn column(g: &mut Grid, x: i32, y: i32) {
    block(g, [x - 9, y - 9, 1], [x + 9, y + 9, 8], STONE);
    for (r, lo, hi, rgb) in [
        (9, 9, 10, SHADE),
        (8, 11, 14, WHITE),
        (6, 15, 81, STONE),
        (7, 82, 84, BRASS),
        (8, 85, 87, WHITE),
    ] {
        drum(g, (x, y), r, lo, hi, rgb);
    }
    for dx in [-4, 0, 4] {
        let dy = if dx == 0 { 6 } else { 5 };
        block(g, [x + dx, y + dy, 15], [x + dx, y + dy, 81], WHITE);
    }
    for (w, h, rgb) in [(9, 88, SHADE), (10, 91, WHITE), (9, 94, STONE)] {
        block(g, [x - w, y - w, h], [x + w, y + w, h + 2], rgb);
    }
}

fn arcade(g: &mut Grid) {
    for x in [-200, -120, -40, 40, 120, 200] {
        column(g, x, -61);
    }
    for x in [-160, -80, 0, 80, 160] {
        for dx in -40i32..40 {
            let rise = (32 * 32 - dx * dx).max(0) as u32;
            let h = 97 + rise.isqrt() as i32;
            block(g, [x + dx, -68, h], [x + dx, -54, 141], STONE);
            let tint = if (dx + 40) % 8 == 0 { SHADE } else { WHITE };
            block(g, [x + dx, -53, h], [x + dx, -52, h + 5], tint);
        }
        block(g, [x - 3, -54, 125], [x + 3, -50, 136], BRASS);
    }
    for (h, rgb) in [(137, SHADE), (140, WHITE), (143, COPPER), (146, 0x82_3c_2d)] {
        block(g, [-210, -73, h], [210, -49, h + 2], rgb);
    }
    banners(g);
}

fn banners(g: &mut Grid) {
    for x in [-120, -40, 40, 120] {
        for dx in -8i32..=8 {
            let h = 63 + dx.abs();
            let y = -48 + dx.rem_euclid(3);
            let red = if dx % 4 == 0 { 0x91_2e_31 } else { 0xc4_3e_31 };
            block(
                g,
                [x + dx, y, h],
                [x + dx, y, 105],
                if dx.abs() == 8 { BRASS } else { red },
            );
            block(g, [x + dx, y, h], [x + dx, y, h + 1], GOLD);
            let l = 6 - dx.abs();
            if l >= 0 {
                block(g, [x + dx, y + 1, 85 - l], [x + dx, y + 1, 85 + l], BRASS);
            }
        }
    }
}

fn landscape(g: &mut Grid) {
    block(g, [-375, -500, -44], [375, -91, -41], 0x17_8c_aa);
    for i in 0i32..280 {
        let x = (i * 167) % 690 - 345;
        let y = -96 - (i * 83) % 389;
        block(g, [x, y, -40], [x + i % 19 + 3, y, -40], 0x65_d6_d3);
    }
    for x in (-320i32..320).step_by(8) {
        let h = (36. * (x as f64 / 55.).sin() + 17. * (x as f64 / 23.).cos()) as i32;
        block(g, [x, -326, -42], [x + 7, -300, h.max(-35)], 0x65_76_8b);
    }
    for x in [-98i32, 98, -65, 65] {
        let y = if x.abs() == 98 { 5 } else { -44 };
        drum(g, (x, y), 8, 0, 11, COPPER);
        drum(g, (x, y), 9, 12, 14, BRASS);
        for n in 0i32..13 {
            let radius = 10 - (n - 4).abs();
            let shade = [0x23_58_4a, 0x33_75_59, 0x48_83_5a][n as usize % 3];
            drum(g, (x + n % 2, y), radius, 15 + n * 5, 20 + n * 5, shade);
        }
    }
}

fn cylinder(g: &mut Grid, x: i32, y: i32, tint: u32) {
    for dx in -11i32..=11 {
        let rear = y - ((121 - dx * dx) as u32).isqrt() as i32;
        block(g, [x + dx, rear, 51], [x + dx, rear + 1, 82], tint);
    }
    for dx in [-11, 11] {
        block(g, [x + dx - 1, y, 51], [x + dx + 1, y + 4, 82], BRASS);
        block(g, [x + dx - 1, y - 7, 14], [x + dx + 1, y - 4, 51], IRON);
        for h in [14, 46] {
            block(g, [x + dx - 2, y - 8, h], [x + dx + 2, y - 3, h + 2], BRASS);
        }
        for h in [56, 74] {
            block(g, [x + dx - 2, y - 1, h], [x + dx + 2, y + 5, h + 1], GOLD);
        }
    }
    for (r, h, top, color) in [
        (12, 51, 52, IRON),
        (13, 53, 54, BRASS),
        (12, 80, 82, BRASS),
        (11, 83, 86, tint),
        (8, 87, 88, GOLD),
        (4, 89, 95, COPPER),
    ] {
        drum(g, (x, y), r, h, top, color);
    }
}

fn pedestal(g: &mut Grid) {
    for (w, d, h, top, tint) in [
        (87, 30, 1, 3, SHADE),
        (85, 28, 4, 6, WHITE),
        (83, 26, 7, 10, IRON),
        (82, 25, 11, 12, BRASS),
    ] {
        block(g, [-w, 10 - d, h], [w, 10 + d, top], tint);
    }
    for x in (-78..=78).step_by(6) {
        block(g, [x, 37, 8], [x + 1, 37, 9], BRASS);
    }
}

pub const CYLINDERS: [(i32, i32); 2] = [(-38, 20), (38, 6)];

pub(super) fn engine(g: &mut Grid) {
    // The tubes turn into the regenerator behind the gauge.
    for (x, y) in CYLINDERS {
        let color = if x < 0 { COPPER } else { TEAL };
        cylinder(g, x, y, color);
        block(g, [x - 2, y.min(13), 92], [x + 2, y.max(13), 96], COPPER);
        block(g, [x.min(0), 11, 92], [x.max(0), 15, 96], COPPER);
        block(g, [x - 13, y - 9, 14], [x + 13, y + 1, 16], BRASS);
        block(g, [x - 10, y - 8, 17], [x + 10, y - 2, 18], IRON);
        for (r, lo, hi) in [(7, 19, 20), (5, 21, 23)] {
            drum(g, (x, y - 5), r, lo, hi, color);
        }
    }
    for x in (-22..=22).step_by(3) {
        block(g, [x, 9, 90], [x + 1, 17, 98], BRASS);
    }
    block(g, [-6, -4, 14], [6, 0, 90], IRON);
    block(g, [-2, -3, 39], [2, 16, 43], BRASS);
    block(g, [-3, 0, 78], [3, 15, 81], BRASS);
    vessels(g);
}

fn vessels(g: &mut Grid) {
    for (x, tint) in [(-69i32, COPPER), (69, TEAL)] {
        drum(g, (x, 13), 11, 14, 18, IRON);
        drum(g, (x, 13), 12, 19, 21, BRASS);
        drum(g, (x, 13), 10, 22, 23, tint);
        for dx in [-10, 10] {
            block(g, [x + dx, 11, 24], [x + dx + 1, 15, 39], IRON);
        }
        drum(g, (x, 13), 11, 40, 41, BRASS);
        drum(g, (x, 13), 9, 42, 44, tint);
        drum(g, (x, 13), 3, 45, 71, tint);
        let y: i32 = if x < 0 { 20 } else { 6 };
        let j = x.signum() * 48;
        block(
            g,
            [j - 1, y.min(13) - 1, 69],
            [j + 1, y.max(13) + 1, 73],
            tint,
        );
        for h in (47..71).step_by(6) {
            drum(g, (x, 13), 4, h, h + 1, BRASS);
        }
        block(
            g,
            [x.min(x.signum() * 48), 11, 69],
            [x.max(x.signum() * 48), 15, 73],
            tint,
        );
    }
}

pub(super) fn courtyard() -> Scene {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    g.set_rect_with_colfunc(
        IVec3::new(-211, -90, FLOOR),
        IVec3::new(211, 133, FLOOR + 7),
        SpanOp::Insert,
        |x, y, _| paint(paving(x, y)),
    );
    landscape(g);
    arcade(g);
    scene
}

pub fn build() -> Scene {
    let mut scene = courtyard();
    let id = scene.grids().next().unwrap().0;
    pedestal(scene.grid_mut(id).unwrap());
    scene
}

/// Refit just the volume above the plinth. The arcade and sea stay resident.
pub fn install(scene: &mut Scene, build: fn(&mut Grid)) {
    let id = scene.grids().next().unwrap().0;
    let g = scene.grid_mut(id).unwrap();
    g.set_rect(
        IVec3::new(-87, -20, FLOOR - 120),
        IVec3::new(87, 40, FLOOR - 13),
        None,
    );
    // Covered top voxels lose their surface paint. Restore the whole inlay
    // before stamping the new equipment onto it.
    block(g, [-81, -14, 13], [81, 34, 13], TEAL);
    build(g);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn swapping_machines_restores_the_exposed_mosaic() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        pedestal(scene.grid_mut(id).unwrap());
        install(&mut scene, engine);
        let top = |scene: &Scene| {
            let g = scene.grid(id).unwrap();
            (-81..=81)
                .flat_map(|x| (-14..=34).map(move |y| g.voxel_color(IVec3::new(x, y, FLOOR - 13))))
                .collect::<Vec<_>>()
        };
        let before = top(&scene);
        install(&mut scene, super::super::beam::build);
        install(&mut scene, super::super::works::build);
        install(&mut scene, engine);
        let after = top(&scene);
        let changed = before.iter().zip(after).filter(|(a, b)| **a != *b).count();
        assert_eq!(changed, 0);
    }
}
