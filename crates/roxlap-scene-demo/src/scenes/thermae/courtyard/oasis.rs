use super::{
    super::hall::{FLOOR, block, drum, paint},
    house::*,
    plot::*,
};
use glam::IVec3;
use roxlap_scene::{ColumnSpan, Grid, GridId, GridTransform, Scene, SpanOp};

fn palm(g: &mut Grid, x: i32, y: i32, seed: i32) {
    let h = 76 + seed.rem_euclid(21);
    for k in (0..h).step_by(4) {
        let w = if k < h / 4 { 3 } else { 2 };
        let bark = if k % 8 == 0 { 0x87_45_24 } else { 0x9f_5a_2d };
        block(g, [x - w, y - w, k + 1], [x + w, y + w, k + 4], bark);
    }
    let mut leaves = Vec::new();
    for i in 0..21 {
        let theta = (i as f32) * 2.39996 + seed as f32;
        let (s, c) = theta.sin_cos();
        let length = 42 - i;
        let green = [0x17_65_4c, 0x24_82_57, 0x53_9e_52, 0xa0_c6_59][i as usize / 6];
        for t in 0..length {
            let u = t as f32 / length as f32;
            let rise = (u * (48. + i as f32) - u * u * (67. - i as f32)) as i32;
            let w = (3.8 * (u * std::f32::consts::PI).sin()).round() as i32;
            for k in -w..=w {
                let z = FLOOR - h - rise + k.abs();
                leaves.push(ColumnSpan {
                    x: x + (c * t as f32 + s * k as f32).round() as i32,
                    y: y + (s * t as f32 - c * k as f32).round() as i32,
                    z0: z - 1,
                    z1: z + 1,
                    color: paint(if k == 0 { 0x69_98_41 } else { green }),
                });
            }
        }
    }
    g.set_columns(&leaves);
    for k in [-4, 4] {
        drum(g, (x + k, y + 3), 3, h - 9, h, 0xbb_56_1f);
    }
}

fn district(g: &mut Grid, x: i32, y: i32, h: i32, k: i32) {
    let wall = [0xca_66_41, 0xe4_92_56, 0xef_b0_72, 0xf6_c9_8d][k.rem_euclid(4) as usize];
    block(g, [x - 29, y - 24, 1], [x + 29, y + 24, h], wall);
    for level in [h - 6, h] {
        block(
            g,
            [x - 30, y - 25, level],
            [x + 30, y + 25, level + 1],
            WHITE,
        );
    }
    for dx in [-19, -5, 9, 21] {
        block(
            g,
            [x + dx - 3, y + 25, h - 24],
            [x + dx + 3, y + 25, h - 13],
            NAVY,
        );
        block(
            g,
            [x + dx - 4, y + 25, h - 25],
            [x + dx + 4, y + 26, h - 24],
            RED,
        );
    }
    if k % 3 == 0 {
        for z in 0..=17 {
            let r = ((324 - z * z) as u32).isqrt() as i32;
            drum(
                g,
                (x, y),
                r,
                h + z,
                h + z,
                if k % 2 == 0 { BLUE } else { WHITE },
            );
        }
        drum(g, (x, y), 1, h + 17, h + 22, GOLD);
    }
}
fn outskirts(g: &mut Grid) {
    for k in -6..=6 {
        let y = -310 + (k * 77i32).rem_euclid(57);
        district(g, k * 64, y, 51 + (k * 23).rem_euclid(77), k);
        if k % 2 == 0 {
            palm(g, k * 60 + 17, y + 44, k * 7);
        }
    }
    for (x, y, h) in [
        (-209, -97, 83),
        (217, -112, 96),
        (-242, 20, 45),
        (220, 107, 67),
        (-264, 176, 77),
    ] {
        district(g, x, y, h, x);
    }
}

fn passage(g: &mut Grid, x: i32, y: i32) {
    for dx in [-39, 39] {
        for (r, lo, hi, c) in [
            (7, 1, 6, RED),
            (6, 7, 9, WHITE),
            (4, 10, 49, 0xeb_b0_76),
            (6, 50, 53, WHITE),
        ] {
            block(g, [x + dx - r, y - r, lo], [x + dx + r, y + r, hi], c);
        }
    }
    for dx in -45i32..=45 {
        let rise = ((34 * 34 - dx * dx).max(0) as u32).isqrt() as i32;
        let h = 51 + rise;
        block(g, [x + dx, y - 4, h], [x + dx, y + 4, 93], 0xda_85_47);
        block(
            g,
            [x + dx, y + 5, h],
            [x + dx, y + 5, h + 5],
            if dx.rem_euclid(8) < 4 { RED } else { WHITE },
        );
    }
    for (h, c) in [(94, BLUE), (96, GOLD), (98, WHITE)] {
        block(g, [x - 47, y - 6, h], [x + 47, y + 6, h + 1], c);
    }
}

fn horizon(g: &mut Grid) {
    let mut relief = Vec::new();
    for x in (-480..480).step_by(3) {
        let t = x as f32;
        let h = (116. + 36. * (t * 0.022).sin() + 38. * (t * 0.013).cos() + 10. * (t * 0.09).sin())
            as i32;
        for u in 0..3 {
            for y in -422..-403 {
                relief.push(ColumnSpan {
                    x: x + u,
                    y,
                    z0: FLOOR - h + (y + 422) * 2,
                    z1: FLOOR,
                    color: paint(0xab_6c_62),
                });
            }
        }
    }
    g.set_columns(&relief);
}

pub fn build(plan: Shell) -> (Scene, GridId) {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    block(g, [-480, -449, -10], [479, 441, -1], 0x00ea_ab64);
    g.set_rect_with_colfunc(
        IVec3::new(-168, -144, FLOOR),
        IVec3::new(167, 223, FLOOR + 1),
        SpanOp::Insert,
        |x, y, _| paint(paving(x, y)),
    );
    horizon(g);
    outskirts(g);
    passage(g, -110, -181);
    passage(g, 97, -181);
    for (y, rise) in stairs() {
        let h = rise * PITCH;
        block(g, [56, 4 * y, 1], [83, 4 * y + 3, h - 1], 0xca_75_43);
        block(g, [56, 4 * y, h], [83, 4 * y + 3, h], WHITE);
    }
    stamp(g, plan);
    for (x, y) in PALMS {
        palm(g, x * 4 + 2, y * 4 + 2, x + 2 * y);
    }
    for (x, y) in [
        (-164, -140),
        (142, -110),
        (180, 140),
        (-211, 111),
        (-110, -239),
    ] {
        palm(g, x, y, x);
    }
    (scene, id)
}
