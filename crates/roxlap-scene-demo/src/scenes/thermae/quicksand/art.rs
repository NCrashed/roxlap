//! A spring court with a water stair and two hoisting posts.
use super::{
    super::{
        desert::*,
        hall::{FLOOR, block, drum, paint},
    },
    pit::profile,
};
use glam::IVec3;
use roxlap_scene::{Grid, GridTransform, Scene, SpanOp};

const CEDAR: u32 = 0x75_39_21;
const CLAY: u32 = 0xdd_85_49;

fn sand(x: i32, y: i32, wet: f32) -> u32 {
    let n = (x * 41 + y * 73 + x * y * 3).rem_euclid(43);
    let u = x as f32;
    let v = y as f32;
    let r = (u * 0.68).hypot(v + 3.0);
    let wave = (r * 1.25 + (u * 0.23 + v * 0.08).sin() * 2.2 + (v * 0.48).cos()).sin();
    let t = (wet + (38. - r) * 0.004 + (n as f32 - 21.) * 0.003).clamp(0., 1.);
    let grain = match n {
        0 => 24.,
        1..=3 => -13.,
        _ if wave > 0.83 => 10.,
        _ => 0.,
    };
    let channel = |a: f32, b: f32| ((a + (b - a) * t) + grain).clamp(0., 255.) as u32;
    channel(248., 170.) << 16 | channel(181., 98.) << 8 | channel(92., 55.)
}

fn beach(g: &mut Grid) {
    g.set_rect_with_colfunc(
        IVec3::new(-80, -60, FLOOR),
        IVec3::new(79, 59, FLOOR),
        SpanOp::Insert,
        |x, y, _| paint(sand(x, y, profile(x as f32 + 0.5, y as f32 + 0.5).0)),
    );
}

fn pylon(g: &mut Grid) {
    for h in 1..=83 {
        let w = 43 - h / 8;
        block(g, [-w, -126, h], [w, -108, h], CLAY);
    }
    for (h, c) in [
        (12, RED),
        (15, WHITE),
        (73, RED),
        (77, BLUE),
        (81, GOLD),
        (84, WHITE),
    ] {
        block(g, [-40, -128, h], [40, -106, h + 2], c);
    }
    block(g, [-26, -108, 16], [26, -106, 72], NAVY);
    mosaic(g);
    for dx in [-31, 31] {
        block(g, [dx - 3, -110, 1], [dx + 3, -103, 72], WHITE);
        for h in [7, 11, 62, 68] {
            block(g, [dx - 4, -111, h], [dx + 4, -102, h + 2], BLUE);
        }
    }
    block(g, [-12, -108, 20], [12, -99, 25], GOLD);
    for j in -9..=9 {
        let c = if j % 4 == 0 { 0x96_f5_e7 } else { 0x27_bd_ce };
        block(g, [j, -101, 1], [j, -98, 24], c);
    }
}

fn mosaic(g: &mut Grid) {
    // Inlaid solar disc and stepped rays above the spring.
    for u in -24i32..=24 {
        for h in 18..=71 {
            let v = h - 49;
            let r = u * u + v * v;
            let ray = ((u as f32).atan2(v as f32) * 12.).cos();
            let c = match r {
                0..=96 => GOLD,
                97..=130 => RED,
                131..=166 => WHITE,
                167..=400 if ray > 0. => GOLD,
                _ if u.abs() > 22 => BLUE,
                _ => continue,
            };
            block(g, [u, -105, h], [u, -105, h], c);
        }
    }
}

fn pools(g: &mut Grid) {
    block(g, [-102, -104, 1], [102, -67, 1], 0x12_9e_bc);
    for s in [-1, 1] {
        let x = s * 94;
        block(g, [x - 12, -94, 1], [x + 12, 68, 1], 0x18_bf_ca);
        for a in [x - 13, x + 13] {
            block(g, [a - 1, -94, 1], [a + 1, 68, 3], WHITE);
            for k in (-92..66).step_by(9) {
                block(g, [a - 1, k, 4], [a + 1, k + 3, 4], BLUE);
            }
        }
        for y in (-83i32..56).step_by(13) {
            let u = x + (y * 23).rem_euclid(10) - 6;
            block(g, [u, y, 2], [u + 6, y, 2], 0x76_e3_dc);
        }
    }
    for y in [-66, 60] {
        block(g, [-80, y, 1], [79, y + 5, 3], WHITE);
        for x in (-78..78).step_by(8) {
            block(g, [x, y + 1, 4], [x + 3, y + 4, 4], BLUE);
        }
    }
}

fn hoist(g: &mut Grid) {
    for x in [-48, -24] {
        block(g, [x - 1, -4, 1], [x + 1, 1, 39], CEDAR);
        for h in [2, 31, 37] {
            block(g, [x - 2, -5, h], [x + 2, 2, h + 1], GOLD);
        }
    }
    block(g, [-53, -3, 34], [-19, 0, 36], CEDAR);
    block(g, [-39, -4, 31], [-33, 1, 39], NAVY);
    for x in [-39, -34] {
        block(g, [x, -5, 31], [x + 1, 2, 39], GOLD);
    }
    for x in [-51, 15, 54] {
        for i in 0..10 {
            block(
                g,
                [x, 7, 2 * i + 1],
                [x + 1, 8, 2 * i + 2],
                if i % 2 == 0 { RED } else { WHITE },
            );
        }
    }
}

fn urn(g: &mut Grid, x: i32, y: i32) {
    for (lo, hi, r, c) in [
        (1, 3, 4, RED),
        (4, 9, 6, CLAY),
        (10, 11, 6, WHITE),
        (12, 14, 4, RED),
        (15, 16, 3, CLAY),
        (17, 18, 4, BLUE),
    ] {
        drum(g, (x, y), r, lo, hi, c);
    }
    drum(g, (x, y), 2, 19, 19, NAVY);
}

pub fn build() -> Scene {
    court(beach, hoist)
}

pub(super) fn court(surface: fn(&mut Grid), gear: fn(&mut Grid)) -> Scene {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    surface(g);
    block(g, [-480, -449, -9], [479, 441, 0], 0xf1_ac_5b);
    horizon(g);
    outskirts(g);
    for side in [-1, 1] {
        passage(g, side * 89, -118);
        for (u, y) in [(72, -85), (122, -42), (151, -74), (126, 43), (174, 17)] {
            palm(g, side * u, y, u * side + y);
        }
        for y in [-53, -45, 15, 28, 47] {
            urn(g, side * 118, y);
        }
        for i in 0i32..9 {
            let x = side * (60 + ((i * 17) % 19));
            let y = if i < 5 {
                -52 + i * 3
            } else {
                43 + (i * 11) % 12
            };
            for j in -2..=2 {
                let h = 2 + (j * 13 + i * 5).rem_euclid(8);
                block(
                    g,
                    [x + j, y, 1],
                    [x + j, y, h],
                    if j % 2 == 0 { 0x73_9c_45 } else { 0x36_7b_46 },
                );
            }
        }
    }
    pools(g);
    pylon(g);
    gear(g);
    scene
}

#[test]
fn the_wet_lens_is_visible_before_the_spring_opens() {
    use glam::DVec3;
    let scene = build();
    let surface = |x: i32| {
        let start = DVec3::new(x as f64 + 0.5, 0.5, (FLOOR - 8) as f64);
        scene.raycast(start, DVec3::Z, 12.).unwrap().color
    };
    assert_eq!(surface(0), Some(paint(sand(0, 0, 1.))));
    assert_eq!(surface(77), Some(paint(sand(77, 0, 0.))));
}
