//! A smithy in section above a Mediterranean harbour. Positive height
//! points up from the yard. The front wall is the viewing cut.
use super::{
    hall::{BRASS, FLOOR, GOLD, IRON, TEAL, block, drum, paint},
    model::{Forge, Outlet},
    shop,
};
use glam::IVec3;
use roxlap_scene::{Grid, GridTransform, Scene, SpanOp};

pub const STONE: u32 = 0xf2_c9_89;
pub const IVORY: u32 = 0xff_e6_aa;
pub const CLAY: u32 = 0xbb_4b_31;
pub const WOOD: u32 = 0x75_39_20;
pub const OAK: u32 = 0xb4_68_31;
pub const SHADE: u32 = 0x47_23_23;

fn clear(g: &mut Grid, [x, y, h]: [i32; 3], [u, v, k]: [i32; 3]) {
    g.set_rect([x, y, FLOOR - k].into(), [u, v, FLOOR - h].into(), None);
}

pub fn build() -> Scene {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    harbour(g);
    paving(g);
    walls(g);
    roof(g);
    flue(g);
    shop::furnish(g);
    scene
}

fn harbour(g: &mut Grid) {
    block(g, [-425, -495, -29], [425, 218, -26], 0x18_92_b5);
    for i in 0i32..158 {
        let x = (i * 127) % 540 - 270;
        let y = -(i * 83) % 282 - 64;
        block(g, [x, y, -25], [x + 3 + i % 15, y, -25], 0x66_d2_d3);
    }
    for i in -39i32..39 {
        let x = i * 7;
        let y = -290 + (i * 3).rem_euclid(11);
        let h = (8. + 28. * (0.21 * i as f32).cos() + 6. * (0.77 * i as f32).sin()) as i32;
        block(g, [x, y, -25], [x + 6, y + 22, h], 0x71_81_9a);
    }
    for side in [-1, 1] {
        for i in 0..5 {
            let x = side * (55 + i * 24);
            let y = -93 - i * 9;
            column(g, x, y, -26, 56 - i * 2);
            block(
                g,
                [x - 13, y - 5, 56 - i * 2],
                [x + 13, y + 5, 61 - i * 2],
                STONE,
            );
            block(
                g,
                [x - 14, y - 6, 61 - i * 2],
                [x + 14, y + 6, 63 - i * 2],
                CLAY,
            );
        }
        for (x, y, h) in [(69, -18, 62), (78, -33, 71), (96, 9, 47), (86, 26, 34)] {
            cypress(g, side * x, y, h);
        }
    }
}

fn cypress(g: &mut Grid, x: i32, y: i32, h: i32) {
    drum(g, (x, y), 2, 0, h / 2, WOOD);
    for i in 0..11 {
        let r = 1 + (10 - i).min(i + 6) * h / 70;
        let b = 7 + i * (h / 12);
        drum(g, (x, y), r, b, b + h / 12, 0x1a_4b_44);
        drum(
            g,
            (x - 1, y + 1),
            r - 1,
            b + 1,
            b + h / 12,
            if i % 3 == 0 { 0x3e_79_4c } else { 0x36_68_48 },
        );
    }
}

fn paving(g: &mut Grid) {
    g.set_rect_with_colfunc(
        IVec3::new(-139, -48, FLOOR),
        IVec3::new(139, 106, FLOOR + 27),
        SpanOp::Insert,
        |x, y, _| {
            let p = (x * 3 + y * 7).rem_euclid(15);
            let stone =
                if (x + (y.div_euclid(9) % 2) * 7).rem_euclid(15) == 0 || y.rem_euclid(9) == 0 {
                    0x9b_6d_55
                } else {
                    0xdc_b0_76
                };
            paint(stone + p as u32 * 0x01_01_01)
        },
    );
    for (h, (w, a, b, rgb)) in [
        (64, -31, 30, 0x91_51_33),
        (61, -28, 28, STONE),
        (58, -23, 25, IRON),
    ]
    .into_iter()
    .enumerate()
    {
        block(g, [-w, a, 1 + h as i32], [w, b, 1 + h as i32], rgb);
    }
    clear(g, [-57, -21, 3], [57, 24, 3]);
    g.set_rect_with_colfunc(
        IVec3::new(-57, -21, FLOOR - 3),
        IVec3::new(57, 24, FLOOR - 3),
        SpanOp::Insert,
        |x, y, _| {
            let tile = (x.div_euclid(6) * 7 + y.div_euclid(6) * 11).rem_euclid(4) as usize;
            paint(if y >= 20 {
                if (x + y).rem_euclid(6) < 2 {
                    GOLD
                } else {
                    TEAL
                }
            } else {
                [0xa9_6e_4d, 0xc0_84_56, 0xcc_97_65, 0xac_78_52][tile]
            })
        },
    );
    clear(g, [-37, 25, 1], [37, 33, 3]);
    for i in 0..3 {
        block(g, [-37, 25 + i * 3, 0], [37, 27 + i * 3, 3 - i], IVORY);
    }
}

fn column(g: &mut Grid, x: i32, y: i32, base: i32, top: i32) {
    for (h, k, r, c) in [
        (base, base + 3, 5, STONE),
        (base + 4, base + 5, 4, IVORY),
        (base + 6, top - 5, 3, STONE),
        (base + 7, base + 9, 3, CLAY),
        (top - 6, top - 5, 3, BRASS),
        (top - 4, top - 3, 4, IVORY),
        (top - 2, top, 5, STONE),
    ] {
        drum(g, (x, y), r, h, k, c);
    }
    for dx in [-2, 0, 2] {
        block(
            g,
            [x + dx, y + 2, base + 10],
            [x + dx, y + 3, top - 7],
            IVORY,
        );
    }
}

fn walls(g: &mut Grid) {
    block(g, [-60, -25, 4], [60, -22, 51], STONE);
    for (h, k, c) in [
        (4, 14, CLAY),
        (15, 15, GOLD),
        (16, 17, TEAL),
        (42, 43, CLAY),
        (44, 46, TEAL),
        (47, 51, WOOD),
    ] {
        block(g, [-57, -22, h], [57, -21, k], c);
    }
    for side in [-1, 1] {
        let x = side * 59;
        block(g, [x - 2, -25, 4], [x + 2, 20, 51], STONE);
        block(g, [x - 2, -20, 4], [x + 2, 20, 13], CLAY);
        column(g, side * 56, 21, 3, 49);
        column(g, side * 54, -18, 3, 48);
        for y in [-17, -4, 9] {
            block(g, [x - 3, y, 13], [x + 3, y + 1, 48], WOOD);
        }
    }
    for x in [-34, -3, 19, 41] {
        block(g, [x - 1, -21, 4], [x + 1, -19, 47], WOOD);
        block(g, [x - 2, -20, 4], [x + 2, -17, 9], SHADE);
    }
    // A bronze-bound double door under a stone relieving arch.
    for dx in -11i32..=11 {
        let h = 28 + (121 - dx * dx).isqrt();
        block(g, [30 + dx, -21, 27], [30 + dx, -19, h], TEAL);
        block(g, [30 + dx, -20, h], [30 + dx, -18, h + 2], IVORY);
    }
    block(g, [29, -19, 38], [31, -17, 42], GOLD);
    door(g, true);
}

fn door(g: &mut Grid, open: bool) {
    clear(g, [21, -26, 4], [38, -18, 27]);
    if !open {
        for i in 0..9 {
            let x = 21 + i * 2;
            block(
                g,
                [x, -22, 4],
                [x + 1, -20, 27],
                if i % 2 == 0 { WOOD } else { OAK },
            );
        }
        for h in [7, 21] {
            block(g, [21, -19, h], [38, -19, h + 1], IRON);
        }
        for x in [27, 32] {
            block(g, [x, -19, 14], [x + 1, -18, 15], GOLD);
        }
    }
}

fn roof(g: &mut Grid) {
    block(g, [-62, -27, 49], [62, 24, 51], SHADE);
    for y in -28i32..=25 {
        let h = 52 + (27 - y.abs()) / 3;
        let c = [0xc0_49_27, 0xd1_56_2b, 0xb6_3b_24, 0xdc_65_31][((y + 28) / 4 % 4) as usize];
        block(g, [-64, y, 52], [64, y, h], c);
        for x in (-64..=64).step_by(5) {
            block(g, [x, y, h], [x + 1, y, h + 1], 0xf3_89_44);
        }
    }
    block(g, [-65, -1, 61], [65, 1, 63], CLAY);
    for (y, h, c) in [
        (24, 46, WOOD),
        (25, 48, GOLD),
        (25, 49, TEAL),
        (25, 50, TEAL),
        (26, 51, BRASS),
    ] {
        block(g, [-63, y, h], [63, y + 1, h], c);
    }
    for x in (-62..63).step_by(6) {
        block(g, [x, 25, 45], [x + 2, 26, 47], OAK);
        block(g, [x, 27, 49], [x + 2, 27, 50], IVORY);
        block(g, [x, -21, 47], [x + 1, 23, 48], WOOD);
    }
}

fn flue(g: &mut Grid) {
    for h in (53..86).step_by(4) {
        block(
            g,
            [-30, -18, h],
            [-7, -1, h + 3],
            if h % 8 == 1 { 0xbc_63_41 } else { 0x9e_45_33 },
        );
        for x in (-29..-8).step_by(8) {
            let dx = if h % 8 == 1 { 3 } else { 0 };
            block(g, [x + dx, -1, h], [x + dx, -1, h + 3], 0x83_40_31);
        }
    }
    facing(g);
    for (h, c) in [(64, STONE), (67, BRASS), (82, TEAL), (85, IVORY)] {
        block(g, [-32, -20, h], [-5, 1, h + 2], c);
    }
    clear(g, [-27, -15, 47], [-10, -4, 89]);
    for i in 0..5 {
        let c = if i == 0 { BRASS } else { 0x6d_42_35 };
        block(g, [-32 + i, -2 - i, 42 + i], [-5 - i, -1 - i, 42 + i], c);
        for x in [-32 + i, -6 - i] {
            block(g, [x, -18, 42 + i], [x + 1, -2 - i, 42 + i], c);
        }
    }
    block(g, [-32, -2, 41], [-5, 0, 41], IRON);
}

pub fn change(scene: &mut Scene, f: &Forge, port: Outlet) {
    let id = scene.grids().next().unwrap().0;
    let g = scene.grid_mut(id).unwrap();
    match port {
        Outlet::Door => door(g, f.open(port)),
        Outlet::Flue if f.open(port) => clear(g, [-27, -15, 50], [-10, -4, 51]),
        Outlet::Flue => block(g, [-27, -15, 50], [-10, -4, 51], IRON),
        Outlet::Roof => clear(g, [-3, -15, 46], [20, 8, 66]),
        Outlet::Wall => clear(g, [-63, -9, 28], [-56, 8, 45]),
    }
}

fn facing(g: &mut Grid) {
    for row in 0..4 {
        for col in 0..3 {
            let x = -30 + col * 8;
            let h = 68 + row * 4;
            block(
                g,
                [x, 0, h],
                [x + 6, 0, h + 2],
                if (row + col) % 2 == 0 {
                    0xbd_5d_39
                } else {
                    0xd1_75_46
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Outlet::{Door, Flue, Roof, Wall};

    #[test]
    fn opening_each_vent_removes_the_corresponding_solid_section() {
        let mut scene = build();
        let mut f = Forge::default();
        for (port, [x, y, h]) in [
            (Door, [30, -21, 16]),
            (Flue, [-18, -9, 50]),
            (Roof, [8, 0, 55]),
            (Wall, [-59, 0, 35]),
        ] {
            let at = IVec3::new(x, y, FLOOR - h);
            let closed = |s: &Scene| s.grids().next().unwrap().1.voxel_solid(at);
            assert_eq!(closed(&scene), !f.open(port));
            for _ in 0..2 {
                f.change(port);
                change(&mut scene, &f, port);
                assert_eq!(closed(&scene), !f.open(port));
            }
        }
    }
}
