//! Each editable dam block occupies the same six-voxel cube as one fluid cell.
use super::{
    basin::{self, BACK, BAYS, Basin, CREST, DAM, EDGE, FRONT, TOP},
    hall::{BRASS, COPPER, FLOOR, GOLD, IRON, TEAL, block, drum, paint},
};
use glam::IVec3;
use roxlap_scene::{Grid, GridTransform, Scene, SpanOp};

pub const SIZE: i32 = 6;
const SAND: u32 = 0xdb_a8_78;
const LIGHT: u32 = 0xff_df_aa;
const RED: u32 = 0xb8_39_2b;
const MOSS: u32 = 0x78_91_4b;

pub fn build() -> Scene {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    horizon(g);
    banks(g);
    for (x, y) in basin::columns() {
        terrace(g, x, y);
    }
    wall(g);
    super::store::build(g);
    sanctuary(g);
    for side in [-1, 1] {
        let axle = side * 78;
        block(g, [axle - 14, 15, 40], [axle + 14, 17, 42], IRON);
        for x in [side * 70, side * 76] {
            block(g, [x - 1, 13, 24], [x + 1, 19, 44], COPPER);
            block(g, [x - 2, 12, 44], [x + 2, 20, 45], BRASS);
        }
    }
    scene
}

fn terrace(g: &mut Grid, x: i32, y: i32) {
    let ground = basin::bed(x, y);
    let top = match ground {
        _ if y == DAM => CREST,
        TOP if x.abs() < 6 => 11,
        TOP => 14 - y,
        h => h,
    } * SIZE;
    let tint =
        [0xa2_7b_65, 0xaf_81_60, 0x95_6c_59, 0xb4_8e_71][(x * 13 + y * 23).rem_euclid(4) as usize];
    let cap = if ground == TOP && y != DAM {
        MOSS
    } else {
        tint
    };
    let (u, v) = (x * SIZE - 3, y * SIZE - 3);
    block(g, [u, v, -17], [u + 5, v + 5, top - 2], tint);
    block(g, [u, v, top - 1], [u + 5, v + 5, top], cap);
}

pub fn wall(g: &mut Grid) {
    for x in -EDGE..=EDGE {
        let h = basin::bed(x, DAM) * SIZE;
        let (u, v) = (x * SIZE, DAM * SIZE);
        g.set_rect_with_colfunc(
            IVec3::new(u - 3, v - 3, FLOOR - h),
            IVec3::new(u + 2, v + 2, FLOOR - CREST * SIZE - 1),
            SpanOp::Insert,
            |x, _, z| paint(facade(x, FLOOR - z)),
        );
    }
    for x in [-84, -27, 27, 84] {
        tower(g, x);
    }
}

fn facade(x: i32, h: i32) -> u32 {
    let dx = (x + 27).rem_euclid(54) - 27;
    let rise = h - 99;
    let radius = dx * dx + rise * rise;
    if (96..=144).contains(&radius) || (dx.abs() + rise.abs() <= 8) {
        return GOLD;
    }
    if dx.abs() <= 13 && rise.abs() <= 18 {
        return if dx.abs() >= 12 || rise.abs() >= 17 {
            BRASS
        } else {
            TEAL
        };
    }
    masonry(x, h)
}

fn masonry(x: i32, h: i32) -> u32 {
    if h >= 123 || h == 78 {
        return LIGHT;
    }
    if h % 6 == 0 || (x + 5 * (h / 6)).rem_euclid(12) == 0 {
        return 0xae_71_58;
    }
    [0xe8_b4_80, 0xf5_c8_98, 0xcf_95_68][(x.div_euclid(12) + h / 6).rem_euclid(3) as usize]
}

fn tower(g: &mut Grid, x: i32) {
    let y = DAM * SIZE;
    for (w, lo, hi, c) in [
        (5, 67, 126, LIGHT),
        (6, 127, 129, BRASS),
        (5, 130, 131, RED),
        (3, 132, 135, LIGHT),
        (1, 136, 140, GOLD),
    ] {
        block(g, [x - w, y - 3, lo], [x + w - 1, y + 4, hi], c);
    }
    block(g, [x - 2, y + 5, 78], [x + 1, y + 5, 124], COPPER);
    for h in [80, 111, 121] {
        block(g, [x - 4, y + 5, h], [x + 3, y + 5, h + 2], GOLD);
    }
}

pub fn panel(x: i32) -> bool {
    BAYS.iter().any(|c| (x - c).abs() <= 3)
}

pub fn cut(g: &mut Grid, water: &mut Basin, x: i32, h: i32) -> usize {
    if !panel(x) {
        return 0;
    }
    let bottom = h.clamp(CREST, TOP);
    let (u, v) = (x * SIZE, DAM * SIZE);
    if bottom >= water.bottom(x, DAM) {
        return 0;
    }
    g.set_rect(
        IVec3::new(u - 3, v - 3, FLOOR - TOP * SIZE),
        IVec3::new(u + 2, v + 2, FLOOR - bottom * SIZE - 1),
        None,
    );
    water.expose(x, |level| {
        g.voxel_solid(IVec3::new(u, v, FLOOR - level * SIZE - 3))
    })
}

fn horizon(g: &mut Grid) {
    block(g, [-352, -325, -28], [352, 245, -25], 0x21_9e_af);
    for i in 0i32..120 {
        let x = (i * 173) % 560 - 280;
        let y = -155 - i * 83 % 150;
        let top = 35 + (i * 43) % 83;
        for (r, lo, hi, c) in [
            (29, -24, top - 16, 0x63_75_81),
            (24, top - 15, top, 0x55_7c_70),
            (19, top + 1, top + 8, 0x64_92_65),
        ] {
            block(g, [x - r, y - r, lo], [x + r, y + r, hi], c);
        }
    }
    for x in (-5..=5).map(|i| i * 48) {
        for dx in -24i32..24 {
            let rise = (19 * 19 - dx * dx).max(0).isqrt();
            let h = if dx.abs() >= 19 { -24 } else { 125 + rise };
            block(g, [x + dx, -156, h], [x + dx, -147, 157], SAND);
            block(
                g,
                [x + dx, -146, 125 + rise],
                [x + dx, -145, 128 + rise],
                LIGHT,
            );
        }
    }
    block(g, [-264, -158, 158], [263, -145, 161], LIGHT);
    block(g, [-264, -158, 162], [263, -145, 164], COPPER);
}

fn hillside(g: &mut Grid, side: i32) {
    for y in -11i32..=8 {
        let u = y * 10;
        let top = match u {
            ..=-51 => 128,
            -50..=-21 => 91,
            -20..=19 => 67,
            _ => 46,
        };
        for i in 0..6 {
            let x = side * (97 + 20 * i);
            let more = if i == 0 {
                0
            } else {
                (i * 17 + y * 23).rem_euclid(17) + i * 4
            };
            let h = top + more;
            block(g, [x - 10, u, -24], [x + 9, u + 9, h - 4], 0xa6_71_56);
            block(
                g,
                [x - 10, u, h - 3],
                [x + 9, u + 9, h],
                if i == 0 { SAND } else { MOSS },
            );
        }
    }
}

fn banks(g: &mut Grid) {
    let end = FRONT * SIZE + 3;
    let start = BACK * SIZE - 3;
    block(g, [-160, start - 10, -24], [160, start - 1, 128], SAND);
    block(g, [-160, start - 10, 129], [160, start - 1, 131], LIGHT);
    for side in [-1, 1] {
        hillside(g, side);
        for (x, y, h) in [
            (103, -80, 128),
            (104, -36, 91),
            (96, 9, 67),
            (96, 58, 46),
            (126, 41, 70),
            (155, -80, 156),
        ] {
            cypress(g, side * x, y, h);
        }
        villa(g, side * 132, -8, 96);
        villa(g, side * 156, -67, 147);
        for x in [24, 72, 120] {
            banner(g, side * x, -143, 157);
        }
        villa(g, if side > 0 { 159 } else { -179 }, 62, 81);
    }
    block(g, [-88, end, -24], [88, end + 7, 49], SAND);
    for h in [40, 49] {
        block(g, [-90, end - 1, h], [90, end + 8, h + 2], LIGHT);
    }
    for x in (-84..=84).step_by(14) {
        block(g, [x - 2, end + 8, -21], [x + 2, end + 10, 47], LIGHT);
    }
}

fn cypress(g: &mut Grid, x: i32, y: i32, base: i32) {
    drum(g, (x, y), 2, base - 4, base + 13, 0x0059_3732);
    for i in 0i32..10 {
        let w = 8 - (i - 3).abs();
        drum(
            g,
            (x + i % 2, y),
            w,
            base + 8 + i * 4,
            base + 11 + i * 4,
            [0x19_57_49, 0x22_66_4a, 0x37_7c_4d][i as usize % 3],
        );
    }
}

fn banner(g: &mut Grid, x: i32, y: i32, h: i32) {
    block(g, [x - 7, y - 2, h], [x + 7, y, h + 1], GOLD);
    for dx in -5i32..=5 {
        let low = h - 25 + dx.abs();
        block(
            g,
            [x + dx, y, low],
            [x + dx, y, h - 1],
            if dx.abs() == 5 { GOLD } else { RED },
        );
        block(g, [x + dx, y + 1, low], [x + dx, y + 1, low + 1], BRASS);
        let w = 4 - dx.abs();
        if w >= 0 {
            block(
                g,
                [x + dx, y + 1, h - 12 - w],
                [x + dx, y + 1, h - 12 + w],
                GOLD,
            );
        }
    }
}

fn villa(g: &mut Grid, x: i32, y: i32, h: i32) {
    block(g, [x - 16, y - 12, 0], [x + 16, y + 12, h + 22], LIGHT);
    for i in [-10, 0, 10] {
        block(
            g,
            [x + i - 2, y + 13, h + 7],
            [x + i + 2, y + 13, h + 16],
            TEAL,
        );
    }
    for side in [-1, 1] {
        let u = x + side * 17;
        for dy in [-7, 5] {
            block(g, [u, y + dy, h + 7], [u, y + dy + 4, h + 16], TEAL);
            block(g, [u, y + dy - 1, h + 5], [u, y + dy + 5, h + 6], BRASS);
        }
    }
    block(g, [x - 17, y - 13, h + 21], [x + 17, y + 14, h + 22], SAND);
    for i in 0..12 {
        let w = 15 - i;
        block(
            g,
            [x - 19, y - w, h + 23 + i],
            [x + 19, y + w, h + 23 + i],
            if i % 3 == 0 { RED } else { COPPER },
        );
    }
}

fn sanctuary(g: &mut Grid) {
    for (r, h, c) in [(15, 66, LIGHT), (13, 69, BRASS), (12, 72, LIGHT)] {
        drum(g, (0, 0), r, h, h + 2, c);
    }
    for (x, y) in [(-9, 0), (9, 0), (-5, 8), (5, 8), (-5, -8), (5, -8)] {
        drum(g, (x, y), 2, 75, 92, LIGHT);
        drum(g, (x, y), 3, 93, 94, BRASS);
    }
    for (r, h, c) in [
        (14, 95, LIGHT),
        (15, 98, RED),
        (12, 101, COPPER),
        (9, 104, RED),
        (6, 107, COPPER),
        (3, 110, GOLD),
    ] {
        drum(g, (0, 0), r, h, h + 2, c);
    }
    for x in -2i32..=2 {
        let y = if x.abs() == 2 { 21 } else { 27 };
        let u = x * 6;
        for i in -2..=2 {
            let h = 60 - ((u + i * 5).rem_euclid(17));
            block(
                g,
                [u + i, y, h],
                [u + i, y, 66],
                if i % 2 == 0 { 0x35_70_44 } else { MOSS },
            );
        }
    }
    drum(g, (0, 0), 3, 75, 79, IRON);
    drum(g, (0, 0), 2, 80, 88, GOLD);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn masonry_and_fluid_open_at_the_same_elevation_and_reset_together() {
        let mut g = Grid::new(GridTransform::identity());
        let mut b = Basin::default();
        wall(&mut g);
        let point = |x, h| IVec3::new(x * SIZE, DAM * SIZE, FLOOR - h * SIZE - 3);
        assert!(g.voxel_solid(point(0, 20)));
        assert_eq!(cut(&mut g, &mut b, 0, 15), 6);
        for h in CREST..TOP {
            assert_eq!(g.voxel_solid(point(0, h)), h < b.bottom(0, DAM));
        }
        assert_eq!(cut(&mut g, &mut b, 0, 18), 0);
        assert_eq!(cut(&mut g, &mut b, 4, 12), 0);
        assert_eq!(cut(&mut g, &mut b, -9, 12), 6);
        assert!(g.voxel_solid(point(4, 20)));
        assert!(g.voxel_solid(point(-1, 17)));
        wall(&mut g);
        let reset = Basin::default();
        for x in -EDGE..=EDGE {
            for h in CREST..TOP {
                assert_eq!(g.voxel_solid(point(x, h)), h < reset.bottom(x, DAM));
            }
        }
    }
}
