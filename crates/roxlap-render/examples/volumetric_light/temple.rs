//! All geometry is ordinary terrain. No shafts are painted into the scene.

use glam::{DVec3, IVec3};
use roxlap_core::AoParams;
use roxlap_render::VoxColor;
use roxlap_scene::{BakeMode, ColumnSpan, Grid, GridTransform, Scene};

const STONE: VoxColor = VoxColor(0x80_c4_b6_a2);
const SLATE: VoxColor = VoxColor(0x80_55_58_70);
const BASALT: VoxColor = VoxColor(0x80_31_30_45);
const BRASS: VoxColor = VoxColor(0x80_ea_a1_47);
const MARBLE: VoxColor = VoxColor(0x80_e8_de_d8);
pub const MOON: VoxColor = VoxColor(0x80_57_93_ff);
pub const FIRE: VoxColor = VoxColor(0x80_ff_63_1c);

fn block(g: &mut Grid, a: [i32; 3], b: [i32; 3], color: VoxColor) {
    g.set_rect(a.into(), b.into(), Some(color));
}

fn column(g: &mut Grid, x: i32, y: i32) {
    // Recessed flutes and alternating bands around the capital and foot.
    let mut shaft = Vec::new();
    for dx in -9..=9 {
        for dy in -9..=9 {
            let r2 = dx * dx + dy * dy;
            if r2 <= 80 {
                shaft.push(ColumnSpan {
                    x: x + dx,
                    y: y + dy,
                    z0: 91,
                    z1: 195,
                    color: if r2 > 56 && (dx * dy) % 3 == 0 {
                        SLATE
                    } else {
                        STONE
                    },
                });
            }
        }
    }
    g.set_columns(&shaft);
    for (z, radius, thickness, color) in [
        (75, 15, 5, SLATE),
        (80, 14, 2, BRASS),
        (82, 12, 4, STONE),
        (86, 10, 4, SLATE),
        (90, 10, 2, BRASS),
        (192, 10, 2, BRASS),
        (194, 11, 5, STONE),
        (199, 13, 3, SLATE),
        (202, 15, 6, BASALT),
    ] {
        block(
            g,
            [x - radius, y - radius, z],
            [x + radius, y + radius, z + thickness - 1],
            color,
        );
    }
}

fn hall(g: &mut Grid) {
    block(g, [-127, -108, 209], [122, 108, 214], BASALT);
    for x in (-126..110).step_by(18) {
        for y in (-99..90).step_by(18) {
            let color = if (x + y) % 36 == 9 {
                STONE
            } else {
                VoxColor(0x80_a2_98_95)
            };
            block(g, [x, y, 208], [x + 16, y + 16, 208], color);
        }
    }
    block(g, [-127, -105, 65], [116, 105, 70], BASALT);
    block(g, [106, -105, 71], [112, 105, 207], SLATE);
    for side in [-1, 1] {
        let y = side * 66;
        // A high strip of open sky above the parapet. The same geometry
        // casts the shadows on the tiles and cuts the beams in the air.
        block(g, [-127, side * 92, 70], [110, side * 96, 83], SLATE);
        block(g, [-127, side * 92, 114], [110, side * 96, 207], SLATE);
        block(g, [-127, side * 89, 110], [110, side * 97, 113], STONE);
        block(g, [-127, side * 91, 116], [110, side * 92, 118], BRASS);
        block(g, [-127, y - 14, 71], [110, y + 14, 74], STONE);
        block(g, [-127, side * 26, 207], [42, side * 27, 208], BRASS);
        for x in (-108..=92).step_by(40) {
            column(g, x, y);
            block(g, [x - 5, -56, 71], [x + 5, 56, 75], SLATE);
            block(g, [x + 2, side * 92, 71], [x + 26, side * 96, 109], BASALT);
        }
        // Paired votive lights along the processional path.
        for x in [-48, 3, 54] {
            let y = side * 38;
            block(g, [x - 3, y - 3, 195], [x + 3, y + 3, 207], BASALT);
            block(g, [x - 4, y - 4, 193], [x + 4, y + 4, 194], BRASS);
            g.set_sphere(IVec3::new(x, y, 191), 2, Some(FIRE));
            block(g, [x, y, 187], [x, y, 190], FIRE);
        }
    }
}

fn sanctuary(g: &mut Grid) {
    // Radial bronze inlay behind the crescent and stepped recesses either side.
    for y in -38i32..=38 {
        for z in -38i32..=38 {
            let r = y * y + z * z;
            let spoke = y.abs() <= 1 || z.abs() <= 1 || (y.abs() - z.abs()).abs() <= 1;
            if (29 * 29..31 * 31).contains(&r) || (spoke && (24 * 24..38 * 38).contains(&r)) {
                block(g, [92, y, 111 + z], [93, y, 111 + z], BRASS);
            }
        }
    }
    for side in [-1, 1] {
        for y in [45, 54, 63] {
            block(g, [101, side * y, 72], [105, side * (y + 6), 203], BASALT);
            block(
                g,
                [100, side * (y + 3), 82],
                [100, side * (y + 3), 190],
                BRASS,
            );
        }
    }
    for i in -26i32..=26 {
        let y = 26 - i.abs();
        for side in [-1, 1] {
            block(
                g,
                [-10 + i, side * y, 207],
                [-10 + i, side * (y + 1), 208],
                BRASS,
            );
        }
    }
}

fn statue(g: &mut Grid) {
    for step in 0..5 {
        let w = 44 - 5 * step;
        let z = 204 - 4 * step;
        block(
            g,
            [28 + 5 * step, -w, z],
            [100, w, z + 3],
            if step == 4 { BASALT } else { SLATE },
        );
        block(g, [28 + 5 * step, -w, z], [28 + 5 * step, w, z], BRASS);
    }
    // A pleated mantle, a veiled face and a crescent cut from a disc.
    for i in 0..13 {
        let z = 185 - i * 3;
        let w = 17 - i / 2;
        block(g, [61, -w, z], [79, w, z + 2], STONE);
        for fold in -2..=2 {
            let y = fold * w / 3;
            block(g, [58, y - 1, z], [60, y + 1, z + 2], MARBLE);
        }
    }
    block(g, [57, -12, 146], [79, 12, 148], BRASS);
    block(g, [59, -12, 122], [78, 12, 145], MARBLE);
    g.set_sphere(IVec3::new(68, 0, 115), 12, Some(STONE));
    block(g, [55, -7, 109], [62, 7, 125], BASALT);
    for side in [-1, 1] {
        block(g, [54, side * 2, 115], [54, side * 5, 115], MOON);
        for i in 0..8 {
            block(
                g,
                [54, side * i, 110 - i / 2],
                [57, side * i, 111 - i / 2],
                BRASS,
            );
            block(g, [57, side * i, 135 - i], [58, side * i, 136 - i], BRASS);
            block(g, [57, side * i, 140 - i], [58, side * i, 140 - i], SLATE);
        }
    }
    for i in -3i32..=3 {
        let w = (3 - i.abs()) / 2;
        block(g, [55, -w, 138 + i], [56, w, 138 + i], MOON);
    }
    for y in -26..=26 {
        for z in -26..=26 {
            if y * y + z * z <= 26 * 26 && y * y + (z + 8) * (z + 8) > 24 * 24 {
                block(g, [83, y, 102 + z], [85, y, 102 + z], MOON);
            }
        }
    }
    for side in [-1, 1] {
        for i in 0..8 {
            let y = side * (11 + i * 3);
            let z = 125 + 2 * i.min(7 - i);
            block(g, [59 - i, y - 2, z], [72 - i, y + 2, z + 8], MARBLE);
            block(
                g,
                [61 - i, y - 2, z + 9],
                [70 - i, y + 2, 151 - i * 2],
                SLATE,
            );
        }
        g.set_sphere(IVec3::new(50, side * 33, 123), 4, Some(BRASS));
        g.set_sphere(IVec3::new(47, side * 33, 117), 4, Some(MOON));
        block(g, [56, side * 9, 108], [61, side * 12, 140], STONE);
        block(g, [56, side * 7, 126], [58, side * 8, 145], BRASS);
    }
}

pub fn build() -> Scene {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::ZERO));
    let g = scene.grid_mut(id).unwrap();
    hall(g);
    sanctuary(g);
    statue(g);
    g.bake(BakeMode::AmbientOcclusion(AoParams {
        strength: 0.8,
        radius: 2,
        ..AoParams::default()
    }));
    scene
}
