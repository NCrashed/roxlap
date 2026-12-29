//! Copper, glazed tile and limestone. All dimensions are in sixteenths of a metre.
use glam::IVec3;
use roxlap_scene::{Grid, GridTransform, Scene, SpanOp, VoxColor};

pub const GLASS_RGB: u32 = 0x54_cc_e4;
pub const GLASS_X: i32 = -143;
pub const STONE_X: i32 = -115;
pub const HAMMER_X: i32 = 174;
pub const GOLD: u32 = 0xf3_b7_54;
pub const TEAL: u32 = 0x21_86_87;
pub const IRON: u32 = 0x28_37_46;
pub const EMBER: u32 = 0xff_86_27;
pub const JADE: u32 = 0x64_ff_dd;
pub const WOOD: u32 = 0x78_4032;
const STONE: u32 = 0xd6_ac_80;
const CLIFF: u32 = 0x64_51_6a;
const SHADE: u32 = 0x86_48_41;

pub fn paint(rgb: u32) -> VoxColor {
    VoxColor(0x8000_0000 | rgb)
}
pub fn block(g: &mut Grid, a: [i32; 3], b: [i32; 3], rgb: u32) {
    g.set_rect(a.into(), b.into(), Some(paint(rgb)));
}

fn range_tile(x: i32, y: i32) -> Option<u32> {
    for (center, enamel) in [(GLASS_X, JADE), (STONE_X, EMBER)] {
        let u = (2 * (x - center) + 1).abs();
        match (u, y) {
            (0..=11, 55) => return Some(enamel),
            (0..=23, 55..=68) => return Some(IRON),
            (0..=25, 54..=69) => return Some(GOLD),
            _ => {}
        }
    }
    None
}

fn floor_tile(x: i32, y: i32) -> VoxColor {
    let hash = (x * 71 + y * 43 + x * y * 3).rem_euclid(9) as u32;
    let seam = [x, y].into_iter().any(|i| i.rem_euclid(16) == 0);
    let edge = matches!(y, -18 | 17);
    let diamond = (x.rem_euclid(32) - 16).abs() + y.abs();
    let tile = if edge || matches!(diamond, 0..=2 | 10) {
        GOLD
    } else if seam {
        0x83_62_62
    } else if (-16..16).contains(&y) {
        if (x / 8).rem_euclid(2) == 0 {
            0x45_76_79
        } else {
            0x49_7e_7b
        }
    } else if (x.div_euclid(16) + y.div_euclid(16)).rem_euclid(2) == 0 {
        STONE
    } else {
        0xc8_99_74
    };
    paint(tile + hash * 0x01_01_01)
}

pub(crate) fn bank(g: &mut Grid, x0: i32, x1: i32) {
    block(g, [x0, -80, 161], [x1, 79, 167], CLIFF);
    block(g, [x0, -80, 163], [x1, 79, 164], GOLD);
    g.set_rect_with_colfunc(
        IVec3::new(x0, -80, 160),
        IVec3::new(x1, 79, 160),
        SpanOp::Insert,
        |x, y, _| {
            if let Some(rgb) = range_tile(x, y) {
                return paint(rgb);
            }
            floor_tile(x, y)
        },
    );
    for x in (x0..=x1 - 15).step_by(16) {
        for y in (-80..80).step_by(16) {
            let taper = (x * 13 + y * 51).rem_euclid(21);
            block(
                g,
                [x + 1, y + 1, 168],
                [x + 14, y + 14, 195 + taper],
                if taper < 10 { CLIFF } else { 0x50_43_5e },
            );
            block(g, [x + 3, y + 3, 188], [x + 12, y + 12, 210 + taper], IRON);
        }
    }
    for y in [-77, 76] {
        block(g, [x0, y - 1, 151], [x1, y + 1, 159], SHADE);
        block(g, [x0, y - 2, 149], [x1, y + 2, 150], STONE);
        for x in (x0 + 6..x1).step_by(32) {
            block(g, [x - 3, y - 3, 142], [x + 3, y + 3, 159], CLIFF);
            block(g, [x - 4, y - 4, 141], [x + 4, y + 4, 142], GOLD);
            block(g, [x - 2, y - 2, 138], [x + 2, y + 2, 140], TEAL);
        }
    }
}

fn pillar(g: &mut Grid, x: i32, y: i32, top: i32) {
    for (z, r, h, color) in [
        (top, 8, 3, TEAL),
        (top + 3, 7, 2, GOLD),
        (top + 5, 6, 3, SHADE),
        (top + 8, 5, 142 - top, STONE),
        (150, 6, 3, GOLD),
        (153, 7, 4, SHADE),
        (157, 8, 3, CLIFF),
    ] {
        block(g, [x - r, y - r, z], [x + r, y + r, z + h - 1], color);
    }
    for d in [-3, 0, 3] {
        block(g, [x - 5, y + d, top + 9], [x - 5, y + d, 148], 0xac_73_57);
    }
}

// The workshop and Helios both use an eight-rayed sun. Width is the
// number of extra grid lines on either side of an axis or diagonal.
pub(crate) fn sun_ray(u: i32, v: i32, width: i32) -> bool {
    let (a, b) = (u.abs(), v.abs());
    a.min(b) <= width || (a - b).abs() <= width
}

fn brass_trim(y: i32, z: i32, r2: i32) -> bool {
    (21 * 21..24 * 24).contains(&r2)
        || (28 * 28..30 * 30).contains(&r2)
        || (r2 < 35 * 35 && sun_ray(y, z, 1))
}

// Front depth and finish of the brass hub, pierced rim and enamel inlay.
fn dial_face(y: i32, z: i32) -> Option<(i32, u32)> {
    let r2 = y * y + z * z;
    match r2 {
        0..=49 => Some((88, EMBER)),
        50..=100 => Some((88, GOLD)),
        _ if brass_trim(y, z, r2) => Some((90, GOLD)),
        _ if r2 < 21 * 21 && (y.abs() - z.abs()).abs() < 4 => Some((92, JADE)),
        _ if r2 < 28 * 28 => Some((92, TEAL)),
        _ => None,
    }
}

fn dial(g: &mut Grid) {
    for y in -35..=35 {
        for z in -35..=35 {
            if let Some((x, color)) = dial_face(y, z) {
                block(g, [x, y, 73 + z], [96, y, 73 + z], color);
            }
        }
    }
}

fn arcade(g: &mut Grid, s: i32) {
    // Cut-out arcade with a silk pennant.
    g.set_rect(
        IVec3::new(95, s * 38, 100),
        IVec3::new(106, s * 55, 149),
        None,
    );
    for i in 0..5 {
        block(
            g,
            [96, s * (38 + i), 99 - i],
            [106, s * (55 - i), 99 - i],
            TEAL,
        );
    }
    block(g, [92, s * 35, 149], [110, s * 57, 151], STONE);
    for y in 38..=55i32 {
        let d = (2 * y - 93).abs() / 2;
        block(
            g,
            [89, s * y, 78],
            [90, s * y, 121 - d],
            if d >= 8 { GOLD } else { TEAL },
        );
        for z in [99 - d, 99 + d, 116 - d] {
            block(g, [88, s * y, z], [89, s * y, z + 1], GOLD);
        }
    }
}

fn gate(g: &mut Grid) {
    for s in [-1, 1] {
        block(g, [97, s * 19, 76], [105, s * 77, 159], SHADE);
        block(g, [94, s * 19, 103], [108, s * 20, 159], GOLD);
        for (x, y, top) in [(100, 28, 49), (101, 65, 68), (155, 65, 85)] {
            pillar(g, x, s * y, top);
        }
        arcade(g, s);
        block(g, [91, s * 23, 70], [110, s * 74, 76], TEAL);
        block(g, [89, s * 23, 73], [110, s * 74, 74], GOLD);
        for j in 0..6 {
            let y = 31 - 3 * j;
            block(
                g,
                [92, s * y, 42 - j * 3],
                [109, s * (y + 4), 50 - j * 3],
                if j % 2 == 0 { TEAL } else { IRON },
            );
        }
    }
    block(g, [97, -28, 47], [106, 28, 114], CLIFF);
    for (z, r, c) in [
        (109, 24, TEAL),
        (112, 21, GOLD),
        (46, 36, TEAL),
        (43, 38, GOLD),
        (39, 40, IRON),
    ] {
        block(g, [91, -r, z], [111, r, z + 2], c);
    }
    dial(g);
}

fn pylons(g: &mut Grid) {
    for x in [-54, 54] {
        for y in [-22, 22] {
            for (z, r, h, c) in [
                (111, 1, 5, GOLD),
                (116, 3, 3, TEAL),
                (119, 4, 2, GOLD),
                (121, 3, 31, WOOD),
                (125, 3, 2, GOLD),
                (149, 4, 2, GOLD),
                (152, 5, 8, IRON),
            ] {
                block(g, [x - r, y - r, z], [x + r, y + r, z + h - 1], c);
            }
            block(g, [x - 2, y - 2, 112], [x + 2, y + 2, 115], EMBER);
            block(g, [x - 4, y - 1, 131], [x + 4, y + 1, 139], TEAL);
            block(g, [x - 4, y, 133], [x + 4, y, 137], JADE);
        }
    }
    // Gallows over the bell. The crossbeam sits above the physics pin.
    for y in [-62, -26] {
        block(g, [-82, y - 2, 93], [-78, y + 2, 159], WOOD);
        for z in [97, 112, 151] {
            block(g, [-83, y - 3, z], [-77, y + 3, z + 2], GOLD);
        }
    }
    block(g, [-84, -68, 89], [-76, -20, 96], TEAL);
    block(g, [-85, -69, 89], [-75, -19, 90], GOLD);
    block(g, [-82, -46, 97], [-78, -42, 100], IRON);
}

pub fn build() -> Scene {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    bank(g, -160, -49);
    bank(g, 48, 191);
    gate(g);
    pylons(g);
    crate::props::stonework::arch(g);
    let x = HAMMER_X;
    for y in [-43, 43] {
        pillar(g, x, y, 79);
        block(g, [x - 6, y - 5, 95], [x - 6, y + 5, 122], TEAL);
        for i in -4i32..=4 {
            block(
                g,
                [x - 7, y + i, 103 + i.abs()],
                [x - 7, y + i, 105 + i.abs()],
                GOLD,
            );
        }
    }
    block(g, [x - 5, -54, 74], [x + 5, 54, 79], TEAL);
    block(g, [x - 6, -56, 73], [x + 6, 56, 74], GOLD);
    block(g, [x - 3, 18, 80], [x + 3, 24, 83], IRON);
    // A bronze fulcrum in the rear courtyard.
    block(g, [x - 11, -3, 155], [x + 10, 2, 159], IRON);
    block(g, [x - 12, -1, 153], [x + 11, 0, 155], GOLD);
    scene
}

#[test]
fn workshop_dial_has_a_raised_hub_and_open_gaps_between_rays() {
    let mut grid = Grid::new(GridTransform::identity());
    dial(&mut grid);
    let at = |x, y, z| grid.voxel_color(IVec3::new(x, y, 73 + z));
    assert_eq!(at(88, 0, 0), Some(paint(EMBER)));
    assert_eq!(at(90, 21, 3), Some(paint(GOLD)));
    assert_eq!(at(90, 28, 3), Some(paint(GOLD)));
    assert_eq!(at(92, 24, 3), Some(paint(TEAL)));
    assert_eq!(at(92, 12, 8), Some(paint(TEAL)));
    assert!(!grid.voxel_solid(IVec3::new(92, 35, 73)));
    assert_eq!(at(88, 7, 0), Some(paint(EMBER)));
    assert_eq!(at(88, 8, 0), Some(paint(GOLD)));
    for sign in [-1, 1] {
        assert_eq!(at(90, sign * 34, 1), Some(paint(GOLD)));
        assert_eq!(at(90, 23, sign * 24), Some(paint(GOLD)));
        assert_eq!(at(92, sign * 10, 12), Some(paint(JADE)));
        assert_eq!(at(92, 12, sign * 6), Some(paint(TEAL)));
        assert!(!grid.voxel_solid(IVec3::new(92, sign * 34, 75)));
    }
}
