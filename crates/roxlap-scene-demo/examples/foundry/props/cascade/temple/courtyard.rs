//! Court of the Sun. Keep the central shaft clear all the way to the paving.
use super::{
    BRAZIERS, GRANITE, LEVELS, PAVING, SEAT,
    frame::{AXIS, BAYS, COLUMNS, PORTALS, TOWERS},
    regions,
};
use crate::architecture::{EMBER, GOLD, IRON, JADE, TEAL, block, paint};
use glam::IVec3;
use roxlap_scene::{Grid, GridTransform, Scene, SpanOp};

pub(super) const SUN_RADIUS: i32 = 17;
const LIME: u32 = 0xed_bc_83;
const GARDENS: [i32; 4] = [-134, -101, -67, 7];
const CLAY: u32 = 0xb9_64_46;

fn sun_tile(dx: i32, dy: i32) -> Option<u32> {
    let r = dx * dx + dy * dy;
    Some(match r {
        49..=73 | 650..=715 | 818..=866 => IRON,
        0..=48 | 74..=95 | 612..=649 | 716..=817 => GOLD,
        _ if r < 612 && (dx.min(dy) <= 1 || (dx - dy).abs() <= 1) => TEAL,
        _ => return None,
    })
}

// The court spans a shallow void. Expose a weathered, walkable rock bed
// when the vault fails, including a margin to catch stone at the edges.
pub(super) fn subsoil(g: &mut Grid) {
    let [a, b] = super::SUBSOIL;
    g.set_rect_with_colfunc(a, b, SpanOp::Insert, |x, y, z| {
        let vein = (x + (y / 3) + ((y / 7) ^ (x / 11))).rem_euclid(21);
        let shade = ((x * 29) ^ (y * 17) ^ (z * 37)).rem_euclid(13) as u32;
        paint(if vein == 0 {
            0x75_4e_42
        } else {
            0x96_66_50 + shade * 0x02_02_01
        })
    });
}

fn paving(g: &mut Grid) {
    g.set_rect_with_colfunc(PAVING[0], PAVING[1], SpanOp::Insert, |x, y, _| {
        let dx = (x + 93).abs();
        let dy = y.abs();
        if let Some(color) = sun_tile(dx, dy) {
            return paint(color);
        }
        let ring = match dy {
            31 | 34 => GOLD,
            32..=33 => IRON,
            _ if (x + y.div_euclid(12) * 6).rem_euclid(16) == 0 || y.rem_euclid(12) == 0 => {
                0x94_60_4c
            }
            _ => 0xcd_93_68 + ((x * 31 + y * 11).rem_euclid(11) as u32) * 0x01_01_01,
        };
        paint(ring)
    });
}

fn crossings(g: &mut Grid) {
    regions(|lo, hi, id| {
        g.set_rect_with_colfunc(lo, hi, SpanOp::Insert, |x, y, z| {
            paint(if id == GRANITE {
                match z - lo.z {
                    0 if (x + 40).abs() < 3 => TEAL,
                    0 => LIME,
                    3 => GOLD,
                    d if (y + d).rem_euclid(6) == 0 => JADE,
                    _ if y.abs() % 6 < 3 => TEAL,
                    _ => IRON,
                }
            } else if z == lo.z {
                CLAY
            } else {
                LIME
            })
        });
    });
}

fn fluting(d: i32, rib: i32, z: i32, rgb: u32) -> roxlap_scene::VoxColor {
    paint(match (d, rib) {
        (5.., _) if z % 8 == 0 => 0xb2_71_47,
        (5.., 0 | 2) => 0xca_89_5b,
        _ => rgb,
    })
}

fn column(g: &mut Grid, x: i32, y: i32, top: i32, bottom: i32) {
    for z in top..bottom {
        let d = (z - top).min(bottom - z - 1);
        let (w, rgb) = match d {
            0 | 1 => (6, IRON),
            2 => (6, GOLD),
            3 => (5, TEAL),
            4 => (4, GOLD),
            _ => (3, LIME),
        };
        g.set_rect_with_colfunc(
            IVec3::new(x - w, y - w, z),
            IVec3::new(x + w, y + w, z),
            SpanOp::Insert,
            |u, v, _| {
                let rib = (u - x).abs().min((v - y).abs());
                fluting(d, rib, z, rgb)
            },
        );
    }
}

fn banner_dye(v: i32, h: i32) -> u32 {
    let d = v.abs() + (h - 9).abs();
    match (v.abs(), h, d) {
        (5, _, _) | (_, _, 4 | 0..=1) | (_, 2, _) => GOLD,
        (u, _, _) if h + u >= 23 => EMBER,
        (_, _, 5..=6) => 0x6a_20_35,
        (0, 12..=18, _) => GOLD,
        (2..=3, _, _) => 0xb5_33_39,
        _ => 0x93_21_36,
    }
}

fn banner(g: &mut Grid, ornaments: &mut Ornaments, x: i32, y: i32, z: i32) {
    // The lower rails hang one cell below the lip of the landing.
    let pin = IVec3::new(x + 3, y, if matches!(z, 52 | 91) { z - 1 } else { z });
    let cloth = ornaments.at(pin);
    if z > 16 {
        for u in x..=x + 2 {
            cloth.extend((y - 6..=y + 6).map(|v| IVec3::new(u, v, z)));
        }
    }
    block(g, [x, y - 6, z], [x + 2, y + 6, z], GOLD);
    for v in -5i32..=5 {
        for h in 1..=24 - v.abs() {
            // The very top rail is inlaid in the roof masonry.
            if z + h > 16 {
                cloth.push(IVec3::new(x, y + v, z + h));
            }
            block(g, [x, y + v, z + h], [x, y + v, z + h], banner_dye(v, h));
        }
    }
}

// A switchback outside each colonnade gives access to all three crossings.
fn stairs(g: &mut Grid, side: i32) {
    // Independent supports stand beyond the ends of the stair flights.
    for (x, z) in [(-148, 91), (-52, 52)] {
        column(g, x, side * 103, z, 160);
    }
    let spine = 107 * side;
    block(g, [-148, spine - 2, 91], [-140, spine + 2, 159], CLAY);
    for (n, top) in LEVELS.into_iter().rev().enumerate() {
        let rise = if n == 0 { 160 - top } else { 39 };
        let (y, end, dir) = if n == 1 {
            (side * 112, -139, -1)
        } else {
            (side * 97, -61, 1)
        };
        flight(g, y, top, rise, end, dir, spine);
        let a = if dir == 1 { end + 2 } else { end - 17 };
        block(
            g,
            [a, side * 104 - 15, top],
            [a + 16, side * 104 + 15, top + 3],
            TEAL,
        );
    }
}

fn flight(g: &mut Grid, y: i32, top: i32, rise: i32, end: i32, dir: i32, spine: i32) {
    // The last tread reaches the lower landing. A continuous stone
    // stringer carries the load through the overlap between treads.
    for i in 0..rise {
        let x = end - dir * i * 2;
        let z = top + i;
        // A central wall under the return flight buttresses both turns.
        if dir < 0 {
            block(g, [x, spine - 2, z + 10], [x + 1, spine + 2, 159], CLAY);
        }
        block(
            g,
            [x, y - 7, z],
            [x + 1, y + 7, (z + 9).min(159)],
            if i % 6 == 0 { GOLD } else { LIME },
        );
    }
    if top + rise < 160 {
        let foot = end - dir * rise * 2;
        block(
            g,
            [foot, y - 7, top + rise],
            [foot + 1, y + 7, top + rise + 3],
            TEAL,
        );
    }
}

// Hanging gardens run along the outside edge, clear of the stairway.
fn vines(g: &mut Grid, ornaments: &mut Ornaments, x: i32, side: i32, z: i32) {
    for k in -7i32..=7 {
        let seed = (x * 19 + k * 37 + z * 13 + side).rem_euclid(23);
        let len = (seed - k.abs() * 2).max(0);
        let y = side * 59;
        let pin = IVec3::new(x + k, side * 60, z);
        let leaves = ornaments.at(pin);
        leaves.push(pin - IVec3::Z);
        for i in 0..=len {
            leaves.push(IVec3::new(x + k, y, z + i - 1));
            let color = match (i + seed) % 7 {
                0 => 0x94_b1_5d,
                1..=3 => 0x44_81_51,
                _ => 0x20_5c_4b,
            };
            let v = if i < 3 { side * 60 } else { y };
            block(
                g,
                [x + k, v.min(y), z + i - 1],
                [x + k, v.max(y), z + i - 1],
                color,
            );
        }
    }
}

fn colonnade(g: &mut Grid, side: i32) {
    stairs(g, side);
    for z in LEVELS {
        // Each separate stone span sits on shared capitals. Leave a one-cell joint.
        for [lo, hi] in BAYS {
            let y = side * 74;
            block(g, [lo, y - 13, z], [hi, y + 13, z + 3], LIME);
            for (h, color) in [(0, GOLD), (1, TEAL), (2, IRON), (3, GOLD)] {
                block(g, [lo, side * 60, z + h], [hi, side * 60, z + h], color);
            }
        }
        for x in COLUMNS {
            column(g, x, side * AXIS, z + 4, (z + 39).min(160));
        }
        landing(g, side, z);
    }
    portals(g, side);
}

fn landing(g: &mut Grid, side: i32, z: i32) {
    let (a, b) = if side < 0 { (-58, -SEAT) } else { (SEAT, 58) };
    // Two transverse courses collect both the corbels and the landing.
    for (h, c) in [
        (0, LIME),
        (1, TEAL),
        (2, IRON),
        (3, GOLD),
        (6, CLAY),
        (7, GOLD),
    ] {
        block(g, [-62, a, z + h], [-19, b, z + h], c);
    }
    for x in PORTALS {
        block(g, [x - 5, a, z + 4], [x + 5, b, z + 5], LIME);
    }
}

fn portals(g: &mut Grid, side: i32) {
    for y in TOWERS {
        for x in PORTALS {
            for (top, bottom) in [(17, 48), (56, 87), (95, 126), (134, 160)] {
                column(g, x, side * y, top, bottom);
            }
        }
        for (h, w, color) in [
            (10, 9, GOLD),
            (8, 8, TEAL),
            (6, 7, TEAL),
            (4, 6, GOLD),
            (2, 5, CLAY),
        ] {
            block(
                g,
                [-58 - w, side * y - w, h],
                [-23 + w, side * y + w, h + 1],
                color,
            );
        }
    }
    for (h, color) in [(12, GOLD), (13, TEAL), (14, IRON), (15, TEAL), (16, GOLD)] {
        block(g, [-65, side * 41 - 17, h], [-16, side * 41 + 17, h], color);
    }
    for x in COLUMNS {
        column(g, x, side * AXIS, 21, 48);
        block(
            g,
            [x - 7, side * AXIS - 7, 17],
            [x + 7, side * AXIS + 7, 20],
            GOLD,
        );
        block(
            g,
            [x - 5, side * AXIS - 5, 14],
            [x + 5, side * AXIS + 5, 16],
            TEAL,
        );
    }
}

fn sun_disc(u: i32, v: i32) -> Option<u32> {
    let r = u * u + v * v;
    Some(match r {
        0..=24 => 0xff_eb_93,
        25..=41 => EMBER,
        42..=58 | 120..=144 => GOLD,
        59..=86 => IRON,
        87..=119 => TEAL,
        _ => {
            let axis = u.abs().min(v.abs()) <= 1;
            let diagonal = (u.abs() - v.abs()).abs() <= 1 && r < 216;
            return (axis || diagonal).then_some(GOLD);
        }
    })
}

// A stepped gilded crown and a solar disc high above the suspended weight.
fn crown(g: &mut Grid, ornaments: &mut Ornaments) {
    for (z, w, color) in [
        (15, 5, GOLD),
        (13, 6, IRON),
        (11, 7, TEAL),
        (9, 8, GOLD),
        (7, 7, CLAY),
    ] {
        block(g, [-40 - w, -23, z], [-40 + w, 23, z + 1], color);
    }
    let disc = ornaments.at(IVec3::new(-47, 0, 10));
    for u in -SUN_RADIUS..=SUN_RADIUS {
        for v in -SUN_RADIUS..=SUN_RADIUS {
            let Some(c) = sun_disc(u, v) else {
                continue;
            };
            disc.extend((-54..=-48).map(|x| IVec3::new(x, u, 10 + v)));
            block(g, [-54, u, 10 + v], [-48, u, 10 + v], c);
        }
    }
}

fn brazier(g: &mut Grid, ornaments: &mut Ornaments, bowl: IVec3) {
    let (x, y) = (bowl.x, bowl.y);
    for (z, w, h, c) in [
        (157, 6, 3, IRON),
        (155, 5, 2, GOLD),
        (148, 3, 7, CLAY),
        (146, 4, 2, TEAL),
        (144, 5, 2, GOLD),
        (bowl.z, 5, 1, IRON),
    ] {
        block(g, [x - w, y - w, z], [x + w, y + w, z + h - 1], c);
    }
    let flame = ornaments.at(bowl);
    for u in -3i32..=3 {
        for v in -3i32..=3 {
            let r = u * u + v * v;
            if r > 12 {
                continue;
            }
            let h = 8 - r / 2 + (u * 17 + v * 7 + x).rem_euclid(5);
            flame.extend((bowl.z - h..bowl.z).map(|z| IVec3::new(x + u, y + v, z)));
            block(
                g,
                [x + u, y + v, bowl.z - h],
                [x + u, y + v, bowl.z - 1],
                if r < 4 { 0xff_e8_79 } else { EMBER },
            );
        }
    }
}

fn approach(g: &mut Grid) {
    block(g, [-202, -56, 142], [-161, 56, 159], LIME);
    for i in 1..18 {
        let x = -162 + 2 * i;
        block(
            g,
            [x, -56, 142 + i],
            [x + 1, 56, 159],
            if i % 3 == 0 { GOLD } else { LIME },
        );
    }
}

fn gate_wall(g: &mut Grid, side: i32) {
    let y = side * 43;
    g.set_rect_with_colfunc(
        IVec3::new(31, y - 23, 60),
        IVec3::new(45, y + 23, 159),
        SpanOp::Insert,
        |_, v, z| {
            let d = (v - y).abs();
            paint(match (z % 18, d) {
                (0, _) => GOLD,
                (1..=3, _) => TEAL,
                (_, 0..=8) => 0x75_39_38,
                (_, 9..=10) => GOLD,
                _ => CLAY,
            })
        },
    );
}

// A single barrel vault cut out of the full wall thickness. The bands
// and the sun are surface colour, with no joints through the stone.
fn vault(g: &mut Grid) {
    for y in -19_i32..=19 {
        let rise = (400 - y * y).isqrt();
        g.set_rect_with_colfunc(
            IVec3::new(27, y, 60),
            IVec3::new(45, y, 114 - rise),
            SpanOp::Insert,
            |x, _, z| {
                let r2 = y * y + (115 - z).pow(2);
                let stone = match r2 {
                    ..=462 | 577..=625 => GOLD,
                    463..=576 => TEAL,
                    _ if x == 27 => sun_disc(y, z - 76).unwrap_or(CLAY),
                    _ => LIME,
                };
                paint(stone)
            },
        );
    }
}

// Recessed gateway across the far side of the court. The opening frames
// the mountains and lets sunlight reach the lowest passage.
fn sanctuary(g: &mut Grid) {
    for side in [-1, 1] {
        gate_wall(g, side);
        for v in [21, 51] {
            // Bond the pilaster to the wall along its full height, including
            // the recessed shaft between capitals.
            let y = side * v;
            block(g, [29, y - 3, 60], [31, y + 3, 159], CLAY);
            for z in [59, 93, 127] {
                column(g, 26, side * v, z, z + 34);
            }
        }
    }
    vault(g);
    for (z, w, rgb) in [
        (56, 58, GOLD),
        (52, 57, TEAL),
        (48, 56, IRON),
        (44, 58, GOLD),
        (40, 49, CLAY),
    ] {
        block(g, [26, -w, z], [48, w, z + 3], rgb);
    }
}

pub(super) fn build() -> (Scene, Ornaments) {
    let mut ornaments = Ornaments::default();
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(grid).unwrap();
    subsoil(g);
    paving(g);
    approach(g);
    sanctuary(g);
    for side in [-1, 1] {
        colonnade(g, side);
        for z in LEVELS {
            for x in GARDENS {
                vines(g, &mut ornaments, x, side, z);
            }
        }
        for z in [13, 52, 91] {
            banner(g, &mut ornaments, -65, side * 51, z);
        }
        for y in [21, 51] {
            banner(g, &mut ornaments, 17, side * y, 61);
        }
    }
    for bowl in BRAZIERS {
        brazier(g, &mut ornaments, bowl);
    }
    crown(g, &mut ornaments);
    crossings(g);
    (scene, ornaments)
}

// Decorative cells carry no load. Record them when painting the scene so
// a missing pin can be detected even if a projectile already removed it.
#[derive(Default)]
pub(in super::super) struct Ornaments(std::collections::HashMap<IVec3, Vec<IVec3>>);

impl Ornaments {
    fn at(&mut self, pin: IVec3) -> &mut Vec<IVec3> {
        self.0.entry(pin).or_default()
    }

    pub(in super::super) fn include(&self, g: &Grid, mask: &mut super::super::CutMask) {
        // Keep planned cuts and their dust in the same collision-page update.
        for i in 0..mask.len() {
            if let Some(cells) = self.0.get(&mask[i].0) {
                mask.extend(
                    cells
                        .iter()
                        .filter(|&&p| g.voxel_solid(p))
                        .map(|&p| (p, super::FractureAction::Crush)),
                );
            }
        }
    }

    pub(in super::super) fn prune(&mut self, g: &mut Grid) {
        let mut loose = Vec::new();
        self.0.retain(|&pin, cells| {
            let attached = g.voxel_solid(pin);
            if !attached {
                loose.extend(cells.iter().copied().filter(|&p| g.voxel_solid(p)));
            }
            attached
        });
        if !loose.is_empty() {
            g.carve_cells_with_colfunc(&loose, |_| paint(LIME));
        }
    }
}
