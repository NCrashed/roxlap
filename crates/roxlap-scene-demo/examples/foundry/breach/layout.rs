//! Cut stone ports terminate against the five middle load-bearing piers.
//! Keep the original reservoir coordinates stable for older checkpoints.
use crate::architecture::{GOLD, IRON, JADE, TEAL, block, paint};
use glam::IVec3;
use roxlap_fluids::flow::Pos;
use roxlap_scene::{Grid, SpanOp};

pub(super) const UNITS_PER_METRE: f64 = 16.;
pub(super) const SIZE: i32 = 4;
// Include the terrace, side stairs, outer walks and six layers under
// the paving. The cistern has one extra layer across the vertical page seam.
pub(super) const START: Pos = [-6, -5, 0];
pub(super) const END: Pos = [26, 34, 16];
pub(super) const SILL: i32 = 6;
pub(super) const COURT_FLOOR: i32 = 9;
pub(super) const DAM_ROWS: i32 = 29;
const ORIGIN: Pos = [-135, -58, 120];
pub(super) const FRONT: i32 = 15;
const STONE: u32 = 0xd6_94_59;
const TILE: u32 = 0x18_57_66;

const PANELS: [(i32, i32); 6] = [
    (-58, -44),
    (-36, -24),
    (-16, -4),
    (4, 16),
    (24, 36),
    (44, 57),
];

/// Panels are one fluid cell thick. The stone piers add two more.
pub(super) fn bore_length(row: i32) -> usize {
    let y = origin([0, row, 0])[1];
    if PANELS.iter().any(|&(a, b)| a <= y && y + SIZE - 1 <= b) {
        3
    } else {
        5
    }
}

pub(super) fn origin(p: Pos) -> Pos {
    std::array::from_fn(|i| ORIGIN[i] + p[i] * SIZE)
}

pub(super) fn cells() -> impl Iterator<Item = Pos> {
    (START[0]..END[0]).flat_map(|x| {
        (START[1]..END[1]).flat_map(move |y| (START[2]..END[2]).map(move |z| [x, y, z]))
    })
}

pub(super) fn full([x, y, z]: Pos) -> bool {
    (17..25).contains(&x) && (0..DAM_ROWS).contains(&y) && (0..SILL).contains(&z)
}

// The rear wall ends at z=116. Keep one layer of headroom inside
// the rim so an immersed object can raise an initially full cistern.
pub(super) fn domain() -> impl Iterator<Item = Pos> {
    cells().chain((17..25).flat_map(|x| (0..DAM_ROWS).map(move |y| [x, y, -1])))
}

pub(super) fn inside([x, y, z]: Pos) -> bool {
    if z == -1 {
        return full([x, y, 0]);
    }
    let p = [x, y, z];
    (0..3).all(|i| (START[i]..END[i]).contains(&p[i]))
}

// The whole vertical interval, including headroom, fits in a VXL chunk.
// Read each of its 16 columns once even when the footprint spans chunks.
const LAYERS: usize = END[2] as usize + 1;
const TOP: i32 = ORIGIN[2] - SIZE;
const BOTTOM: i32 = ORIGIN[2] + SIZE * END[2];
const _: () = assert!(TOP >= 0 && BOTTOM <= roxlap_scene::CHUNK_SIZE_Z as i32);

fn stack(g: &Grid, x: i32, y: i32) -> [u64; LAYERS] {
    use roxlap_formats::edit::{MAXZDIM, expandrle};
    use roxlap_scene::voxel_split;
    let base = IVec3::from(origin([x, y, 0]));
    let mut air = [u64::MAX; LAYERS];
    let mut runs = [0; MAXZDIM as usize + 2];
    for slot in 0..16 {
        let (key, at) = voxel_split(base + IVec3::new(slot % 4, slot / 4, 0));
        let Some(chunk) = g.chunk(key) else {
            continue;
        };
        let idx = (at.x + at.y * chunk.vsid) as usize;
        expandrle(chunk.column_data(idx), &mut runs);
        for span in runs.as_chunks::<2>().0 {
            if span[0] >= BOTTOM {
                break;
            }
            for z in span[0].max(TOP)..span[1].min(BOTTOM) {
                let d = z - TOP;
                air[(d / SIZE) as usize] &= !(1u64 << (slot + 16 * (d % SIZE)));
            }
            if span[1] >= BOTTOM {
                break;
            }
        }
    }
    air
}

pub(super) fn masks(g: &Grid) -> impl Iterator<Item = (Pos, u64)> + '_ {
    (START[0]..END[0]).flat_map(move |x| {
        (START[1]..END[1]).flat_map(move |y| {
            stack(g, x, y)
                .into_iter()
                .enumerate()
                .map(move |(i, bits)| ([x, y, i as i32 - 1], bits))
                .filter(|(p, _)| inside(*p))
        })
    })
}

#[cfg(test)]
pub(super) fn voids(g: &Grid, [x, y, z]: Pos) -> u64 {
    stack(g, x, y)[(z + 1) as usize]
}

#[cfg(test)]
pub(super) fn blocked(g: &Grid, p: Pos) -> bool {
    voids(g, p) != u64::MAX
}

pub fn build(g: &mut Grid) {
    // The sill is lower than every outlet. The raised rear cistern holds
    // six layers of water, with a one-layer lip above the waterline.
    block(g, [-67, -58, 144], [-36, 57, 159], TILE);
    block(g, [-35, -62, 116], [-32, 61, 159], TEAL);
    block(g, [-35, -62, 115], [-32, 61, 116], GOLD);
    for (a, b) in PANELS {
        panel(g, a, b);
    }
    for y in [-62, 58] {
        block(g, [-67, y, 116], [-36, y + 3, 159], TEAL);
        block(g, [-67, y, 115], [-36, y + 3, 116], GOLD);
        block(g, [-137, y, 139], [-68, y + 3, 159], TILE);
        block(g, [-137, y, 138], [-68, y + 3, 139], GOLD);
    }
    // A viewing terrace with steps down to the spillway.
    block(g, [-160, -76, 128], [-136, 75, 159], IRON);
    block(g, [-160, -76, 126], [-138, 75, 127], STONE);
    block(g, [-137, -76, 126], [-136, 75, 127], GOLD);
    for y in [-75, 63] {
        for i in 0..17 {
            let x = -135 + 4 * i;
            block(g, [x, y, 128 + 2 * i], [x + 3, y + 11, 159], STONE);
            block(g, [x, y, 128 + 2 * i], [x, y + 11, 128 + 2 * i], GOLD);
        }
    }
}

fn panel(g: &mut Grid, a: i32, b: i32) {
    g.set_rect_with_colfunc(
        IVec3::new(-67, a, 116),
        IVec3::new(-64, b, 143),
        SpanOp::Insert,
        |_, y, z| {
            let u = (y - i32::midpoint(a, b)).abs();
            let v = (z - 130).abs();
            paint(match (u + v, y, z) {
                (0..=1, _, _) => JADE,
                (2..=3, _, _) => TILE,
                (4, _, _) | (_, _, 116 | 143) => GOLD,
                (_, y, _) if y == a || y == b => TEAL,
                (_, _, z) if z % 6 == 2 => 0xb3_6c_41,
                _ => STONE,
            })
        },
    );
}

fn excavate(g: &mut Grid, lo: Pos, hi: Pos) {
    g.set_rect(
        origin(lo).into(),
        origin(hi).map(|v| v + SIZE - 1).into(),
        None,
    );
}

fn well(g: &mut Grid, x: i32, y: i32) {
    excavate(g, [x, y, 12], [x, y, 12]);
    excavate(g, [x - 2, y - 1, 10], [x + 2, y + 1, 11]);
    excavate(g, [x - 1, y - 2, 10], [x + 1, y + 2, 11]);
}

/// Dig only stone. The survey discovers the inlet, elbows and outlets.
pub(super) fn cut_gallery(g: &mut Grid, gallery: super::Gallery) {
    excavate(g, [19, 8, SILL], [19, 8, 13]);
    excavate(g, [14, 8, 13], [18, 8, 13]);
    excavate(g, [14, 9, 13], [14, 16, 13]);
    excavate(g, [10, 16, 13], [13, 16, 13]);
    well(g, 10, 16);
    if gallery == super::Gallery::Fork {
        // Parallel intakes keep the common stem supplied while each deep
        // shaft shares its face budget with falling water.
        for y in [7, 9] {
            excavate(g, [18, y, SILL], [18, y, 13]);
        }
        // A two-cell-wide bend fed by the same narrow stem.
        excavate(g, [13, 4, 13], [14, 7, 13]);
        excavate(g, [5, 4, 13], [12, 5, 13]);
        well(g, 5, 4);
    }
}
