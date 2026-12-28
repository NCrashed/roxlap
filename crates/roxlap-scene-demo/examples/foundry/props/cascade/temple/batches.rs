//! A wing can lose several storeys in a single solve. Publish complete
//! members from the ground up within each bay. The next disconnected bay
//! can wait while the first one falls. Labels still split disconnected bodies.
use super::{super::CutMask, FractureAction, IVec3, LEVELS, Member, frame, label};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, VecDeque},
};

const TARGET: usize = 4800;
// Keep a monolithic slab intact up to the rubble layer's merge limit.
const SOLID_LIMIT: usize = crate::props::rubble::MAX_STONE_CELLS as usize;

fn column(x: i32) -> i32 {
    frame::COLUMNS
        .into_iter()
        .find(|&at| (x - at).abs() <= 7)
        .unwrap_or(x)
}

fn beam(p: IVec3) -> i32 {
    if p.y.abs() < 60 {
        0
    } else {
        frame::BAYS.partition_point(|[_, hi]| *hi < p.x) as i32 + 1
    }
}

fn shaft(p: IVec3, level: i32) -> (i32, i32, i32) {
    let side = p.y.signum();
    if p.y.abs() >= 60 {
        (level + 4, side, column(p.x))
    } else {
        let tower = frame::TOWERS
            .into_iter()
            .min_by_key(|y| (p.y.abs() - y).abs())
            .unwrap();
        (level + 8, side, tower)
    }
}

// Group adjacent cells by architectural joints for scheduling only. Terrain
// demolition still finds connected pieces from the actual voxel geometry.
fn member(p: IVec3, kind: Member) -> (Reverse<i32>, i32, i32) {
    let level = LEVELS.into_iter().rev().find(|&z| z <= p.z).unwrap_or(0);
    let side = p.y.signum();
    let (top, row, bay) = match kind {
        Member::Shaft => shaft(p, level),
        Member::Beam => (level, side, beam(p)),
        Member::Bracket => (level + 4, side, 0),
        Member::Crossing => (level, 0, 0),
        Member::Finial => (0, side, column(p.x)),
        Member::Crown if p.y.abs() <= 23 => (0, 0, 0),
        Member::Crown => (0, side, 0),
    };
    (Reverse(top), row, bay)
}

// Follow the footing failure from the sanctuary towards the entrance.
// A span travels with its rear column. The first span has both entrance
// columns. Keep the two inner porticoes and their shared decks together.
fn bay_order(p: IVec3, kind: Member) -> (Reverse<i32>, i32) {
    if p.y.abs() < 60 {
        return (Reverse(super::LEFT.midpoint(super::RIGHT)), 0);
    }
    let at = if matches!(kind, Member::Beam) {
        frame::COLUMNS[beam(p) as usize]
    } else {
        column(p.x).max(frame::COLUMNS[1])
    };
    (Reverse(at), p.y.signum())
}

pub(super) fn spans(loose: &[IVec3]) -> VecDeque<CutMask> {
    let mut groups = BTreeMap::<_, CutMask>::new();
    for &p in loose {
        let kind = label(p);
        let mask = groups
            .entry((bay_order(p, kind), member(p, kind)))
            .or_default();
        mask.push((p, FractureAction::Detach(kind as u16)));
    }
    let mut queue = VecDeque::<CutMask>::new();
    for mut group in groups.into_values() {
        if let Some(last) = queue.back_mut()
            && last.len() + group.len() <= TARGET
        {
            last.append(&mut group);
        } else {
            queue.push_back(group);
        }
    }
    queue
}

pub(super) fn stone(loose: &[IVec3]) -> VecDeque<CutMask> {
    let mut queue = VecDeque::new();
    if !loose.is_empty() {
        let cells = loose
            .iter()
            .map(|&p| (p, FractureAction::Detach(1)))
            .collect();
        rubble(cells, &mut queue);
    }
    queue
}

// Only split oversized loose stone. Bisect its longest dimension on a
// rough inclined plane fitted to this release, independent of storey lines.
// Each mask is flooded by TerrainDemolition, so gaps still separate bodies.
fn rubble(mut cells: CutMask, queue: &mut VecDeque<CutMask>) {
    if cells.len() <= SOLID_LIMIT {
        queue.push_back(cells);
        return;
    }
    let (lo, hi) = cells
        .iter()
        .fold((IVec3::MAX, IVec3::MIN), |(lo, hi), &(p, _)| {
            (lo.min(p), hi.max(p))
        });
    let axis = (hi - lo).max_position();
    let a = (axis + 1) % 3;
    let b = (axis + 2) % 3;
    let slope = if (lo[a] + hi[b]) & 1 == 0 { 3 } else { -3 };
    let mid = cells.len() / 2;
    cells.select_nth_unstable_by_key(mid, |&(p, _)| {
        // A coherent seam leaves broad contact faces. Per-voxel noise
        // turns each side into hundreds of interlocking collider boxes.
        let u = p[a].div_euclid(4);
        let v = p[b].div_euclid(4);
        let grain = ((u * 17) ^ (v * 37) ^ (u * v)) & 3;
        let plane = 3 * p[axis] + slope * u - 2 * v + grain;
        (plane, p.to_array())
    });
    let high = cells.split_off(mid);
    rubble(high, queue);
    rubble(cells, queue);
}
