//! A wing can lose several storeys in a single solve. Publish complete
//! members from the ground up, keeping direct mask planning off the hot path
//! for the rest of the wing. Labels still split disconnected rigid bodies.
use super::{super::CutMask, FractureAction, Grid, IVec3, LEVELS, Member, frame, label};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, VecDeque},
};

const TARGET: usize = 4800;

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

pub(in super::super) fn batches(loose: &[IVec3], g: &Grid) -> VecDeque<CutMask> {
    let mut groups = BTreeMap::<_, CutMask>::new();
    for &p in loose {
        let kind = label(p);
        let mask = groups.entry(member(p, kind)).or_default();
        mask.push((p, FractureAction::Detach(kind as u16)));
        super::courtyard::trim(g, p, mask);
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
