//! Build one compound per populated chunk. Keep exact run interiors and cavities.
use crate::rp;
use glam::{IVec2, IVec3};
use roxlap_core::{
    GridView,
    world_query::{Cube, getcube},
};
use roxlap_formats::vxl::Vxl;
use roxlap_scene::{CHUNK_SIZE_Z, Solidity, VoxColor};

#[derive(Clone, Copy)]
struct Block {
    lo: IVec3,
    hi: IVec3, // exclusive
}

impl Block {
    fn part(self, scale: f64) -> (rp::Pose, rp::SharedShape) {
        let half = (self.hi - self.lo).as_dvec3() * (0.5 * scale);
        let center = (self.hi + self.lo).as_dvec3() * (0.5 * scale);
        (
            rp::Pose::from_translation(crate::raw(center)),
            rp::SharedShape::cuboid(half.x, half.y, half.z),
        )
    }
}

// Merge only full matching faces. Sort on the fixed rectangle, then the moving edge.
fn merge(blocks: &mut Vec<Block>, axis: usize) {
    let other = 1 - axis;
    let face = |b: &Block| (b.lo.z, b.hi.z, b.lo[other], b.hi[other]);
    blocks.sort_unstable_by_key(|b| (face(b), b.lo[axis]));
    blocks.dedup_by(|next, last| {
        if face(next) != face(last) || last.hi[axis] != next.lo[axis] {
            return false;
        }
        last.hi[axis] = next.hi[axis];
        true
    });
}

fn runs(v: &Vxl, policy: Solidity) -> Vec<Block> {
    let view = GridView::from_single_vxl(v);
    let mut blocks = Vec::new();
    let end = CHUNK_SIZE_Z as i32 - i32::from(!policy.bedrock_blocks);
    for y in 0..v.vsid {
        for x in 0..v.vsid {
            let at = IVec2::new(x as i32, y as i32);
            view.for_each_run(x, y, |top, bot| {
                let mut start = top;
                let stop = bot.min(end);
                let mut emit = |from, to| {
                    if from < to {
                        blocks.push(Block {
                            lo: at.extend(from),
                            hi: (at + IVec2::ONE).extend(to),
                        });
                    }
                };
                if let Some(pass) = policy.passable {
                    for z in top..stop {
                        let cube = getcube(&v.data, &v.column_offset, v.vsid, at.x, at.y, z);
                        if matches!(cube, Cube::Color(rgb) if pass(VoxColor(rgb))) {
                            emit(start, z);
                            start = z + 1;
                        }
                    }
                }
                emit(start, stop);
            });
        }
    }
    blocks
}

pub(super) fn build(v: &Vxl, policy: Solidity, scale: f64) -> Option<rp::SharedShape> {
    let mut blocks = runs(v, policy);
    if blocks.is_empty() {
        return None;
    }
    merge(&mut blocks, 0);
    merge(&mut blocks, 1);
    let parts = blocks.into_iter().map(|b| b.part(scale)).collect();
    Some(rp::SharedShape::compound(parts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_scene::{Grid, GridTransform};

    #[test]
    fn exact_boxes_keep_a_gap_and_merge_rectangles_touching_the_chunk_edges() {
        let mut grid = Grid::new(GridTransform::identity());
        for x in [0, 5] {
            grid.set_rect(
                IVec3::new(x, 0, 0),
                IVec3::new(x + 2, 3, 1),
                Some(VoxColor(0x80aa_9933)),
            );
        }
        let shape = build(grid.chunk(IVec3::ZERO).unwrap(), Solidity::default(), 0.5).unwrap();
        let parts = shape.as_compound().unwrap().shapes();
        assert_eq!(parts.len(), 2);
        for (pose, part) in parts {
            let b = part.compute_aabb(pose);
            assert_eq!(b.maxs - b.mins, rp::Vector::new(1.5, 2., 1.));
            assert!(b.mins == rp::Vector::ZERO || b.mins == rp::Vector::X * 2.5);
        }
    }
}
