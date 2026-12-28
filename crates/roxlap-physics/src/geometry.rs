//! Build one compound per populated chunk. Keep exact run interiors and cavities.
mod fracture;
mod pages;
mod proxy;
use std::sync::Arc;
mod volume;
pub use fracture::VoxelPiece;
pub use volume::VoxelVolume;

use crate::rp;
use glam::{DVec3, IVec2, IVec3};
use roxlap_core::{
    GridView,
    world_query::{Cube, getcube},
};
use roxlap_formats::vxl::Vxl;
use roxlap_scene::{CHUNK_SIZE_Z, Solidity, VoxColor};

#[derive(Clone, Copy, Debug)]
struct Block {
    lo: IVec3,
    hi: IVec3, // exclusive
}

impl Block {
    // Before box merging each block is a single vertical run.
    fn cells(self) -> impl Iterator<Item = IVec3> {
        (self.lo.z..self.hi.z).map(move |z| self.lo.with_z(z))
    }

    fn part(self, scale: f64, pivot: DVec3) -> (rp::Pose, rp::SharedShape) {
        let half = (self.hi - self.lo).as_dvec3() * (0.5 * scale);
        let center = ((self.hi.as_dvec3() + self.lo.as_dvec3()) * 0.5 - pivot) * scale;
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
    region(
        v,
        policy,
        IVec3::ZERO,
        IVec3::new(v.vsid as i32, v.vsid as i32, CHUNK_SIZE_Z as i32),
    )
}

fn region(v: &Vxl, policy: Solidity, lo: IVec3, hi: IVec3) -> Vec<Block> {
    let view = GridView::from_single_vxl(v);
    let mut blocks = Vec::new();
    let end =
        hi.z.min(CHUNK_SIZE_Z as i32 - i32::from(!policy.bedrock_blocks));
    for y in lo.y..hi.y {
        for x in lo.x..hi.x {
            let at = IVec2::new(x, y);
            view.for_each_run(x as u32, y as u32, |top, bot| {
                let top = top.max(lo.z);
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

pub(super) const PAGE: i32 = 16;

pub(super) fn page(v: &Vxl, policy: Solidity, scale: f64, lo: IVec3) -> Option<rp::SharedShape> {
    compound(
        region(v, policy, lo, lo + IVec3::splat(PAGE)),
        scale,
        DVec3::ZERO,
    )
}

pub(super) fn terrain_shapes(
    v: &Vxl,
    policy: Solidity,
    scale: f64,
    paged: bool,
) -> Vec<(IVec3, rp::SharedShape)> {
    if !paged {
        return build(v, policy, scale)
            .into_iter()
            .map(|s| (IVec3::ZERO, s))
            .collect();
    }
    // Slice each solid column once. Empty pages never get a collider.
    let mut pages = std::collections::BTreeMap::<_, Vec<Block>>::new();
    for mut run in runs(v, policy) {
        while run.lo.z < run.hi.z {
            let at = run.lo / PAGE * PAGE;
            let hi = run.hi.with_z(run.hi.z.min(at.z + PAGE));
            pages
                .entry(at.to_array())
                .or_default()
                .push(Block { lo: run.lo, hi });
            run.lo.z = hi.z;
        }
    }
    pages
        .into_iter()
        .map(|(key, blocks)| {
            (
                IVec3::from_array(key),
                compound(blocks, scale, DVec3::ZERO).unwrap(),
            )
        })
        .collect()
}

pub(super) fn build(v: &Vxl, policy: Solidity, scale: f64) -> Option<rp::SharedShape> {
    compound(runs(v, policy), scale, DVec3::ZERO)
}

// Try both horizontal orders on irregular voxel pages. Only full matching
// faces merge, so neither order bridges cavities. Keep ties stable. Avoid
// copying unbounded inputs from a full, unpaged terrain bake.
fn compact(mut runs: Vec<Block>) -> Vec<Block> {
    let alternate = (4..=PAGE.pow(3) as usize)
        .contains(&runs.len())
        .then(|| runs.clone());
    merge(&mut runs, 0);
    merge(&mut runs, 1);
    if runs.len() > 2
        && let Some(mut yx) = alternate
    {
        merge(&mut yx, 1);
        merge(&mut yx, 0);
        if yx.len() < runs.len() {
            return yx;
        }
    }
    runs
}

fn compound(blocks: Vec<Block>, scale: f64, pivot: DVec3) -> Option<rp::SharedShape> {
    if blocks.is_empty() {
        return None;
    }
    let blocks = compact(blocks);
    let parts = blocks.into_iter().map(|b| b.part(scale, pivot)).collect();
    Some(rp::SharedShape::compound(parts))
}

#[derive(Debug)]
pub(super) struct Solid {
    pub(super) shape: rp::SharedShape,
    pub(super) count: u32,
    runs: Box<[Block]>,
}

impl Solid {
    fn new(mut runs: Vec<Block>, pivot: DVec3, scale: f64) -> Arc<Self> {
        runs.sort_unstable_by_key(|b| (b.lo.y, b.lo.x, b.lo.z));
        let count = runs.iter().map(|b| (b.hi.z - b.lo.z) as u32).sum();
        let shape = compound(runs.clone(), scale, pivot).expect("nonempty solid");
        Arc::new(Self {
            shape,
            count,
            runs: runs.into_boxed_slice(),
        })
    }
}

/// A solid voxel snapshot with a fixed local pivot. Clones share the baked boxes.
#[derive(Clone)]
pub struct VoxelShape {
    pub(super) parts: Arc<[Arc<Solid>]>,
    pub(crate) pivot: DVec3,
    pub(crate) scale: f64,
    count: u32,
}

/// Surface hit in the source volume's local voxel coordinates.
#[derive(Debug, Clone, Copy)]
pub struct VoxelHit {
    /// Occupied cell to remove.
    pub cell: IVec3,
    /// Outward local face normal. Add this to `cell` to build on the face.
    pub normal: IVec3,
    /// Distance from the ray origin in world units.
    pub distance: f64,
}

impl VoxelShape {
    /// Bake a prop from one scene chunk. The pivot is in chunk-local voxel units.
    /// The implicit bedrock layer is excluded. Empty chunks return `None`.
    ///
    /// # Errors
    /// Requires a finite pivot and a finite positive world size per voxel.
    pub fn from_chunk(v: &Vxl, pivot: DVec3, scale: f64) -> std::io::Result<Option<Self>> {
        if !pivot.is_finite() || !crate::positive(scale) {
            return Err(crate::invalid("invalid voxel pivot or scale"));
        }
        Ok(Self::from_runs(runs(v, Solidity::default()), pivot, scale))
    }

    fn from_runs(blocks: Vec<Block>, pivot: DVec3, scale: f64) -> Option<Self> {
        (!blocks.is_empty())
            .then(|| Self::assembled(vec![Solid::new(blocks, pivot, scale)], pivot, scale))
    }

    fn assembled(parts: Vec<Arc<Solid>>, pivot: DVec3, scale: f64) -> Self {
        let count = parts.iter().map(|p| p.count).sum();
        Self {
            parts: parts.into(),
            pivot,
            scale,
            count,
        }
    }

    fn runs(&self) -> impl Iterator<Item = &Block> {
        self.parts.iter().flat_map(|p| p.runs.iter())
    }

    fn first_cell(&self) -> (i32, i32, i32) {
        self.parts
            .iter()
            .map(|p| {
                let lo = p.runs[0].lo;
                (lo.y, lo.x, lo.z)
            })
            .min()
            .unwrap()
    }

    /// Occupied cells, including those hidden inside the model.
    #[must_use]
    pub fn count(&self) -> u32 {
        self.count
    }

    /// Full merged boxes touching a closed query region in body-local world
    /// units, with the pivot offset applied. Even if simulation uses a debris
    /// proxy, these bounds follow the exact solid and preserve openings.
    pub fn local_boxes_in(&self, min: DVec3, max: DVec3) -> impl Iterator<Item = [DVec3; 2]> + '_ {
        let overlaps = move |a: &rp::Aabb| {
            crate::vec(a.mins).cmple(max).all() && crate::vec(a.maxs).cmpge(min).all()
        };
        // The compound already stores the translated AABBs of its component
        // cuboids. Reject whole voxel pages before visiting individual boxes.
        self.parts
            .iter()
            .map(|part| part.shape.as_compound().expect("voxel compound"))
            .filter(move |page| overlaps(page.local_aabb()))
            .flat_map(rapier3d_f64::geometry::Compound::aabbs)
            .filter(move |a| overlaps(a))
            .map(|a| [crate::vec(a.mins), crate::vec(a.maxs)])
    }

    /// Axis-aligned extent of the solid in body-local world units, including
    /// the pivot offset. Independent of any simplified simulation collider.
    #[must_use]
    pub fn local_bounds(&self) -> [DVec3; 2] {
        let bounds = |part: &Arc<Solid>| {
            let aabb = part.shape.compute_local_aabb();
            [crate::vec(aabb.mins), crate::vec(aabb.maxs)]
        };
        self.parts
            .iter()
            .map(bounds)
            .reduce(|[a, b], [c, d]| [a.min(c), b.max(d)])
            .expect("a baked voxel shape contains at least one solid")
    }

    /// Pick this model at a body pose, even if its simulation uses a simpler collider.
    /// Rays starting inside solids have no entry face and return `None`.
    #[must_use]
    pub fn pick(
        &self,
        body: crate::BodyState,
        origin: DVec3,
        direction: DVec3,
        range: f64,
    ) -> Option<VoxelHit> {
        if !origin.is_finite() || !crate::positive(range) {
            return None;
        }
        let inv = body.rotation.conjugate();
        let start = inv * (origin - body.position);
        let dir = inv * direction.try_normalize()?;
        let ray = rp::Ray::new(crate::raw(start), crate::raw(dir));
        let hit = self
            .parts
            .iter()
            .filter_map(|p| p.shape.cast_local_ray_and_get_normal(&ray, range, true))
            .min_by(|a, b| a.time_of_impact.total_cmp(&b.time_of_impact))?;
        let normal = crate::vec(hit.normal).round().as_ivec3();
        if normal == IVec3::ZERO {
            return None;
        }
        let distance = hit.time_of_impact;
        let point = self.pivot + (start + dir * distance) / self.scale;
        let cell = (point - normal.as_dvec3() * 1e-6).floor().as_ivec3();
        Some(VoxelHit {
            cell,
            normal,
            distance,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_scene::{Grid, GridTransform};

    #[test]
    fn local_bounds_include_disconnected_solids_scale_and_pivot() {
        let mut grid = Grid::new(GridTransform::identity());
        for v in [IVec3::new(-4, 1, 7), IVec3::new(105, 5, 2)] {
            grid.set_voxel(v, Some(VoxColor(0x80aa_9933)));
        }
        let shape = VoxelVolume::from_grid(&grid)
            .bake(DVec3::splat(1.), 2.)
            .unwrap()
            .unwrap();
        let [lo, hi] = shape.local_bounds();
        let mut boxes = shape.local_boxes_in(lo, hi).collect::<Vec<_>>();
        let corner = DVec3::new(-8., 2., 14.);
        assert_eq!(shape.local_boxes_in(corner, corner).count(), 1);
        assert_eq!(
            shape.local_boxes_in(DVec3::ZERO, DVec3::splat(1.)).count(),
            0
        );
        boxes.sort_by(|a, b| a[0].x.total_cmp(&b[0].x));
        assert_eq!(
            boxes,
            [
                [DVec3::new(-10., 0., 12.), DVec3::new(-8., 2., 14.)],
                [DVec3::new(208., 8., 2.), DVec3::new(210., 10., 4.)],
            ]
        );
        assert_eq!(
            shape.local_bounds(),
            [DVec3::new(-10., 0., 2.), DVec3::new(210., 10., 14.)]
        );
    }

    #[test]
    fn page_uses_the_smaller_exact_cover_for_a_t_junction_on_either_axis() {
        for (long, side) in [(IVec3::X, IVec3::Y), (IVec3::Y, IVec3::X)] {
            let mut grid = Grid::new(GridTransform::identity());
            let center = IVec3::splat(4);
            let color = Some(VoxColor(0x80aa_9933));
            grid.set_rect(center - long, center + long, color);
            grid.set_voxel(center + side, color);
            let chunk = grid.chunk(IVec3::ZERO).unwrap();
            let shape = page(chunk, Solidity::default(), 1., IVec3::ZERO).unwrap();
            let baked = terrain_shapes(chunk, Solidity::default(), 1., true);
            let prop = VoxelVolume::from_grid(&grid)
                .bake(DVec3::ZERO, 1.)
                .unwrap()
                .unwrap();
            for collider in [&shape, &baked[0].1, &prop.parts[0].shape] {
                let boxes = collider.as_compound().unwrap().shapes();
                assert_eq!(boxes.len(), 2);
                for i in -1..=1 {
                    for j in -1..=1 {
                        let p = center + long * i + side * j;
                        let point = crate::raw(p.as_dvec3() + 0.5);
                        let covered = boxes
                            .iter()
                            .filter(|(pose, b)| {
                                let aabb = b.compute_aabb(pose);
                                point.cmpge(aabb.mins).all() && point.cmple(aabb.maxs).all()
                            })
                            .count();
                        assert_eq!(covered, usize::from(grid.voxel_solid(p)));
                    }
                }
            }
        }
    }

    #[test]
    fn equal_box_counts_keep_the_original_horizontal_contact_seam() {
        let mut grid = Grid::new(GridTransform::identity());
        let p = IVec3::splat(4);
        for d in [IVec3::X, IVec3::Y] {
            grid.set_rect(p - d, p + d, Some(VoxColor(0x80aa_9933)));
        }
        let shape = page(
            grid.chunk(IVec3::ZERO).unwrap(),
            Solidity::default(),
            1.,
            IVec3::ZERO,
        )
        .unwrap();
        let parts = shape.as_compound().unwrap().shapes();
        assert_eq!(parts.len(), 3);
        assert!(parts.iter().any(|(pose, part)| {
            let b = part.compute_aabb(pose);
            b.maxs - b.mins == crate::raw(DVec3::new(3., 1., 1.))
        }));
    }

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
