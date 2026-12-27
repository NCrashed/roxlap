//! Multi-chunk edit API on [`Grid`].
//!
//! Region-shape edit operations ([`Grid::set_voxel`],
//! [`Grid::set_rect`], [`Grid::set_sphere`]) take grid-local voxel
//! coordinates spanning any number of chunks. The implementation:
//!
//! 1. Computes the chunk index range the operation touches.
//! 2. For each chunk in that range, intersects the edit region
//!    with the chunk's voxel footprint and translates to
//!    chunk-local coordinates.
//! 3. Calls the corresponding [`roxlap_formats::edit`] primitive
//!    with the per-chunk slice of the edit.
//!
//! Implicit-air chunks are materialised on demand via
//! [`Grid::ensure_chunk`] when the operation inserts voxels
//! (`color = Some(_)`); pure-carve operations (`color = None`)
//! skip materialisation for chunks that don't already exist —
//! carving from already-air voxels is a no-op.

use std::collections::BTreeMap;

use glam::IVec3;
use roxlap_formats::color::VoxColor;
use roxlap_formats::edit::{
    ScumCtx, Vspan, insslab, set_cube, set_rect, set_rect_with_colfunc, set_spans_with_colfunc,
    set_sphere, set_sphere_with_colfunc,
};

use crate::Grid;
use roxlap_formats::vxl::Vxl;

use crate::addr::{CHUNK_SIZE, GridLocalPos, voxel_split};

/// Re-export of [`roxlap_formats::edit::SpanOp`] so scene callers can
/// name the add-vs-carve flag without depending on `roxlap-formats`
/// directly. Used by [`Grid::set_sphere_with_colfunc`] /
/// [`Grid::set_rect_with_colfunc`].
pub use roxlap_formats::edit::SpanOp;

/// One column of a batched edit: where it is, the inclusive z span to
/// fill, and what colour to fill it. See [`Grid::set_columns`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ColumnSpan {
    /// Grid-local column, across.
    pub x: i32,
    /// …and along.
    pub y: i32,
    /// Bottom of the span, in grid-local voxels; inclusive.
    pub z0: i32,
    /// …and its top, also inclusive.
    pub z1: i32,
    /// What the span is filled with.
    pub color: VoxColor,
}

impl Grid {
    /// Set or carve a single voxel at grid-local coordinate
    /// `voxel`. `color = Some(c)` inserts a solid voxel of colour
    /// `c`; `color = None` carves to air.
    ///
    /// Inserting in an implicit-air chunk materialises that chunk
    /// (allocates a fresh [`Vxl`]); carving from a missing chunk
    /// is a no-op.
    ///
    /// [`Vxl`]: roxlap_formats::vxl::Vxl
    pub fn set_voxel(&mut self, voxel: IVec3, color: Option<VoxColor>) {
        let (chunk, at) = voxel_split(voxel);
        let at = at.as_ivec3();
        self.edit_chunk(chunk, op_for(color), at, at, |vxl| {
            set_cube(vxl, at.x, at.y, at.z, color);
        });
    }

    /// Run `edit` on one chunk and record the change. `lo..=hi` is the
    /// chunk-local extent of the edit; it may reach outside the chunk.
    ///
    /// Inserts materialise a missing chunk. Carves skip it, since implicit
    /// air has nothing to remove, and leave its version alone.
    fn edit_chunk(
        &mut self,
        idx: IVec3,
        op: SpanOp,
        lo: IVec3,
        hi: IVec3,
        edit: impl FnOnce(&mut Vxl),
    ) {
        // S6.2: any edit invalidates the billboard impostor cache; the
        // next Far-tier render rebuilds it.
        self.billboards = None;
        let vxl = if op == SpanOp::Insert {
            self.ensure_chunk(idx)
        } else if let Some(vxl) = self.chunk_mut(idx) {
            vxl
        } else {
            return;
        };
        edit(vxl);
        // PF.12 — one voxel wider: an edit rewrites the exposed-face
        // records of the adjacent columns too.
        self.bump_chunk_version_bbox(idx, (lo - 1).max(IVec3::ZERO), (hi + 1).min(CHUNK_SIZE - 1));
    }

    /// Carve an unordered set of grid-local cells. Duplicate cells are harmless.
    /// The callback supplies colours for newly exposed interiors in grid-local
    /// coordinates. Each existing chunk is edited and invalidated once.
    pub fn carve_cells_with_colfunc(
        &mut self,
        cells: &[IVec3],
        mut paint: impl FnMut(IVec3) -> VoxColor,
    ) {
        let mut chunks = BTreeMap::<_, Vec<_>>::new();
        for &p in cells {
            let (chunk, local) = voxel_split(p);
            chunks.entry(chunk.to_array()).or_default().push(local);
        }
        for (key, mut list) in chunks {
            let idx = IVec3::from_array(key);
            let origin = idx * CHUNK_SIZE;
            list.sort_unstable_by_key(|p| (p.y, p.x, p.z));
            list.dedup();
            let mut lo = CHUNK_SIZE;
            let mut hi = IVec3::ZERO;
            let mut spans = Vec::new();
            for run in list.chunk_by(|a, b| *a + glam::UVec3::Z == *b) {
                let first = run[0];
                let last = run[run.len() - 1];
                lo = lo.min(first.as_ivec3());
                hi = hi.max(last.as_ivec3());
                spans.push(Vspan {
                    x: first.x,
                    y: first.y,
                    z0: first.z as u8,
                    z1: last.z as u8,
                });
            }
            self.edit_chunk(idx, SpanOp::Carve, lo, hi, |vxl| {
                set_spans_with_colfunc(vxl, &spans, SpanOp::Carve, |x, y, z| {
                    paint(origin + IVec3::new(x, y, z))
                });
                let levels = vxl.mip_count();
                if levels > 1 {
                    vxl.remip_bbox(lo.x, lo.y, hi.x, hi.y, levels);
                }
            });
        }
    }

    /// Write z spans, usually one per column, in a single edit batch.
    ///
    /// **What a terrain of reliefs needs, and what a rect cannot say.**
    /// Ground whose surface is not flat is a height per column, so writing
    /// it through [`set_rect`](Self::set_rect) is one call per column --
    /// and each of those opens its own edit context, which allocates and
    /// zeroes a row cache as wide as the chunk. Seven kilobytes of setup
    /// to write three voxels, paid millions of times while a map loads.
    /// Measured over one cell of sixteen by sixteen sub-columns, the
    /// per-column calls cost 45x what the same voxels cost written
    /// together.
    ///
    /// So this opens one context per chunk and walks the columns through
    /// it. Order does not matter to the caller: the context reads its rows
    /// forward and never back, so the batch is sorted here into the order
    /// it wants.
    ///
    /// Spans are inclusive on both ends and given in grid-local voxels; a
    /// column crossing a chunk boundary in z is split. Missing chunks are
    /// materialised -- this only ever inserts, since a carve has no colour
    /// to carry and [`set_rect`](Self::set_rect) already says it in one
    /// call.
    pub fn set_columns(&mut self, cols: &[ColumnSpan]) {
        // Chunk-local spans, grouped by the chunk they land in.
        let mut by_chunk: BTreeMap<[i32; 3], Vec<ColumnSpan>> = BTreeMap::new();
        for c in cols {
            let (z0, z1) = (c.z0.min(c.z1), c.z0.max(c.z1));
            for_each_chunk(
                IVec3::new(c.x, c.y, z0),
                IVec3::new(c.x, c.y, z1),
                |idx, lo, hi| {
                    by_chunk
                        .entry(idx.to_array())
                        .or_default()
                        .push(ColumnSpan {
                            x: lo.x,
                            y: lo.y,
                            z0: lo.z,
                            z1: hi.z,
                            color: c.color,
                        });
                },
            );
        }

        for (idx, mut list) in by_chunk {
            // The context walks its rows forward and never back.
            list.sort_by_key(|c| (c.y, c.x));
            let (mut lo, mut hi) = (IVec3::MAX, IVec3::MIN);
            for c in &list {
                lo = lo.min(IVec3::new(c.x, c.y, c.z0));
                hi = hi.max(IVec3::new(c.x, c.y, c.z1));
            }
            self.edit_chunk(IVec3::from_array(idx), SpanOp::Insert, lo, hi, |vxl| {
                let mut ctx = ScumCtx::new(vxl);
                // Set once for the whole batch: rebuilding it per column
                // would be an allocation each. Where spans of one column
                // overlap, the first has written the voxel already.
                ctx.set_colfunc(|x, y, z| {
                    let first = list.partition_point(|c| (c.y, c.x) < (y, x));
                    let column = list[first..].iter().take_while(|c| (c.y, c.x) == (y, x));
                    let mut color = VoxColor(0);
                    for c in column {
                        color = c.color;
                        if (c.z0..=c.z1).contains(&z) {
                            break;
                        }
                    }
                    color
                });
                for c in &list {
                    ctx.with_column(c.x, c.y, |spans| insslab(spans, c.z0, c.z1 + 1));
                }
                ctx.finish();
            });
        }
    }

    /// Set or carve an axis-aligned box `[lo, hi]` in grid-local
    /// voxel coordinates. Inclusive on both ends, like
    /// [`roxlap_formats::edit::set_rect`].
    ///
    /// The box is decomposed per chunk: each touched chunk receives
    /// a `set_rect` call with the box clipped to its footprint and
    /// translated to chunk-local. Inserts materialise missing
    /// chunks; carves skip them.
    ///
    /// `lo` and `hi` may be in any order on each axis — the
    /// decomposition normalises them.
    ///
    /// One box, one edit context. A surface that is NOT flat wants
    /// [`set_columns`](Self::set_columns) instead: written through here it
    /// is a call per column, and the context each of those opens is then
    /// the whole cost.
    pub fn set_rect(&mut self, lo: IVec3, hi: IVec3, color: Option<VoxColor>) {
        for_each_chunk(lo.min(hi), lo.max(hi), |idx, lo, hi| {
            self.edit_chunk(idx, op_for(color), lo, hi, |vxl| {
                set_rect(vxl, lo.into(), hi.into(), color);
            });
        });
    }

    /// Set or carve a sphere of voxels at grid-local centre
    /// `centre` with the given `radius`. Euclidean distance, like
    /// [`roxlap_formats::edit::set_sphere`].
    ///
    /// The bounding box of the sphere is enumerated chunk by chunk;
    /// each touched chunk receives a `set_sphere` call with the
    /// centre re-expressed in chunk-local coords (the per-chunk
    /// call clips the sphere to the chunk's footprint internally).
    /// Chunks the sphere doesn't actually reach get materialised
    /// only if `color.is_some()` and they fall within the AABB —
    /// the per-chunk `set_sphere` is a no-op for non-overlapping
    /// chunks but the materialisation cost remains. A subsequent
    /// pre-pass that filters chunks against `radius²` could avoid
    /// this; out of scope for v1.
    pub fn set_sphere(&mut self, centre: IVec3, radius: u32, color: Option<VoxColor>) {
        let (lo, hi) = sphere_bounds(centre, radius);
        for_each_chunk(lo, hi, |idx, lo, hi| {
            let centre = centre - idx * CHUNK_SIZE;
            self.edit_chunk(idx, op_for(color), lo, hi, |vxl| {
                set_sphere(vxl, centre.into(), radius, color);
            });
        });
    }

    /// Carve or insert a sphere with a per-voxel colour callback —
    /// the colfunc counterpart of [`Grid::set_sphere`], forwarding to
    /// [`roxlap_formats::edit::set_sphere_with_colfunc`].
    ///
    /// Use this (with [`SpanOp::Carve`]) to control the colour of the
    /// interior surface a carve newly exposes: a plain `set_sphere`
    /// carve inherits the nearest original colour of the column
    /// (CT.6), whereas this lets the closure return a crater colour, a
    /// depth gradient, jitter, or a texture lookup. With
    /// [`SpanOp::Insert`] the closure colours the inserted voxels.
    ///
    /// `colfunc(x, y, z)` receives **grid-local** voxel coordinates
    /// (not chunk-local) and returns a voxlap-packed BGRA colour as
    /// `i32` — the per-chunk decomposition translates coordinates back
    /// to grid-local before invoking the closure, so a position- or
    /// depth-dependent colour stays continuous across chunk seams.
    ///
    /// Like [`Grid::set_sphere`]: [`SpanOp::Insert`] materialises
    /// missing chunks; [`SpanOp::Carve`] skips chunks that don't yet
    /// exist (carving implicit air is a no-op).
    pub fn set_sphere_with_colfunc<F>(
        &mut self,
        centre: IVec3,
        radius: u32,
        op: SpanOp,
        mut colfunc: F,
    ) where
        F: FnMut(i32, i32, i32) -> VoxColor,
    {
        let (lo, hi) = sphere_bounds(centre, radius);
        for_each_chunk(lo, hi, |idx, lo, hi| {
            let origin = idx * CHUNK_SIZE;
            let centre = centre - origin;
            self.edit_chunk(idx, op, lo, hi, |vxl| {
                set_sphere_with_colfunc(vxl, centre.into(), radius, op, |x, y, z| {
                    colfunc(origin.x + x, origin.y + y, origin.z + z)
                });
            });
        });
    }

    /// Carve or insert an axis-aligned box `[lo, hi]` (inclusive) with
    /// a per-voxel colour callback — the colfunc counterpart of
    /// [`Grid::set_rect`], forwarding to
    /// [`roxlap_formats::edit::set_rect_with_colfunc`]. See
    /// [`Grid::set_sphere_with_colfunc`] for the coordinate and
    /// chunk-materialisation contract; `colfunc` likewise receives
    /// grid-local coordinates.
    pub fn set_rect_with_colfunc<F>(&mut self, lo: IVec3, hi: IVec3, op: SpanOp, mut colfunc: F)
    where
        F: FnMut(i32, i32, i32) -> VoxColor,
    {
        for_each_chunk(lo.min(hi), lo.max(hi), |idx, lo, hi| {
            let origin = idx * CHUNK_SIZE;
            self.edit_chunk(idx, op, lo, hi, |vxl| {
                set_rect_with_colfunc(vxl, lo.into(), hi.into(), op, |x, y, z| {
                    colfunc(origin.x + x, origin.y + y, origin.z + z)
                });
            });
        });
    }
}

/// A colour inserts, no colour carves.
fn op_for(color: Option<VoxColor>) -> SpanOp {
    if color.is_some() {
        SpanOp::Insert
    } else {
        SpanOp::Carve
    }
}

/// The inclusive box around a sphere.
#[allow(clippy::cast_possible_wrap)]
fn sphere_bounds(centre: IVec3, radius: u32) -> (IVec3, IVec3) {
    (centre - radius as i32, centre + radius as i32)
}

/// Split the inclusive grid-local box `lo..=hi` over the chunks it touches:
/// `f` gets each chunk's index and its part of the box, chunk-local.
fn for_each_chunk(lo: IVec3, hi: IVec3, mut f: impl FnMut(IVec3, IVec3, IVec3)) {
    let (first, last) = (voxel_split(lo).0, voxel_split(hi).0);
    for z in first.z..=last.z {
        for y in first.y..=last.y {
            for x in first.x..=last.x {
                let idx = IVec3::new(x, y, z);
                let origin = idx * CHUNK_SIZE;
                f(
                    idx,
                    (lo - origin).max(IVec3::ZERO),
                    (hi - origin).min(CHUNK_SIZE - 1),
                );
            }
        }
    }
}

/// Convenience: forward a [`GridLocalPos`]-style decomposition
/// back to [`voxel_global`] for callers that already hold one.
/// Stays here rather than in [`crate::addr`] because it's only
/// useful in the edit-API call shape.
///
/// [`voxel_global`]: crate::addr::voxel_global
#[must_use]
pub fn voxel_at(local: &GridLocalPos) -> IVec3 {
    crate::addr::voxel_global(local.chunk, local.voxel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CHUNK_SIZE_XY;
    use crate::GridTransform;
    use crate::chunks::tests::voxel_is_solid;

    const TEST_COL: VoxColor = VoxColor(0x80_aa_bb_cc);

    #[test]
    fn carving_sparse_cells_preserves_gaps_mips_and_grid_coordinates() {
        let mut g = Grid::new(GridTransform::identity());
        let p = IVec3::new(-8, 6, 40);
        g.set_rect(p - IVec3::splat(4), p + IVec3::splat(4), Some(TEST_COL));
        let chunk = IVec3::NEG_X;
        let v = g.chunk_mut(chunk).unwrap();
        v.generate_mips(3);
        let before = g.chunk_version(chunk);
        let fresh = VoxColor(0x80_ff_80_00);
        let gap = p + IVec3::Z;
        let missing = IVec3::new(8, 4, 20);
        g.carve_cells_with_colfunc(&[p + IVec3::Z * 2, p, p, missing, p - IVec3::Z], |q| {
            assert!(q.x < 0);
            fresh
        });
        assert!(g.chunk(IVec3::ZERO).is_none());
        assert_eq!(g.chunk_version(chunk), before + 1);
        assert!(g.voxel_solid(gap));
        assert_eq!(g.voxel_color(gap), Some(fresh));
        for z in [-1, 0, 2] {
            assert!(!g.voxel_solid(p + IVec3::Z * z));
        }
        let v = g.chunk(chunk).unwrap();
        assert_eq!(v.mip_count(), 3);
    }

    #[test]
    fn set_voxel_inserts_in_correct_chunk() {
        // Voxel at grid-local (5, 6, 7) sits in chunk (0, 0, 0)
        // at local (5, 6, 7).
        let mut g = Grid::new(GridTransform::identity());
        g.set_voxel(IVec3::new(5, 6, 7), Some(TEST_COL));
        let vxl = g.chunk(IVec3::ZERO).expect("chunk created");
        assert!(voxel_is_solid(vxl, 5, 6, 7));
        // Adjacent voxel still air.
        assert!(!voxel_is_solid(vxl, 5, 6, 8));
        assert_eq!(g.chunk_count(), 1);
    }

    #[test]
    fn set_voxel_negative_coords_use_neg_chunk() {
        // Voxel (-1, 0, 0) sits in chunk (-1, 0, 0) at local
        // (CHUNK_SIZE_XY - 1, 0, 0).
        let mut g = Grid::new(GridTransform::identity());
        g.set_voxel(IVec3::new(-1, 0, 0), Some(TEST_COL));
        assert!(g.chunk(IVec3::new(-1, 0, 0)).is_some());
        let vxl = g.chunk(IVec3::new(-1, 0, 0)).unwrap();
        assert!(voxel_is_solid(vxl, CHUNK_SIZE_XY - 1, 0, 0));
        // Chunk (0, 0, 0) was NOT created.
        assert!(g.chunk(IVec3::ZERO).is_none());
    }

    #[test]
    fn set_voxel_carve_then_insert_round_trips() {
        let mut g = Grid::new(GridTransform::identity());
        g.set_voxel(IVec3::new(10, 10, 10), Some(TEST_COL));
        assert!(voxel_is_solid(g.chunk(IVec3::ZERO).unwrap(), 10, 10, 10));
        g.set_voxel(IVec3::new(10, 10, 10), None);
        assert!(!voxel_is_solid(g.chunk(IVec3::ZERO).unwrap(), 10, 10, 10));
    }

    #[test]
    fn set_voxel_carve_in_missing_chunk_is_noop() {
        // Carving in a chunk that doesn't exist should NOT create
        // it (it's already implicit-air; nothing to do).
        let mut g = Grid::new(GridTransform::identity());
        g.set_voxel(IVec3::new(5, 5, 5), None);
        assert_eq!(g.chunk_count(), 0);
    }

    /// AO regression on real `set_rect` geometry (floor + pillar): AO must
    /// darken **only concave** edges — the pillar's convex top + its flat
    /// vertical faces (above the floor contact) stay open; only the floor /
    /// pillar-base contact occludes. Guards the "pillow border on every edge"
    /// bug (the estnorm normal tilts near a convex edge and used to count the
    /// voxel's own folded surface as occlusion).
    #[test]
    fn ao_only_concave_on_setrect_pillar() {
        let mut g = Grid::new(GridTransform::identity());
        g.set_rect(
            IVec3::new(0, 0, 60),
            IVec3::new(64, 64, 63),
            Some(VoxColor(0x80_4d_8a_3a)),
        ); // floor z60..62
        g.set_rect(
            IVec3::new(20, 20, 30),
            IVec3::new(30, 30, 60),
            Some(VoxColor(0x80_8a_8a_92)),
        ); // pillar z30..59
        let vxl = g.chunk(IVec3::ZERO).expect("chunk");
        let cache = roxlap_core::EstNormCache::build(
            &vxl.data,
            &vxl.column_offset,
            CHUNK_SIZE_XY,
            16,
            16,
            40,
            40,
        );
        let ao = |x, y, z| cache.ambient_occlusion(x, y, z, 1);

        // Convex top face (z=30) + flat vertical faces (z 31..57, clear of the
        // floor at z60) must NOT occlude.
        for x in 20..30 {
            for y in 20..30 {
                assert!(
                    ao(x, y, 30) < 0.01,
                    "convex top ({x},{y},30) occluded: {}",
                    ao(x, y, 30)
                );
            }
            for z in 31..57 {
                let a = ao(x, 20, z);
                assert!(
                    a < 0.01,
                    "flat front face ({x},20,{z}) occluded (pillow): {a}"
                );
            }
        }
        // Concave floor-to-pillar contact occludes.
        assert!(
            ao(19, 24, 60) > 0.1,
            "concave base must occlude: {}",
            ao(19, 24, 60)
        );
    }

    #[test]
    fn set_rect_within_one_chunk() {
        let mut g = Grid::new(GridTransform::identity());
        g.set_rect(IVec3::new(0, 0, 0), IVec3::new(3, 3, 3), Some(TEST_COL));
        assert_eq!(g.chunk_count(), 1);
        let vxl = g.chunk(IVec3::ZERO).unwrap();
        for z in 0..=3 {
            for y in 0..=3 {
                for x in 0..=3 {
                    assert!(voxel_is_solid(vxl, x, y, z), "({x},{y},{z}) air");
                }
            }
        }
        // Just outside the rect.
        assert!(!voxel_is_solid(vxl, 4, 0, 0));
        assert!(!voxel_is_solid(vxl, 0, 4, 0));
        assert!(!voxel_is_solid(vxl, 0, 0, 4));
    }

    #[test]
    fn set_rect_spans_two_chunks_x() {
        // Box [(126, 0, 0) .. (129, 0, 0)] crosses the chunk-0 /
        // chunk-1 boundary on x at 128.
        let mut g = Grid::new(GridTransform::identity());
        g.set_rect(IVec3::new(126, 0, 0), IVec3::new(129, 0, 0), Some(TEST_COL));
        assert_eq!(g.chunk_count(), 2);

        // Chunk (0,0,0): voxels x=126, 127 at (y=0, z=0) solid.
        let v0 = g.chunk(IVec3::ZERO).unwrap();
        assert!(voxel_is_solid(v0, 126, 0, 0));
        assert!(voxel_is_solid(v0, 127, 0, 0));
        assert!(!voxel_is_solid(v0, 125, 0, 0));

        // Chunk (1,0,0): voxels x=0, 1 at (y=0, z=0) solid.
        let v1 = g.chunk(IVec3::new(1, 0, 0)).unwrap();
        assert!(voxel_is_solid(v1, 0, 0, 0));
        assert!(voxel_is_solid(v1, 1, 0, 0));
        assert!(!voxel_is_solid(v1, 2, 0, 0));
    }

    #[test]
    fn set_rect_spans_z_boundary() {
        // Box at z=255..256 crosses chunk boundary on z (256 = 1
        // chunk on z-axis).
        let mut g = Grid::new(GridTransform::identity());
        g.set_rect(IVec3::new(0, 0, 254), IVec3::new(0, 0, 257), Some(TEST_COL));
        assert_eq!(g.chunk_count(), 2);
        let v0 = g.chunk(IVec3::ZERO).unwrap();
        assert!(voxel_is_solid(v0, 0, 0, 254));
        assert!(voxel_is_solid(v0, 0, 0, 255));
        let v1 = g.chunk(IVec3::new(0, 0, 1)).unwrap();
        assert!(voxel_is_solid(v1, 0, 0, 0));
        assert!(voxel_is_solid(v1, 0, 0, 1));
        assert!(!voxel_is_solid(v1, 0, 0, 2));
    }

    #[test]
    fn set_rect_unsorted_lo_hi_normalised() {
        // Passing hi < lo should produce the same result as lo < hi.
        let mut g1 = Grid::new(GridTransform::identity());
        let mut g2 = Grid::new(GridTransform::identity());
        g1.set_rect(IVec3::new(0, 0, 0), IVec3::new(3, 3, 3), Some(TEST_COL));
        g2.set_rect(IVec3::new(3, 3, 3), IVec3::new(0, 0, 0), Some(TEST_COL));
        let v1 = g1.chunk(IVec3::ZERO).unwrap();
        let v2 = g2.chunk(IVec3::ZERO).unwrap();
        for z in 0..=3 {
            for y in 0..=3 {
                for x in 0..=3 {
                    assert_eq!(voxel_is_solid(v1, x, y, z), voxel_is_solid(v2, x, y, z));
                }
            }
        }
    }

    #[test]
    fn set_sphere_within_one_chunk() {
        let mut g = Grid::new(GridTransform::identity());
        g.set_sphere(IVec3::new(64, 64, 100), 5, Some(TEST_COL));
        assert_eq!(g.chunk_count(), 1);
        let vxl = g.chunk(IVec3::ZERO).unwrap();
        // Centre is solid.
        assert!(voxel_is_solid(vxl, 64, 64, 100));
        // 1 voxel from centre is solid (radius 5).
        assert!(voxel_is_solid(vxl, 65, 64, 100));
        assert!(voxel_is_solid(vxl, 64, 64, 105));
        // Just outside radius is air.
        assert!(!voxel_is_solid(vxl, 70, 64, 100));
    }

    #[test]
    fn set_sphere_spans_chunk_boundary() {
        // Centre at (127, 64, 100), radius 4 → reaches into chunk
        // (1,0,0) on the +x side.
        let mut g = Grid::new(GridTransform::identity());
        g.set_sphere(IVec3::new(127, 64, 100), 4, Some(TEST_COL));
        // 2 chunks: (0,0,0) and (1,0,0).
        assert_eq!(g.chunk_count(), 2);

        let v0 = g.chunk(IVec3::ZERO).unwrap();
        // (127, 64, 100) is the centre, in chunk 0 at local
        // (127, 64, 100).
        assert!(voxel_is_solid(v0, 127, 64, 100));
        // (124, 64, 100) is 3 voxels away, inside the sphere.
        assert!(voxel_is_solid(v0, 124, 64, 100));

        let v1 = g.chunk(IVec3::new(1, 0, 0)).unwrap();
        // Voxel (128, 64, 100) is centre + 1x → in chunk 1 at
        // local (0, 64, 100).
        assert!(voxel_is_solid(v1, 0, 64, 100));
        // Voxel (130, 64, 100) is 3 voxels from centre, still inside.
        assert!(voxel_is_solid(v1, 2, 64, 100));
    }

    // ---- S6.2: billboard cache invalidation ----

    /// Helper: stamp a sentinel billboard cache onto a grid so the
    /// invalidation tests can detect when the edit cleared it. We
    /// use a 32-resolution `new_empty` cache — populating real
    /// snapshots would work too but is needlessly expensive when
    /// the test only cares about Some/None state.
    fn stamp_sentinel_cache(g: &mut Grid) {
        g.billboards = Some(crate::BillboardCache::new_empty(32));
    }

    #[test]
    fn set_voxel_invalidates_billboard_cache() {
        let mut g = Grid::new(GridTransform::identity());
        stamp_sentinel_cache(&mut g);
        assert!(g.billboards.is_some());
        g.set_voxel(IVec3::new(5, 5, 5), Some(TEST_COL));
        assert!(
            g.billboards.is_none(),
            "set_voxel should clear the billboard cache"
        );
    }

    #[test]
    fn set_voxel_carve_also_invalidates() {
        // Even no-op carves invalidate — the cache must be conservative.
        let mut g = Grid::new(GridTransform::identity());
        stamp_sentinel_cache(&mut g);
        g.set_voxel(IVec3::new(5, 5, 5), None); // missing-chunk no-op
        assert!(
            g.billboards.is_none(),
            "carve should clear the cache (conservative)"
        );
    }

    #[test]
    fn set_rect_invalidates_billboard_cache() {
        let mut g = Grid::new(GridTransform::identity());
        stamp_sentinel_cache(&mut g);
        g.set_rect(IVec3::new(0, 0, 0), IVec3::new(3, 3, 3), Some(TEST_COL));
        assert!(g.billboards.is_none(), "set_rect should clear the cache");
    }

    #[test]
    fn set_sphere_invalidates_billboard_cache() {
        let mut g = Grid::new(GridTransform::identity());
        stamp_sentinel_cache(&mut g);
        g.set_sphere(IVec3::new(64, 64, 100), 5, Some(TEST_COL));
        assert!(g.billboards.is_none(), "set_sphere should clear the cache");
    }

    #[test]
    fn set_voxel_dispatches_to_correct_chunk_on_y_z_axes() {
        // Sanity check the y / z chunk dispatches use the right
        // chunk size (XY=128, Z=256). voxel (200, 300, 500)
        // should go to chunk (1, 2, 1), local (72, 44, 244).
        let mut g = Grid::new(GridTransform::identity());
        g.set_voxel(IVec3::new(200, 300, 500), Some(TEST_COL));
        let vxl = g
            .chunk(IVec3::new(1, 2, 1))
            .expect("expected chunk (1, 2, 1)");
        assert!(voxel_is_solid(vxl, 72, 44, 244));
    }

    // ---- S7.2: chunk version counter bumps ----

    #[test]
    fn chunk_version_defaults_to_zero_for_missing() {
        let g = Grid::new(GridTransform::identity());
        assert_eq!(g.chunk_version(IVec3::ZERO), 0);
        assert_eq!(g.chunk_version(IVec3::new(7, -3, 12)), 0);
    }

    #[test]
    fn set_voxel_insert_bumps_to_one() {
        let mut g = Grid::new(GridTransform::identity());
        assert_eq!(g.chunk_version(IVec3::ZERO), 0);
        g.set_voxel(IVec3::new(5, 5, 5), Some(TEST_COL));
        assert_eq!(g.chunk_version(IVec3::ZERO), 1);
    }

    #[test]
    fn set_voxel_carve_in_existing_chunk_bumps() {
        // Sequence (insert, carve) → version 2.
        let mut g = Grid::new(GridTransform::identity());
        g.set_voxel(IVec3::new(5, 5, 5), Some(TEST_COL));
        g.set_voxel(IVec3::new(5, 5, 5), None);
        assert_eq!(g.chunk_version(IVec3::ZERO), 2);
    }

    #[test]
    fn set_voxel_carve_in_missing_chunk_does_not_bump() {
        // No-op edit path — no chunk created, no version bump.
        let mut g = Grid::new(GridTransform::identity());
        g.set_voxel(IVec3::new(5, 5, 5), None);
        assert_eq!(g.chunk_version(IVec3::ZERO), 0);
        assert!(g.chunk_versions.is_empty());
    }

    #[test]
    fn set_rect_multi_chunk_bumps_every_touched_chunk() {
        // Box crossing the x=128 boundary → two chunks both bumped.
        let mut g = Grid::new(GridTransform::identity());
        g.set_rect(IVec3::new(126, 0, 0), IVec3::new(129, 0, 0), Some(TEST_COL));
        assert_eq!(g.chunk_version(IVec3::ZERO), 1);
        assert_eq!(g.chunk_version(IVec3::new(1, 0, 0)), 1);
        // No other chunks touched.
        assert_eq!(g.chunk_versions.len(), 2);
    }

    #[test]
    fn set_rect_carve_bumps_only_existing_chunks() {
        // Insert into chunk 0; then carve a 2-chunk-wide rect that
        // overlaps chunk 0 + chunk 1. Chunk 0 (exists) should bump
        // again; chunk 1 (still implicit-air) should NOT.
        let mut g = Grid::new(GridTransform::identity());
        g.set_voxel(IVec3::new(0, 0, 0), Some(TEST_COL));
        assert_eq!(g.chunk_version(IVec3::ZERO), 1);
        g.set_rect(IVec3::new(126, 0, 0), IVec3::new(129, 0, 0), None);
        assert_eq!(g.chunk_version(IVec3::ZERO), 2);
        assert_eq!(g.chunk_version(IVec3::new(1, 0, 0)), 0);
    }

    // ---- variant (a): colfunc carve/insert on Grid ----

    /// Carving a sphere with a colfunc paints the newly-exposed
    /// interior walls with the closure's colour, whereas a plain
    /// `set_sphere(None)` carve inherits the nearest original colour
    /// of the column (CT.6 — pre-CT.6 it left them colour 0, which
    /// the CPU marcher then stepped through as a hole).
    #[test]
    fn set_sphere_with_colfunc_paints_exposed_interior() {
        const CRATER: VoxColor = VoxColor(0x00_44_55_66);
        // A solid block; (64,64,55) starts as a buried interior voxel.
        let mut g = Grid::new(GridTransform::identity());
        g.set_rect(
            IVec3::new(40, 40, 40),
            IVec3::new(90, 90, 90),
            Some(TEST_COL),
        );
        assert!(g.voxel_color(IVec3::new(64, 64, 55)).is_none()); // interior: not a surface texel yet

        g.set_sphere_with_colfunc(IVec3::new(64, 64, 64), 8, SpanOp::Carve, |_x, _y, _z| {
            CRATER
        });

        // Centre carved away.
        assert!(!g.voxel_solid(IVec3::new(64, 64, 64)));
        // (64,64,55) is just below the carved z-range [56,72]: still
        // solid, now exposed upward, and painted CRATER.
        assert!(g.voxel_solid(IVec3::new(64, 64, 55)));
        assert_eq!(g.voxel_color(IVec3::new(64, 64, 55)), Some(CRATER));

        // Contrast: a plain None-carve INHERITS the nearest original
        // colour (CT.6) — the exposed voxel keeps the material look.
        let mut g2 = Grid::new(GridTransform::identity());
        g2.set_rect(
            IVec3::new(40, 40, 40),
            IVec3::new(90, 90, 90),
            Some(TEST_COL),
        );
        g2.set_sphere(IVec3::new(64, 64, 64), 8, None);
        assert!(g2.voxel_solid(IVec3::new(64, 64, 55)));
        assert_eq!(g2.voxel_color(IVec3::new(64, 64, 55)), Some(TEST_COL));
    }

    /// The colfunc must receive **grid-local** coordinates, not the
    /// per-chunk-local coordinates the decomposition uses internally.
    /// Carve a sphere straddling the x=128 chunk seam and encode the
    /// coordinate into the colour: an exposed voxel in chunk (1,0,0)
    /// must read back its grid-local position, not its chunk-local one.
    #[test]
    fn set_sphere_with_colfunc_uses_grid_local_coords_across_chunks() {
        // Encode grid-local (x,y,z) into the low 24 bits.
        #[allow(clippy::cast_sign_loss)]
        let encode = |x: i32, y: i32, z: i32| VoxColor(((x << 16) | (y << 8) | z) as u32);

        let mut g = Grid::new(GridTransform::identity());
        // Solid block spanning chunks (0,0,0) and (1,0,0) (seam at 128).
        g.set_rect(
            IVec3::new(120, 60, 60),
            IVec3::new(140, 80, 80),
            Some(TEST_COL),
        );
        // Centre on the seam; reaches into chunk 1 (+x side).
        g.set_sphere_with_colfunc(IVec3::new(128, 70, 70), 5, SpanOp::Carve, |x, y, z| {
            encode(x, y, z)
        });

        // Column (130,70) in chunk 1 (local x=2) carves z∈[66,74];
        // z=65 is just below → exposed, solid, painted with its
        // GRID-LOCAL coords. The chunk-local bug would store
        // encode(2,70,65) instead.
        let p = IVec3::new(130, 70, 65);
        assert!(g.voxel_solid(p));
        #[allow(clippy::cast_sign_loss)]
        let want = encode(130, 70, 65);
        assert_eq!(g.voxel_color(p), Some(want));
        // Sanity: it is NOT the chunk-local encoding.
        #[allow(clippy::cast_sign_loss)]
        let chunk_local = encode(2, 70, 65);
        assert_ne!(g.voxel_color(p), Some(chunk_local));
    }

    #[test]
    fn set_rect_with_colfunc_uses_grid_local_coords_in_every_chunk() {
        let encode = |x: i32, y: i32, z: i32| {
            VoxColor(((x & 0xff) << 16 | (y & 0xff) << 8 | (z & 0xff)) as u32)
        };
        let mut g = Grid::new(GridTransform::identity());
        let (lo, hi) = (IVec3::new(126, -2, 255), IVec3::new(129, 1, 257));
        g.set_rect_with_colfunc(lo, hi, SpanOp::Insert, encode);
        for p in [lo, hi, IVec3::new(128, -1, 256), IVec3::new(127, 0, 255)] {
            assert_eq!(g.voxel_color(p), Some(encode(p.x, p.y, p.z)), "{p}");
        }
    }

    #[test]
    fn an_edit_marks_one_voxel_around_it_as_changed() {
        let mut g = Grid::new(GridTransform::identity());
        g.ensure_chunk(IVec3::ZERO);
        let last = CHUNK_SIZE - 1;
        for (at, lo, hi) in [
            (IVec3::splat(50), IVec3::splat(49), IVec3::splat(51)),
            (IVec3::ZERO, IVec3::ZERO, IVec3::ONE),
            (last.with_z(9), (last - 1).with_z(8), last.with_z(10)),
        ] {
            let _ = g.take_chunk_dirty(IVec3::ZERO);
            g.set_voxel(at, Some(TEST_COL));
            let dirty = g.take_chunk_dirty(IVec3::ZERO);
            assert_eq!(dirty, Some(crate::DirtyExtent::Bbox(lo, hi)), "{at}");
        }
    }

    #[test]
    fn set_rect_with_colfunc_carve_paints_exposed_face() {
        const WALL: VoxColor = VoxColor(0x00_12_34_56);
        let mut g = Grid::new(GridTransform::identity());
        g.set_rect(
            IVec3::new(40, 40, 40),
            IVec3::new(90, 90, 90),
            Some(TEST_COL),
        );
        // Carve a box out of the middle; (64,64,49) sits just below it.
        g.set_rect_with_colfunc(
            IVec3::new(50, 50, 50),
            IVec3::new(80, 80, 80),
            SpanOp::Carve,
            |_x, _y, _z| WALL,
        );
        assert!(!g.voxel_solid(IVec3::new(64, 64, 64)));
        assert!(g.voxel_solid(IVec3::new(64, 64, 49)));
        assert_eq!(g.voxel_color(IVec3::new(64, 64, 49)), Some(WALL));
    }

    #[test]
    fn set_sphere_with_colfunc_invalidates_billboard_cache() {
        let mut g = Grid::new(GridTransform::identity());
        g.set_rect(
            IVec3::new(40, 40, 40),
            IVec3::new(90, 90, 90),
            Some(TEST_COL),
        );
        stamp_sentinel_cache(&mut g);
        g.set_sphere_with_colfunc(IVec3::new(64, 64, 64), 6, SpanOp::Carve, |_, _, _| {
            VoxColor(1)
        });
        assert!(g.billboards.is_none());
    }

    #[test]
    fn set_sphere_multi_chunk_bumps_every_written_chunk() {
        // Sphere centred on (127, 64, 100) radius 4 → touches
        // chunks (0,0,0) and (1,0,0).
        let mut g = Grid::new(GridTransform::identity());
        g.set_sphere(IVec3::new(127, 64, 100), 4, Some(TEST_COL));
        assert_eq!(g.chunk_version(IVec3::ZERO), 1);
        assert_eq!(g.chunk_version(IVec3::new(1, 0, 0)), 1);
    }
}

#[cfg(test)]
mod batched_columns {
    use glam::IVec3;
    use roxlap_formats::color::VoxColor;

    use super::ColumnSpan;
    use crate::{GridTransform, Scene};

    fn span(x: i32, y: i32, z0: i32, z1: i32, c: u32) -> ColumnSpan {
        ColumnSpan {
            x,
            y,
            z0,
            z1,
            color: VoxColor(c),
        }
    }

    /// **The batch has to write what the one-at-a-time calls wrote.**
    /// It is a faster road to the same place, and the only way to know it
    /// is the same place is to drive both.
    #[test]
    fn a_batch_lands_where_the_calls_would_have() {
        let mut scene = Scene::new();
        let (a, b) = (
            scene.add_grid(GridTransform::identity()),
            scene.add_grid(GridTransform::identity()),
        );
        // A relief: every column its own height, over two chunks in x.
        let cols: Vec<ColumnSpan> = (0..200)
            .flat_map(|x| (0..3).map(move |y| span(x, y, 60, 60 + (x % 7), 0xFF20_3040)))
            .collect();

        let one = scene.grid_mut(a).expect("grid");
        for c in &cols {
            one.set_rect(
                IVec3::new(c.x, c.y, c.z0),
                IVec3::new(c.x, c.y, c.z1),
                Some(c.color),
            );
        }
        scene.grid_mut(b).expect("grid").set_columns(&cols);

        for c in &cols {
            for z in c.z0 - 1..=c.z1 + 1 {
                let at = IVec3::new(c.x, c.y, z);
                assert_eq!(
                    scene.grid(a).expect("grid").voxel_color(at),
                    scene.grid(b).expect("grid").voxel_color(at),
                    "at {at:?}",
                );
            }
        }
    }

    /// Layers of one column (soil under grass) keep their own colours,
    /// whatever order they come in.
    #[test]
    fn spans_of_one_column_keep_their_colours() {
        let (grass, soil) = (
            span(5, 5, 50, 50, 0x8011_1111),
            span(5, 5, 51, 60, 0x8022_2222),
        );
        for cols in [[grass, soil], [soil, grass]] {
            let mut scene = Scene::new();
            let id = scene.add_grid(GridTransform::identity());
            let grid = scene.grid_mut(id).expect("grid");
            grid.set_columns(&cols);
            for c in cols {
                for z in c.z0..=c.z1 {
                    assert_eq!(
                        grid.voxel_color(IVec3::new(5, 5, z)),
                        Some(c.color),
                        "z {z}"
                    );
                }
            }
        }
    }

    /// …and an empty batch touches nothing, which is what a map painting
    /// a cell with no tile hands over.
    #[test]
    fn an_empty_batch_is_a_no_op() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        scene.grid_mut(id).expect("grid").set_columns(&[]);
        assert_eq!(scene.grid(id).expect("grid").chunk_count(), 0);
    }
}
