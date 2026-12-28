//! Voxel lookups across the chunks of a grid.

use glam::IVec3;

use super::bricks::{BRICK_LOG2, BrickCache, BrickMap};
#[cfg(doc)]
use super::shadow::SamplerShadow;
#[cfg(test)]
use super::tests::prof;
use crate::grid_view::GridView;

/// Cross-chunk voxel sampler (Substage DDA.4 / DDA.7).
///
/// What the DDA needs to look up a voxel of one grid: the grid, the brick maps
/// and how a coordinate splits into chunk and cell. Read-only, so one is shared
/// by the whole frame; the lookups themselves go through a [`Cursor`].
pub(super) struct Sampler<'a> {
    pub(super) grid: &'a GridView<'a>,
    bricks: &'a BrickCache,
    /// Effective render mip (DDA.6). Traversal cells are mip-`mip`
    /// cells; sampling reads mip-`mip` data.
    pub(super) mip: u32,
    /// Chunk size in mip-`mip` cells is a power of two; store it as
    /// `log2` (shift) + `size - 1` (mask) so [`Self::locate`] splits a
    /// cell into `(chunk, in-chunk)` with a shift + an `&` per axis
    /// instead of a signed `div_euclid`. Arithmetic `>>` floors toward -∞
    /// and `& mask` gives the non-negative remainder even for negative
    /// cells, so results are identical to the division form.
    shift: IVec3,
    mask: IVec3,
    /// Shortest chunk side in mip cells. Bounds empty-space skips.
    min_side: i32,
    /// CA.1 — cutaway clip plane in **mip-cells**, `ceil(z_clip / 2^mip)`
    /// (matching the GPU formula). Cells with `c[2] < z_clip_mip` read as
    /// air. Round UP so a coarse cell that STRADDLES the plane is HIDDEN
    /// (all its voxels must be at/above `z_clip` to survive) — a plain
    /// floor kept the straddling cell, leaking the cut-away boundary
    /// layer (e.g. a deck's ceiling) as a ring past the mip-0 radius
    /// (`GPU_ZCLIP_MIP_BUG`). `i32::MIN` = disabled: no real cell index is
    /// ever below it, so the gate is branch-cheap with no `Option` unwrap
    /// per cell.
    z_clip_mip: i32,
}

impl<'a> Sampler<'a> {
    pub(super) fn new(
        grid: &'a GridView<'a>,
        bricks: &'a BrickCache,
        mip: u32,
        z_clip: Option<i32>,
    ) -> Self {
        let cs_xy = (grid.chunk_size_xy >> mip).max(1);
        let cs_z = (crate::grid_view::CHUNK_SIZE_Z >> mip).max(1);
        debug_assert!(
            cs_xy.is_power_of_two() && cs_z.is_power_of_two(),
            "chunk dims must be powers of two for the shift/mask split"
        );
        let size = IVec3::new(cs_xy as i32, cs_xy as i32, cs_z as i32);
        Self {
            grid,
            bricks,
            mip,
            shift: size.map(|n| n.trailing_zeros() as i32),
            mask: size - 1,
            min_side: size.min_element(),
            // CA.1 — mip-0 voxel z → mip-cells, rounded UP:
            // `ceil(z / 2^mip) = (z + (2^mip - 1)) >> mip`. The identity
            // holds for negative z too (clip planes can be negative on
            // stacked-chz grids). Round-up hides a straddling boundary
            // cell instead of leaking it (`GPU_ZCLIP_MIP_BUG`); the GPU
            // marcher uses the SAME formula — CA.3's parity gate depends
            // on the two staying identical. mip 0 ⇒ `+0 >> 0` = exact.
            z_clip_mip: z_clip.map_or(i32::MIN, |z| z.saturating_add((1 << mip) - 1) >> mip),
        }
    }

    /// Split a grid-local **mip-`mip` cell** index into `(chunk index,
    /// in-chunk mip-cell)` via shift + mask (see field docs). Chunk
    /// indices are mip-independent; only the per-chunk resolution
    /// shrinks with mip.
    #[inline]
    fn locate(&self, c: [i32; 3]) -> ([i32; 3], IVec3) {
        let c = IVec3::from(c);
        ((c >> self.shift).to_array(), c & self.mask)
    }

    /// Look up a chunk. Rare next to the queries inside one, so kept out of
    /// their way.
    #[cold]
    fn chunk(&self, index: [i32; 3]) -> Chunk<'a> {
        Chunk {
            index,
            view: self.grid.chunk_ref(index),
            bricks: self.bricks.get(index, self.mip),
        }
    }
}

/// A chunk's voxels and brick map.
#[derive(Clone, Copy)]
struct Chunk<'a> {
    index: [i32; 3],
    /// `None` for a chunk without data.
    view: Option<&'a GridView<'a>>,
    bricks: Option<&'a BrickMap>,
}

/// Answers the DDA's per-voxel queries for a [`Sampler`], remembering the chunk
/// it looked at last: a ray usually stays in one chunk for many voxels, so most
/// queries cost an index compare and a brick bit test instead of a lookup.
///
/// Small enough to copy: a shadow ray starts from the primary ray's chunk
/// without moving the primary ray's cursor.
#[derive(Clone, Copy)]
pub(super) struct Cursor<'a> {
    pub(super) sampler: &'a Sampler<'a>,
    chunk: Chunk<'a>,
}

impl<'a> Cursor<'a> {
    pub(super) fn new(sampler: &'a Sampler<'a>) -> Self {
        Self {
            sampler,
            chunk: sampler.chunk([0; 3]),
        }
    }

    /// The chunk at `index`, looked up only if it isn't the current one.
    #[inline]
    fn chunk(&mut self, index: [i32; 3]) -> &Chunk<'a> {
        if self.chunk.index != index {
            self.chunk = self.sampler.chunk(index);
        }
        &self.chunk
    }

    /// Hit colour for grid-local mip-cell `c`, or `None` for air /
    /// empty chunk / explicit zero-RGB placeholder record. CT.6 —
    /// solid-but-uncoloured cells HIT (with the run-top / bedrock
    /// fallback colour) instead of being stepped through; see
    /// [`GridView::surface_color_mip`]. Brick-gated so air inside a
    /// populated chunk costs only a bit test, not a slab walk.
    pub(super) fn hit(&mut self, c: [i32; 3]) -> Option<u32> {
        #[cfg(test)]
        prof::SURF.set(prof::SURF.get() + 1);
        // CA.1 — cutaway: cells above the clip plane (z-down, so
        // `z < z_clip`) read as air. `c[2]` is the grid-local ABSOLUTE
        // mip-cell z (spanning stacked chz chunks) — testing the
        // in-chunk `loc[2]` alone would pass on 1-chunk fixtures and
        // break on multi-deck ships. Shadow marches share this gate
        // via [`SamplerShadow`], so hidden decks stop casting too.
        if c[2] < self.sampler.z_clip_mip {
            return None;
        }
        let (index, loc) = self.sampler.locate(c);
        let chunk = self.chunk(index);
        let occupied = chunk
            .bricks
            .is_some_and(|bm| bm.occupied((loc >> BRICK_LOG2).to_array()));
        if !occupied {
            return None;
        }
        let [x, y, z] = loc.to_array().map(|v| v as u32);
        chunk
            .view?
            .surface_color_mip(x, y, z, self.sampler.mip)
            .map(|c| c.0)
    }

    /// The biggest box around `c` known to be empty, as `log2` of its side
    /// in cells: a super-brick, a brick, or `None`. A ray may skip it whole:
    /// an empty box can't hide a surface.
    #[inline]
    pub(super) fn empty_box(&mut self, c: [i32; 3]) -> Option<u32> {
        let (index, loc) = self.sampler.locate(c);
        let bricks = self.chunk(index).bricks;
        BrickMap::empty_box_within(bricks, loc, self.sampler.min_side)
    }
}
