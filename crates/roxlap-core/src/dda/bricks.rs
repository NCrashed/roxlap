//! Which blocks of a chunk hold voxels, so rays can skip the rest.

use std::collections::HashMap;

use glam::IVec3;

#[cfg(doc)]
use super::render_dda;
use crate::grid_view::GridView;

/// Brick edge length in voxels — one occupancy bit per `BRICK³` block.
pub(super) const BRICK: i32 = 1 << BRICK_LOG2;
pub(super) const BRICK_LOG2: u32 = 3;

/// Super-brick edge in cells (`BRICK` bricks per axis).
pub(super) const SUPER: i32 = 1 << SUPER_LOG2;
pub(super) const SUPER_LOG2: u32 = 2 * BRICK_LOG2;

/// Brick occupancy of one chunk at one mip (Substage DDA.3).
///
/// One bit per `BRICK³` block, set iff any voxel in the block is solid. A
/// ray jumps over empty blocks whole, and an air voxel in an occupied chunk
/// costs a bit test instead of a walk of the column's slab chain. Kept
/// across frames by [`BrickCache`].
#[derive(Debug)]
pub struct BrickMap {
    /// Brick counts along x / y / z (one entry per `BRICK³` cells).
    nb: [i32; 3],
    /// Brick occupancy bitset; brick `(bx, by, bz)` is bit
    /// `(bz * nb[1] + by) * nb[0] + bx`.
    bits: Box<[u64]>,
    /// Super-brick counts (one entry per `BRICK³` *bricks* = `SUPER³`
    /// cells), `ceil(nb / BRICK)`.
    ns: [i32; 3],
    /// Super-brick occupancy (DDA.7 perf): a coarse level so a ray
    /// through open air above the terrain skips `SUPER` cells per outer
    /// step instead of `BRICK`. A super-brick is set iff any child brick
    /// is set.
    super_bits: Box<[u64]>,
}

impl BrickMap {
    /// Scan every mip-`mip` column of `grid`, building brick + super-
    /// brick occupancy. `mip` must be `< grid.mip_count()`.
    fn build(grid: &GridView<'_>, mip: u32) -> Self {
        let vsid_m = (grid.vsid >> mip).max(1);
        let z_m = (crate::grid_view::CHUNK_SIZE_Z >> mip).max(1);
        let nb = [vsid_m, vsid_m, z_m].map(|n| n.div_ceil(BRICK as u32));
        let ns = nb.map(|n| n.div_ceil(BRICK as u32) as i32);
        let nb = nb.map(|n| n as i32);
        let vsid_m = vsid_m as i32;
        let count = (nb[0] * nb[1] * nb[2]) as usize;
        let scount = (ns[0] * ns[1] * ns[2]) as usize;
        let mut bits = vec![0u64; count.div_ceil(64)].into_boxed_slice();
        let mut super_bits = vec![0u64; scount.div_ceil(64)].into_boxed_slice();
        for y in 0..vsid_m {
            for x in 0..vsid_m {
                let (bx, by) = (x / BRICK, y / BRICK);
                grid.for_each_run_mip(x as u32, y as u32, mip, |top, bot| {
                    for bz in (top / BRICK)..=((bot - 1) / BRICK) {
                        let idx = ((bz * nb[1] + by) * nb[0] + bx) as usize;
                        bits[idx / 64] |= 1u64 << (idx % 64);
                        let sidx =
                            (((bz / BRICK) * ns[1] + by / BRICK) * ns[0] + bx / BRICK) as usize;
                        super_bits[sidx / 64] |= 1u64 << (sidx % 64);
                    }
                });
            }
        }
        Self {
            nb,
            bits,
            ns,
            super_bits,
        }
    }

    /// Whether brick `b` is in range and holds any solid voxel.
    #[inline]
    pub(super) fn occupied(&self, b: [i32; 3]) -> bool {
        Self::bit(&self.bits, self.nb, b)
    }

    /// Whether super-brick `s` is in range and holds any solid voxel.
    #[inline]
    fn occupied_super(&self, s: [i32; 3]) -> bool {
        Self::bit(&self.super_bits, self.ns, s)
    }

    /// The biggest box around chunk-local `cell` that holds no voxel, as
    /// `log2` of its side in cells, or `None` if there may be one nearby.
    ///
    /// Only for chunks whose sides are multiples of 64 cells at the map's
    /// mip, as at mip 0. A box could stick out of a smaller chunk.
    #[inline]
    #[must_use]
    pub fn empty_box(&self, cell: IVec3) -> Option<u32> {
        Self::empty_box_within(Some(self), cell, SUPER)
    }

    /// Missing chunks are empty. Even there the skip must fit inside the
    /// chunk, or it could cross into a populated neighbour at coarse mips.
    #[inline]
    pub(super) fn empty_box_within(map: Option<&Self>, cell: IVec3, min_side: i32) -> Option<u32> {
        if min_side >= SUPER
            && !map.is_some_and(|b| b.occupied_super((cell >> SUPER_LOG2).to_array()))
        {
            Some(SUPER_LOG2)
        } else if min_side >= BRICK
            && !map.is_some_and(|b| b.occupied((cell >> BRICK_LOG2).to_array()))
        {
            Some(BRICK_LOG2)
        } else {
            None
        }
    }

    /// Bit of block `b` in a bitset of `n` blocks per axis; `false` outside.
    #[inline]
    fn bit(bits: &[u64], n: [i32; 3], b: [i32; 3]) -> bool {
        // As `u32`, a negative index is out of range too.
        let within = |a: usize| (b[a] as u32) < n[a] as u32;
        if !(within(0) && within(1) && within(2)) {
            return false;
        }
        let idx = ((b[2] * n[1] + b[1]) * n[0] + b[0]) as usize;
        (bits[idx / 64] >> (idx % 64)) & 1 != 0
    }
}

/// Persistent, cross-frame brick occupancy cache (Substage DDA.7
/// perf). Keyed by `(chunk x, y, z, mip)` with the chunk's edit
/// `version`; an entry is reused until its chunk's version changes, so a
/// static / streamed-once world pays **zero** brick-build cost after the
/// first frame (the per-frame rebuild was the dominant DDA cost).
///
/// Owned by the caller across frames (the scene's `Grid`), populated
/// single-threaded via [`Self::ensure`], then borrowed immutably by the
/// threads that render.
#[derive(Debug, Default)]
pub struct BrickCache {
    maps: HashMap<(i32, i32, i32, u32), (u64, BrickMap)>,
}

impl BrickCache {
    /// An empty cache (same as [`Default`]). Entries appear via
    /// [`ensure`](Self::ensure) as chunks are first rendered.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Ensure a current mip-`mip` brick map exists for `chunk` (built
    /// from `view`); rebuilds only when the cached `version` differs.
    pub fn ensure(&mut self, chunk: [i32; 3], mip: u32, version: u64, view: &GridView<'_>) {
        let key = (chunk[0], chunk[1], chunk[2], mip);
        let stale = self.maps.get(&key).is_none_or(|(v, _)| *v != version);
        if stale {
            self.maps.insert(key, (version, BrickMap::build(view, mip)));
        }
    }

    #[inline]
    pub(super) fn get(&self, chunk: [i32; 3], mip: u32) -> Option<&BrickMap> {
        self.maps
            .get(&(chunk[0], chunk[1], chunk[2], mip))
            .map(|(_, m)| m)
    }

    /// Drop cached entries whose chunk fails `keep` — bounds memory as
    /// streaming evicts chunks. Called once per frame by the scene.
    pub fn retain_chunks(&mut self, keep: impl Fn([i32; 3]) -> bool) {
        self.maps.retain(|k, _| keep([k.0, k.1, k.2]));
    }

    /// The mip-`mip` brick map of `chunk`, if there is one for exactly this
    /// `version`. An older map may call a box empty that has been built in
    /// since. Without a map, the caller has to look at every voxel.
    #[must_use]
    pub fn current(&self, chunk: IVec3, mip: u32, version: u64) -> Option<&BrickMap> {
        self.maps
            .get(&(chunk.x, chunk.y, chunk.z, mip))
            .and_then(|(built, map)| (*built == version).then_some(map))
    }
}

/// Build a throwaway [`BrickCache`] covering every populated chunk of
/// `grid` at the effective mip — for the sequential [`render_dda`] /
/// tests, where no persistent cache is threaded in. Returns
/// `(cache, effective_mip)`.
pub(super) fn local_cache(grid: &GridView<'_>, requested_mip: u32) -> (BrickCache, u32) {
    let mip = effective_mip(grid, requested_mip);
    let mut cache = BrickCache::new();
    if let Some(cg) = grid.chunk_grid {
        for dz in 0..cg.chunks_z as i32 {
            for dy in 0..cg.chunks_y as i32 {
                for dx in 0..cg.chunks_x as i32 {
                    let slot = ((dz * cg.chunks_y as i32 + dy) * cg.chunks_x as i32 + dx) as usize;
                    if let Some(Some(view)) = cg.chunks.get(slot) {
                        let ch = [
                            cg.origin_chunk_xy[0] + dx,
                            cg.origin_chunk_xy[1] + dy,
                            cg.origin_chunk_z + dz,
                        ];
                        cache.ensure(ch, mip, 0, view);
                    }
                }
            }
        }
    } else {
        cache.ensure([0, 0, 0], mip, 0, grid);
    }
    (cache, mip)
}

/// Clamp a requested render mip to one every populated chunk actually
/// has built — so the uniform-mip traversal never under-samples a chunk
/// that lacks the requested level (which would punch holes). `0` short-
/// circuits (always available).
#[must_use]
pub fn effective_mip(grid: &GridView<'_>, requested: u32) -> u32 {
    if requested == 0 {
        return 0;
    }
    if let Some(cg) = grid.chunk_grid {
        let chunks = cg.chunks.iter().flatten();
        chunks.fold(requested, |m, c| m.min(c.mip_count().saturating_sub(1)))
    } else {
        requested.min(grid.mip_count().saturating_sub(1))
    }
}
