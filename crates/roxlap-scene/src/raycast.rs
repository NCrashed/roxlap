//! World queries: [`Scene::raycast`] and [`Scene::resolve_voxel`].
//!
//! Below them is the ray traversal of one grid, with all distances in
//! voxels.

use glam::{DVec3, IVec3};

use crate::addr::{CHUNK_SIZE, voxel_split};
use crate::{Grid, GridId, Scene, VoxColor};

#[cfg(test)]
mod tests;

/// A solid-voxel hit from [`Scene::raycast`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    /// The grid the ray hit.
    pub grid: GridId,
    /// Grid-local integer voxel coordinate of the hit cell.
    pub voxel: IVec3,
    /// World-space hit point (`origin + t · normalize(dir)`).
    pub world: DVec3,
    /// World distance from the ray origin to the hit.
    pub t: f64,
    /// Packed colour of the hit voxel, or `None` if it's an untextured
    /// (bedrock / interior) cell. See [`Grid::voxel_color`].
    pub color: Option<VoxColor>,
}

impl Scene {
    /// Cast a world-space ray and return the nearest solid voxel hit
    /// across all grids, or `None` if nothing solid lies within
    /// `max_dist`. Renderer-independent (no depth buffer, no camera) —
    /// the primitive for line-of-sight, projectiles, AI probing, and
    /// off-screen / backend-agnostic picking.
    ///
    /// `dir` need not be normalised. Each grid's ray is transformed
    /// into the grid's local frame (so rotated / translated grids are
    /// handled exactly) and marched with a voxel DDA against
    /// [`Grid::voxel_solid`]; the closest hit by world distance `t`
    /// wins. The distance limit is inclusive. The walk skips absent
    /// chunks and stops at the grid bounds even for an infinite range.
    #[must_use]
    pub fn raycast(&self, origin: DVec3, dir: DVec3, max_dist: f64) -> Option<RayHit> {
        self.raycast_impl(origin, dir, max_dist, false)
    }

    /// CA.4 — clip-aware [`Self::raycast`] variant for click-to-select
    /// on decks: voxels each grid's [`Grid::z_clip`] hides read as air,
    /// so the ray lands on what the CUT render shows (the exposed
    /// interior) instead of the hidden hull above it. Grids without a
    /// clip behave exactly as in `raycast`. Use the plain `raycast`
    /// for gameplay traces — hidden decks still block projectiles and
    /// line-of-sight (the clip is render/picking-only).
    #[must_use]
    pub fn raycast_clipped(&self, origin: DVec3, dir: DVec3, max_dist: f64) -> Option<RayHit> {
        self.raycast_impl(origin, dir, max_dist, true)
    }

    fn raycast_impl(
        &self,
        origin: DVec3,
        dir: DVec3,
        max_dist: f64,
        apply_clip: bool,
    ) -> Option<RayHit> {
        let len = dir.length();
        if len < 1e-12 || max_dist <= 0.0 {
            return None;
        }
        let dn = dir / len; // unit world direction → t is world distance
        let mut best: Option<RayHit> = None;
        for (id, grid) in self.query_grids() {
            // World ray → grid-local voxel space. `ld` stays
            // UNIT (rotation preserves length), so `voxel_dda` marches
            // in voxel units and returns a voxel-distance `t`. SC — the
            // grid's `voxel_world_size` scales the boundary both ways:
            // the origin divides into voxel coords, the world march cap
            // divides into voxel units, and the returned voxel `t`
            // multiplies back to a WORLD distance so it stays
            // comparable across grids of different scale. `vws == 1.0`
            // is the pre-SC path, bit-for-bit.
            let vws = grid.transform.voxel_world_size;
            let lo = grid.transform.world_to_local(origin);
            let ld = grid.transform.world_dir_to_local(dn);
            // CA.4 — the clipped variant applies each grid's OWN clip.
            let z_clip = if apply_clip {
                grid.z_clip.unwrap_or(i32::MIN)
            } else {
                i32::MIN
            };
            if let Some((voxel, t_local)) = voxel_dda(grid, lo, ld, max_dist / vws, z_clip) {
                let t = t_local * vws;
                if best.as_ref().is_none_or(|b| t < b.t) {
                    best = Some(RayHit {
                        grid: id,
                        voxel,
                        world: origin + dn * t,
                        t,
                        color: grid.voxel_color(voxel),
                    });
                }
            }
        }
        best
    }

    /// Resolve a world-space surface hit to the owning grid + its
    /// grid-local voxel — the picking back half. `ray_dir` is the view
    /// direction the hit was found along (need not be normalised). The
    /// search follows it from `world` for half a voxel of each grid, but
    /// at most half a world unit. Returns the first solid voxel, or `None`
    /// if there is none. Voxels hidden by [`Grid::z_clip`] only count if
    /// there is no other.
    ///
    /// Backend-agnostic: pair with a renderer depth read to turn a
    /// click into a voxel — `world = cam.pos + t · normalize(ray_dir)`,
    /// then `resolve_voxel(world, ray_dir)`. `roxlap-render`'s
    /// `SceneRenderer::pick` wires exactly that.
    #[must_use]
    pub fn resolve_voxel(&self, world: DVec3, ray_dir: DVec3) -> Option<(GridId, IVec3)> {
        let len = ray_dir.length();
        if len < 1e-9 || !(world.is_finite() && len.is_finite()) {
            return None;
        }
        let dir = ray_dir / len;
        let nearest = |cut_away: bool| {
            let mut best: Option<(f64, GridId, IVec3)> = None;
            for (id, grid) in self.query_grids() {
                let z_min = match (cut_away, grid.z_clip) {
                    (false, z_clip) => z_clip.unwrap_or(i32::MIN),
                    (true, Some(_)) => i32::MIN,
                    (true, None) => continue,
                };
                let vws = grid.transform.voxel_world_size;
                let reach = 0.5 * vws.recip().min(1.0);
                let origin = grid.transform.world_to_local(world);
                let local_dir = grid.transform.world_dir_to_local(dir);
                if let Some((voxel, t)) = first_solid_near(grid, origin, local_dir, reach, z_min)
                    && best.is_none_or(|(nearest, ..)| t * vws < nearest)
                {
                    best = Some((t * vws, id, voxel));
                }
            }
            best
        };
        let (_, id, voxel) = nearest(false).or_else(|| nearest(true))?;
        Some((id, voxel))
    }
}

/// The cell a ray is in at `at`. On a border that is the cell it goes into.
fn cell_at(at: DVec3, dir: DVec3) -> IVec3 {
    DVec3::select(dir.cmplt(DVec3::ZERO), at.ceil() - 1.0, at.floor()).as_ivec3()
}

/// Clip to the half-open populated bounds before converting to i32.
/// The upper face can lie one past the largest representable cell.
fn clip(origin: DVec3, dir: DVec3, (lo, hi): (DVec3, DVec3), limit: f64) -> Option<(f64, f64)> {
    let away_below =
        (origin.cmplt(lo) & dir.cmple(DVec3::ZERO)) | (origin.cmple(lo) & dir.cmplt(DVec3::ZERO));
    let away_above = origin.cmpge(hi) & dir.cmpge(DVec3::ZERO);
    if (away_below | away_above).any() {
        return None;
    }

    let (mut enter, mut exit) = (0.0_f64, limit);
    for axis in 0..3 {
        if dir[axis] == 0.0 {
            continue;
        }
        let a = (lo[axis] - origin[axis]) / dir[axis];
        let b = (hi[axis] - origin[axis]) / dir[axis];
        enter = enter.max(a.min(b));
        exit = exit.min(a.max(b));
    }
    (enter <= exit).then_some((enter, exit))
}

/// Amanatides–Woo traversal. Boundary times always refer to the original
/// ray, including after a jump across an empty chunk.
struct Walk {
    origin: DVec3,
    dir: DVec3,
    step: IVec3,
    cell: IVec3,
    t: f64,
    end: f64,
    next: DVec3,
    delta: DVec3,
}

impl Walk {
    fn new(origin: DVec3, dir: DVec3, bounds: (DVec3, DVec3), limit: f64) -> Option<Self> {
        if !origin.is_finite() || !dir.is_finite() || dir == DVec3::ZERO || limit.is_nan() {
            return None;
        }
        let (t, end) = clip(origin, dir, bounds, limit)?;
        let mut walk = Self {
            origin,
            dir,
            step: IVec3::select(dir.cmpeq(DVec3::ZERO), IVec3::ZERO, dir.signum().as_ivec3()),
            cell: cell_at(origin + dir * t, dir),
            t,
            end,
            next: DVec3::INFINITY,
            delta: dir.recip().abs(),
        };
        walk.next = walk.boundaries(walk.cell);
        Some(walk)
    }

    fn times(&self, planes: DVec3) -> DVec3 {
        DVec3::select(
            self.step.cmpeq(IVec3::ZERO),
            DVec3::INFINITY,
            (planes - self.origin) / self.dir,
        )
    }

    fn boundaries(&self, cell: IVec3) -> DVec3 {
        self.times(cell.as_dvec3() + self.step.max(IVec3::ZERO).as_dvec3())
    }

    fn cross(&mut self, axis: usize, time: f64) -> Option<()> {
        if time > self.end {
            return None;
        }
        self.cell[axis] = self.cell[axis].checked_add(self.step[axis])?;
        self.t = time;
        Some(())
    }

    fn advance(&mut self) -> Option<()> {
        // min_position breaks ties in X, Y, Z order, one face at a time.
        let axis = self.next.min_position();
        self.cross(axis, self.next[axis])?;
        self.next[axis] += self.delta[axis];
        Some(())
    }

    fn skip_chunk(&mut self, base: IVec3) -> Option<()> {
        let last = base + self.step.max(IVec3::ZERO) * (CHUNK_SIZE - IVec3::ONE);
        let exits = self.boundaries(last);
        let axis = exits.min_position();
        self.cell[axis] = last[axis];
        self.cross(axis, exits[axis])?;

        // Projection can round to either side of an integer. Compare the
        // nearest plane's time with the exit to resolve that side exactly.
        // On a tie only axes earlier than the exit axis have crossed.
        let planes = (self.origin + self.dir * self.t).round();
        let times = self.times(planes);
        for other in 0..3 {
            if other == axis || self.step[other] == 0 {
                continue;
            }
            let crossed = times[other] < self.t || (times[other] == self.t && other < axis);
            let below = (self.step[other] > 0) != crossed;
            self.cell[other] = (planes[other] - f64::from(below)) as i32;
        }
        self.next = self.boundaries(self.cell);
        Some(())
    }
}

/// Every cell an `IVec3` can hold.
fn cell_range() -> (DVec3, DVec3) {
    let (min, max) = (f64::from(i32::MIN), f64::from(i32::MAX));
    (DVec3::splat(min), DVec3::splat(max + 1.0))
}

/// Bounds for a walk of `limit` voxels. The grid's own bounds take a scan of
/// all its chunks. A ray that crosses few chunks is faster without them.
fn walk_bounds(grid: &Grid, dir: DVec3, limit: f64) -> Option<(DVec3, DVec3)> {
    /// Chunks scanned in the time it takes to jump across an absent one.
    const SCANNED_PER_JUMP: f64 = 16.0;
    let jumps = limit * (dir.abs() / CHUNK_SIZE.as_dvec3()).element_sum();
    if jumps * SCANNED_PER_JUMP < grid.chunk_count() as f64 {
        Some(cell_range())
    } else {
        grid.voxel_bounds()
    }
}

fn voxel_dda(
    grid: &Grid,
    origin: DVec3,
    dir: DVec3,
    limit: f64,
    z_clip: i32,
) -> Option<(IVec3, f64)> {
    let bounds = walk_bounds(grid, dir, limit)?;
    walk_grid(grid, Walk::new(origin, dir, bounds, limit)?, z_clip)
}

/// Look up each chunk once, then walk its slabs in place or jump across air.
fn walk_grid(grid: &Grid, mut walk: Walk, z_clip: i32) -> Option<(IVec3, f64)> {
    loop {
        let (index, offset) = voxel_split(walk.cell);
        let base = walk.cell - offset.as_ivec3();
        let Some(chunk) = grid.chunk(index) else {
            walk.skip_chunk(base)?;
            continue;
        };
        let mut local = offset;
        while local.cmplt(CHUNK_SIZE.as_uvec3()).all() {
            if walk.cell.z >= z_clip && Grid::chunk_voxel_solid(chunk, local) {
                return Some((walk.cell, walk.t));
            }
            walk.advance()?;
            // Negative offsets also fall outside the unsigned chunk extent.
            local = (walk.cell - base).as_uvec3();
        }
    }
}

/// [`voxel_dda`] for a path shorter than one voxel, where each axis can
/// cross only one face. Needs neither the grid's bounds nor a walk.
fn first_solid_near(
    grid: &Grid,
    origin: DVec3,
    dir: DVec3,
    limit: f64,
    z_min: i32,
) -> Option<(IVec3, f64)> {
    let (start, end) = clip(origin, dir, cell_range(), limit)?;
    // The path rarely leaves its first chunk, so look that up only once.
    let mut cell = cell_at(origin + dir * start, dir);
    let (first, _) = voxel_split(cell);
    let chunk = grid.chunk(first);
    let solid = |cell: IVec3| {
        let (index, voxel) = voxel_split(cell);
        let chunk = if index == first {
            chunk
        } else {
            grid.chunk(index)
        };
        cell.z >= z_min && chunk.is_some_and(|chunk| Grid::chunk_voxel_solid(chunk, voxel))
    };
    if solid(cell) {
        return Some((cell, start));
    }
    // Ending exactly on a face counts as crossing it.
    let last = cell_at(origin + dir * end, dir);
    if cell == last {
        return None;
    }
    let faces = (cell.max(last).as_dvec3() - origin) / dir;
    let mut times = DVec3::select(cell.cmpeq(last), DVec3::INFINITY, faces);
    while cell != last {
        let axis = times.min_position();
        cell[axis] = last[axis];
        if solid(cell) {
            return Some((cell, times[axis]));
        }
        times[axis] = f64::INFINITY;
    }
    None
}
