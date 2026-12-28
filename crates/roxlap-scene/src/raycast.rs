//! World queries: [`Scene::raycast`] and [`Scene::resolve_voxel`].
//!
//! Below them is the ray traversal of one grid. It measures time: at `t` the
//! ray is at `origin + dir * t`, in voxels.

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
        if len < 1e-12 || !len.is_finite() || max_dist <= 0.0 {
            return None;
        }
        let dir = without_factor(dir);
        let len = dir.length();
        let mut best: Option<RayHit> = None;
        for (id, grid) in self.query_grids() {
            // CA.4 — the clipped variant applies each grid's OWN clip.
            let z_clip = if apply_clip {
                grid.z_clip.unwrap_or(i32::MIN)
            } else {
                i32::MIN
            };
            if let Some((voxel, t)) = cast(grid, origin, dir, max_dist, z_clip)
                && best.is_none_or(|b| t < b.t)
            {
                best = Some(RayHit {
                    grid: id,
                    voxel,
                    world: origin + dir * (t / len),
                    t,
                    color: grid.voxel_color(voxel),
                });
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
        let ray_dir = without_factor(ray_dir);
        let nearest = |cut_away: bool| {
            let mut best: Option<(f64, GridId, IVec3)> = None;
            for (id, grid) in self.query_grids() {
                let z_min = match (cut_away, grid.z_clip) {
                    (false, z_clip) => z_clip.unwrap_or(i32::MIN),
                    (true, Some(_)) => i32::MIN,
                    (true, None) => continue,
                };
                let reach = 0.5 * grid.transform.voxel_world_size.min(1.0);
                if let Some((voxel, t)) = cast(grid, world, ray_dir, reach, z_min)
                    && best.is_none_or(|(nearest, ..)| t < nearest)
                {
                    best = Some((t, id, voxel));
                }
            }
            best
        };
        let (_, id, voxel) = nearest(false).or_else(|| nearest(true))?;
        Some((id, voxel))
    }
}

/// `dir` divided by the largest odd number that divides all its parts. This is
/// exact, unlike normalizing. `(1, 1, 1)` and `(3, 3, 3)` become the same ray,
/// so they round the same way. Powers of two never change the rounding.
fn without_factor(dir: DVec3) -> DVec3 {
    let odd_part = |value: f64| {
        let fraction = value.to_bits() & ((1 << 52) - 1);
        let digits = fraction | u64::from(value.is_normal()) << 52;
        digits >> digits.trailing_zeros().min(63)
    };
    let factor = dir.to_array().map(odd_part).into_iter().fold(0, odd_gcd);
    dir / factor as f64
}

/// The greatest common divisor of two numbers that are odd or zero.
fn odd_gcd(mut a: u64, mut b: u64) -> u64 {
    if a == 0 || b == 0 {
        return a | b;
    }
    while a != b && a > 1 {
        let gap = a.abs_diff(b);
        a = a.min(b);
        b = gap >> gap.trailing_zeros();
    }
    a
}

/// The first solid voxel of `grid` on a world ray, and its world distance if
/// that is at most `range`.
fn cast(grid: &Grid, origin: DVec3, dir: DVec3, range: f64, z_clip: i32) -> Option<(IVec3, f64)> {
    /// Rounding can put the limit just before a hit that is in range, so the
    /// walk goes a little further. The distance of the hit decides.
    const SLACK: f64 = 1.0 + 16.0 * f64::EPSILON;
    let size = grid.transform.voxel_world_size;
    let origin = grid.transform.world_to_local(origin);
    // Not normalized: rounding would part faces that the ray reaches together.
    let dir = grid.transform.world_dir_to_local(dir);
    let limit = range / size / dir.length() * SLACK;
    let (voxel, t) = voxel_dda(grid, origin, dir, limit, z_clip)?;
    // `t * dir.length()` would round once more than the length of the way.
    let distance = (dir * t).length() * size;
    (distance <= range).then_some((voxel, distance))
}

/// The cell a ray is in at `at`. On a border that is the cell it goes into.
fn cell_at(at: DVec3, dir: DVec3) -> IVec3 {
    DVec3::select(dir.cmplt(DVec3::ZERO), at.ceil() - 1.0, at.floor()).as_ivec3()
}

/// Amanatides–Woo traversal. A ray that reaches several faces at once crosses
/// X before Y before Z. Each crossing time is one division that depends only
/// on the ray and the plane, so equal times stay equal after rounding, and
/// where a walk starts or jumps cannot change the order.
struct Walk {
    origin: DVec3,
    dir: DVec3,
    step: IVec3,
    cell: IVec3,
    t: f64,
    end: f64,
    next: DVec3,
    /// The crossings after `next`. A division is slow, so each one starts a
    /// crossing early.
    after: DVec3,
}

impl Walk {
    fn new(origin: DVec3, dir: DVec3, bounds: (DVec3, DVec3), limit: f64) -> Option<Self> {
        if !origin.is_finite() || !dir.is_finite() || limit.is_nan() {
            return None;
        }
        let still = dir.cmpeq(DVec3::ZERO);
        if still.all() {
            return None;
        }
        let backward = dir.cmplt(DVec3::ZERO);

        // Clip to the half-open bounds before converting to i32. The upper
        // face can lie one past the largest cell.
        let (lo, hi) = bounds;
        let beside = origin.cmplt(lo) | origin.cmpge(hi);
        let leaving = (origin.cmple(lo) & backward) | (origin.cmpge(hi) & dir.cmpgt(DVec3::ZERO));
        if ((still & beside) | leaving).any() {
            return None;
        }
        let near = (DVec3::select(backward, hi, lo) - origin) / dir;
        let far = (DVec3::select(backward, lo, hi) - origin) / dir;
        let t = DVec3::select(still, DVec3::ZERO, near)
            .max_element()
            .max(0.0);
        let end = DVec3::select(still, DVec3::INFINITY, far)
            .min_element()
            .min(limit);
        if t > end {
            return None;
        }

        let mut walk = Self {
            origin,
            dir,
            step: IVec3::select(
                still,
                IVec3::ZERO,
                IVec3::select(backward, IVec3::NEG_ONE, IVec3::ONE),
            ),
            cell: cell_at(origin, dir),
            t,
            end,
            next: DVec3::INFINITY,
            after: DVec3::INFINITY,
        };
        if t > 0.0 {
            // The last face crossed on the way into the bounds.
            let axis = (0..3).rev().find(|&axis| near[axis] == t)?;
            walk.cell[axis] = DVec3::select(backward, hi - 1.0, lo)[axis] as i32;
            walk.settle(axis);
        }
        walk.find_boundaries();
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

    fn find_boundaries(&mut self) {
        let (cell, step) = (self.cell.as_dvec3(), self.step.as_dvec3());
        let planes = cell + step.max(DVec3::ZERO);
        self.next = self.times(planes);
        self.after = self.times(planes + step);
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
        self.next[axis] = self.after[axis];
        let plane =
            f64::from(self.cell[axis]) + f64::from(self.step[axis] + self.step[axis].max(0));
        self.after[axis] = (plane - self.origin[axis]) / self.dir[axis];
        Some(())
    }

    fn skip_chunk(&mut self, base: IVec3) -> Option<()> {
        let last = base + self.step.max(IVec3::ZERO) * (CHUNK_SIZE - IVec3::ONE);
        let exits = self.boundaries(last);
        let axis = exits.min_position();
        self.cell[axis] = last[axis];
        self.cross(axis, exits[axis])?;
        self.settle(axis);
        self.find_boundaries();
        Some(())
    }

    /// Move the other axes to the cell they are in when `axis` crosses at `t`.
    fn settle(&mut self, axis: usize) {
        // Projection can round to either side of an integer. Compare the
        // nearest plane's time with `t` to resolve that side exactly.
        // On a tie only axes earlier than `axis` have crossed.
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
    }
}

/// Every cell an `IVec3` can hold.
fn cell_range() -> (DVec3, DVec3) {
    let (min, max) = (f64::from(i32::MIN), f64::from(i32::MAX));
    (DVec3::splat(min), DVec3::splat(max + 1.0))
}

/// Bounds for a walk that ends at `limit`. The grid's own bounds take a scan of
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
// Long rays are about a third slower when this is inlined into its caller.
#[inline(never)]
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
