//! World queries: [`Scene::raycast`] and [`Scene::resolve_voxel`].
//!
//! Below them is the ray traversal of one grid. It measures time: at `t` the
//! ray is at `origin + dir * t`, in the grid's axes and in world units.

use std::cmp::Ordering;

use glam::{BVec3, DQuat, DVec3, IVec3};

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
    /// World-space hit point. Computed from the entry face before rounding
    /// the world distance to `t`.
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
    /// [`Grid::voxel_solid`]. The first crossing wins even when two hit
    /// distances round to the same `t`. The distance limit is inclusive.
    /// The walk skips absent chunks and stops at the grid bounds even
    /// for an infinite range.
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
        let dir = shortest(dir);
        let hit = self.nearest(origin, dir, |grid| {
            let clip = if apply_clip { grid.z_clip } else { None };
            Some((max_dist, clip.unwrap_or(i32::MIN)))
        })?;
        Some(RayHit {
            grid: hit.grid,
            voxel: hit.voxel,
            world: hit.entry.point(origin, dir),
            t: hit.distance,
            color: self.grid(hit.grid)?.voxel_color(hit.voxel),
        })
    }

    /// Keep the entry face until all grids have been compared. Two different
    /// faces can have the same rounded distance from the ray origin.
    fn nearest(
        &self,
        origin: DVec3,
        dir: DVec3,
        limits: impl Fn(&Grid) -> Option<(f64, i32)>,
    ) -> Option<GridHit> {
        self.query_grids()
            .filter_map(|(id, grid)| {
                let (range, clip) = limits(grid)?;
                let walk = voxel_dda(grid, origin, dir, range, clip)?;
                let entry = walk.entry_time();
                let distance = walk.distance(entry);
                (distance <= range).then_some(GridHit {
                    grid: id,
                    voxel: walk.cell,
                    distance,
                    entry,
                })
            })
            .min_by(|a, b| a.entry.compare(b.entry))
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
        let ray_dir = shortest(ray_dir);
        let nearest = |cut_away: bool| {
            self.nearest(world, ray_dir, |grid| {
                let z_min = match (cut_away, grid.z_clip) {
                    (false, z_clip) => z_clip.unwrap_or(i32::MIN),
                    (true, Some(_)) => i32::MIN,
                    (true, None) => return None,
                };
                let reach = 0.5 * grid.transform.voxel_world_size.min(1.0);
                Some((reach, z_min))
            })
        };
        let hit = nearest(false).or_else(|| nearest(true))?;
        Some((hit.grid, hit.voxel))
    }
}

struct GridHit {
    grid: GridId,
    voxel: IVec3,
    distance: f64,
    entry: Crossing,
}

/// Directions in whole numbers stay below this. Then `f64` holds them exactly
/// and finds their length to less than half a unit.
const WHOLE: f64 = (1_u64 << 50) as f64;

/// The shortest direction in whole numbers that points where `dir` points.
/// This is exact, unlike normalizing. `(1, 1, 1)` and `(3, 3, 3)` become the
/// same ray, so they round the same way. If the numbers get too long, `dir`
/// only loses its odd factor. Powers of two never change the rounding.
fn shortest(dir: DVec3) -> DVec3 {
    let (mut factor, mut unit) = (0, f64::INFINITY);
    for value in dir.abs().to_array().into_iter().filter(|&v| v > 0.0) {
        let fraction = value.to_bits() & ((1 << 52) - 1);
        let digits = fraction | u64::from(value.is_normal()) << 52;
        let odd = digits >> digits.trailing_zeros();
        factor = odd_gcd(factor, odd);
        unit = unit.min(value / odd as f64);
    }
    let dir = dir / factor as f64;
    let whole = dir / unit;
    if whole.abs().max_element() < WHOLE {
        whole
    } else {
        dir
    }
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

/// Both parts of a sum: rounded, and what rounding took from it.
fn two_sum<T>(a: T, b: T) -> (T, T)
where
    T: Copy + std::ops::Add<Output = T> + std::ops::Sub<Output = T>,
{
    let sum = a + b;
    let b_part = sum - a;
    (sum, (a - (sum - b_part)) + (b - b_part))
}

/// Keep the roundoff of each product and addition in a non-overlapping
/// expansion (Shewchuk). Only round the result after large terms cancel.
fn sum_products<const N: usize>(terms: [(f64, f64); N]) -> f64 {
    let mut storage = [[0.0; 2]; N];
    let parts = storage.as_flattened_mut();
    let mut count = 0;
    for (x, y) in terms {
        let product = x * y;
        for mut sum in [product, x.mul_add(y, -product)] {
            if sum == 0.0 {
                continue;
            }
            for part in &mut parts[..count] {
                (sum, *part) = two_sum(sum, *part);
            }
            parts[count] = sum;
            count += 1;
        }
    }
    parts[..count].iter().sum()
}

/// Time along a ray as a signed gap divided by a positive speed. The gap
/// includes the roundoff of both subtractions, world to grid and grid to face.
#[derive(Clone, Copy, PartialEq)]
struct Crossing {
    gap: [f64; 3],
    speed: f64,
}

impl Crossing {
    fn scaled(self, factor: f64) -> [(f64, f64); 3] {
        self.gap.map(|part| (part, factor))
    }

    fn compare(self, other: Self) -> Ordering {
        if self == other {
            return Ordering::Equal;
        }
        // Cross-multiply before rounding either quotient.
        let [a, b, c] = self.scaled(other.speed);
        let [d, e, f] = other.scaled(-self.speed);
        let diff = sum_products([a, b, c, d, e, f]);
        diff.partial_cmp(&0.0).unwrap_or(Ordering::Equal)
    }

    fn exact_gap(self) -> Option<f64> {
        let [gap, rest, offset] = self.gap;
        // Near a translated face the offset can span several ulps of
        // the gap and still add to it exactly.
        let (gap, error) = two_sum(gap, offset);
        (rest + error == 0.0).then_some(gap)
    }

    fn point(self, origin: DVec3, dir: DVec3) -> DVec3 {
        if let Some(gap) = self.exact_gap() {
            let time = gap / self.speed;
            if (-time).mul_add(self.speed, gap) == 0.0 {
                return dir.mul_add(DVec3::splat(time), origin);
            }
        }
        // (origin * speed + dir * gap) / speed keeps the entry point even
        // when a single ulp of the travel distance spans an entire chunk.
        DVec3::from_array(std::array::from_fn(|axis| {
            let [a, b, c] = self.scaled(dir[axis]);
            sum_products([a, b, c, (origin[axis], self.speed)]) / self.speed
        }))
    }
}

/// Bound on the relative error of crossing times and distances.
const RELATIVE_ERROR: f64 = 16.0 * f64::EPSILON;
const SLACK: f64 = 1.0 + RELATIVE_ERROR;

/// Amanatides–Woo traversal. The faces between cells are at `n * size`, as
/// `f64` rounds it. A ray crosses them in a strict order: by time, and X before
/// Y before Z at the same time. [`Self::before`] decides that without rounding,
/// and the last face crossed determines the cell. So it does not matter where
/// a walk starts or how it jumps.
#[derive(Clone, Debug)]
struct Walk {
    origin: DVec3,
    origin_error: DVec3,
    dir: DVec3,
    size: f64,
    bounds: (IVec3, IVec3),
    step: IVec3,
    cell: IVec3,
    t: f64,
    end: f64,
    /// The axis of the last face crossed.
    entry: usize,
    next: DVec3,
    /// The crossings after `next`. A division is slow, so each one starts a
    /// crossing early.
    after: DVec3,
}

impl Walk {
    fn new(
        (origin, origin_error): (DVec3, DVec3),
        dir: DVec3,
        size: f64,
        bounds: (DVec3, DVec3),
        limit: f64,
    ) -> Option<Self> {
        if !origin.is_finite() || !dir.is_finite() || limit.is_nan() {
            return None;
        }
        let still = dir.cmpeq(DVec3::ZERO);
        if still.all() {
            return None;
        }
        let backward = dir.cmplt(DVec3::ZERO);

        // The bounds are half-open.
        let (lo, hi) = (bounds.0 * size, bounds.1 * size);
        // Subtract the translation remainder last. A rounded origin can
        // land exactly on a face from either side of it.
        let to_lo = (lo - origin) - origin_error;
        let to_hi = (hi - origin) - origin_error;
        let below = to_lo.cmpgt(DVec3::ZERO);
        let at_or_above = to_hi.cmple(DVec3::ZERO);
        let beside = below | at_or_above;
        let leaving =
            (to_lo.cmpge(DVec3::ZERO) & backward) | (at_or_above & dir.cmpgt(DVec3::ZERO));
        if ((still & beside) | leaving).any() {
            return None;
        }
        let far = DVec3::select(backward, to_lo, to_hi) / dir;
        let far = DVec3::select(still, DVec3::INFINITY, far).min_element();

        let mut walk = Self {
            origin,
            origin_error,
            bounds: (bounds.0.as_ivec3(), (bounds.1 - DVec3::ONE).as_ivec3()),
            dir,
            size,
            step: IVec3::select(
                still,
                IVec3::ZERO,
                IVec3::select(backward, IVec3::NEG_ONE, IVec3::ONE),
            ),
            cell: IVec3::ZERO,
            t: 0.0,
            end: far.min(limit) * SLACK,
            entry: 0,
            next: DVec3::INFINITY,
            after: DVec3::INFINITY,
        };
        let outside = below | to_hi.cmplt(DVec3::ZERO);
        walk.enter(DVec3::select(backward, hi, lo), outside)?;
        Some(walk)
    }

    fn enter(&mut self, near: DVec3, outside: BVec3) -> Option<()> {
        // The ray is in the bounds once it has crossed the last near face.
        let entry = (0..3)
            .filter(|&axis| outside.test(axis))
            .map(|axis| (axis, near[axis]))
            .reduce(|a, b| if self.before(a, b) { b } else { a });
        if let Some((axis, face)) = entry {
            let backward = self.step.cmplt(IVec3::ZERO);
            self.cell[axis] = IVec3::select(backward, self.bounds.1, self.bounds.0)[axis];
            self.reach(axis, self.time((axis, face)))?;
        }
        self.settle(entry)
    }

    /// Signed distance along an axis, including the grid translation.
    fn gap(&self, axis: usize, face: f64) -> f64 {
        (face - self.origin[axis]) - self.origin_error[axis]
    }

    /// When the ray crosses a face, given as its axis and position.
    fn time(&self, (axis, face): (usize, f64)) -> f64 {
        self.gap(axis, face) / self.dir[axis]
    }

    /// Whether the ray crosses face `a` before face `b`, on two different axes.
    fn before(&self, a: (usize, f64), b: (usize, f64)) -> bool {
        let (time_a, time_b) = (self.time(a), self.time(b));
        if time_a * SLACK < time_b || time_b * SLACK < time_a {
            return time_a < time_b;
        }
        self.crossing(a)
            .compare(self.crossing(b))
            .then(a.0.cmp(&b.0))
            .is_lt()
    }

    fn crossing(&self, (axis, face): (usize, f64)) -> Crossing {
        let (gap, rest) = two_sum(face, -self.origin[axis]);
        let sign = self.dir[axis].signum();
        Crossing {
            gap: [gap * sign, rest * sign, -self.origin_error[axis] * sign],
            speed: self.dir[axis].abs(),
        }
    }

    fn entry_time(&self) -> Crossing {
        if self.t == 0.0 {
            return Crossing {
                gap: [0.0; 3],
                speed: 1.0,
            };
        }
        let axis = self.entry;
        let near = f64::from(self.cell[axis]) + f64::from(self.step[axis] < 0);
        self.crossing((axis, near * self.size))
    }

    /// The faces in front of the ray in `cell`.
    fn faces(&self, cell: IVec3) -> DVec3 {
        (cell.as_dvec3() + self.step.max(IVec3::ZERO).as_dvec3()) * self.size
    }

    fn times(&self, faces: DVec3) -> DVec3 {
        let still = self.step.cmpeq(IVec3::ZERO);
        let gaps = (faces - self.origin) - self.origin_error;
        DVec3::select(still, DVec3::INFINITY, gaps / self.dir)
    }

    /// The axis on which the ray leaves `cell`. `times` are its crossings.
    fn exit(&self, cell: IVec3, times: DVec3) -> usize {
        let axis = times.min_position();
        let close = times.cmple(DVec3::splat(times[axis] * SLACK));
        if close.bitmask().is_power_of_two() {
            return axis;
        }
        self.exact_exit(cell)
    }

    #[cold]
    fn exact_exit(&self, cell: IVec3) -> usize {
        let faces = self.faces(cell);
        (0..3)
            .filter(|&axis| self.step[axis] != 0)
            .map(|axis| (axis, faces[axis]))
            .reduce(|a, b| if self.before(b, a) { b } else { a })
            .map_or(0, |(axis, _)| axis)
    }

    fn reach(&mut self, axis: usize, time: f64) -> Option<()> {
        (self.t, self.entry) = (time, axis);
        (time <= self.end).then_some(())
    }

    fn advance(&mut self) -> Option<()> {
        let axis = self.exit(self.cell, self.next);
        self.reach(axis, self.next[axis])?;
        self.cell[axis] = self.cell[axis].checked_add(self.step[axis])?;
        self.next[axis] = self.after[axis];
        let ahead = f64::from(self.step[axis] + self.step[axis].max(0));
        self.after[axis] = self.time((axis, (f64::from(self.cell[axis]) + ahead) * self.size));
        Some(())
    }

    fn skip_chunk(&mut self, base: IVec3) -> Option<()> {
        let last = base + self.step.max(IVec3::ZERO) * (CHUNK_SIZE - IVec3::ONE);
        let faces = self.faces(last);
        let times = self.times(faces);
        let axis = self.exit(last, times);
        self.reach(axis, times[axis])?;
        self.cell[axis] = last[axis].checked_add(self.step[axis])?;
        self.settle(Some((axis, faces[axis])))
    }

    /// Find the last plane at or below the ray, preserving the axis order
    /// at ties. The two extra cells let us reject rays outside the i32 range.
    #[cold]
    fn distant_cell(&self, axis: usize, entry: (usize, f64)) -> Option<i32> {
        let backward = self.step[axis] < 0;
        let mut lo = i64::from(i32::MIN) - 1;
        let mut hi = i64::from(i32::MAX) + 2;
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if self.before((axis, mid as f64 * self.size), entry) == backward {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        i32::try_from(lo).ok()
    }

    /// Find the cell on the other axes when the ray crosses the face `entry`, or
    /// on all of them where it starts. `None` if an `i32` cannot hold it.
    fn settle(&mut self, entry: Option<(usize, f64)>) -> Option<()> {
        let travel = self.dir * self.t;
        let at = (self.origin + travel) + self.origin_error;
        for axis in 0..3 {
            if entry.is_some_and(|(crossed, _)| crossed == axis) {
                continue;
            }
            let nearest = (at[axis] / self.size).round();
            let face = nearest * self.size;
            let backward = self.step[axis] < 0;
            let crossed = match entry {
                Some(entry) if self.step[axis] != 0 => {
                    // Cancellation can put a distant ray back in a chunk it
                    // already left. Only trust the nearest plane if the
                    // projection is accurate to within half a cell.
                    if travel[axis].abs() * RELATIVE_ERROR >= 0.5 * self.size {
                        self.cell[axis] = self.distant_cell(axis, entry)?;
                        continue;
                    }
                    self.before((axis, face), entry)
                }
                _ if backward => self.gap(axis, face) >= 0.0,
                _ => self.gap(axis, face) <= 0.0,
            };
            let cell = nearest - f64::from(crossed == backward);
            self.cell[axis] = cell as i32;
            if f64::from(self.cell[axis]) != cell {
                return None;
            }
        }
        let faces = self.faces(self.cell);
        self.next = self.times(faces);
        self.after = self.times(self.faces(self.cell.saturating_add(self.step)));
        Some(())
    }

    /// How far the ray went from its start to the face it crossed last.
    fn distance(&self, entry: Crossing) -> f64 {
        // The caller may have the limit as a plain number or as the length of
        // the way. Both have to match.
        self.whole_distance(entry).unwrap_or_else(|| {
            // The walk's time is approximate. Combine both remainders before
            // rounding the gap for the inclusive distance check.
            let [gap, rest, offset] = entry.gap;
            let time = (gap + (rest + offset)) / entry.speed;
            (self.dir * time).length()
        })
    }

    /// The distance if `f64` holds it without rounding. For that `dir` needs a
    /// whole length.
    fn whole_distance(&self, entry: Crossing) -> Option<f64> {
        let dir = self.dir.abs();
        if self.t == 0.0 || dir != dir.trunc() || dir.max_element() >= WHOLE {
            return None;
        }
        let len = dir.length().round();
        // `len` is so close that comparing the lowest 64 bits is enough.
        let square = |whole: f64| (whole as i64).wrapping_mul(whole as i64);
        let squares = dir.to_array().map(square);
        if squares.into_iter().fold(0, i64::wrapping_add) != square(len) {
            return None;
        }
        let gap = entry.exact_gap()?;
        let speed = entry.speed;
        // `gap * len / speed`, with what each step rounds off.
        let product = gap * len;
        let lost = gap.mul_add(len, -product);
        let left = |distance: f64| (-distance).mul_add(speed, product) + lost;
        let rounded = product / speed;
        let distance = rounded + left(rounded) / speed;
        (left(distance) == 0.0).then_some(distance)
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
    let chunk = CHUNK_SIZE.as_dvec3() * grid.transform.voxel_world_size;
    let jumps = limit * (dir.abs() / chunk).element_sum();
    if jumps * SCANNED_PER_JUMP < grid.chunk_count() as f64 {
        Some(cell_range())
    } else {
        grid.voxel_bounds()
    }
}

fn voxel_dda(grid: &Grid, origin: DVec3, dir: DVec3, range: f64, z_clip: i32) -> Option<Walk> {
    // Normalizing here could part faces that the ray reaches together.
    let local = |v| {
        if grid.transform.rotation == DQuat::IDENTITY {
            v
        } else {
            grid.transform.world_dir_to_local(v)
        }
    };
    let dir = local(dir);
    let limit = range / dir.length();
    let bounds = walk_bounds(grid, dir, limit)?;
    let size = grid.transform.voxel_world_size;
    let (origin, error) = if grid.transform.origin == DVec3::ZERO {
        (local(origin), DVec3::ZERO)
    } else {
        let (point, error) = two_sum(origin, -grid.transform.origin);
        (local(point), local(error))
    };
    let walk = Walk::new((origin, error), dir, size, bounds, limit)?;
    walk_grid(grid, walk, z_clip)
}

/// Walk until the first solid voxel. Looks up each chunk once, then walks its
/// slabs in place or jumps across air.
// Long rays are about a third slower when this is inlined into its caller.
#[inline(never)]
fn walk_grid(grid: &Grid, mut walk: Walk, z_clip: i32) -> Option<Walk> {
    // The slack on the exit time can span many chunks for distant rays.
    while walk.cell.cmpge(walk.bounds.0).all() && walk.cell.cmple(walk.bounds.1).all() {
        let (index, offset) = voxel_split(walk.cell);
        let base = walk.cell - offset.as_ivec3();
        let Some(chunk) = grid.chunk(index) else {
            walk.skip_chunk(base)?;
            continue;
        };
        let mut local = offset;
        while local.cmplt(CHUNK_SIZE.as_uvec3()).all() {
            if walk.cell.z >= z_clip && Grid::chunk_voxel_solid(chunk, local) {
                return Some(walk);
            }
            walk.advance()?;
            // Negative offsets also fall outside the unsigned chunk extent.
            local = (walk.cell - base).as_uvec3();
        }
    }
    None
}
