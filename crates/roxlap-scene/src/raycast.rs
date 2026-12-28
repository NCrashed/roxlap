//! Grid-local ray traversal for scene queries. All distances are in voxels.

use glam::{DVec3, IVec3};

use crate::{Grid, addr::CHUNK_SIZE, voxel_split};

#[cfg(test)]
mod tests;

/// Clip to the half-open populated bounds before converting to i32.
/// The upper face can lie one past the largest representable cell.
fn clip(origin: DVec3, dir: DVec3, (lo, hi): (DVec3, DVec3), limit: f64) -> Option<(f64, f64)> {
    let away_below = origin.cmplt(lo) & dir.cmple(DVec3::ZERO);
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
            cell: (origin + dir * t).floor().as_ivec3(),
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

/// Look up each chunk once, then walk its slabs in place or jump across air.
pub(super) fn voxel_dda(
    grid: &Grid,
    origin: DVec3,
    dir: DVec3,
    limit: f64,
    z_clip: i32,
) -> Option<(IVec3, f64)> {
    let mut walk = Walk::new(origin, dir, grid.voxel_bounds()?, limit)?;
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
pub(super) fn first_solid_near(
    grid: &Grid,
    origin: DVec3,
    dir: DVec3,
    limit: f64,
) -> Option<(IVec3, f64)> {
    // The path rarely leaves its first chunk, so look that up only once.
    let mut cell = origin.floor().as_ivec3();
    let (first, _) = voxel_split(cell);
    let chunk = grid.chunk(first);
    let solid = |cell| {
        let (index, voxel) = voxel_split(cell);
        let chunk = if index == first {
            chunk
        } else {
            grid.chunk(index)
        };
        chunk.is_some_and(|chunk| Grid::chunk_voxel_solid(chunk, voxel))
    };
    if solid(cell) {
        return Some((cell, 0.0));
    }
    // Ending exactly on a face counts as crossing it, in both directions.
    let end = origin + dir * limit;
    let last = DVec3::select(dir.cmplt(DVec3::ZERO), end.ceil() - 1.0, end.floor()).as_ivec3();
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
