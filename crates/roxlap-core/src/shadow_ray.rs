//! Walking a hard-shadow ray through a voxel grid until something blocks it.
//!
//! The caller says what each cell holds, so grids can store voxels as they
//! like: `roxlap-scene` keeps chunks in a map, the renderer in a table.

use glam::{IVec3, Vec3};

use crate::dda::intersect_aabb;
use crate::grid_walk::{GridWalk, PARALLEL};

/// What a shadow ray finds in a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowCell {
    /// Blocks the ray.
    Solid,
    /// Lets the ray through.
    Air,
    /// Lets the ray through, and so does the whole aligned cube of
    /// `1 << shift` cells per side around the cell, so the ray may jump it.
    EmptyBox(u32),
}

/// Is a ray from `origin` along `dir` blocked before `max_t` by a cell in the
/// box `lo..hi`? `look` says what a cell holds.
///
/// Everything is in cells, and `max_t` in units of `dir`'s length. After
/// `max_steps` cells the ray counts as unblocked; a jumped box costs as many
/// steps as walking through it, so jumps don't change the answer.
#[must_use]
pub fn shadow_ray_blocked(
    (lo, hi): (IVec3, IVec3),
    origin: Vec3,
    dir: Vec3,
    max_t: f32,
    max_steps: u32,
    look: impl FnMut(IVec3) -> ShadowCell,
) -> bool {
    // Runs along the far side of the box, just outside.
    let parallel = dir.abs().cmple(Vec3::splat(PARALLEL));
    if (parallel & origin.cmpge(hi.as_vec3())).any() {
        return false;
    }
    let (origin, dir) = (origin.to_array(), dir.to_array());
    let (lo_f, hi_f) = (lo.as_vec3().to_array(), hi.as_vec3().to_array());
    let Some((t_enter, t_exit)) = intersect_aabb(origin, dir, lo_f, hi_f) else {
        return false;
    };
    if t_enter >= t_exit {
        return false; // Touches the box from outside.
    }
    let (lo, hi) = (lo.to_array(), hi.to_array());
    let t_range = (t_enter, t_exit.min(max_t));
    let walk = GridWalk::enter_box(lo, hi, origin, dir, 1.0, t_range);
    let walk = ShadowWalk::new(walk, origin, dir, 1.0);
    walk_blocked(walk, (lo, hi), max_steps, look)
}

/// [`shadow_ray_blocked`] for a ray that is already in the grid.
#[inline]
pub(crate) fn walk_blocked(
    mut walk: ShadowWalk,
    (lo, hi): ([i32; 3], [i32; 3]),
    max_steps: u32,
    mut look: impl FnMut(IVec3) -> ShadowCell,
) -> bool {
    let mut used = 0u32;
    while used < max_steps && walk.at.inside(lo, hi) {
        match look(walk.at.cell.into()) {
            ShadowCell::Solid => return true,
            ShadowCell::Air => {
                walk.advance();
                used += 1;
            }
            ShadowCell::EmptyBox(shift) => {
                let from = walk.at.cell;
                if !walk.leave(shift) {
                    return false;
                }
                let crossed: u32 = (0..3).map(|a| from[a].abs_diff(walk.at.cell[a])).sum();
                used = used.saturating_add(crossed);
            }
        }
    }
    false
}

/// A [`GridWalk`] that visits the same cells whether it steps or jumps, so
/// shadows don't depend on which empty boxes are known.
///
/// [`GridWalk::advance`] adds up `t_delta`, and its rounding can swap two
/// boundaries at nearly the same `t`. Here every `t_max` is worked out from the
/// boundary itself. Terrain rays don't need that, and are 10% slower with it.
pub(crate) struct ShadowWalk {
    at: GridWalk,
    origin: [f32; 3],
    /// `1 / dir`.
    inv: [f32; 3],
    cell_size: f32,
}

impl ShadowWalk {
    /// Go on from where `at` is on the ray.
    #[inline]
    pub(crate) fn new(at: GridWalk, origin: [f32; 3], dir: [f32; 3], cell_size: f32) -> Self {
        let mut walk = Self {
            at,
            origin,
            inv: dir.map(|d| 1.0 / d),
            cell_size,
        };
        for a in 0..3 {
            if at.step[a] != 0 {
                walk.at.t_max[a] = walk.t_leaving(a, at.cell[a]);
            }
        }
        walk
    }

    /// Ray parameter where the ray, moving along axis `a`, leaves `cell`.
    #[inline]
    fn t_leaving(&self, a: usize, cell: i32) -> f32 {
        let boundary = cell + i32::from(self.at.step[a] > 0);
        (boundary as f32 * self.cell_size - self.origin[a]) * self.inv[a]
    }

    /// Step into the next cell.
    #[inline]
    fn advance(&mut self) {
        self.at.advance();
        let a = self.at.last_axis;
        self.at.t_max[a] = self.t_leaving(a, self.at.cell[a]);
    }

    /// Leave the empty box of `1 << shift` cells per side around the current
    /// cell, ending exactly where [`Self::advance`] would. `false` if the ray
    /// never leaves it.
    #[inline]
    fn leave(&mut self, shift: u32) -> bool {
        let mut exit_t = f32::INFINITY;
        let mut exit_axis = GridWalk::NO_AXIS;
        // The box's last cell in the direction of the ray.
        let mut last = self.at.cell;
        let low_bits = (1 << shift) - 1;
        for a in 0..3 {
            if self.at.step[a] == 0 {
                continue;
            }
            last[a] = if self.at.step[a] > 0 {
                last[a] | low_bits
            } else {
                last[a] & !low_bits
            };
            let t = self.t_leaving(a, last[a]);
            if t < exit_t {
                exit_t = t;
                exit_axis = a;
            }
        }
        if exit_axis == GridWalk::NO_AXIS {
            return false;
        }
        for a in 0..3 {
            // Of boundaries at the same `t`, `advance` crosses the lower axis
            // first.
            let crossed = |t: f32| t < exit_t || (t == exit_t && a < exit_axis);
            if a == exit_axis || !crossed(self.at.t_max[a]) {
                continue;
            }
            // Estimate the cell, then correct what rounding got wrong.
            let (from, step) = (self.at.cell[a], self.at.step[a]);
            let count = ((exit_t - self.at.t_max[a]) / self.at.t_delta[a]) as i32 + 1;
            let mut cell = from + step * count.min((last[a] - from).abs());
            while cell != from && !crossed(self.t_leaving(a, cell - step)) {
                cell -= step;
            }
            while crossed(self.t_leaving(a, cell)) {
                cell += step;
            }
            self.at.cell[a] = cell;
            self.at.t_max[a] = self.t_leaving(a, cell);
        }
        let a = exit_axis;
        self.at.cell[a] = last[a] + self.at.step[a];
        self.at.t_max[a] = self.t_leaving(a, self.at.cell[a]);
        self.at.t = exit_t;
        self.at.last_axis = a;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOX: (IVec3, IVec3) = (IVec3::new(-8, -8, -8), IVec3::splat(24));

    fn hits(wall: IVec3, origin: Vec3, dir: Vec3, max_t: f32, max_steps: u32) -> bool {
        let look = |cell| {
            if cell == wall {
                ShadowCell::Solid
            } else {
                ShadowCell::Air
            }
        };
        shadow_ray_blocked(BOX, origin, dir, max_t, max_steps, look)
    }

    #[test]
    fn stops_at_the_light_the_box_and_the_step_limit() {
        let (wall, origin) = (IVec3::new(10, 0, 0), Vec3::splat(0.5));
        assert!(hits(wall, origin, Vec3::X, 9.5, 11));
        assert!(!hits(wall, origin, Vec3::X, 9.4, 11), "light before it");
        assert!(!hits(wall, origin, Vec3::X, 9.5, 10), "out of steps");
        assert!(!hits(wall, origin, Vec3::NEG_X, 1e9, 1000), "behind");
        assert!(!hits(IVec3::new(24, 0, 0), origin, Vec3::X, 1e9, 1000));
        let outside = Vec3::new(-50.5, 0.5, 0.5);
        assert!(hits(wall, outside, Vec3::X, 1e9, 1000), "from outside");
        assert!(!hits(wall, outside, Vec3::X, 40.0, 1000));
        assert!(!hits(wall, outside, Vec3::Y, 1e9, 1000), "misses the box");
        assert!(!hits(wall, origin, Vec3::ZERO, 1e9, 1000), "goes nowhere");
    }

    /// A ray leaving a surface it starts exactly on must not hit it.
    #[test]
    fn a_ray_leaving_a_boundary_is_not_blocked_by_the_cell_behind() {
        let (wall, origin) = (IVec3::ZERO, Vec3::new(0.0, 0.5, 0.5));
        assert!(!hits(wall, origin, Vec3::NEG_X, 1e9, 1000));
        assert!(hits(wall, origin, Vec3::X, 1e9, 1000));
        assert!(!hits(wall, origin.with_x(1.0), Vec3::X, 1e9, 1000));
        assert!(hits(wall, origin.with_x(1.0), Vec3::NEG_X, 1e9, 1000));
    }

    /// Jumping empty boxes gives the same answer for every step limit.
    #[test]
    fn jumps_do_not_change_the_answer() {
        let wall = IVec3::new(17, 9, 3);
        let origin = Vec3::new(-7.3, -6.6, -4.9);
        let dir = (wall.as_vec3() + 0.4 - origin).normalize();
        for max_steps in 0..80 {
            let look = |cell: IVec3| match cell {
                c if c == wall => ShadowCell::Solid,
                c if c >> 3 == wall >> 3 => ShadowCell::Air,
                _ => ShadowCell::EmptyBox(3),
            };
            assert_eq!(
                shadow_ray_blocked(BOX, origin, dir, 1e9, max_steps, look),
                hits(wall, origin, dir, 1e9, max_steps),
                "{max_steps} steps"
            );
        }
        assert!(hits(wall, origin, dir, 1e9, 80));
    }

    /// A ray through a voxel edge visits the same cells with and without
    /// jumps, so an outdated brick map can't change the shadow.
    #[test]
    fn jumps_do_not_skip_cells_on_a_diagonal() {
        let (wall, origin) = (IVec3::new(8, 7, 0), Vec3::splat(0.5));
        for dir in [
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0).normalize(),
        ] {
            let look = |cell: IVec3| match cell {
                c if c == wall => ShadowCell::Solid,
                c if c >> 3 == wall >> 3 => ShadowCell::Air,
                _ => ShadowCell::EmptyBox(3),
            };
            assert!(hits(wall, origin, dir, 1e9, 1000));
            assert!(shadow_ray_blocked(BOX, origin, dir, 1e9, 1000, look));
        }
    }

    /// Every cell is solid here, so any ray that gets into the box is blocked.
    #[test]
    fn rays_that_only_touch_the_box_are_not_blocked() {
        let blocked = |origin, dir| {
            let bounds = (IVec3::ZERO, IVec3::splat(16));
            shadow_ray_blocked(bounds, origin, dir, 1e9, 1000, |_| ShadowCell::Solid)
        };
        for a in 0..3 {
            let (out, along) = (Vec3::AXES[a], Vec3::AXES[(a + 1) % 3]);
            let near = Vec3::splat(0.5) * (1.0 - out);
            let far = near + 16.0 * out;
            assert!(!blocked(near, -out), "leaves the near face {a}");
            assert!(blocked(near, out));
            assert!(blocked(near, along), "in the first cells");
            assert!(!blocked(far, out), "leaves the far face {a}");
            assert!(blocked(far, -out));
            assert!(!blocked(far, along), "slides along the far face {a}");
            // Passes an edge of the box from outside.
            let edge = near + 14.5 * along - out;
            assert!(!blocked(edge, out + along), "touches an edge");
            assert!(blocked(edge - 0.5 * along, out + along));
        }
    }

    /// Steps and jumps must end in exactly the same state. Diagonal rays cross
    /// several boundaries at once, or nearly so when the direction is rounded.
    #[test]
    fn jumps_match_single_steps() {
        let (lo, hi) = (BOX.0.to_array(), BOX.1.to_array());
        let spread = |i: i32, k: i32| ((i * k + 1) as f32 * 0.618_034).fract() * 2.0 - 1.0;
        let any = (1..300).map(|i| Vec3::new(spread(i, 3), spread(i, 5), spread(i, 11)));
        let diagonal = (0..27).map(|i| (IVec3::new(i % 3, i / 3 % 3, i / 9) - 1).as_vec3());
        for dir in any.chain(diagonal).filter(|dir| *dir != Vec3::ZERO) {
            for dir in [dir, dir.normalize(), dir.normalize() * 0.37] {
                for start in [0.0, 0.3, 0.5, 5.7, 8.0] {
                    for (shift, cell_size) in [(1, 1.0), (3, 1.0), (3, 4.0), (4, 1.0)] {
                        let origin = [start * cell_size; 3];
                        let dir = dir.to_array();
                        let t = (0.0, f32::INFINITY);
                        let walk = || GridWalk::enter_box(lo, hi, origin, dir, cell_size, t);
                        let mut jumped = ShadowWalk::new(walk(), origin, dir, cell_size);
                        let mut stepped = ShadowWalk::new(walk(), origin, dir, cell_size);
                        while jumped.at.inside(lo, hi) {
                            let block = |w: &ShadowWalk| w.at.cell.map(|c| c >> shift);
                            let from = block(&stepped);
                            while block(&stepped) == from {
                                stepped.advance();
                            }
                            assert!(jumped.leave(shift));
                            assert_eq!(jumped.at, stepped.at, "{origin:?} {dir:?} {shift}");
                        }
                    }
                }
            }
        }
    }
}
