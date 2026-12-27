//! 3D-DDA: walking the cells of a voxel grid along a ray.
//!
//! Shared by the terrain, terrain shadow and sprite ray loops. Everything is
//! per axis and picked by index, so it stays in arrays instead of glam types.

use glam::{IVec3, Vec3};

/// A direction component below this counts as parallel to the axis.
pub(crate) const PARALLEL: f32 = 1e-9;

/// Index of the axis with the smallest `t_max` (the next boundary the
/// ray crosses).
#[inline]
pub(crate) fn min_axis(t_max: [f32; 3]) -> usize {
    if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
        0
    } else if t_max[1] <= t_max[2] {
        1
    } else {
        2
    }
}

/// A ray inside one cell of the grid, ready to step to the next.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct GridWalk {
    pub cell: [i32; 3],
    /// Cell step per axis: `-1`, `1`, or `0` if the ray runs parallel to it.
    pub step: [i32; 3],
    /// Ray parameter where the current cell was entered.
    pub t: f32,
    /// Ray parameter where the walk ends.
    pub t_exit: f32,
    /// Ray parameter of the next boundary per axis, and between boundaries.
    /// `+inf` on axes the ray runs parallel to, so those are never stepped.
    pub t_max: [f32; 3],
    pub t_delta: [f32; 3],
    /// Axis of the face crossed into this cell; [`Self::NO_AXIS`] if the ray
    /// started in it.
    pub last_axis: usize,
}

impl GridWalk {
    pub(crate) const NO_AXIS: usize = 3;

    /// Start in `cell`, which holds the ray at parameter `t`.
    #[inline]
    pub(crate) fn from_cell(
        cell: [i32; 3],
        origin: [f32; 3],
        dir: [f32; 3],
        cell_size: f32,
        (t, t_exit): (f32, f32),
    ) -> Self {
        let mut walk = Self {
            cell,
            step: [0; 3],
            t,
            t_exit,
            t_max: [f32::INFINITY; 3],
            t_delta: [f32::INFINITY; 3],
            last_axis: Self::NO_AXIS,
        };
        for a in 0..3 {
            if dir[a] > PARALLEL {
                walk.step[a] = 1;
                let boundary = (cell[a] + 1) as f32 * cell_size;
                walk.t_max[a] = (boundary - origin[a]) / dir[a];
                walk.t_delta[a] = cell_size / dir[a];
            } else if dir[a] < -PARALLEL {
                walk.step[a] = -1;
                let boundary = cell[a] as f32 * cell_size;
                walk.t_max[a] = (boundary - origin[a]) / dir[a];
                walk.t_delta[a] = -cell_size / dir[a];
            }
        }
        walk
    }

    /// Start where the ray enters the box of cells `lo..hi`, at `t`. The face
    /// it enters through counts as the last step; a ray starting inside the
    /// box has none.
    #[inline]
    pub(crate) fn enter_box(
        lo: [i32; 3],
        hi: [i32; 3],
        origin: [f32; 3],
        dir: [f32; 3],
        cell_size: f32,
        (t, t_exit): (f32, f32),
    ) -> Self {
        let p = (Vec3::from(origin) + Vec3::from(dir) * t) / cell_size;
        // On a boundary, a ray going down is about to enter the lower cell.
        let down = Vec3::from(dir).cmplt(Vec3::splat(-PARALLEL));
        let cell = Vec3::select(down, p.ceil() - 1.0, p.floor()).as_ivec3();
        let mut cell = cell.clamp(IVec3::from(lo), IVec3::from(hi) - 1).to_array();

        // The ray is inside once it has crossed the near plane of every axis,
        // so it enters through the plane it crosses last.
        let mut entry_axis = Self::NO_AXIS;
        let mut entry_t = 0.0;
        for a in 0..3 {
            if dir[a].abs() <= PARALLEL {
                continue;
            }
            let near = if dir[a] > 0.0 { lo[a] } else { hi[a] };
            let near_t = (near as f32 * cell_size - origin[a]) / dir[a];
            if near_t >= entry_t {
                entry_axis = a;
                entry_t = near_t;
            }
        }
        if entry_axis != Self::NO_AXIS {
            // `p` is on the boundary here and may round to either side.
            let a = entry_axis;
            cell[a] = if dir[a] > 0.0 { lo[a] } else { hi[a] - 1 };
        }

        Self {
            last_axis: entry_axis,
            ..Self::from_cell(cell, origin, dir, cell_size, (t, t_exit))
        }
    }

    /// Still in the box of cells `lo..hi` and not past `t_exit`?
    #[inline]
    pub(crate) fn inside(&self, lo: [i32; 3], hi: [i32; 3]) -> bool {
        let within = |a: usize| self.cell[a] >= lo[a] && self.cell[a] < hi[a];
        let past_exit = self.t > self.t_exit;
        within(0) && within(1) && within(2) && !past_exit
    }

    /// Ray parameter where the ray leaves the current cell.
    #[inline]
    pub(crate) fn t_leave(&self) -> f32 {
        self.t_max[min_axis(self.t_max)]
    }

    /// Step into the next cell.
    #[inline]
    pub(crate) fn advance(&mut self) {
        let a = min_axis(self.t_max);
        self.t = self.t_max[a];
        self.cell[a] += self.step[a];
        self.t_max[a] += self.t_delta[a];
        self.last_axis = a;
    }

    /// Normal of the face crossed into the current cell; zero if the ray
    /// started in it.
    #[inline]
    pub(crate) fn normal(&self) -> [f32; 3] {
        let mut n = [0.0; 3];
        if self.last_axis != Self::NO_AXIS {
            n[self.last_axis] = -(self.step[self.last_axis] as f32);
        }
        n
    }
}

/// Jumps a [`GridWalk`] across boxes known to be empty.
///
/// Where the ray crosses two boundaries at once, a jump may pass a different
/// corner cell than single steps would. That is fine for camera rays, whose
/// brick maps are always up to date; shadow rays use `ShadowWalk` instead.
pub(crate) struct BoxSkip {
    origin: [f32; 3],
    /// `1 / dir`, so a jump multiplies instead of dividing.
    inv: [f32; 3],
    cell_size: f32,
}

impl BoxSkip {
    #[inline]
    pub(crate) fn new(origin: [f32; 3], dir: [f32; 3], cell_size: f32) -> Self {
        Self {
            origin,
            inv: dir.map(|d| 1.0 / d),
            cell_size,
        }
    }

    /// Leave the empty box of `1 << shift` cells per side around the current
    /// cell. `false` if the ray never leaves it.
    ///
    /// The exit axis lands exactly on the boundary cell. The other axes move
    /// by the number of boundaries they cross, counted from `t` differences:
    /// recomputing the position from `origin + dir * t` loses too much
    /// precision far from the camera and lands one cell off, which showed as
    /// dark seams and sky pinholes on distant geometry.
    #[inline]
    pub(crate) fn leave(&self, walk: &mut GridWalk, shift: u32) -> bool {
        let mut exit_t = f32::INFINITY;
        let mut exit_axis = GridWalk::NO_AXIS;
        let mut plane = [0; 3];
        for a in 0..3 {
            if walk.step[a] == 0 {
                continue;
            }
            let ahead = i32::from(walk.step[a] > 0);
            plane[a] = ((walk.cell[a] >> shift) + ahead) << shift;
            let t = (plane[a] as f32 * self.cell_size - self.origin[a]) * self.inv[a];
            if t < exit_t {
                exit_t = t;
                exit_axis = a;
            }
        }
        if exit_axis == GridWalk::NO_AXIS {
            return false;
        }
        for a in 0..3 {
            if a == exit_axis || walk.step[a] == 0 || walk.t_max[a] > exit_t {
                continue;
            }
            let crossed = ((exit_t - walk.t_max[a]) / walk.t_delta[a]) as i32 + 1;
            walk.cell[a] += crossed * walk.step[a];
            walk.t_max[a] += crossed as f32 * walk.t_delta[a];
        }
        let behind = i32::from(walk.step[exit_axis] < 0);
        walk.cell[exit_axis] = plane[exit_axis] - behind;
        walk.t_max[exit_axis] = exit_t + walk.t_delta[exit_axis];
        walk.t = exit_t.max(walk.t);
        walk.last_axis = exit_axis;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LO: [i32; 3] = [-8, 0, 16];
    const HI: [i32; 3] = [24, 32, 48];

    fn enter(origin: [f32; 3], dir: [f32; 3], t: f32) -> GridWalk {
        GridWalk::enter_box(LO, HI, origin, dir, 1.0, (t, f32::INFINITY))
    }

    /// Rays from outside, aimed at points spread over the inside of the box,
    /// with the parameter where they enter it.
    fn rays() -> impl Iterator<Item = ([f32; 3], [f32; 3], f32)> {
        let (lo, hi) = (IVec3::from(LO).as_vec3(), IVec3::from(HI).as_vec3());
        (1..=500u32).map(move |i| {
            let spread = |k: u32| ((i * k + 1) as f32 * 0.618_034).fract();
            let target = lo + (hi - lo) * Vec3::new(spread(1), spread(7), spread(13));
            let away = Vec3::new(spread(3), spread(5), spread(11)) - 0.5;
            let origin = target + away.normalize() * 100.0;
            let dir = target - origin;
            let (a, b) = ((lo - origin) / dir, (hi - origin) / dir);
            (origin.into(), dir.into(), a.min(b).max_element())
        })
    }

    #[test]
    fn enters_through_the_face_the_ray_hits() {
        // The dir length changes how `t` rounds, not the voxel.
        for length in [1.0, 1e4] {
            for a in 0..3 {
                for (sign, plane, cell) in [(1.0, LO[a], LO[a]), (-1.0, HI[a], HI[a] - 1)] {
                    let mut origin = [4.5, 20.5, 30.5];
                    origin[a] = plane as f32 - sign * 10.3;
                    let mut dir = [0.0; 3];
                    dir[a] = sign * length;
                    let walk = enter(origin, dir, 10.3 / length);
                    let mut want = [4, 20, 30];
                    want[a] = cell;
                    assert_eq!(walk.cell, want, "axis {a}, direction {sign}");
                    let mut normal = [0.0; 3];
                    normal[a] = -sign;
                    assert_eq!(walk.normal(), normal);
                }
            }
        }
    }

    /// From very far away the entry point is off by whole cells, but the ray
    /// still starts in the outermost one.
    #[test]
    fn distant_rays_start_at_the_edge_of_the_box() {
        for i in 1..100 {
            let distance = 1e6 * i as f32;
            let speed = 1.0 + 0.01 * i as f32;
            let walk = enter(
                [-distance, 20.5, 30.5],
                [speed, 0.0, 0.0],
                (distance - 8.0) / speed,
            );
            assert_eq!(walk.cell, [LO[0], 20, 30], "from {distance}");
        }
    }

    #[test]
    fn a_ray_starting_inside_has_no_entry_face() {
        let mut walk = enter([4.5, 20.5, 30.5], [0.0, 1.0, 0.0], 0.0);
        assert_eq!((walk.cell, walk.normal()), ([4, 20, 30], [0.0; 3]));
        walk.advance();
        assert_eq!((walk.cell, walk.t), ([4, 21, 30], 0.5));
        assert_eq!(walk.normal(), [0.0, -1.0, 0.0]);
    }

    /// A ray starting exactly on a boundary starts in the cell it moves into,
    /// however slowly it moves.
    #[test]
    fn starts_in_the_cell_ahead_of_a_boundary() {
        for a in 0..3 {
            for speed in [1.0, 1e-3, 1e-7] {
                for (dir_a, step) in [(speed, 0), (-speed, -1)] {
                    let mut origin: [f32; 3] = [4.5, 20.5, 30.5];
                    origin[a] = origin[a].floor();
                    let mut dir = [0.0; 3];
                    dir[(a + 1) % 3] = 1.0;
                    dir[a] = dir_a;
                    let mut want = [4, 20, 30];
                    want[a] += step;
                    let walk = enter(origin, dir, 0.0);
                    assert_eq!(walk.cell, want, "axis {a}, direction {dir_a}");
                    assert_eq!(walk.normal(), [0.0; 3]);
                }
            }
        }
    }

    /// Each cell must hold the ray between the parameters it is entered and
    /// left at, until the ray leaves the box.
    #[test]
    fn walk_follows_the_ray() {
        for (origin, dir, t) in rays() {
            let mut walk = enter(origin, dir, t);
            assert!(walk.inside(LO, HI));
            while walk.inside(LO, HI) {
                let middle = walk.t.midpoint(walk.t_leave());
                let p = Vec3::from(origin) + Vec3::from(dir) * middle;
                let cell = IVec3::from(walk.cell).as_vec3();
                let outside = (cell - p).max(p - cell - 1.0).max_element();
                assert!(outside < 1e-3, "{p} is not in {cell}");
                walk.advance();
            }
        }
        let mut walk = enter([4.5, 20.5, 6.0], [0.0, 0.0, 1.0], 10.0);
        walk.t_exit = 9.0;
        assert!(!walk.inside(LO, HI), "past the end of the ray");
    }

    /// Jumping over a box ends in the cell that plain steps lead to.
    #[test]
    fn box_skip_matches_single_steps() {
        for shift in [1, 3, 4] {
            for (origin, dir, t) in rays() {
                let skip = BoxSkip::new(origin, dir, 1.0);
                let mut jumped = enter(origin, dir, t);
                let mut stepped = jumped;
                while jumped.inside(LO, HI) {
                    let block = |w: &GridWalk| w.cell.map(|c| c >> shift);
                    let start = block(&stepped);
                    while block(&stepped) == start {
                        stepped.advance();
                    }
                    assert!(skip.leave(&mut jumped, shift));
                    assert_eq!(jumped.cell, stepped.cell, "shift {shift}");
                    assert_eq!(jumped.last_axis, stepped.last_axis);
                    assert!((jumped.t - stepped.t).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn box_skip_stops_when_the_ray_goes_nowhere() {
        let (origin, dir) = ([4.5, 20.5, 30.5], [0.0; 3]);
        let mut walk = enter(origin, dir, 0.0);
        assert!(!BoxSkip::new(origin, dir, 1.0).leave(&mut walk, 3));
    }
}
