//! 3D-DDA: walking the cells of a voxel grid along a ray.
//!
//! Shared by the terrain, terrain shadow and sprite ray loops. Everything is
//! per axis and picked by index, so it stays in arrays instead of glam types.

use glam::{IVec3, Vec3};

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
            if dir[a] > 1e-9 {
                walk.step[a] = 1;
                let boundary = (cell[a] + 1) as f32 * cell_size;
                walk.t_max[a] = (boundary - origin[a]) / dir[a];
                walk.t_delta[a] = cell_size / dir[a];
            } else if dir[a] < -1e-9 {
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
        let cell = p.floor().as_ivec3();
        let mut cell = cell.clamp(IVec3::from(lo), IVec3::from(hi) - 1).to_array();

        // The ray is inside once it has crossed the near plane of every axis,
        // so it enters through the plane it crosses last.
        let mut entry_axis = Self::NO_AXIS;
        let mut entry_t = 0.0;
        for a in 0..3 {
            if dir[a].abs() <= 1e-9 {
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

        let mut walk = Self::from_cell(cell, origin, dir, cell_size, (t, t_exit));
        walk.last_axis = entry_axis;
        walk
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
