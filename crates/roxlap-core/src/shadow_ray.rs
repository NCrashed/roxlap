//! Walking a hard-shadow ray through a voxel grid until something blocks it.
//!
//! The caller says what each cell holds, so grids can store voxels as they
//! like: `roxlap-scene` keeps chunks in a map, the renderer in a table.

use glam::{IVec3, Vec3};

use crate::dda::intersect_aabb;
use crate::grid_walk::{BoxSkip, GridWalk};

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
    let (origin, dir) = (origin.to_array(), dir.to_array());
    let (lo_f, hi_f) = (lo.as_vec3().to_array(), hi.as_vec3().to_array());
    let Some((t_enter, t_exit)) = intersect_aabb(origin, dir, lo_f, hi_f) else {
        return false;
    };
    let (lo, hi) = (lo.to_array(), hi.to_array());
    let t_range = (t_enter, t_exit.min(max_t));
    let walk = GridWalk::enter_box(lo, hi, origin, dir, 1.0, t_range);
    let skip = BoxSkip::new(origin, dir, 1.0);
    walk_blocked(walk, &skip, (lo, hi), max_steps, look)
}

/// [`shadow_ray_blocked`] for a ray that is already in the grid.
#[inline]
pub(crate) fn walk_blocked(
    mut walk: GridWalk,
    skip: &BoxSkip,
    (lo, hi): ([i32; 3], [i32; 3]),
    max_steps: u32,
    mut look: impl FnMut(IVec3) -> ShadowCell,
) -> bool {
    let mut used = 0u32;
    while used < max_steps && walk.inside(lo, hi) {
        match look(walk.cell.into()) {
            ShadowCell::Solid => return true,
            ShadowCell::Air => {
                walk.advance();
                used += 1;
            }
            ShadowCell::EmptyBox(shift) => {
                let from = walk.cell;
                if !skip.leave(&mut walk, shift) {
                    return false;
                }
                let crossed: u32 = (0..3).map(|a| from[a].abs_diff(walk.cell[a])).sum();
                used = used.saturating_add(crossed);
            }
        }
    }
    false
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
}
