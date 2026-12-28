//! Finding the first solid voxel on a ray through a sprite.

use glam::Mat3;

use super::SpriteDense;
use crate::dda::intersect_aabb;
use crate::grid_walk::GridWalk;

/// Rays per packet.
pub(super) const LANES: usize = 8;

/// Inverse of the sprite basis (columns `s | h | f`), or `None` if
/// degenerate. Maps a world delta into local voxel space.
///
/// Not [`Mat3::inverse`]: that has no degeneracy threshold and rounds
/// differently.
pub(super) fn invert_basis(basis: Mat3) -> Option<Mat3> {
    let (s, h, f) = (basis.x_axis, basis.y_axis, basis.z_axis);
    let adjugate = Mat3::from_cols(h.cross(f), f.cross(s), s.cross(h)).transpose();
    let det = basis.row(0).dot(adjugate.x_axis);
    if det.abs() < 1e-12 {
        return None;
    }
    Some(adjugate * (1.0 / det))
}

/// Walk a ray (in sprite-local voxel space) to its first solid voxel. The ray
/// parameter is the same as the world ray's.
pub(super) fn first_solid(
    dense: &SpriteDense,
    origin: [f32; 3],
    dir: [f32; 3],
) -> Option<GridWalk> {
    let hi = dense.dims.map(|d| d as f32);
    let t_range = intersect_aabb(origin, dir, [0.0; 3], hi)?;
    first_solid_within(dense, origin, dir, t_range)
}

/// [`first_solid`] for a ray already clipped to `(t_enter, t_exit)`.
#[inline]
pub(super) fn first_solid_within(
    dense: &SpriteDense,
    origin: [f32; 3],
    dir: [f32; 3],
    t_range: (f32, f32),
) -> Option<GridWalk> {
    let mut walk = GridWalk::enter_box([0; 3], dense.dims, origin, dir, 1.0, t_range);
    for _ in 0..dense.max_steps() {
        if !walk.inside([0; 3], dense.dims) {
            return None;
        }
        if dense.occ[dense.idx_of(walk.cell)] {
            return Some(walk);
        }
        walk.advance();
    }
    None
}
