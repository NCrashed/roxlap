//! Shadows cast by sprites.

use std::sync::Arc;

use glam::{DVec3, Mat3, Vec3};

use super::SpriteDense;
use super::ray::{first_solid_within, invert_basis};
use crate::dda::{WorldOccluder, intersect_aabb};

/// XS.2 — one sprite volume in the scene shadow occluder: its decoded dense
/// voxels + world pose, with the cached inverse instance basis for
/// world→sprite-local transforms. PF.8 — the dense grid is shared
/// (`Arc`) with the draw path's per-model cache instead of deep-cloned
/// per occluder rebuild.
struct SpriteOccEntry {
    dense: Arc<SpriteDense>,
    pos: Vec3,
    pivot: Vec3,
    minv: Mat3,
}

/// XS.2 — a [`WorldOccluder`] over sprite volumes, so **sprites cast** hard
/// shadows onto terrain and each other (and so a sprite-receive query also
/// sees other sprites). Owns the decoded [`SpriteDense`] grids; populate with
/// [`Self::push`].
///
/// A world-space shadow ray is transformed into each sprite's local frame and
/// the dense occupancy is DDA-marched. The ray parameter is the same in both
/// frames, so `max_t` holds for scaled instances too. Empty ⇒ casts nothing.
#[derive(Default)]
pub struct SpriteOccluder {
    entries: Vec<SpriteOccEntry>,
}

impl SpriteOccluder {
    /// An empty occluder (casts nothing). Add sprite volumes with
    /// [`push`](Self::push).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether the occluder holds any sprite volumes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Add a decoded sprite volume at a world pose (`pos` = world pivot;
    /// `s`/`h`/`f` = model→world basis columns, the same pose the draw uses).
    /// A degenerate (non-invertible) basis is skipped. PF.8 — takes the
    /// dense grid by `Arc` (an occluder rebuild shares the draw path's
    /// cached decodes instead of re-densifying every caster per frame).
    pub fn push(
        &mut self,
        dense: Arc<SpriteDense>,
        pos: [f32; 3],
        s: [f32; 3],
        h: [f32; 3],
        f: [f32; 3],
    ) {
        // Same clip render scale as the draw entry (see
        // `draw_sprite_dense_shaded`) — shadows must match the pixels.
        let sc = dense.voxel_world_size;
        let Some(minv) = invert_basis(Mat3::from_cols_array_2d(&[s, h, f]) * sc) else {
            return;
        };
        let pivot = dense.pivot.into();
        self.entries.push(SpriteOccEntry {
            dense,
            pos: pos.into(),
            pivot,
            minv,
        });
    }
}

impl WorldOccluder for SpriteOccluder {
    fn occluded_world(&self, origin: DVec3, dir: Vec3, max_t: f32) -> bool {
        self.entries
            .iter()
            .any(|e| sprite_entry_occluded(e, origin, dir, max_t))
    }
}

/// March one sprite entry's dense occupancy along a world-space ray; `true` if
/// a solid voxel blocks it within `max_t` world units.
fn sprite_entry_occluded(e: &SpriteOccEntry, ow: DVec3, dw: Vec3, max_t: f32) -> bool {
    // World → sprite-local voxel space (same transform as the draw). SC.2 —
    // the origin subtraction runs in f64 (both are large world coords, so this
    // avoids catastrophic cancellation) then narrows to f32 for the local
    // basis apply; the sprite frame's coords are small.
    let rel = (ow - e.pos.as_dvec3()).as_vec3();
    let origin = (e.minv * rel + e.pivot).to_array();
    let dir = (e.minv * dw).to_array();

    let hi = e.dense.dims.map(|d| d as f32);
    let Some((t0, t1)) = intersect_aabb(origin, dir, [0.0; 3], hi) else {
        return false;
    };
    let t_enter = t0.max(0.0);
    let t_exit = t1.min(max_t);
    if t_enter > t_exit {
        return false;
    }
    first_solid_within(&e.dense, origin, dir, (t_enter, t_exit)).is_some()
}
