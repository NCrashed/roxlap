//! Shadow rays, within one grid or across the scene.

use glam::{DVec3, Mat3, Vec3};

use super::fow::fow_verdict_at;
use super::sampler::Cursor;
#[cfg(doc)]
use super::{DdaEnv, render_dda_parallel};
use super::{FowStyler, FowVerdict};
use crate::grid_walk::GridWalk;
use crate::shadow_ray::{ShadowCell, ShadowWalk, walk_blocked};

/// CPU.2 — a hard-shadow occlusion test for the dynamic-lighting shade.
/// `occluded(origin, dir, max_t)` returns `true` if a solid voxel blocks
/// the segment from `origin` (grid-local, already biased off the surface)
/// along `dir` for `t` in `0..=max_t`. Terrain hits pass
/// a [`SamplerShadow`] (marches the current grid only) or a
/// [`WorldShadow`] (cross-grid + sprites, XS.1/XS.2); sprites that don't
/// cast/receive shadows pass `None`.
pub(crate) trait ShadowTester {
    fn occluded(&self, origin: Vec3, dir: Vec3, max_t: f32) -> bool;
}

/// XS.1 — a **world-space** occlusion oracle over the whole scene (all grids,
/// and sprites in XS.2). Implemented in `roxlap-scene` (it needs the grid /
/// sprite stores); the CPU DDA reaches it through [`DdaEnv::world_shadow`] so
/// shadow rays cross grid + object boundaries instead of stopping at the
/// current grid. `occluded_world(origin, dir, max_t)` is in **world** voxel
/// units: `true` iff any solid voxel anywhere blocks the segment.
///
/// SC.2 — `origin` is **f64**: a scaled scene puts a fine grid's voxels at
/// large world coordinates, and each occluder re-projects the ray into its
/// own voxel frame (dividing by that grid's `vws`), so the world origin must
/// keep full precision through the lift. `dir` stays f32 (a unit-ish
/// direction); implementations narrow to f32 only at their voxel-frame entry.
///
/// `Sync` because [`DdaEnv`] (which borrows it) is shared across the
/// rayon workers of [`render_dda_parallel`]; the occluder is a
/// read-only borrow of the scene, so this holds.
pub trait WorldOccluder: Sync {
    /// `true` iff any solid voxel in the scene blocks the segment from
    /// world-space `origin` (f64) in unit direction `dir` within `max_t`
    /// world voxel units.
    fn occluded_world(&self, origin: DVec3, dir: Vec3, max_t: f32) -> bool;
}

/// XS.1 — per-grid context for a cross-scene shadow query: the scene-wide
/// [`WorldOccluder`] plus the **current grid's** local→world transform, so a
/// grid-local shadow ray (the frame `shade_dynamic` works in) can be lifted
/// to world space before the scene-wide test.
#[derive(Clone, Copy)]
pub struct WorldShadowCtx<'a> {
    /// The scene-wide occlusion oracle every lifted shadow ray is
    /// tested against.
    pub occluder: &'a dyn WorldOccluder,
    /// The current grid's world-space origin — the translation part of
    /// its local→world transform (added to rotated positions;
    /// directions skip it). SC.2 — **f64**: kept full-precision so a
    /// scaled grid's large world coordinates survive the lift (see
    /// [`WorldOccluder`]).
    pub origin: DVec3,
    /// The grid's local→world rotation. The voxel scale is not folded in; it
    /// rides in `voxel_world_size`.
    pub rotation: Mat3,
    /// SC.2 — the caster grid's `voxel_world_size` (world units per voxel).
    /// The shade works in the grid's voxel frame, so lifting a shadow ray to
    /// world scales the local **position** and **direction** by this (a
    /// voxel offset becomes `vws` world units). `1.0` for an unscaled grid
    /// (byte-identical to XS.1) and for already-world-space sprites.
    pub voxel_world_size: f32,
}

impl<'a> WorldShadowCtx<'a> {
    /// Identity transform — for shading already in world space (sprites): the
    /// grid-local ray IS the world ray.
    #[must_use]
    pub fn identity(occluder: &'a dyn WorldOccluder) -> Self {
        Self {
            occluder,
            origin: DVec3::ZERO,
            rotation: Mat3::IDENTITY,
            voxel_world_size: 1.0,
        }
    }
}

/// XS.2 — a [`WorldOccluder`] that ORs two others (e.g. the grid occluder +
/// the sprite occluder), so a single shadow query covers both. `true` if
/// either blocks the ray.
pub struct CompositeOccluder<'a> {
    /// First occluder — queried first (short-circuits `b` on a hit).
    pub a: &'a dyn WorldOccluder,
    /// Second occluder — queried only when `a` reports no hit.
    pub b: &'a dyn WorldOccluder,
}

impl WorldOccluder for CompositeOccluder<'_> {
    fn occluded_world(&self, origin: DVec3, dir: Vec3, max_t: f32) -> bool {
        self.a.occluded_world(origin, dir, max_t) || self.b.occluded_world(origin, dir, max_t)
    }
}

/// XS.1 — [`ShadowTester`] that lifts a grid-local shadow ray to world space
/// (via [`WorldShadowCtx`]) and queries the scene-wide [`WorldOccluder`], so
/// occlusion crosses grid + sprite boundaries. Sprites (already world-space)
/// use an identity [`WorldShadowCtx`] (see [`WorldShadowCtx::identity`]).
pub(crate) struct WorldShadow<'a> {
    pub ctx: WorldShadowCtx<'a>,
}

impl ShadowTester for WorldShadow<'_> {
    fn occluded(&self, origin: Vec3, dir: Vec3, max_t: f32) -> bool {
        // SC.2 — the shade works in the caster grid's VOXEL frame. Lift to
        // world: a voxel offset becomes `vws` world units, so the local
        // position scales by vws before rotate+translate, and the ray
        // direction scales by vws too (the world segment then covers
        // `t · vws` world units — `max_t` is a caster-voxel distance). The
        // occluder side divides back out by its own vws, so a grid shadowing
        // ITSELF is scale-invariant and vws==1.0 is byte-identical to XS.1.
        let WorldShadowCtx {
            occluder,
            origin: grid_origin,
            rotation,
            voxel_world_size: scale,
        } = self.ctx;
        // The rotated-local term is small (voxel offset), so it stays f32;
        // the large grid origin is f64 to keep full world precision.
        let local = rotation * (origin * scale);
        let world = grid_origin + local.as_dvec3();
        occluder.occluded_world(world, rotation * dir * scale, max_t)
    }
}

/// CPU.2 — safety cap on a shadow ray's voxel steps (the `shadow_max_dist`
/// / light-distance bound is the real limit; this only backstops a
/// degenerate ray). Mirrors the GPU `shadow_max_steps`.
pub(super) const SHADOW_MAX_STEPS: u32 = 1024;

/// CPU.2 — [`ShadowTester`] backed by the render [`Cursor`]: a hard-shadow
/// occlusion march over the grid's mip-`mip` voxels. The march reuses the
/// same [`Cursor::hit`] occupancy the primary ray uses (so a shadow ray is
/// blocked by the same surfaces the camera sees) and the same `[lo_c, hi_c)`
/// voxel-box bounds, stepping a standard 3D-DDA until it hits a solid cell
/// (occluded), leaves the box / exceeds `max_t` (lit), or hits the step cap.
pub(super) struct SamplerShadow<'a, 'f> {
    /// Where the primary ray is; each shadow ray moves its own copy.
    pub(super) cursor: Cursor<'a>,
    pub(super) cell_size: f32,
    pub(super) lo_c: [i32; 3],
    pub(super) hi_c: [i32; 3],
    /// FW.2 review #1 — the fog-of-war styler (if any): a solid cell the
    /// observer never saw (`Hide`) must NOT block a shadow ray, or its
    /// silhouette leaks as a shadow shape on visible geometry. Same
    /// classifier the primary ray uses, so shadows and vision agree.
    pub(super) fow: Option<&'f dyn FowStyler>,
}

impl ShadowTester for SamplerShadow<'_, '_> {
    fn occluded(&self, origin: Vec3, dir: Vec3, max_t: f32) -> bool {
        let cell = (origin / self.cell_size).floor().as_ivec3().to_array();
        let (origin, dir) = (origin.to_array(), dir.to_array());
        let walk = GridWalk::from_cell(cell, origin, dir, self.cell_size, (0.0, max_t));
        let walk = ShadowWalk::new(walk, origin, dir, self.cell_size);
        let bounds = (self.lo_c, self.hi_c);
        let mut cursor = self.cursor;
        walk_blocked(walk, bounds, SHADOW_MAX_STEPS, |cell| {
            let cell = cell.to_array();
            if let Some(shift) = cursor.empty_box(cell) {
                ShadowCell::EmptyBox(shift)
            } else if cursor.hit(cell).is_some() && !self.fow_hidden(cell) {
                // A surface that the observer knows.
                ShadowCell::Solid
            } else {
                ShadowCell::Air
            }
        })
    }
}

impl SamplerShadow<'_, '_> {
    /// FW.2 review #1 — is `cellc` (mip-cell index) a fog-Hidden cell?
    /// A Hidden solid casts no shadow (unseen geometry stays invisible,
    /// including its shadow silhouette). Sampled at the coarse cell's
    /// centre, matching the primary ray's lookup.
    #[inline]
    fn fow_hidden(&self, cellc: [i32; 3]) -> bool {
        self.fow.is_some_and(|styler| {
            let verdict = fow_verdict_at(styler, cellc, self.cursor.sampler.mip);
            matches!(verdict, FowVerdict::Hide)
        })
    }
}
