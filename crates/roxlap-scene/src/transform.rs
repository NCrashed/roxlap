//! Where a grid sits in the world.

use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};

/// f64 world placement of one grid: position + orientation.
///
/// `origin` is the grid's local-space origin in world coords — a
/// grid-local point `p` (in voxel units) maps to
/// `origin + rotation * (p * voxel_world_size)`.
///
/// SC — `voxel_world_size` is the grid's **world units per voxel**
/// (`1.0` = the classic 1:1). A coarse planet grid might use `4.0`
/// (big voxels) and a finely detailed ship `0.25`, so they coexist at
/// the right relative sizes in one scene. The scale enters ONLY at the
/// world↔grid-local boundary (`crate::world_to_grid_local` /
/// `crate::grid_local_to_world`, `Scene::raycast`, shadows); the
/// per-grid voxel storage, marchers and bakes are scale-agnostic. Only
/// a uniform scalar is supported (anisotropic scale would break the
/// ray-length invariant the raycast/shadow `t` conversion relies on).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GridTransform {
    /// The grid's local-space origin, in world coordinates.
    pub origin: DVec3,
    /// The grid's orientation about `origin`.
    pub rotation: DQuat,
    /// SC — world units per voxel (`1.0` = 1:1). See the type docs.
    /// **`#[serde(skip)]`**: this field is NOT part of `GridTransform`'s
    /// wire form (which stays frozen for snapshot back-compat). The
    /// snapshot persists it as a trailing field on
    /// [`crate::snapshot::GridSnapshot`] instead, so old saves — which
    /// predate it — still load (defaulting to `1.0`). A standalone
    /// `GridTransform` deserialize also defaults it to `1.0`.
    #[serde(skip, default = "one_f64")]
    pub voxel_world_size: f64,
}

/// serde default for [`GridTransform::voxel_world_size`].
fn one_f64() -> f64 {
    1.0
}

impl GridTransform {
    /// Identity transform at world origin, 1 world unit per voxel.
    /// Useful as a default for the first grid added to an otherwise
    /// empty scene.
    #[must_use]
    pub fn identity() -> Self {
        Self {
            origin: DVec3::ZERO,
            rotation: DQuat::IDENTITY,
            voxel_world_size: 1.0,
        }
    }

    /// Axis-aligned grid placed at `origin` with no rotation, 1 world
    /// unit per voxel.
    #[must_use]
    pub fn at(origin: DVec3) -> Self {
        Self {
            origin,
            rotation: DQuat::IDENTITY,
            voxel_world_size: 1.0,
        }
    }

    /// SC — axis-aligned grid at `origin` with `voxel_world_size` world
    /// units per voxel (no rotation). `1.0` = the classic 1:1.
    ///
    /// `voxel_world_size` must be finite and `> 0`: it scales every
    /// world↔grid boundary, and a `0` collapses the GPU marcher's
    /// `chunk_dim` to zero → `floor(origin / 0)` = NaN (garbage geometry),
    /// worse than the CPU's divide. Debug-asserted here; release builds
    /// trust the caller.
    #[must_use]
    pub fn at_scale(origin: DVec3, voxel_world_size: f64) -> Self {
        debug_assert!(
            voxel_world_size.is_finite() && voxel_world_size > 0.0,
            "voxel_world_size must be finite and > 0, got {voxel_world_size}"
        );
        Self {
            origin,
            rotation: DQuat::IDENTITY,
            voxel_world_size,
        }
    }

    /// A world-space **point** in this grid's local voxel frame:
    /// un-translated, un-rotated, then divided by
    /// [`voxel_world_size`](Self::voxel_world_size).
    #[must_use]
    pub fn world_to_local(&self, point: DVec3) -> DVec3 {
        self.world_dir_to_local(point - self.origin) / self.voxel_world_size
    }

    /// A world-space **direction** in this grid's axes: rotated only, so
    /// its length stays in world units. Divide by
    /// [`voxel_world_size`](Self::voxel_world_size) for a voxel-space
    /// vector.
    #[must_use]
    pub fn world_dir_to_local(&self, dir: DVec3) -> DVec3 {
        self.rotation.inverse() * dir
    }
}

impl Default for GridTransform {
    fn default() -> Self {
        Self::identity()
    }
}
