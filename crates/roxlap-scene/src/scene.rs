//! [`Scene`]: the grids of a world.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use glam::DVec3;

#[cfg(doc)]
use crate::render;
#[cfg(not(target_arch = "wasm32"))]
use crate::streaming;
use crate::{Grid, GridId, GridTransform};

#[cfg(test)]
mod tests;

/// Top-level scene container. Holds a flat collection of grids
/// keyed by [`GridId`].
///
/// Grids are edited through [`Scene::grid_mut`] and drawn together by
/// [`render::render_scene_composed`].
#[derive(Debug, Default)]
pub struct Scene {
    /// Ordered, so rendering and queries do not depend on hash order.
    pub(crate) grids: BTreeMap<GridId, Grid>,
    instance: SceneInstance,
    // Transient camera intent. Never copied into a saved scene.
    pub(crate) detail_preload: Option<(DVec3, Instant)>,
    pub(crate) next_grid_id: u32,
    /// S7.3: per-scene streaming pool + result channel. Stored on
    /// the `Scene` so `pump_streaming` can dispatch background
    /// tasks and drain results across pump calls. `cfg`-gated out
    /// on wasm32 where `pump_streaming` short-circuits to
    /// `pump_streaming_sync` (no rayon pool there).
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) streaming: streaming::StreamingState,
}

impl Scene {
    /// New empty scene — no grids.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// This scene's identity; see [`SceneInstance`].
    #[must_use]
    pub fn instance(&self) -> SceneInstance {
        self.instance
    }

    /// Number of grids currently registered.
    #[must_use]
    pub fn grid_count(&self) -> usize {
        self.grids.len()
    }

    /// Register a new grid. Returns its fresh, unique [`GridId`].
    ///
    /// SC — debug-asserts `transform.voxel_world_size` is finite and `> 0`
    /// (catches a direct `GridTransform { .. }` literal that bypasses
    /// [`GridTransform::at_scale`]); a `0` breaks the scaled marcher.
    ///
    /// # Panics
    /// If every `u32` id has been used.
    pub fn add_grid(&mut self, transform: GridTransform) -> GridId {
        debug_assert!(
            transform.voxel_world_size.is_finite() && transform.voxel_world_size > 0.0,
            "grid voxel_world_size must be finite and > 0, got {}",
            transform.voxel_world_size
        );
        let id = GridId(self.next_grid_id);
        self.next_grid_id = id.0.checked_add(1).expect("grid ids used up");
        self.grids.insert(id, Grid::new(transform));
        id
    }

    /// Remove a grid by id. Returns the removed [`Grid`] (so the
    /// caller can reclaim its chunks) or `None` if the id wasn't
    /// registered. Removed ids are not reissued.
    pub fn remove_grid(&mut self, id: GridId) -> Option<Grid> {
        self.grids.remove(&id)
    }

    /// Borrow a registered grid.
    #[must_use]
    pub fn grid(&self, id: GridId) -> Option<&Grid> {
        self.grids.get(&id)
    }

    /// Mutably borrow a registered grid.
    pub fn grid_mut(&mut self, id: GridId) -> Option<&mut Grid> {
        self.grids.get_mut(&id)
    }

    /// Iterator over all `(id, grid)` pairs in ascending [`GridId`] order.
    pub fn grids(&self) -> impl Iterator<Item = (GridId, &Grid)> {
        self.grids.iter().map(|(id, g)| (*id, g))
    }

    /// Mutable iterator over all `(id, grid)` pairs in ascending
    /// [`GridId`] order.
    pub fn grids_mut(&mut self) -> impl Iterator<Item = (GridId, &mut Grid)> {
        self.grids.iter_mut().map(|(id, g)| (*id, g))
    }

    /// FW.1 — grids the renderers draw: every grid EXCEPT one flagged
    /// [`Grid::render_excluded`] (the real fog-of-war grid, shown via
    /// its known twin instead). Both render passes — primary AND the
    /// shadow occluder — iterate this, so unseen live geometry casts no
    /// shadow either. With no FW grids this yields every grid, so
    /// renders stay byte-identical.
    pub fn render_grids(&self) -> impl Iterator<Item = (GridId, &Grid)> {
        self.grids
            .iter()
            .filter(|(_, g)| g.renderable())
            .map(|(id, g)| (*id, g))
    }

    /// FW.1 — mutable [`Self::render_grids`] (the render caches / LOD
    /// bookkeeping phase).
    pub fn render_grids_mut(&mut self) -> impl Iterator<Item = (GridId, &mut Grid)> {
        self.grids
            .iter_mut()
            .filter(|(_, g)| g.renderable())
            .map(|(id, g)| (*id, g))
    }

    /// FW.1 — grids visible to gameplay: every grid EXCEPT one flagged
    /// [`Grid::presentation_only`] (a fog-of-war twin — derived visual
    /// state that must never answer a query). Raycasts, `resolve_voxel`,
    /// collision, cutaway hit-tests, water, audio occlusion and
    /// streaming iterate this, never [`Self::grids`]. With no FW grids
    /// it yields every grid, so query results are unchanged.
    pub fn query_grids(&self) -> impl Iterator<Item = (GridId, &Grid)> {
        self.grids
            .iter()
            .filter(|(_, g)| g.queryable())
            .map(|(id, g)| (*id, g))
    }

    /// FW.1 — mutable [`Self::query_grids`] (streaming / eviction).
    pub fn query_grids_mut(&mut self) -> impl Iterator<Item = (GridId, &mut Grid)> {
        self.grids
            .iter_mut()
            .filter(|(_, g)| g.queryable())
            .map(|(id, g)| (*id, g))
    }
}

/// Which [`Scene`] value this is. Every scene gets a fresh one when it
/// is made (new, default or from a snapshot), so a renderer that keeps
/// per-scene GPU state can tell a replacement scene from the one it
/// uploaded, even when the two hold the same grid ids and chunk
/// versions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SceneInstance(u64);

impl Default for SceneInstance {
    fn default() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}
