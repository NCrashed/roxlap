//! Streaming: chunks are generated, or loaded from a [`ChunkStore`], as the
//! camera nears them and evicted as it leaves.
//!
//! - [`ChunkGenerator`] and [`ChunkStore`] supply the chunks.
//! - [`StreamRadius`] sets the distances, per grid.
//! - [`Scene::pump_streaming`](crate::Scene::pump_streaming) does the work on
//!   a background pool,
//!   [`pump_streaming_sync`](crate::Scene::pump_streaming_sync) in place.

use std::fmt;

use glam::{DVec3, IVec3};
use roxlap_formats::vxl::Vxl;

use crate::addr::CHUNK_SIZE;

mod pump;

pub(crate) use pump::for_each_chunk_in_radius;

/// Pluggable per-chunk procedural generator.
///
/// `Grid` instances optionally carry a `Box<dyn ChunkGenerator>`.
/// When the streaming layer (or a direct
/// [`Grid::ensure_chunk_generated`](crate::Grid::ensure_chunk_generated)
/// call) needs a chunk that is not yet materialised, it asks the
/// generator to produce one. The returned [`Vxl`] is moved into the
/// grid's sparse chunk map at the requested index.
///
/// Generators are expected to be deterministic functions of
/// `chunk_idx` plus their own configuration: calling `generate` with
/// the same index twice should return equivalent chunks. This is
/// what makes "evict + re-stream" sound under [`crate::Grid`]'s
/// no-persistence default.
///
/// `Send + Sync` is required so generation can run on a
/// background rayon pool without per-call locking. `Debug` is
/// required so [`crate::Grid`] can derive `Debug` while holding a
/// `Box<dyn ChunkGenerator>`.
pub trait ChunkGenerator: fmt::Debug + Send + Sync {
    /// Produce the chunk at `chunk_idx`. Implementations should not
    /// allocate or touch any state outside their own configuration
    /// — running this from a background thread must be safe.
    fn generate(&self, chunk_idx: IVec3) -> Vxl;

    /// Per-chunk filter consulted by [`crate::Scene::pump_streaming`]
    /// (+ the synchronous [`crate::Grid::ensure_chunk_generated`]
    /// helper) before dispatching `generate`. Returning `false`
    /// skips the chunk entirely — it never enters the grid's chunk
    /// map and `origin_chunk_z` (etc.) reflect only the indices the
    /// generator actually materialises.
    ///
    /// Used to avoid creating empty chunks for layers the generator has no
    /// content for (e.g. the streaming-hills demo's `HillsChunkGenerator`
    /// declines `chunk_idx.z != 0`).
    ///
    /// Default returns `true`.
    fn should_generate(&self, _chunk_idx: IVec3) -> bool {
        true
    }
}

/// Pluggable persistence for **edited** streamed chunks (QE.5a).
///
/// The [`ChunkGenerator`] contract makes evict + re-stream sound for
/// *pristine* chunks (generation is deterministic), but an edited
/// chunk (`chunk_version != 0` — the player dug, built, or a bake
/// wrote into it) would silently revert to generator output when the
/// camera walks away and comes back. A `ChunkStore` closes that hole:
///
/// - **Eviction** ([`crate::Scene::pump_streaming`] /
///   [`pump_streaming_sync`](crate::Scene::pump_streaming_sync)):
///   every evicted chunk whose version is non-zero is handed to
///   [`store`](Self::store) *before* it is dropped.
/// - **Stream-in**: before running the generator for a missing chunk,
///   the streaming layer asks [`load`](Self::load); a hit installs
///   the stored chunk (with its persisted edit version) and the
///   generator is not called. A stored chunk wins even where
///   [`ChunkGenerator::should_generate`] declines the index (edits
///   can materialise chunks the generator never would).
///
/// Implementations own the actual storage — an in-memory map, a
/// save-file region, a database. `load` runs on the streaming pool's
/// background threads under [`crate::Scene::pump_streaming`] (so
/// blocking IO is fine there) but **inline** under the synchronous
/// paths ([`pump_streaming_sync`](crate::Scene::pump_streaming_sync)
/// / [`Grid::ensure_chunk_generated`](crate::Grid::ensure_chunk_generated));
/// `store` always runs inline during the eviction pass — keep it
/// cheap (e.g. queue bytes for a writer thread).
///
/// Note [`crate::Scene::to_snapshot`] serialises only *materialised*
/// chunks — chunks living solely in the store are the host's to save
/// alongside the snapshot.
pub trait ChunkStore: fmt::Debug + Send + Sync {
    /// Persist an edited chunk that is about to be evicted. `version`
    /// is its [`crate::Grid::chunk_version`] (always non-zero here).
    fn store(&self, chunk_idx: IVec3, vxl: &Vxl, version: u64);

    /// Load a previously stored chunk. `Some((vxl, version))` installs
    /// it (restoring `version` as the chunk's edit version) instead of
    /// generating; `None` falls through to the generator.
    fn load(&self, chunk_idx: IVec3) -> Option<(Vxl, u64)>;
}

/// Per-grid streaming activity / eviction radii (S7.1).
///
/// Both values are in **grid-local voxel units** — the same scale
/// as a `GridLocalPos::voxel` coordinate. The math falls out
/// cleanly from there: chunks span fixed integer voxel extents and
/// the camera's grid-local position is also expressed in voxels.
///
/// Semantics inside [`crate::Scene::pump_streaming_sync`]:
///
/// - A chunk whose AABB-to-camera distance is `≤ r_active` MUST be
///   loaded; if absent + a generator is attached, it gets streamed
///   in via [`crate::Grid::ensure_chunk_generated`].
/// - A chunk whose AABB-to-camera distance is `> r_evict` is
///   dropped from the chunk map.
/// - Chunks in the hysteresis band `(r_active, r_evict]` are
///   neither streamed in nor evicted — they're left as-is. The
///   gap prevents a camera oscillating near a boundary from
///   thrashing generation + eviction.
///
/// The [`Default`] / [`Self::DISABLED`] value is `r_active = 0`,
/// `r_evict = ∞`: [`crate::Scene::pump_streaming_sync`] is a no-op.
/// Existing grids keep the pre-S7 "absent stays absent, present
/// stays present" behaviour until a caller opts in.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StreamRadius {
    /// Chunks closer than this (grid-local voxels, AABB distance)
    /// are streamed in.
    pub r_active: f64,
    /// Chunks farther than this (grid-local voxels, AABB distance)
    /// are evicted. Must be `≥ r_active`.
    pub r_evict: f64,
}

/// Largest `r_active` accepted from a snapshot, in voxels. Each pump visits
/// every chunk index in range: about 8 million here, and it grows with the
/// cube of the radius.
const MAX_LOADED_ACTIVE_RADIUS: f64 = 16_384.0;

impl StreamRadius {
    /// `r_active = 0`, `r_evict = ∞` — `pump_streaming_sync`
    /// never streams a chunk in or evicts one. The default for
    /// pre-S7.1 grids.
    pub const DISABLED: Self = Self {
        r_active: 0.0,
        r_evict: f64::INFINITY,
    };

    /// New radius pair. Requires `r_evict >= r_active` so the
    /// hysteresis band is well-formed (or empty when `==`).
    ///
    /// # Panics
    ///
    /// Panics if `r_evict < r_active`, if `r_active` is `NaN` or
    /// negative, or if `r_evict` is negative. NaN and negative
    /// radii are policy bugs — failing loud at construction beats
    /// silently degenerating chunk-AABB tests later.
    #[must_use]
    pub fn new(r_active: f64, r_evict: f64) -> Self {
        assert!(
            r_evict >= r_active,
            "StreamRadius: r_evict ({r_evict}) must be >= r_active ({r_active})"
        );
        assert!(
            r_active.is_finite() && r_active >= 0.0,
            "StreamRadius: r_active must be finite and >= 0, got {r_active}"
        );
        assert!(
            r_evict >= 0.0,
            "StreamRadius: r_evict must be >= 0, got {r_evict}"
        );
        Self { r_active, r_evict }
    }

    /// Whether a restored pair passes [`Self::new`]'s rules and its active
    /// radius is small enough to walk every frame.
    pub(crate) fn is_loadable(self) -> bool {
        (0.0..=MAX_LOADED_ACTIVE_RADIUS).contains(&self.r_active) && self.r_evict >= self.r_active
    }

    /// `true` for the [`Self::DISABLED`] sentinel pair. Lets
    /// `pump_streaming_sync` skip the per-grid pass cheaply when
    /// streaming is off.
    #[must_use]
    pub fn is_disabled(self) -> bool {
        self.r_active == 0.0 && self.r_evict == f64::INFINITY
    }
}

impl Default for StreamRadius {
    fn default() -> Self {
        Self::DISABLED
    }
}

/// Squared distance from `p_local` (grid-local f64) to the AABB of
/// the chunk at `chunk_idx`, also in grid-local voxel units.
///
/// The chunk at `(chx, chy, chz)` covers voxel-space
/// `[chx*XY, (chx+1)*XY) × [chy*XY, (chy+1)*XY) × [chz*Z, (chz+1)*Z)`.
/// Standard "clamp point to AABB then subtract" gives the closest
/// point on the box; squared length avoids a sqrt per chunk in the
/// streaming inner loop.
///
/// Returns `0.0` if `p_local` is inside the chunk.
#[must_use]
pub(crate) fn chunk_aabb_dist_sq(p_local: DVec3, chunk_idx: IVec3) -> f64 {
    let size = CHUNK_SIZE.as_dvec3();
    let lo = chunk_idx.as_dvec3() * size;
    let hi = lo + size;
    // Operand order matters for a NaN position: `DVec3::max` keeps its
    // argument, so this stays 0 like `f64::max`.
    (p_local - hi)
        .max((lo - p_local).max(DVec3::ZERO))
        .length_squared()
}

// ===========================================================
// S7.3 async dispatch — native only.
// ===========================================================
//
// On wasm32 the streaming pool / channel infrastructure is
// cfg'd out and `Scene::pump_streaming` short-circuits to
// `pump_streaming_sync` — there's no rayon `ThreadPool::build`
// on `wasm32-unknown-unknown` without the wasm-bindgen-rayon
// adapter, which is a binary-side concern that the scene crate
// doesn't pull in.

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native::{ChunkResult, StreamingState};

#[cfg(not(target_arch = "wasm32"))]
mod native {
    use super::*;
    use crate::GridId;

    /// One generator result carried back over the channel from a
    /// rayon worker to the main thread (S7.3). Kept `pub(crate)`
    /// — callers don't construct or inspect these directly.
    pub(crate) struct ChunkResult {
        pub grid_id: GridId,
        pub chunk_idx: IVec3,
        /// Unique per dispatch; see `Grid::gen_tickets`.
        pub ticket: u64,
        /// `Grid::chunk_version(chunk_idx)` at dispatch time. The
        /// main thread compares against the live counter on
        /// install; mismatch ⇒ an edit happened mid-generation,
        /// discard the result.
        pub version_at_dispatch: u64,
        /// The produced chunk, or `None` when the task had nothing
        /// to install (QE.5a: store miss + generator declined the
        /// index) — the drain then just clears the pending entry.
        pub vxl: Option<Vxl>,
        /// QE.5a — set when `vxl` came from the [`ChunkStore`]: the
        /// persisted edit version to restore on install.
        pub restored_version: Option<u64>,
    }

    /// Per-scene streaming state: dedicated rayon `ThreadPool` plus
    /// the `crossbeam_channel` inbox the background tasks send
    /// results into. One `StreamingState` lives on each
    /// [`crate::Scene`].
    ///
    /// The pool is built lazily on first dispatch — a scene that
    /// only ever uses [`crate::Scene::pump_streaming_sync`] pays
    /// no thread-pool overhead.
    pub(crate) struct StreamingState {
        pub thread_count: usize,
        pub pool: Option<rayon::ThreadPool>,
        pub tx: crossbeam_channel::Sender<ChunkResult>,
        pub rx: crossbeam_channel::Receiver<ChunkResult>,
        pub next_ticket: u64,
    }

    impl Default for StreamingState {
        fn default() -> Self {
            // Unbounded so a slow drain (e.g. a frame stall in
            // pump_streaming) doesn't block rayon workers on send.
            // Inbox lifetime is bounded by pending_gen — there
            // can't be more in-flight messages than there are
            // chunks in pending_gen sets across all grids.
            let (tx, rx) = crossbeam_channel::unbounded();
            Self {
                thread_count: 2,
                pool: None,
                tx,
                rx,
                next_ticket: 0,
            }
        }
    }

    impl std::fmt::Debug for StreamingState {
        // Intentionally elides the channel + pool internals — they
        // print noisily and add nothing over the summary booleans.
        // `finish_non_exhaustive` signals that omission to clippy.
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("StreamingState")
                .field("thread_count", &self.thread_count)
                .field("pool_built", &self.pool.is_some())
                .finish_non_exhaustive()
        }
    }

    impl StreamingState {
        /// Lazily construct the pool with the current
        /// `thread_count`. Idempotent — second call is a no-op
        /// when the pool already exists.
        ///
        /// # Panics
        /// Panics if rayon fails to build the pool (typically OS
        /// thread-allocation failure).
        pub fn ensure_pool(&mut self) {
            if self.pool.is_none() {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(self.thread_count)
                    .thread_name(|i| format!("roxlap-stream-{i}"))
                    .build()
                    .expect("rayon ThreadPoolBuilder");
                self.pool = Some(pool);
            }
        }

        /// Update the desired thread count. If the pool was already
        /// built, drops the old pool (which blocks until in-flight
        /// tasks finish — rayon's standard contract) and rebuilds
        /// with the new count on the next [`Self::ensure_pool`]
        /// call. The channel survives the rebuild so any results
        /// the old pool's tasks managed to send before drop are
        /// still drained by the next pump.
        ///
        /// No-op when the new count matches the current one.
        ///
        /// # Panics
        /// Panics if `n == 0`.
        pub fn set_thread_count(&mut self, n: usize) {
            assert!(n > 0, "streaming thread count must be >= 1");
            if self.thread_count == n {
                return;
            }
            self.thread_count = n;
            self.pool = None;
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
