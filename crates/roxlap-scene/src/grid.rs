//! [`Grid`]: one placed set of chunks and its settings.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use glam::{DVec3, IVec2, IVec3};
use roxlap_core::{BrickCache, GridView};
use roxlap_formats::vxl::Vxl;

use crate::addr::CHUNK_SIZE;
use crate::archive::Archive;
use crate::{
    BakeLight, BillboardCache, CHUNK_SIZE_XY, ChunkGenerator, ChunkStore, GridTransform, Lod,
    LodThresholds, StreamRadius, WaterVolume, billboard, chunks, select_lod, streaming,
};
#[cfg(doc)]
use crate::{BakeMode, Scene};

mod changes;
#[cfg(test)]
mod tests;

pub use changes::DirtyExtent;

/// One independent voxel grid in a scene. Holds its world placement
/// and a sparse map of populated chunks. Empty chunk slots are
/// implicit air and skipped during rendering / raycasts.
///
/// Each chunk is internally a [`Vxl`] with `vsid = CHUNK_SIZE_XY`.
/// Vertical worlds are built by stacking chunks along
/// grid-local `+z`.
#[derive(Debug)]
pub struct Grid {
    /// World placement (origin + rotation).
    pub transform: GridTransform,
    /// Sparse chunk storage keyed by `(chx, chy, chz)` chunk
    /// coordinates. Use `chunk` and `chunk_indices` to include disk terrain.
    pub chunks: HashMap<IVec3, Vxl>,
    pub(crate) archive: Archive,
    /// Whether sky pixels rendered for this grid should be
    /// composited into the final framebuffer. `true` is the
    /// historical "grid owns its own sky" behaviour: ray misses
    /// inside this grid's frustum paint sky_color into the temp
    /// buffer. Set `false` for grids that are a foreground object
    /// (e.g. a ship) — the sky is owned by a single "world" grid
    /// (the ground) and other grids should not contribute sky
    /// pixels, otherwise their grid-local-frame sky lookup
    /// rotates with the grid and visibly fights the world's sky
    /// during compose. See [`crate::render::render_scene_composed`]
    /// for the masking implementation.
    pub render_sky: bool,
    /// Cap on the mip levels the CPU renderer may use for this grid, at
    /// every LOD tier. `None` ⇒ no cap. `Some(n)` ⇒ mips `0..n`. Use
    /// to disable multi-mip on a per-grid basis — small grids
    /// (rotating ships) don't benefit from deep mips.
    /// `Some(1)` = mip-0 only.
    pub mip_levels_override: Option<u32>,
    /// CA.0 — cutaway deck clip: grid-local **absolute** voxel z
    /// (z-down, spanning stacked chz chunks — the same space
    /// [`Self::set_voxel`] addresses). `Some(z)` makes both renderers
    /// treat every voxel with `z < z_clip` as air, exposing the
    /// interior for an isometric "deck view" (SS13-style); `z_clip`
    /// itself is the first visible layer and its top face renders as
    /// the cut surface. Stays glued to a rotated/moving grid (the clip
    /// is grid-local). **Render-only**: simulation, collision, audio
    /// occlusion and pathing still see the full grid — a hidden deck
    /// keeps blocking sound and movement. Point lights are NOT
    /// filtered by the engine; cull lights on hidden decks game-side
    /// when setting the clip. Persisted in snapshots (wire v4+; older
    /// saves load with `None`). `None` (the default) = no clipping,
    /// byte-identical to pre-CA renders. Set directly or via
    /// [`Scene::set_grid_z_clip`].
    pub z_clip: Option<i32>,
    /// World-distance thresholds for per-grid LOD tier selection
    /// (S6.0). Defaults to [`LodThresholds::always_near`], so a
    /// freshly-constructed grid always renders at full voxel. See
    /// [`crate::lod`].
    pub lod_thresholds: LodThresholds,
    /// Lazy [`BillboardCache`] for the `Lod::Far` tier (S6.2).
    /// `None` until the first Far-tier render needs it; populated then via [`BillboardCache::build`] and
    /// cleared by edits ([`Self::set_voxel`] / [`Self::set_rect`]
    /// / [`Self::set_sphere`]) to force a rebuild on next Far use.
    /// Callers may also force-invalidate via direct assignment.
    pub billboards: Option<BillboardCache>,
    /// Optional procedural generator (S7.0). When set,
    /// [`Self::ensure_chunk_generated`] uses it to materialise
    /// chunks that are still absent from [`Self::chunks`].
    ///
    /// Streaming generates the missing chunks around the camera with it,
    /// on a background pool in [`Scene::pump_streaming`]. The
    /// trait bound is `Send + Sync` (needed for S7.3 async
    /// dispatch) + `Debug` (needed so [`Grid`] keeps deriving
    /// `Debug`).
    ///
    /// `None` is the default — a grid without a generator
    /// leaves absent chunks absent.
    ///
    /// `Arc` (not `Box`) so S7.3's async dispatch can clone the
    /// generator into background rayon tasks without moving it out
    /// of the grid. Trait bound `Send + Sync` (required at S7.0)
    /// already makes `Arc<dyn ChunkGenerator>` `Send + Sync`.
    pub generator: Option<Arc<dyn ChunkGenerator>>,
    /// QE.5b - optional host-assigned tag, carried through snapshots.
    /// Grid ids are runtime-opaque, so a save/load cycle gives hosts
    /// nothing to rebind their own per-grid data (generators, stores,
    /// gameplay state) against; a stable name closes that gap. Not
    /// interpreted by the engine.
    pub name: Option<String>,
    /// QE.5a - optional persistence for edited streamed chunks: the
    /// eviction pass hands every `chunk_version != 0` chunk to
    /// [`ChunkStore::store`] before dropping it, and stream-in asks
    /// [`ChunkStore::load`] before running the generator. `None` (the
    /// default) means evicting an edited chunk discards the edits.
    pub store: Option<Arc<dyn ChunkStore>>,
    /// Streaming activity / eviction radii used by
    /// [`Scene::pump_streaming_sync`] (S7.1). Defaults to
    /// [`StreamRadius::DISABLED`] so existing grids see no change
    /// in behaviour until the caller opts in.
    pub stream_radius: StreamRadius,
    /// EV.3 — baked point lights ([`BakeLight`], grid-local voxel
    /// coords) consumed by [`BakeMode::PointLights`]: [`Grid::bake`]
    /// and [`Grid::bake_bbox`] write each light's Lambertian pool
    /// into the brightness bytes, so incremental carve relights keep
    /// their glow. Authoring state only — editing this list does
    /// **not** rebake by itself (call [`Grid::bake`] after) and it is
    /// not carried through snapshots (the baked bytes are; re-set the
    /// list after a load if you keep editing). Ignored by the other
    /// bake modes and by the dynamic `LightRig`.
    pub bake_lights: Vec<BakeLight>,
    /// WT.0 — the grid's water volumes ([`WaterVolume`], grid-local
    /// voxel AABBs; surface = each volume's `lo.z`, z-down). The
    /// PHYSICS representation of water — [`Scene::water_depth_at`]
    /// and the swim state read these; the *visual* water is ordinary
    /// (typically volumetric-material) voxels the host fills
    /// separately. Authoring state like [`Self::bake_lights`], but —
    /// unlike them — persisted in snapshots (wire v3+; older saves
    /// load with no water).
    pub water_volumes: Vec<WaterVolume>,
    /// Per-chunk edit version counter (S7.2). Each user edit
    /// through [`Self::set_voxel`] / [`Self::set_rect`] /
    /// [`Self::set_sphere`] bumps the counter for every chunk it
    /// actually wrote to. [`Self::ensure_chunk_generated`] does
    /// NOT bump — a freshly generated chunk has no edits and
    /// reads as version 0.
    ///
    /// Wired up here so the S7.3 async dispatch can detect "an
    /// edit happened while a chunk was being generated in the
    /// background" and discard the now-stale result: each
    /// background task captures the dispatch-time version and
    /// only installs its result iff the current version still
    /// matches.
    ///
    /// Missing entries read as `0` via [`Self::chunk_version`].
    /// Evictions in [`Scene::pump_streaming_sync`] drop the
    /// corresponding entry so the map stays bounded.
    ///
    /// QE.3b — private: every mutation goes through
    /// [`Self::bump_chunk_version`] / [`Self::bump_chunk_version_bbox`]
    /// / the crate-internal tracking helpers, so the
    /// version/extent/counter triple can never desync. Read via
    /// [`Self::chunk_version`] / [`Self::chunk_versions`].
    pub(crate) chunk_versions: HashMap<IVec3, u64>,
    /// In-flight background generation tasks (S7.3).
    ///
    /// Populated by [`Scene::pump_streaming`] when it dispatches a
    /// generator call onto the streaming rayon pool, drained when
    /// the corresponding `ChunkResult` is received and processed
    /// (either installed or discarded). The set is consulted to
    /// avoid re-dispatching the same chunk while a previous task
    /// is still running.
    ///
    /// Stays empty when only the synchronous
    /// [`Scene::pump_streaming_sync`] is used — that path generates
    /// inline on the calling thread.
    pub pending_gen: HashSet<IVec3>,
    /// Ticket of the newest task for each entry of [`Self::pending_gen`].
    /// An evicted chunk can be dispatched again while its old task still
    /// runs; the ticket tells their results apart.
    pub(crate) gen_tickets: HashMap<IVec3, u64>,
    /// Cross-frame DDA brick-occupancy cache (Substage DDA.7 perf).
    /// Keyed by `(chunk, mip)` + the chunk's edit version, so a static
    /// chunk's brick map is built once and reused every frame.
    /// Not serialised.
    pub dda_brick_cache: BrickCache,
    /// PF.12 — per-chunk change extent accumulated since a consumer
    /// last [`Self::take_chunk_dirty`]'d it: the partial-refresh /
    /// incremental-remip companion to [`Self::chunk_versions`]. Bounded
    /// by the chunk count (one merged entry per chunk). Not serialised.
    chunk_dirty: HashMap<IVec3, DirtyExtent>,
    // Only track streaming addresses while a terrain mirror consumes them.
    pub(crate) mirror: std::sync::Weak<()>,
    /// PF.13 (H9) — monotonic counter bumped by EVERY chunk-set /
    /// chunk-content mutation (edits, installs, evictions). Per-frame
    /// consumers (the GPU dirty poll, the brick-cache sweep) compare it
    /// against their last-seen value and skip their O(all chunks) scans
    /// outright on quiet frames. Not serialised.
    mutations: u64,
    /// PF.13 (H9) — `(mutation counter, requested mip, effective mip)`
    /// of the last [`Self::ensure_dda_bricks`] sweep; a matching pair
    /// skips the whole per-chunk ensure + retain pass.
    last_bricks: Option<(u64, u32, u32)>,
    /// FW.1 — fog-of-war exclusion. `render_excluded` marks the *real*
    /// simulated grid whose visuals are shown through a known twin
    /// instead: every render path (primary AND shadow) skips it, so its
    /// live geometry — and any shadow it would cast — never reaches the
    /// screen (a shadow from unseen geometry is an information leak).
    /// It is still fully present to simulation, collision, audio and
    /// pathing. `false` (the default) = normal grid, byte-identical to
    /// pre-FW renders. See [`crate::fow`].
    pub render_excluded: bool,
    /// FW.1 — fog-of-war exclusion. `presentation_only` marks the known
    /// *twin* grid: it is drawn like any other grid but excluded from
    /// EVERY gameplay query — raycasts, collision, `resolve_voxel`,
    /// cutaway hit-tests, audio occlusion, streaming and LOD
    /// bookkeeping — and from snapshots (it is derived state rebuilt
    /// from the real grid). `false` (the default) = normal grid. See
    /// [`crate::fow`].
    pub presentation_only: bool,
    /// FW.1 — GPU residency sizing hint `(origin_chunk, chunks_dims)`
    /// in chunk coordinates. A fog-of-war twin gains chunks over its
    /// lifetime as the observer explores; without a hint the GPU
    /// backend sizes the twin's chunk-space region AND its modular slot
    /// pool from whatever chunks were resident at the first upload, so a
    /// later-explored chunk outside that box is unaddressable (the
    /// marcher never looks there) or aliases an occupied slot (rooms
    /// flicker). [`crate::FowTwin`] sets this to the REAL grid's full
    /// chunk bounding box, so the twin's region + pool cover the whole
    /// ship from the first frame. `None` (the default) = size from the
    /// grid's own chunks, the pre-FW behaviour. Not serialised
    /// (transient render state).
    pub gpu_residency_hint: Option<([i32; 3], [u32; 3])>,
    /// Minimum packed colour words per GPU slot for a grid with a
    /// [residency hint](Self::gpu_residency_hint). Use for surfaces that
    /// start sparse and expose many more faces as they move. The reserve
    /// counts against the scene buffer budget, including empty slots.
    /// Set before the first upload. Zero uses the ordinary stride.
    pub gpu_color_words_per_chunk: u32,
    /// Opt static terrain into the GPU renderer's shared mip-zero cache.
    /// All opted-in grids share the largest requested number of slots.
    /// Zero keeps the whole grid resident. Set before the initial upload.
    /// This runtime policy is independent of CPU physics and snapshot data.
    pub gpu_detail_slots: u16,
}

impl Grid {
    /// New empty grid at the given transform — no chunks populated,
    /// `render_sky = true`, LOD thresholds default to
    /// [`LodThresholds::always_near`], no billboard cache.
    #[must_use]
    pub fn new(transform: GridTransform) -> Self {
        Self {
            transform,
            chunks: HashMap::new(),
            archive: Archive::default(),
            render_sky: true,
            mip_levels_override: None,
            z_clip: None,
            lod_thresholds: LodThresholds::always_near(),
            billboards: None,
            generator: None,
            name: None,
            store: None,
            stream_radius: StreamRadius::DISABLED,
            bake_lights: Vec::new(),
            water_volumes: Vec::new(),
            chunk_versions: HashMap::new(),
            pending_gen: HashSet::new(),
            gen_tickets: HashMap::new(),
            dda_brick_cache: BrickCache::new(),
            chunk_dirty: HashMap::new(),
            mirror: std::sync::Weak::new(),
            mutations: 0,
            last_bricks: None,
            render_excluded: false,
            presentation_only: false,
            gpu_residency_hint: None,
            gpu_color_words_per_chunk: 0,
            gpu_detail_slots: 0,
        }
    }

    /// FW.1 — the render predicate behind [`Scene::render_grids`]: a
    /// grid is drawn (primary + shadow) unless it is the
    /// [`Self::render_excluded`] real fog-of-war grid. Single source of
    /// the rule so it can't drift across the render sites.
    #[must_use]
    pub fn renderable(&self) -> bool {
        !self.render_excluded
    }

    /// FW.1 — the query predicate behind [`Scene::query_grids`]: a grid
    /// answers gameplay queries (raycast, collision, audio, streaming,
    /// snapshot) unless it is a [`Self::presentation_only`] twin.
    /// Single source of the rule.
    #[must_use]
    pub fn queryable(&self) -> bool {
        !self.presentation_only
    }

    /// Find populated chunks near the eye, reporting squared distance
    /// to their bounds in local voxel units. Large maps only visit the
    /// neighbourhood, unless `radius` covers more than the whole map.
    pub fn nearby_chunks(&self, eye: DVec3, radius: f64, mut visit: impl FnMut(IVec3, f64)) {
        let local = self.transform.world_to_local(eye);
        let distance = |idx| streaming::chunk_aabb_dist_sq(local, idx);
        let count = self.chunk_count();
        let neighbourhood = (radius * 2.0 / CHUNK_SIZE.as_dvec3() + 3.0).element_product();
        if count < 1024 || neighbourhood > count as f64 {
            for &idx in self.chunk_indices() {
                let d = distance(idx);
                if d <= radius * radius {
                    visit(idx, d);
                }
            }
        } else {
            streaming::for_each_chunk_in_radius(local, radius, |idx| {
                if self.has_chunk(idx) {
                    visit(idx, distance(idx));
                }
            });
        }
    }

    /// Ensure the DDA brick cache holds current mip-`requested_mip`
    /// occupancy maps for every populated chunk, rebuilding only chunks
    /// whose edit version changed (Substage DDA.7). Clamps the mip to a
    /// level every chunk has built (so coarse rendering never holes) and
    /// returns that effective mip. Evicts cache entries for chunks no
    /// longer present. Call once per frame before the DDA render.
    pub fn ensure_dda_bricks(&mut self, requested_mip: u32) -> u32 {
        // Split-borrow disjoint fields so the cache mutates while the
        // chunks + versions are read.
        // PF.13 (H9) — quiet frame at the same requested mip ⇒ nothing
        // in the cache can be stale: skip the whole O(chunks) sweep.
        if let Some((counter, req, eff)) = self.last_bricks
            && counter == self.mutations
            && req == requested_mip
        {
            return eff;
        }
        let mutations = self.mutations;
        let Self {
            chunks,
            archive,
            chunk_versions,
            dda_brick_cache,
            ..
        } = self;
        // Match chunk_xyz_backing: a missing brick map makes the CPU
        // marcher skip the entire page, even when its VXL is present.
        // Borrow immutable pages without promoting them to editable chunks.
        let all = chunks
            .iter()
            .chain(archive.pages.iter().map(|(idx, page)| (idx, page.exact())));
        // Effective uniform mip: min built mip across chunks, capped.
        let mut mip = requested_mip;
        if requested_mip > 0 {
            for (_, vxl) in all.clone() {
                mip = mip.min(vxl.mip_count().saturating_sub(1));
            }
        }
        for (idx, vxl) in all {
            let version = chunk_versions.get(idx).copied().unwrap_or(0);
            let view = GridView::from_single_vxl(vxl);
            dda_brick_cache.ensure([idx.x, idx.y, idx.z], mip, version, &view);
        }
        dda_brick_cache.retain_chunks(|c| {
            let at = IVec3::from_array(c);
            chunks.contains_key(&at) || archive.pages.contains_key(&at)
        });
        self.last_bricks = Some((mutations, requested_mip, mip));
        mip
    }

    /// FW.4 — the grid's XY FOOTPRINT as grid-local cell (mip-0 voxel)
    /// bounds `[lo, hi)`: the whole ship's extent, so a fog point can be
    /// classified as "over the grid" vs "open space" (review #1, hazard
    /// 3). Prefers [`Self::gpu_residency_hint`] (a fog twin's full-ship
    /// bbox — bigger than its copy-on-seen chunk subset); falls back to
    /// the materialised chunk XY bbox. `None` for an empty grid with no
    /// hint.
    #[must_use]
    pub fn footprint_cells(&self) -> Option<(IVec2, IVec2)> {
        let cs = CHUNK_SIZE_XY as i32;
        if let Some((oc, dims)) = self.gpu_residency_hint {
            let oc = IVec2::new(oc[0], oc[1]);
            let lo = oc * cs;
            let hi = (oc + IVec2::new(dims[0] as i32, dims[1] as i32)) * cs;
            return Some((lo, hi));
        }
        // The outermost chunk's far edge is one past `i32::MAX`; the casts
        // saturate.
        let (lo, hi) = self.voxel_bounds()?;
        Some((lo.truncate().as_ivec2(), hi.truncate().as_ivec2()))
    }

    /// Box around the populated chunks, in grid-local voxels `[lo, hi)`.
    /// `None` for an empty grid. Walks every chunk key. In `f64`, which is
    /// exact for every chunk index.
    pub(crate) fn voxel_bounds(&self) -> Option<(DVec3, DVec3)> {
        let (min, max) = chunks::index_bounds(self.chunk_indices().copied())?;
        let size = CHUNK_SIZE.as_dvec3();
        Some((min.as_dvec3() * size, (max.as_dvec3() + DVec3::ONE) * size))
    }

    /// Bounding-sphere radius of the populated chunk set in
    /// **world** space (SC.3 — the voxel half-extent is scaled by
    /// `voxel_world_size`, so it pairs directly with the world-distance
    /// LOD thresholds in [`crate::LodThresholds::from_radius`]).
    ///
    /// Walks the sparse chunk map once, computes the chunk-index
    /// AABB, converts to voxel-space half-extent, returns its
    /// Euclidean length. Empty grid → `0.0`.
    ///
    /// Conservative — bounds the full chunk volume, not just its
    /// populated voxels (a chunk containing one voxel still
    /// contributes `CHUNK_SIZE_XY × CHUNK_SIZE_XY × CHUNK_SIZE_Z`
    /// to the bbox). For LOD picking that's fine: an over-bound
    /// sphere errs on the side of `Near`.
    ///
    /// Cost: `O(chunks.len())`; recomputed on every call. Callers
    /// who need this every frame should keep the result until
    /// chunks are added or removed.
    #[must_use]
    pub fn bounding_radius(&self) -> f64 {
        // SC.3 — voxel radius → world radius (byte-identical at vws==1).
        billboard::grid_bounds(self).radius * self.transform.voxel_world_size
    }

    /// Pick this grid's LOD tier for the given world-space camera
    /// position. Convenience wrapper around [`crate::select_lod`]
    /// that pulls [`Self::lod_thresholds`] from the grid.
    #[must_use]
    pub fn select_lod(&self, camera_world_pos: DVec3) -> Lod {
        select_lod(camera_world_pos, &self.transform, self.lod_thresholds)
    }
}
