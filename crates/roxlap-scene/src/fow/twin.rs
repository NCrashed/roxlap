//! The known twin: a second grid holding what the observer last saw.

use std::collections::HashMap;

use glam::{IVec2, IVec3};
use roxlap_formats::vxl::Vxl;

use super::FogOfWar;
use super::mask::FastSet;
use super::sight::chunk_layers;
use crate::chunks::index_bounds;
use crate::{CHUNK_SIZE_XY, DirtyExtent, Grid, GridId, GridTransform, LodThresholds, Scene};

/// (edit version, materialised?) of a real chunk — the twin's
/// copy-freshness key. Either changing means the twin's copy is stale.
pub(super) type ChunkSig = (u64, bool);

pub(crate) fn chunk_sig(grid: &Grid, idx: IVec3) -> ChunkSig {
    (grid.chunk_version(idx), grid.has_chunk(idx))
}

/// Full chunk bounding box `(origin_chunk, chunks_dims)` of a grid, for
/// the twin's GPU residency hint — sized to the WHOLE real grid so the
/// twin's pool never aliases as exploration adds chunks. `None` for an
/// empty grid.
pub(crate) fn grid_chunk_bbox(grid: &Grid) -> Option<([i32; 3], [u32; 3])> {
    let (lo, hi) = index_bounds(grid.chunk_indices().copied())?;
    Some((lo.to_array(), (hi - lo + 1).as_uvec3().to_array()))
}

/// FW.1 render-config the twin mirrors from the real grid each sync, so
/// the drawn twin looks exactly like the real grid would have (a moving
/// ship, a CA deck clip, LOD / mip overrides). NOT mirrored: the flags
/// (`presentation_only` stays on the twin), streaming, water, bake
/// lights — those are authoring / sim state the twin must never carry.
pub(super) struct TwinMirror {
    transform: GridTransform,
    render_sky: bool,
    mip_levels_override: Option<u32>,
    lod_thresholds: LodThresholds,
    z_clip: Option<i32>,
}

impl TwinMirror {
    fn read(g: &Grid) -> Self {
        Self {
            transform: g.transform,
            render_sky: g.render_sky,
            mip_levels_override: g.mip_levels_override,
            lod_thresholds: g.lod_thresholds,
            z_clip: g.z_clip,
        }
    }

    fn apply(&self, g: &mut Grid) {
        g.transform = self.transform;
        g.render_sky = self.render_sky;
        g.mip_levels_override = self.mip_levels_override;
        // FW.2 review #3 — the twin keeps the real grid's Near→Mid
        // behaviour (Mid mip is coarse but still marched through the
        // fog-aware DDA), but NEVER reaches the Far tier: Far blits a
        // `BillboardCache` impostor built from the raw twin with no
        // per-cell fog styling, so at Far distance the whole known+unseen
        // ship would flash fully visible — exactly the range where
        // concealment matters most. `r_mid = INFINITY` extends Mid to
        // any distance.
        let mut lod = self.lod_thresholds;
        lod.r_mid = f64::INFINITY;
        g.lod_thresholds = lod;
        g.z_clip = self.z_clip;
    }
}

/// FW.1 — the known-twin binding for one fog-of-war grid (entry-doc
/// decision 1): a second grid registered in the [`Scene`] that holds
/// the *last-seen* copy of the real grid and is what actually renders.
/// The real grid is flagged [`Grid::render_excluded`] (simulated, never
/// drawn); the twin is flagged [`Grid::presentation_only`] (drawn,
/// never queried). [`Self::sync`] copies chunks from real → twin ONLY
/// under currently Visible / Heard cells, so geometry (and its baked
/// light) outside the observer's knowledge stays frozen at what they
/// last saw — "memory" is simply the twin not being updated there.
///
/// v1 sync is **chunk-granular** (entry-doc decision 2): a chunk under
/// any live cell re-copies whenever its real edit version changed, so
/// an edit in the *unseen* part of a partially-seen chunk becomes
/// visible early (bounded by one chunk). The per-column refinement is a
/// deliberate follow-up.
pub struct FowTwin {
    real: GridId,
    twin: GridId,
    /// Per real-chunk `(version, present)` last copied into the twin.
    /// A live chunk re-copies only when this differs.
    copied: HashMap<IVec3, ChunkSig>,
    /// Quiet-frame gate: `(mask_version, real mutation_counter)` of the
    /// last [`Self::sync`] that ran. Unchanged ⇒ nothing to copy, skip
    /// the whole live-cell rescan. Gates the COPY only — the render-config
    /// mirror runs on every `sync`, since re-posing or clipping the real
    /// grid moves neither of these counters.
    last_synced: Option<(u64, u64)>,
}

impl FowTwin {
    /// Register a known twin for `real`: adds a grid mirroring `real`'s
    /// transform, flags `real` [`Grid::render_excluded`] and the twin
    /// [`Grid::presentation_only`], and sizes the twin's GPU residency
    /// hint to the real grid's full chunk bbox (so its slot pool covers
    /// the whole ship from the first upload — no aliasing as rooms are
    /// explored). The twin starts empty (all Unseen); the first
    /// [`Self::sync`] copies what the observer can see.
    ///
    /// # Panics
    /// If `real` is not a registered grid.
    pub fn attach(scene: &mut Scene, real: GridId) -> Self {
        let (transform, hint) = {
            let g = scene
                .grid(real)
                .expect("FowTwin::attach: real grid must be registered");
            (g.transform, grid_chunk_bbox(g))
        };
        let twin = scene.add_grid(transform);
        scene
            .grid_mut(real)
            .expect("real grid just checked")
            .render_excluded = true;
        let t = scene.grid_mut(twin).expect("twin just added");
        t.presentation_only = true;
        t.gpu_residency_hint = hint;
        Self {
            real,
            twin,
            copied: HashMap::new(),
            last_synced: None,
        }
    }

    /// The simulated grid (flagged `render_excluded`).
    #[must_use]
    pub fn real(&self) -> GridId {
        self.real
    }

    /// The rendered twin grid (flagged `presentation_only`).
    #[must_use]
    pub fn twin(&self) -> GridId {
        self.twin
    }

    /// Undo [`Self::attach`]: clear `real`'s `render_excluded` (it
    /// renders normally again) and remove the twin grid. Call before
    /// dropping the fog-of-war for this grid.
    pub fn detach(self, scene: &mut Scene) {
        if let Some(r) = scene.grid_mut(self.real) {
            r.render_excluded = false;
        }
        scene.remove_grid(self.twin);
    }

    /// Advance the twin for the current fog state: mirror the real
    /// grid's render config, then copy-on-first-seen / re-sync every
    /// chunk under a Visible or Heard cell whose real version changed.
    ///
    /// Returns `false` — and does nothing — when either grid is missing
    /// (e.g. after a snapshot load or lockstep rollback: the twin was
    /// derived state and is gone, the real grid loaded with fog off).
    /// A host **must** treat `false` as "re-arm fog-of-war": drop this
    /// binding and [`Self::attach`] a fresh one. `#[must_use]` so the
    /// signal can't be silently dropped.
    ///
    /// Cheap on quiet frames: if neither the mask nor the real grid
    /// changed since the last run it early-outs before the live-cell
    /// rescan. The render-config mirror is NOT part of that early-out —
    /// it runs every frame, because the config moves without touching
    /// either gate (see below).
    #[must_use]
    pub fn sync(&mut self, scene: &mut Scene, fow: &FogOfWar) -> bool {
        // Both grids must still exist — a lost twin means the host has
        // not re-armed after a load/rollback.
        let Some(real_mut) = scene.grid(self.real).map(Grid::mutation_counter) else {
            return false;
        };
        if scene.grid(self.twin).is_none() {
            return false;
        }

        // Mirror the render config FIRST, before the quiet-frame gate.
        // Neither gate moves when it changes: re-posing the real grid is
        // not a voxel edit (no mutation) and turns no cell visible or
        // dark (no mask version), and the same holds for a `z_clip`
        // cutaway, `render_sky`, or a LOD tweak. Gating the mirror on
        // them freezes the twin — the only grid that draws — at its last
        // busy frame: a hull rotating over a settled mask stalls on
        // screen while everything seated from its live transform slides
        // off it, and a cutaway raised on a quiet frame never opens.
        let mirror = TwinMirror::read(scene.grid(self.real).expect("checked above"));
        mirror.apply(scene.grid_mut(self.twin).expect("checked above"));

        // Quiet-frame early-out: the mask version moves on any
        // visibility/fade change, the mutation counter on any real edit
        // or chunk install/evict — nothing else can change what to COPY.
        let key = (fow.mask_version(), real_mut);
        if self.last_synced == Some(key) {
            return true;
        }
        // First sync of a fresh twin (nothing copied yet): walk ALL known
        // cells so REMEMBERED geometry is copied too, not just what's
        // live this frame (#2 — else a fog off/on re-arm renders memory
        // rooms empty). Steady state uses the cheap live-only walk.
        let first_scan = self.last_synced.is_none();
        self.last_synced = Some(key);

        let real = scene.grid_mut(self.real).expect("checked above");
        let hint = grid_chunk_bbox(real);
        let copies = self.take_stale_chunks(real, &known_chunks(fow, first_scan));

        let twin = scene.grid_mut(self.twin).expect("checked above");
        twin.gpu_residency_hint = hint;
        self.write_copies(twin, copies);
        true
    }

    /// Copy every chunk of `wanted` that changed since its last copy. The
    /// real grid never renders, so nothing else consumes its dirty
    /// extents: taking them here lets the twin re-upload only the edited
    /// box, and stops the map from growing for ever.
    fn take_stale_chunks(&self, real: &mut Grid, wanted: &FastSet<IVec3>) -> Vec<TwinCopy> {
        let mut copies = Vec::new();
        for &idx in wanted {
            let sig = chunk_sig(real, idx);
            let copied = self.copied.get(&idx);
            if copied == Some(&sig) {
                continue;
            }
            let extent = real.take_chunk_dirty(idx);
            copies.push(TwinCopy {
                idx,
                chunk: real.chunk(idx).cloned(),
                sig,
                // The first copy is new to the twin as a whole.
                edited: extent.filter(|_| copied.is_some()),
            });
        }
        copies
    }

    fn write_copies(&mut self, twin: &mut Grid, copies: Vec<TwinCopy>) {
        for copy in copies {
            let idx = copy.idx;
            if let Some(vxl) = copy.chunk {
                twin.chunks.insert(idx, vxl);
                match copy.edited {
                    Some(DirtyExtent::Bbox(lo, hi)) => twin.bump_chunk_version_bbox(idx, lo, hi),
                    _ => twin.bump_chunk_version(idx),
                }
                // Drop the Far-tier impostors like every other chunk-set
                // path (S7.4) — else the twin renders a frozen first-look
                // impostor at distance.
                twin.billboards = None;
            } else if !twin.chunks.contains_key(&idx) {
                // Open space in both grids: nothing to record.
                continue;
            }
            // A chunk the real grid no longer has (evicted) KEEPS the
            // twin's last-seen copy as MEMORY: removing it would drop
            // geometry the observer is looking at.
            self.copied.insert(idx, copy.sig);
        }
    }
}

/// One chunk on its way from the real grid to the twin.
pub(super) struct TwinCopy {
    idx: IVec3,
    /// `None` if the real grid has no such chunk.
    chunk: Option<Vxl>,
    sig: ChunkSig,
    /// What changed since the previous copy; `None` = the whole chunk.
    edited: Option<DirtyExtent>,
}

/// Indices of the chunks under every live cell, or under every known one.
pub(super) fn known_chunks(fow: &FogOfWar, remembered_too: bool) -> FastSet<IVec3> {
    let mut chunks = FastSet::default();
    let collect = |deck: usize, cell: IVec2, _| {
        let band = fow.config().decks[deck];
        let xy = cell.div_euclid(IVec2::splat(CHUNK_SIZE_XY as i32));
        chunks.extend(chunk_layers(&(band.z_top..=band.z_bottom)).map(|z| xy.extend(z)));
    };
    if remembered_too {
        fow.for_each_known_cell(collect);
    } else {
        fow.for_each_live_cell(collect);
    }
    chunks
}
