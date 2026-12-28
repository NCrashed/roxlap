//! FW.0 — fog-of-war mask core (`PORTING-FOW.md`): SS13-style
//! *knowledge* visibility, computed host-side, applied by renderers
//! in later substages.
//!
//! A [`FogOfWar`] tracks, per deck and per mip-0 XY column ("cell"),
//! what the observed character *knows*: never seen ([`CellState::Unseen`]),
//! seen before ([`CellState::Memory`]), currently in the facing cone /
//! peripheral radius ([`CellState::Visible`]), or revealed by a sound
//! source ([`CellState::Heard`]). Each cell carries a 6-bit intensity
//! that fades between states (the boundary is a smooth per-cell
//! taper — **no dither**, the OC round-1 lesson) and decays while in
//! Memory.
//!
//! Conventions (chapter 2: **+z is DOWN**):
//! - Cells are grid-local mip-0 XY columns; a [`DeckBand`] limits each
//!   deck's z extent (`z_top` is the ceiling — the *smaller* z).
//! - Line of sight is a 2D recursive shadowcast on the active deck: a
//!   cell blocks when any solid voxel intersects the band's eye-level
//!   z range. Cell opacity (and the light-gate sample) is cached per
//!   XY chunk tile and invalidated by [`Grid::chunk_version`](crate::Grid::chunk_version)s, so
//!   edits are picked up without rescanning quiet chunks.
//! - The optional [`LightGate`] keeps *dark* cells from becoming
//!   Visible: a cell in sight is seen only if the baked brightness of
//!   the first solid surface under the eye passes the gate (or an
//!   emissive colour key lights the cell regardless of bake).
//!   Dynamic lights do NOT open vision in v1 (entry-doc decision 5).
//!
//! This module is **presentation-only** state (entry-doc decision 10):
//! nothing in the simulation, collision, audio, or pathing may read
//! the mask, and no snapshot wire change is involved (savegame
//! persistence of explored area is an explicit follow-up). Renderers
//! consume it in FW.2/FW.3; the known-twin sync (FW.1) walks
//! [`FogOfWar::for_each_live_cell`].

use glam::{DVec3, I64Vec2, IVec2, Vec2};

use crate::GridTransform;
use crate::addr::{voxel_global, world_to_grid_local};

mod config;
mod mask;
mod sight;
mod styler;
#[cfg(test)]
mod tests;
mod twin;
mod update;

pub use config::{DeckBand, LightGate, VisionConfig};
pub use mask::{CellState, GpuFowMask, INTENSITY_MAX};
pub use styler::FowRender;
pub use twin::FowTwin;
#[cfg(test)]
pub(crate) use twin::{chunk_sig, grid_chunk_bbox};

use config::span_shift_of;
use mask::{DeckCell, DeckLayer, FastMap, FastSet, TILE};

/// Largest radius of one heard blob, in mask cells. A blob is stamped cell
/// by cell, so without a cap a huge loudness would never return.
const MAX_HEARD_RADIUS: f32 = 256.0;

/// Who is looking: grid-local cell, facing, and active deck index.
/// The caller converts from world space ([`crate::world_to_grid_local`])
/// — keeping the mask grid-local makes ship rotation/movement free.
#[derive(Debug, Clone, Copy)]
pub struct FowObserver {
    /// Observer cell (grid-local mip-0 XY column).
    pub cell: IVec2,
    /// Facing direction, grid-local XY. Zero disables the cone
    /// (peripheral-only vision).
    pub facing: Vec2,
    /// Active deck index into [`VisionConfig::decks`].
    pub deck: usize,
    /// The character's eye z, grid-local (z-down). LOS is blocked by any
    /// solid voxel within `±EYE_HALF` of it, so vision tracks the real
    /// eye over stairs / ramps / boulders — not the deck floor.
    pub eye_z: i32,
}

/// One live heard reveal. Its covered cells + intensities are computed
/// ONCE at [`FogOfWar::hear`] time (they never change over the TTL), so
/// the per-tick union carries no `sqrt`.
struct HeardBlob {
    deck: usize,
    cells: Vec<(IVec2, f32)>,
    ttl: f32,
}

/// Everything about one observer that the shadowcast's result depends on.
/// Equal keys mean the same visible set, so the pass can be skipped.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ObserverKey {
    cell: IVec2,
    /// Quantised, since a fractional turn cannot move a cell boundary.
    facing: i32,
    eye_z: i32,
    /// Covers grid edits near this observer — a wall knocked down opens
    /// sight without anyone moving.
    edit_key: u64,
    config_gen: u64,
}

/// The fog-of-war state for ONE FW-enabled grid (entry-doc decision
/// 3): per-deck mask layers, the LOS cache, heard blobs, and the
/// fade/decay state machine. Owned by the host beside the scene;
/// call [`Self::update`] (one observer) or
/// [`Self::update_many`] (a party, a side) once per tick with their
/// grid-local poses.
pub struct FogOfWar {
    config: VisionConfig,
    config_gen: u64,
    /// `log2` of the validated [`VisionConfig::cell_span`] — every
    /// column↔mask-cell conversion is this shift, so the power of two is
    /// checked once rather than divided by everywhere.
    span_shift: u32,
    layers: Vec<DeckLayer>,
    /// Currently-visible cells of `visible_deck`, all at full intensity.
    visible: FastSet<IVec2>,
    visible_deck: usize,
    /// One entry per observer whose LOS the current `visible` set was
    /// built from — the "nothing moved, skip the shadowcast" cache.
    ///
    /// A list rather than a hash of the observers: a collision here is a
    /// fog that silently stops updating, and next to a shadowcast an
    /// exact compare over a handful of keys costs nothing.
    los_key: Vec<ObserverKey>,
    /// Whether [`los_key`](Self::los_key) describes a real previous pass.
    /// Distinguishes "no observers last time" from "never ran".
    los_valid: bool,
    heard: Vec<HeardBlob>,
    /// Set when a blob was added, so the next tick rebuilds the union;
    /// blob expiry sets it inline. Steady state skips the rebuild.
    heard_dirty: bool,
    /// Cells currently stamped Heard → target intensity.
    heard_cells: FastMap<DeckCell, f32>,
    /// Cells mid-fade/decay → current fractional intensity (the float
    /// is the truth while transitioning; the mask byte is its
    /// rounding). Never holds a Visible cell.
    transitions: FastMap<DeckCell, f32>,
    mask_version: u64,
    /// FW.4 — bumps ONLY when the set of Visible cells changes (a cell
    /// enters or leaves the facing cone / peripheral). Sprite visibility
    /// (decision 8) depends on nothing else — Memory/Unseen/Heard all
    /// hide — so the GPU sprite-cull skip cache keys on this, NOT on
    /// `mask_version` (which bumps on every intensity fade). Review perf
    /// #1: without it every fade frame re-culls an identical sprite set.
    sprite_epoch: u64,
}

impl FogOfWar {
    /// A fresh all-Unseen fog for `config`.
    #[must_use]
    pub fn new(config: VisionConfig) -> Self {
        let layers = config.decks.iter().map(|_| DeckLayer::default()).collect();
        let span_shift = span_shift_of(&config);
        Self {
            config,
            config_gen: 0,
            span_shift,
            layers,
            visible: FastSet::default(),
            visible_deck: 0,
            los_key: Vec::new(),
            los_valid: false,
            heard: Vec::new(),
            heard_dirty: false,
            heard_cells: FastMap::default(),
            transitions: FastMap::default(),
            mask_version: 0,
            sprite_epoch: 0,
        }
    }

    /// Current tuning.
    #[must_use]
    pub fn config(&self) -> &VisionConfig {
        &self.config
    }

    /// Replace the tuning (sliders in the demo). The deck list must
    /// keep its length — layers are keyed by index; explored memory
    /// survives the swap. Forces a LOS + light-sample recompute.
    ///
    /// # Panics
    /// If `config.decks.len()` differs from the current one.
    pub fn set_config(&mut self, config: VisionConfig) {
        assert_eq!(
            config.decks.len(),
            self.config.decks.len(),
            "FW deck count is fixed per FogOfWar (layers are index-keyed)"
        );
        // A span change re-frames every stored cell, so the memory it
        // was written at no longer means what it says: drop it rather
        // than leave blocks of the old grain lying in the mask.
        let span_shift = span_shift_of(&config);
        if span_shift != self.span_shift {
            self.layers = config.decks.iter().map(|_| DeckLayer::default()).collect();
            self.visible.clear();
            self.heard.clear();
            self.heard_cells.clear();
            self.transitions.clear();
            self.los_valid = false;
            self.span_shift = span_shift;
        }
        self.config = config;
        self.config_gen += 1;
        // The mask snapshot carries the bands and styling, and sprite
        // hiding reads the bands, so both caches are stale now even if no
        // cell changes.
        self.mask_version += 1;
        self.sprite_epoch = self.sprite_epoch.wrapping_add(1);
    }

    /// One mask cell's width in grid columns.
    #[must_use]
    pub fn cell_span(&self) -> u32 {
        1 << self.span_shift
    }

    /// The mask cell a grid column falls in. Arithmetic shift, so a
    /// column left of the origin lands in the block it is inside rather
    /// than the one truncation would round it toward.
    #[inline]
    fn mask_of(&self, column: IVec2) -> IVec2 {
        column >> self.span_shift
    }

    /// …and back: the mask cell's low-corner column.
    #[inline]
    fn column_of(&self, cell: IVec2) -> IVec2 {
        cell << self.span_shift
    }

    /// Whether the last scan saw this mask cell.
    fn sees(&self, (deck, cell): DeckCell) -> bool {
        deck == self.visible_deck && self.visible.contains(&cell)
    }

    /// Bumped whenever any mask byte or the config changes — FW.3 gates
    /// the GPU mask re-upload on it.
    #[must_use]
    pub fn mask_version(&self) -> u64 {
        self.mask_version
    }

    /// FW.4 — bumped ONLY when the Visible-cell set or the config changes
    /// (see the field docs). Sprite visibility depends on nothing else, so the
    /// GPU sprite-cull skip cache keys on this instead of `mask_version`
    /// — an intensity fade re-uploads the mask but does not re-cull the
    /// sprites (review perf #1).
    #[must_use]
    pub fn sprite_epoch(&self) -> u64 {
        self.sprite_epoch
    }

    /// The deck the last [`Self::update`] ran LOS on.
    #[must_use]
    pub fn visible_deck(&self) -> usize {
        self.visible_deck
    }

    /// What the observer knows about the grid column `cell` on `deck`,
    /// plus the current fade intensity `0..=63`. Under a
    /// [`VisionConfig::cell_span`] wider than one column, that is what
    /// the column's block knows.
    #[must_use]
    pub fn state(&self, deck: usize, cell: IVec2) -> (CellState, u8) {
        let Some(layer) = self.layers.get(deck) else {
            return (CellState::Unseen, 0);
        };
        let b = layer.byte(self.mask_of(cell));
        (CellState::from_bits(b >> 6), b & INTENSITY_MAX)
    }

    /// Decision 6 — a sound source at `cell` on `deck` was heard at
    /// `loudness` (feed it `source_acoustics` transmission×gain, or
    /// any game-side loudness): stamps a live Heard blob of radius
    /// `heard_radius × loudness` for `heard_duration` seconds.
    /// Hearing goes through walls by design — no LOS test. Returns
    /// whether a blob was actually stamped (a sub-cell radius — a
    /// too-faint source — stamps nothing). The radius is capped at 256
    /// mask cells, and a NaN loudness stamps nothing.
    pub fn hear(&mut self, deck: usize, cell: IVec2, loudness: f32) -> bool {
        if deck >= self.config.decks.len() || loudness.is_nan() || loudness <= 0.0 {
            return false;
        }
        // In mask cells, like everything the blob is later compared
        // against -- the radius and the taper are declared in columns.
        let span = self.cell_span() as f32;
        let centre = self.mask_of(cell);
        let r = (self.config.heard_radius * loudness / span).clamp(0.0, MAX_HEARD_RADIUS);
        let ri = r.ceil() as i32;
        let taper = (self.config.edge_taper / span).max(1.0);
        let mut cells = Vec::new();
        for dy in -ri..=ri {
            for dx in -ri..=ri {
                let d = IVec2::new(dx, dy).as_dvec2().length() as f32;
                let t = ((r - d) / taper).clamp(0.0, 1.0);
                if t > 0.0 {
                    cells.push((centre + IVec2::new(dx, dy), t * f32::from(INTENSITY_MAX)));
                }
            }
        }
        if cells.is_empty() {
            return false;
        }
        self.heard.push(HeardBlob {
            deck,
            cells,
            ttl: self.config.heard_duration,
        });
        self.heard_dirty = true;
        true
    }

    /// FW.4 — map a WORLD point to `(deck, grid-local cell)`, or `None`
    /// if it lies OUTSIDE the fog grid's `footprint` (grid-local cell
    /// bounds `[lo, hi)`, from [`crate::Grid::footprint_cells`]). Off the
    /// footprint = open space the fog knows nothing about (hazard 3 —
    /// actors on the water / in space are never touched). A z between
    /// decks (a stair, a jump, the hull) falls back to the observer's
    /// active deck, so an actor mid-transit over a visible XY does not
    /// pop out (review #6).
    fn resolve_world(
        &self,
        transform: &GridTransform,
        footprint: (IVec2, IVec2),
        world: DVec3,
    ) -> Option<(usize, IVec2)> {
        let glp = world_to_grid_local(world, transform);
        let v = voxel_global(glp.chunk, glp.voxel);
        let (lo, hi) = footprint;
        if v.x < lo.x || v.x >= hi.x || v.y < lo.y || v.y >= hi.y {
            return None; // outside the grid footprint — open space
        }
        let deck = self
            .config
            .deck_for_z(v.z)
            .unwrap_or_else(|| self.visible_deck());
        Some((deck, IVec2::new(v.x, v.y)))
    }

    /// FW.4 — [`Self::hear`] for a WORLD-space source: maps `world`
    /// through the fog grid's `transform` (+ its `footprint`) to a cell +
    /// deck and stamps a heard blob. Returns whether a blob was stamped —
    /// `false` when the source is OUTSIDE the footprint (a passing ship's
    /// noise must not stamp this grid's mask — review #2) or too faint to
    /// cover a cell. `transform`/`footprint` come from the fog grid.
    pub fn hear_world(
        &mut self,
        transform: &GridTransform,
        footprint: (IVec2, IVec2),
        world: DVec3,
        loudness: f32,
    ) -> bool {
        match self.resolve_world(transform, footprint, world) {
            Some((deck, cell)) => self.hear(deck, cell, loudness),
            None => false,
        }
    }

    /// FW.4 — decision 8: should a sprite at world position `world` be
    /// HIDDEN by the fog? Shown ONLY where the observer currently SEES
    /// it — a Visible cell. Memory / Unseen cells hide it (you see the
    /// frozen geometry of a remembered room, not the actors in it); a
    /// Heard cell also hides the sprite in v1 (hearing reveals the
    /// GEOMETRY pocket, not a precise live actor — a dimmed heard-sprite
    /// is a follow-up, review #5). A point OUTSIDE the grid `footprint`
    /// is open space and is NEVER hidden (hazard 3 — review #1).
    /// `transform`/`footprint` come from the fog grid. Binary (no alpha
    /// fade in v1).
    #[must_use]
    pub fn hides_sprite(
        &self,
        transform: &GridTransform,
        footprint: (IVec2, IVec2),
        world: DVec3,
    ) -> bool {
        self.resolve_world(transform, footprint, world)
            .is_some_and(|(deck, cell)| self.state(deck, cell).0 != CellState::Visible)
    }

    /// Every live cell — Visible and Heard — with its state. FW.1's
    /// known-twin sync walks this each frame to decide which chunks
    /// re-copy. Cheap: only the (small) live + heard sets. A cell that
    /// has SINCE decayed to Memory keeps its already-copied geometry in
    /// the twin, so it need not reappear here — but see
    /// [`Self::for_each_known_cell`] for a fresh twin.
    /// Cells are reported as their low-corner grid COLUMN, so a caller
    /// walking them into chunk indices needs to know nothing about
    /// [`VisionConfig::cell_span`] (a mask cell never straddles a chunk).
    pub fn for_each_live_cell(&self, mut f: impl FnMut(usize, IVec2, CellState)) {
        for &cell in &self.visible {
            f(self.visible_deck, self.column_of(cell), CellState::Visible);
        }
        for &key in self.heard_cells.keys() {
            // A cell the active deck also sees is reported once, as
            // Visible (it wins) — skip the Heard duplicate.
            if !self.sees(key) {
                f(key.0, self.column_of(key.1), CellState::Heard);
            }
        }
    }

    /// Every KNOWN cell — Visible, Memory, or Heard (state != Unseen) —
    /// across all decks. A FRESH twin (first sync after (re)attach — fog
    /// toggled off then on, or re-armed after a load) walks this ONCE so
    /// it copies geometry for REMEMBERED rooms too; otherwise the mask
    /// would say Memory while the new twin holds no geometry there, and
    /// the remembered rooms would render empty. Steady-state syncs use
    /// the cheap [`Self::for_each_live_cell`] (a demoted cell keeps the
    /// copy it got while Visible). Walks the mask tiles, so O(explored).
    pub fn for_each_known_cell(&self, mut f: impl FnMut(usize, IVec2, CellState)) {
        for (deck, layer) in self.layers.iter().enumerate() {
            for (&at, tile) in &layer.mask {
                for (idx, &b) in tile.bytes.iter().enumerate() {
                    let state = CellState::from_bits(b >> 6);
                    if state == CellState::Unseen {
                        continue;
                    }
                    let in_tile = IVec2::new(idx as i32 % TILE, idx as i32 / TILE);
                    f(deck, self.column_of(at * TILE + in_tile), state);
                }
            }
        }
    }

    /// Raw mask tiles of one deck (tile key = chunk XY index; 128×128
    /// row-major bytes) — the FW.3 GPU upload path.
    pub fn deck_tiles(&self, deck: usize) -> impl Iterator<Item = (IVec2, &[u8])> {
        self.layers
            .get(deck)
            .into_iter()
            .flat_map(|l| l.mask.iter().map(|(&at, t)| (at, &t.bytes[..])))
    }

    /// FW.3 — flatten the whole mask into a dense deck-major, row-major
    /// byte buffer over the grid-local cell rectangle
    /// `[origin_cell, origin_cell + (width, height))`, for GPU upload.
    /// Cell `(x, y)` on deck `d` lives at
    /// `d*width*height + (y - origin_y)*width + (x - origin_x)`; cells
    /// outside a materialised tile stay `0` (Unseen ⇒ the shader hides
    /// them). The caller sizes the rectangle to the twin's
    /// [`Grid::gpu_residency_hint`](crate::Grid::gpu_residency_hint) (`origin_chunk * 128`,
    /// `chunks_dims * 128`) so it covers the whole ship. Also returns the
    /// per-deck `(z_top, z_bottom)` bands and styling the shader needs to
    /// reproduce [`FowRender`]'s verdict. Gate uploads on
    /// [`Self::mask_version`].
    #[must_use]
    pub fn gpu_mask(&self, origin_cell: IVec2, width: u32, height: u32) -> GpuFowMask {
        // The caller sizes the rectangle in grid COLUMNS (a residency
        // hint is chunks); the buffer holds mask CELLS. Round both corners
        // outwards, so the rectangle the caller asked for is covered
        // whatever the span. An empty side stays empty, and the far corner
        // can lie past `i32::MAX`.
        let cells_across = |from: i32, columns: u32| {
            let last = i64::from(from) + i64::from(columns) - 1;
            let first = i64::from(from >> self.span_shift);
            match columns {
                0 => 0,
                _ => ((last >> self.span_shift) - first + 1) as u32,
            }
        };
        let width = cells_across(origin_cell.x, width);
        let height = cells_across(origin_cell.y, height);
        let origin_cell = self.mask_of(origin_cell);
        let size = I64Vec2::new(width.into(), height.into());
        let (w, h) = (width as usize, height as usize);
        let mut cells = vec![0u8; self.layers.len() * w * h];
        for (deck, layer) in self.layers.iter().enumerate() {
            let base = deck * w * h;
            for (&at, tile) in &layer.mask {
                // The tile's corner in the buffer, and the part of the
                // tile that lands inside it.
                let tile_size = i64::from(TILE);
                let corner = at.as_i64vec2() * tile_size - origin_cell.as_i64vec2();
                let lo = (-corner).max(I64Vec2::ZERO);
                let hi = (size - corner).min(I64Vec2::splat(tile_size));
                if lo.cmpge(hi).any() {
                    continue;
                }
                let len = (hi.x - lo.x) as usize;
                for y in lo.y..hi.y {
                    let src = (y * tile_size + lo.x) as usize;
                    let dst = base + (corner.y + y) as usize * w + (corner.x + lo.x) as usize;
                    cells[dst..dst + len].copy_from_slice(&tile.bytes[src..src + len]);
                }
            }
        }
        GpuFowMask {
            origin_cell: [origin_cell.x, origin_cell.y],
            width,
            height,
            cell_span: self.cell_span(),
            decks: self
                .config
                .decks
                .iter()
                .map(|d| [d.z_top, d.z_bottom])
                .collect(),
            active_deck: self.visible_deck,
            cells,
            memory_dim: self.config.memory_dim,
            memory_desaturate: self.config.memory_desaturate,
            unseen_occludes: self.config.unseen_occludes,
            version: self.mask_version,
        }
    }
}
