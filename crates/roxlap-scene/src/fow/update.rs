//! The per-tick update: sight, heard blobs and fades.

use super::mask::{DeckCell, FastMap, FastSet, pack};
use super::sight::{
    CellSampler, LosScan, SightBand, local_edit_key, normalize_facing, quantize_facing,
};
use super::{CellState, FogOfWar, FowObserver, INTENSITY_MAX, ObserverKey};
use crate::Grid;

/// Intensity settle threshold — transitions below this snap and stop
/// ticking.
const SETTLE_EPS: f32 = 0.25;

impl FogOfWar {
    /// Advance the fog one tick: recompute LOS if the observer moved /
    /// turned / switched deck or the grid was edited (the
    /// [`Grid::mutation_counter`] key), restamp heard blobs, and step
    /// every fading cell by `dt` seconds.
    pub fn update(&mut self, grid: &Grid, observer: &FowObserver, dt: f32) {
        self.update_many(grid, std::slice::from_ref(observer), dt);
    }

    /// Advance the fog one tick from **several** observers at once: what
    /// is visible is the union of what each of them can see.
    ///
    /// The one-observer [`update`](Self::update) is the first-person
    /// model — a character looking down a corridor. A strategy game is the
    /// other shape: a dozen units, each seeing all round itself, and
    /// ground stays explored once anyone has walked it. That difference
    /// is entirely in the count, so it is the only thing this adds; a
    /// 360° observer is one whose `facing` is zero-length, which the cone
    /// already reads as "peripheral only".
    ///
    /// **One deck at a time.** `visible` is the visible set of a single
    /// deck by construction, so the deck comes from the first observer
    /// and any observer on another one is ignored. A map whose units
    /// stand on two decks at once needs a per-deck visible set, which is
    /// a wider change than this.
    ///
    /// An empty slice means nobody is looking: everything visible demotes
    /// to memory, which is also what a wiped-out side should see.
    pub fn update_many(&mut self, grid: &Grid, observers: &[FowObserver], dt: f32) {
        let mut changed = false;
        let deck = observers.first().map_or(self.visible_deck, |o| o.deck);

        // Deck switch: demote the whole visible set of the old deck.
        if deck != self.visible_deck && !self.visible.is_empty() {
            changed |= self.demote_all_visible();
            self.los_valid = false;
        }
        self.visible_deck = deck;

        // Only the observers this pass actually casts from: the named
        // deck, and a deck the config knows about.
        let live: Vec<&FowObserver> = if deck < self.config.decks.len() {
            observers.iter().filter(|o| o.deck == deck).collect()
        } else {
            Vec::new()
        };

        if live.is_empty() {
            // Nobody looking (or every observer off a configured deck):
            // nothing is visible.
            changed |= self.demote_all_visible();
            self.los_key.clear();
            self.los_valid = true;
        } else {
            // LOS recompute when any observer's key moves. The cell is
            // the observer's MASK cell: a body that has not left its
            // block cannot have changed what the block can see, so a
            // wide span is also how often this pass runs, not only how
            // much of it there is. The edit key stays in columns -- it
            // is about the geometry in view, which the grid keeps at its
            // own grain.
            let band = self.config.decks[deck];
            let radius = self.config.range.max(self.config.peripheral_range).ceil() as i32;
            let keys: Vec<ObserverKey> = live
                .iter()
                .map(|o| ObserverKey {
                    cell: self.mask_of(o.cell),
                    facing: quantize_facing(o.facing),
                    eye_z: o.eye_z,
                    edit_key: local_edit_key(
                        grid,
                        SightBand::new(band, o.eye_z),
                        self.config_gen,
                        o.cell,
                        radius,
                    ),
                    config_gen: self.config_gen,
                })
                .collect();
            if !self.los_valid || self.los_key != keys {
                self.los_key = keys;
                self.los_valid = true;
                changed |= self.recompute_los(grid, &live);
            }
        }

        changed |= self.update_heard(dt);
        changed |= self.tick_transitions(dt);

        if changed {
            self.mask_version += 1;
        }
    }

    /// Nobody sees anything any more: the whole visible set becomes
    /// Memory. Returns whether any mask byte changed.
    fn demote_all_visible(&mut self) -> bool {
        if self.visible.is_empty() {
            return false;
        }
        self.sprite_epoch = self.sprite_epoch.wrapping_add(1);
        let mut changed = false;
        for cell in std::mem::take(&mut self.visible) {
            changed |= self.demote_to_memory((self.visible_deck, cell));
        }
        changed
    }

    /// Rebuild the visible set via shadowcast; diff against the old
    /// one, stamping states and queueing fades. Returns whether any
    /// mask byte changed.
    fn recompute_los(&mut self, grid: &Grid, observers: &[&FowObserver]) -> bool {
        let deck = self.visible_deck;
        let band = self.config.decks[deck];
        // One scan per observer, all writing into the same set.
        let mut new_visible = FastSet::default();
        // The scan works in mask cells throughout, so the declared
        // reaches -- which are columns, like every other coordinate on
        // this module's surface -- come in divided by the span.
        let span = self.cell_span() as f32;
        let (range, peripheral) = (
            self.config.range / span,
            self.config.peripheral_range / span,
        );
        let cone_half_angle = self.config.cone_half_angle;
        for observer in observers {
            LosScan {
                samples: CellSampler {
                    grid,
                    gate: self.config.light_gate.as_ref(),
                    band: SightBand::new(band, observer.eye_z),
                    config_gen: self.config_gen,
                    span_shift: self.span_shift,
                    opacity: &mut self.layers[deck].opacity,
                    key_memo: None,
                },
                range,
                peripheral,
                cone_half_angle,
                radius: range.max(peripheral).ceil() as i32,
                origin: observer.cell >> self.span_shift,
                facing: normalize_facing(observer.facing),
                out: &mut new_visible,
            }
            .run();
        }

        let mut changed = false;
        // FW.4 — the VISIBLE set is exactly what gates sprite visibility;
        // bump `sprite_epoch` iff its membership changed (a demotion or a
        // new cell), so the GPU sprite cull re-runs then — and NOT on the
        // intensity fades that follow (which leave membership untouched).
        let mut membership_changed = false;
        // Demotions: previously visible, no longer.
        let old = std::mem::take(&mut self.visible);
        for &cell in &old {
            if !new_visible.contains(&cell) {
                changed |= self.demote_to_memory((deck, cell));
                membership_changed = true;
            }
        }
        // Stamps: state flips to Visible AND intensity snaps to full at
        // once. Visual-pass round 7 (#3): no fade-in — a cell only
        // briefly in the cone (the edge sweeping past as you turn) must
        // still demote at FULL intensity, or it leaves a faint memory
        // streak where the cone edge passed. The fade-in was invisible
        // live anyway (Visible is unstyled); dropping it makes the memory
        // uniform regardless of sweep speed. Any pending decay is
        // cancelled — the cell is fully lit again.
        for &cell in &new_visible {
            membership_changed |= !old.contains(&cell);
            changed |= self.layers[deck].write(cell, pack(CellState::Visible, INTENSITY_MAX));
            self.transitions.remove(&(deck, cell));
        }
        self.visible = new_visible;
        if membership_changed {
            self.sprite_epoch = self.sprite_epoch.wrapping_add(1);
        }
        changed
    }

    /// Flip a cell to Memory (keeping its intensity) and queue its
    /// decay. No-op on Unseen cells.
    fn demote_to_memory(&mut self, (deck, cell): DeckCell) -> bool {
        let Some(layer) = self.layers.get_mut(deck) else {
            return false;
        };
        let b = layer.byte(cell);
        if CellState::from_bits(b >> 6) == CellState::Unseen {
            return false;
        }
        let intensity = b & INTENSITY_MAX;
        let changed = layer.write(cell, pack(CellState::Memory, intensity));
        self.transitions
            .entry((deck, cell))
            .or_insert_with(|| f32::from(intensity));
        changed
    }

    /// Tick blob TTLs, rebuild the heard union only when the blob set
    /// changed (perf: the union carries no `sqrt` — blob cells are
    /// precomputed), then stamp the Heard byte for every union cell the
    /// active-deck LOS pass didn't already claim as Visible.
    fn update_heard(&mut self, dt: f32) -> bool {
        let mut changed = false;
        let before = self.heard.len();
        for blob in &mut self.heard {
            blob.ttl -= dt;
        }
        self.heard.retain(|b| b.ttl > 0.0);
        let expired = self.heard.len() != before;

        // The union depends only on the blob set — rebuild solely when
        // a blob was added (`heard_dirty`) or expired. Visible-priority
        // is NOT baked in here (it changes as the observer moves); it is
        // applied at stamp time below, so union stays blob-only.
        if self.heard_dirty || expired {
            self.heard_dirty = false;
            let mut now: FastMap<DeckCell, f32> = FastMap::default();
            for blob in &self.heard {
                for &(cell, target) in &blob.cells {
                    let e = now.entry((blob.deck, cell)).or_insert(0.0);
                    *e = e.max(target);
                }
            }
            // Demote cells that fell out of every blob — but NOT one the
            // just-run LOS pass marked Visible (the player turned toward
            // the noise): stomping it back to Memory left a live cell
            // dead ahead rendering as memory until the observer moved.
            let old = std::mem::take(&mut self.heard_cells);
            for &key in old.keys() {
                if !now.contains_key(&key) && !self.sees(key) {
                    changed |= self.demote_to_memory(key);
                }
            }
            self.heard_cells = now;
        }

        // Stamp the Heard byte for union cells (skipping any the active
        // deck currently sees) and queue their fades. Runs every tick so
        // a cell that just left the visible cone reverts Visible→Heard.
        for (&key, &target) in &self.heard_cells {
            if self.sees(key) {
                continue;
            }
            let (deck, cell) = key;
            let cur = self.layers[deck].byte(cell);
            let intensity = cur & INTENSITY_MAX;
            changed |= self.layers[deck].write(cell, pack(CellState::Heard, intensity));
            if (f32::from(intensity) - target).abs() > SETTLE_EPS {
                self.transitions
                    .entry(key)
                    .or_insert_with(|| f32::from(intensity));
            }
        }
        changed
    }

    /// Step every transitioning cell toward its current target.
    fn tick_transitions(&mut self, dt: f32) -> bool {
        let cfg = &self.config;
        let mut changed = false;
        self.transitions.retain(|key, cur| {
            let &(deck, cell) = key;
            // Target + rate from current membership.
            let (target, rate) = if let Some(&t) = self.heard_cells.get(key) {
                (t, if *cur < t { cfg.fade_in } else { cfg.fade_out })
            } else {
                // Memory: fast fall to memory_intensity, then slow
                // decay to memory_floor (0 decay = stop at sustain).
                let sustain = f32::from(cfg.memory_intensity);
                if *cur > sustain {
                    (sustain.max(f32::from(cfg.memory_floor)), cfg.fade_out)
                } else if cfg.memory_decay > 0.0 {
                    (f32::from(cfg.memory_floor).min(*cur), cfg.memory_decay)
                } else {
                    (*cur, f32::INFINITY)
                }
            };

            let step = rate * dt;
            if (*cur - target).abs() <= step.max(SETTLE_EPS) {
                *cur = target;
            } else if *cur < target {
                *cur += step;
            } else {
                *cur -= step;
            }

            let layer = &mut self.layers[deck];
            let b = layer.byte(cell);
            let state = CellState::from_bits(b >> 6);
            let rounded = (cur.round().clamp(0.0, f32::from(INTENSITY_MAX))) as u8;
            changed |= layer.write(cell, pack(state, rounded));
            // Memory cells settle for good only once fully decayed (or
            // decay is off); Heard cells settle at their target.
            let memory_pending = state == CellState::Memory
                && cfg.memory_decay > 0.0
                && *cur > f32::from(cfg.memory_floor) + SETTLE_EPS;
            memory_pending || (*cur - target).abs() > SETTLE_EPS
        });
        changed
    }
}
