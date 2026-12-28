//! AU.2 — the playback boundary: the [`AudioOut`] trait the acoustics
//! core feeds, and the pure [`SourcePool`] slot policy shared by any
//! backend.
//!
//! Every backend type stays behind this trait (hazard 1 of the entry
//! doc: kira has a history of breaking API redesigns — the acoustics
//! core and the hosts must compile without it). The kira
//! implementation lives in [`crate::kira_out`] behind the `kira`
//! cargo feature.

use glam::{DQuat, DVec3};

use crate::{ListenerAcoustics, SourceAcoustics, synth::SoundBuffer};

/// A registered sound asset (backend-owned decoded buffer). The number is
/// the backend's own handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SoundKey(pub usize);

/// One live spatial source (a pooled backend track). Stale after the
/// source is stopped or stolen — backend calls on a stale id are
/// no-ops by contract. The number is the backend's own handle; one that
/// uses [`SourcePool`] gets it from there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SourceId(pub u64);

/// The playback backend the acoustics core drives. Implementations
/// apply parameter changes with **tweens** (~120 ms for per-source
/// occlusion, ~1 s for the listener's reverb) — never as raw jumps
/// (hazard 3: parameter zippering).
pub trait AudioOut {
    /// Register a mono PCM buffer; the key is valid for this backend's
    /// lifetime.
    fn register(&mut self, sound: &SoundBuffer) -> SoundKey;

    /// Update the listener pose (world position + orientation).
    fn set_listener(&mut self, pos: DVec3, orientation: DQuat);

    /// Fire a one-shot at a world position. `initial` sets the source's
    /// occlusion parameters **instantly** at spawn (no tween) — a fresh
    /// voice has nothing to zipper against, and a one-shot's envelope is
    /// often gone before a 120 ms ramp would arrive, so it must start
    /// already muffled; pass `None` for a fully-clear start. Returns
    /// `None` when every pooled track is busy with something more
    /// important (the pool steals finished/oldest one-shots first, never
    /// loops).
    fn play(
        &mut self,
        sound: SoundKey,
        at: DVec3,
        initial: Option<&SourceAcoustics>,
    ) -> Option<SourceId>;

    /// Start a looping source (crystal hum) with the same instant
    /// `initial` occlusion as [`play`](Self::play) — a hum entering
    /// earshot through rock must start muffled, not blip clear for
    /// 120 ms. Loops hold their track until [`stop`](Self::stop).
    fn play_loop(
        &mut self,
        sound: SoundKey,
        at: DVec3,
        initial: Option<&SourceAcoustics>,
    ) -> Option<SourceId>;

    /// Stop a source and free its track. Stale ids are ignored.
    fn stop(&mut self, id: SourceId);

    /// Move a live source (tracked emitters). Stale ids are ignored.
    fn set_source_position(&mut self, id: SourceId, pos: DVec3);

    /// Apply occlusion parameters to a live source (~120 ms tween).
    fn apply_source(&mut self, id: SourceId, acoustics: &SourceAcoustics);

    /// Apply the listener's reverb environment (~1 s tween).
    fn apply_listener(&mut self, acoustics: &ListenerAcoustics);

    /// AU2.2 — Doppler pitch for a live source: a playback-rate factor
    /// from [`crate::doppler_factor`] (`1.0` = neutral, `> 1`
    /// approaching). Backends without pitch control may ignore it —
    /// the default is a no-op — and implementations should tween
    /// (~120 ms) like the other per-source parameters. Meant for
    /// loops and long tails; bending a one-shot mid-envelope reads as
    /// a glitch. Stale ids are ignored.
    fn set_source_pitch(&mut self, id: SourceId, factor: f32) {
        let _ = (id, factor);
    }

    /// WT.3 — a LISTENER-side lowpass over the whole mix (the master
    /// path): the underwater muffle. A cutoff at or above
    /// [`LISTENER_LOWPASS_OPEN_HZ`] is neutral; a few hundred Hz is
    /// the canonical submerged value. Unlike the per-source occlusion
    /// lowpass this dulls EVERYTHING — every voice and the reverb
    /// tail alike.
    ///
    /// Drive it per frame from the submersion signal
    /// (`CharacterBody::eye_in_water` in roxlap-scene): the dunk must
    /// track the camera crossing the surface at FRAME rate, which is
    /// why this is its own method and not a [`ListenerAcoustics`]
    /// field — the reverb environment rides a ~2 Hz probe cadence
    /// with ~1 s tweens, and a muffle quantized to that would lag a
    /// head-dip by up to a second. Implementations tween fast
    /// (~120 ms). Default: no-op (a backend without a master filter
    /// simply stays clear — the [`set_source_pitch`](Self::set_source_pitch)
    /// contract).
    fn set_listener_lowpass(&mut self, cutoff_hz: f32) {
        let _ = cutoff_hz;
    }
}

/// WT.3 — the neutral (fully open) listener-lowpass cutoff: passing
/// this (or anything above) to [`AudioOut::set_listener_lowpass`]
/// means "not submerged". Defined AS [`crate::OPEN_CUTOFF_HZ`] —
/// "open" means the same thing on the per-source and listener paths
/// by construction, not by a pin test.
pub const LISTENER_LOWPASS_OPEN_HZ: f32 = crate::OPEN_CUTOFF_HZ;

/// WT.3 — the canonical SUBMERGED listener-lowpass cutoff: the value
/// the demos (and any host without its own tuning) pass while the
/// eye is under water. One named default so every call site muffles
/// identically and a listening-pass retune is a one-line change.
/// Tuned dark enough to read as "under the surface" while speech-band
/// content stays intelligible.
pub const LISTENER_LOWPASS_SUBMERGED_HZ: f32 = 700.0;

/// How a pooled slot is currently used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotUse {
    Free,
    /// A one-shot: stealable once finished, and the OLDEST one is
    /// stolen when the pool is full (a new sound beats a stale tail).
    OneShot,
    /// A loop: never stolen; freed only by an explicit stop.
    Looping,
}

/// Backend-agnostic voice-slot policy for a fixed pool of spatial
/// tracks — pure and unit-tested here so every backend (the built-in
/// kira one, or a host's own [`AudioOut`]) inherits the same behaviour
/// (hazard 2: tracks are created up front and reused; a per-shot
/// allocation storm is the classic mistake). One-shots are stealable
/// (oldest first) when the pool is full, and of several free slots the one
/// stopped longest ago is used, so a sound can fade out. Loops hold their slot until
/// explicitly stopped.
#[derive(Debug)]
pub struct SourcePool {
    slots: Vec<Slot>,
    next_id: u64,
    clock: u64,
}

#[derive(Debug, Clone, Copy)]
struct Slot {
    used: SlotUse,
    id: SourceId,
    /// [`SourcePool::clock`] when the slot was last taken or stopped.
    changed: u64,
}

impl SourcePool {
    /// A pool of `capacity` voice slots (at least 1).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            slots: vec![
                Slot {
                    used: SlotUse::Free,
                    id: SourceId(0),
                    changed: 0,
                };
                capacity.max(1)
            ],
            next_id: 1,
            clock: 0,
        }
    }

    /// Allocate a slot for a new source. `finished` reports whether the
    /// backend says slot `i`'s current sound has stopped on its own
    /// (finished one-shots are reclaimed eagerly). Returns
    /// `(slot index, fresh id)`; `None` only when every slot holds a loop.
    #[must_use]
    pub fn allocate(
        &mut self,
        looping: bool,
        mut finished: impl FnMut(usize) -> bool,
    ) -> Option<(usize, SourceId)> {
        self.clock += 1;
        // Reclaim finished one-shots first.
        for i in 0..self.slots.len() {
            if self.slots[i].used == SlotUse::OneShot && finished(i) {
                self.slots[i].used = SlotUse::Free;
            }
        }
        let oldest = |used| {
            (0..self.slots.len())
                .filter(|&i| self.slots[i].used == used)
                .min_by_key(|&i| self.slots[i].changed)
        };
        let idx = oldest(SlotUse::Free).or_else(|| oldest(SlotUse::OneShot))?;
        let id = SourceId(self.next_id);
        self.next_id += 1;
        self.slots[idx] = Slot {
            used: if looping {
                SlotUse::Looping
            } else {
                SlotUse::OneShot
            },
            id,
            changed: self.clock,
        };
        Some((idx, id))
    }

    /// The slot currently owned by `id`, if it hasn't been stolen or
    /// stopped since.
    #[must_use]
    pub fn slot_of(&self, id: SourceId) -> Option<usize> {
        self.slots
            .iter()
            .position(|s| s.used != SlotUse::Free && s.id == id)
    }

    /// Free `id`'s slot (explicit stop). Stale ids are ignored.
    pub fn release(&mut self, id: SourceId) -> Option<usize> {
        let i = self.slot_of(id)?;
        self.clock += 1;
        self.slots[i].used = SlotUse::Free;
        self.slots[i].changed = self.clock;
        Some(i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_reuses_freed_and_finished_slots() {
        let mut p = SourcePool::new(2);
        let (i0, a) = p.allocate(false, |_| false).expect("slot 0");
        let (i1, _b) = p.allocate(false, |_| false).expect("slot 1");
        assert_ne!(i0, i1);
        // Full, nothing finished ⇒ steals the OLDEST one-shot (a).
        let (i2, c) = p.allocate(false, |_| false).expect("steal oldest");
        assert_eq!(i2, i0);
        assert_eq!(p.slot_of(a), None, "stolen id is stale");
        assert_eq!(p.slot_of(c), Some(i0));
        // Finished slots are reclaimed before stealing.
        let (i3, _d) = p.allocate(false, |i| i == i1).expect("reclaim finished");
        assert_eq!(i3, i1);
    }

    /// A stopped sound still fades out on its track, so other free slots go
    /// first.
    #[test]
    fn the_slot_stopped_last_is_reused_last() {
        let mut p = SourcePool::new(3);
        let ids: Vec<_> = (0..3)
            .map(|_| p.allocate(true, |_| false).unwrap())
            .collect();
        for i in [1, 0, 2] {
            p.release(ids[i].1);
        }
        let order: Vec<_> = (0..3)
            .map(|_| p.allocate(true, |_| false).unwrap().0)
            .collect();
        assert_eq!(order, [1, 0, 2]);
    }

    #[test]
    fn loops_are_never_stolen() {
        let mut p = SourcePool::new(2);
        let (_, l0) = p.allocate(true, |_| false).expect("loop 0");
        let (_, _l1) = p.allocate(true, |_| false).expect("loop 1");
        assert!(
            p.allocate(false, |_| false).is_none(),
            "a pool full of loops refuses one-shots"
        );
        // Explicit stop frees the slot for the next allocation.
        let freed = p.release(l0).expect("live loop releases");
        let (i, _) = p.allocate(false, |_| false).expect("freed slot");
        assert_eq!(i, freed);
        assert!(p.release(l0).is_none(), "double release is a no-op");
    }

    /// A device-free [`AudioOut`] mock over a real [`SourcePool`], to
    /// pin the trait contract the (untestable, device-bound) kira
    /// backend follows: register keys, play/stop through the pool, and
    /// ignore calls on stale ids.
    #[derive(Default)]
    struct MockOut {
        sounds: usize,
        pool: Option<SourcePool>,
        applied: Vec<SourceId>,
        stopped: Vec<SourceId>,
    }

    impl AudioOut for MockOut {
        fn register(&mut self, _sound: &SoundBuffer) -> SoundKey {
            let k = SoundKey(self.sounds);
            self.sounds += 1;
            k
        }
        fn set_listener(&mut self, _pos: glam::DVec3, _orientation: glam::DQuat) {}
        fn play(
            &mut self,
            _sound: SoundKey,
            _at: glam::DVec3,
            _initial: Option<&SourceAcoustics>,
        ) -> Option<SourceId> {
            let p = self.pool.get_or_insert_with(|| SourcePool::new(2));
            p.allocate(false, |_| false).map(|(_, id)| id)
        }
        fn play_loop(
            &mut self,
            _sound: SoundKey,
            _at: glam::DVec3,
            _initial: Option<&SourceAcoustics>,
        ) -> Option<SourceId> {
            let p = self.pool.get_or_insert_with(|| SourcePool::new(2));
            p.allocate(true, |_| false).map(|(_, id)| id)
        }
        fn stop(&mut self, id: SourceId) {
            if let Some(p) = self.pool.as_mut()
                && p.release(id).is_some()
            {
                self.stopped.push(id);
            }
        }
        fn set_source_position(&mut self, _id: SourceId, _pos: glam::DVec3) {}
        fn apply_source(&mut self, id: SourceId, _a: &SourceAcoustics) {
            // Contract: only act on a live id.
            if self.pool.as_ref().and_then(|p| p.slot_of(id)).is_some() {
                self.applied.push(id);
            }
        }
        fn apply_listener(&mut self, _a: &ListenerAcoustics) {}
    }

    #[test]
    fn audio_out_contract_via_mock() {
        use crate::{AcousticsConfig, SoundBuffer, SourceAcoustics};
        // AudioOut is object-safe (hosts store `Box<dyn AudioOut>`).
        let _obj: Box<dyn AudioOut> = Box::new(MockOut::default());

        let buf = SoundBuffer {
            sample_rate: 8,
            samples: vec![0.0; 8],
        };
        let mut out = MockOut::default();
        let k0 = out.register(&buf);
        let k1 = out.register(&buf);
        assert_ne!(k0, k1, "distinct sound keys");

        let a = out.play(k0, glam::DVec3::ZERO, None).expect("first voice");
        let b = out.play(k1, glam::DVec3::ZERO, None).expect("second voice");
        // Applying to live sources is honoured.
        let clear = SourceAcoustics::clear(&AcousticsConfig::default());
        out.apply_source(a, &clear);
        out.apply_source(b, &clear);
        // Stop `a`, then a stale apply on `a` must be ignored.
        out.stop(a);
        out.apply_source(a, &clear);

        assert_eq!(out.stopped, vec![a]);
        assert_eq!(out.applied, vec![a, b], "stale apply on `a` was dropped");
    }

    /// WT.3 — the listener-lowpass default is a REAL no-op: a backend
    /// that never implements it (the mock) inherits a method that
    /// leaves every bit of its state untouched — not merely "doesn't
    /// panic". ("Open == per-source open" needs no pin anymore:
    /// [`LISTENER_LOWPASS_OPEN_HZ`] is DEFINED as
    /// [`crate::OPEN_CUTOFF_HZ`], the same constant the config
    /// default uses.)
    #[test]
    fn listener_lowpass_default_is_a_no_op() {
        let mut out = MockOut::default();
        let s = out.register(&SoundBuffer {
            samples: vec![0.0],
            sample_rate: 44_100,
        });
        let id = out.play(s, glam::DVec3::ZERO, None).expect("voice");
        out.set_listener_lowpass(400.0);
        out.set_listener_lowpass(f32::NAN);
        out.set_listener_lowpass(super::LISTENER_LOWPASS_OPEN_HZ);
        // Nothing observable moved: no stops, no applies, the pool
        // still owns the voice, no extra sounds registered.
        assert!(out.stopped.is_empty());
        assert!(out.applied.is_empty());
        assert_eq!(out.sounds, 1);
        assert!(out.pool.as_ref().is_some_and(|p| p.slot_of(id).is_some()));
    }
}
