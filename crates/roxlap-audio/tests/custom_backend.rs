//! A playback backend written outside the crate, as a host would.

use glam::{DQuat, DVec3};
use roxlap_audio::{
    AcousticsConfig, AudioOut, LISTENER_LOWPASS_OPEN_HZ, ListenerAcoustics, SoundBuffer, SoundKey,
    SourceAcoustics, SourceId, SourcePool,
};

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
    fn set_listener(&mut self, _pos: DVec3, _orientation: DQuat) {}
    fn play(
        &mut self,
        _sound: SoundKey,
        _at: DVec3,
        _initial: Option<&SourceAcoustics>,
    ) -> Option<SourceId> {
        let p = self.pool.get_or_insert_with(|| SourcePool::new(2));
        p.allocate(false, |_| false).map(|(_, id)| id)
    }
    fn play_loop(
        &mut self,
        _sound: SoundKey,
        _at: DVec3,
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
    fn set_source_position(&mut self, _id: SourceId, _pos: DVec3) {}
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

    let a = out.play(k0, DVec3::ZERO, None).expect("first voice");
    let b = out.play(k1, DVec3::ZERO, None).expect("second voice");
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
    let id = out.play(s, DVec3::ZERO, None).expect("voice");
    out.set_listener_lowpass(400.0);
    out.set_listener_lowpass(f32::NAN);
    out.set_listener_lowpass(LISTENER_LOWPASS_OPEN_HZ);
    // Nothing observable moved: no stops, no applies, the pool
    // still owns the voice, no extra sounds registered.
    assert!(out.stopped.is_empty());
    assert!(out.applied.is_empty());
    assert_eq!(out.sounds, 1);
    assert!(out.pool.as_ref().is_some_and(|p| p.slot_of(id).is_some()));
}
