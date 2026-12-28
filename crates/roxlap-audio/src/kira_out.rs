//! AU.2 — the [`kira`] 0.12 playback backend for [`AudioOut`].
//!
//! Topology (entry doc decision 2): one shared [`SendTrack`] carrying a
//! [`Reverb`] whose feedback/damping/mix tween at runtime, and a fixed
//! **pool** of [`SpatialTrack`]s (hazard 2: allocate up front, reuse) —
//! each carrying its own lowpass [`Filter`] and a per-source send into
//! the reverb. The acoustics core hands us parameters; we apply them
//! with tweens (hazard 3: never raw jumps).
//!
//! Every `kira` type stays inside this module — the rest of the crate,
//! and every host, compiles without the feature (hazard 1: kira's API
//! churns).

#[cfg(not(target_arch = "wasm32"))]
use kira::backend::cpal::cpal::ErrorKind;
mod capture;
pub use capture::{MixBlock, MixCapture};
use std::sync::Arc;
use std::time::Duration;

use glam::{DQuat, DVec3};
use kira::{
    AudioManager, AudioManagerSettings, Decibels, Easing, Frame, Mix, Tween,
    effect::{
        filter::{FilterBuilder, FilterHandle, FilterMode},
        reverb::{ReverbBuilder, ReverbHandle},
    },
    sound::{
        EndPosition, PlaybackPosition, Region,
        static_sound::{StaticSoundData, StaticSoundHandle, StaticSoundSettings},
    },
    track::{
        SendTrackBuilder, SendTrackHandle, SendTrackId, SpatialTrackBuilder, SpatialTrackDistances,
        SpatialTrackHandle,
    },
};

use crate::backend::{AudioOut, SourceId, SourcePool};
use crate::synth::SoundBuffer;
use crate::{AcousticsConfig, ListenerAcoustics, SoundKey, SourceAcoustics};

#[cfg(not(test))]
use kira::DefaultBackend as Backend;
/// Unit tests render offline, without an audio device.
#[cfg(test)]
use tests::Offline as Backend;

/// Fast tween for per-frame parameters — per-source occlusion (gain,
/// cutoff, send) and the listener pose — short so a moving listener
/// tracks smoothly without zippering.
const FAST_TWEEN: Duration = Duration::from_millis(120);
/// Slow tween for the reverb *environment* (feedback, damping, send
/// level) — the room's character eases in over ~a second (the estimator
/// already smooths, this is the final anti-zipper).
const ENV_TWEEN: Duration = Duration::from_millis(1000);
/// Very short fade when a playing voice is stolen, so the cut doesn't
/// click.
const STEAL_TWEEN: Duration = Duration::from_millis(15);
/// How long a new sound waits. kira spreads even an instant parameter change
/// over one block (128 frames), so without the wait a muffled sound would
/// start at the level of the track's previous one.
const START_DELAY: Duration = Duration::from_millis(5);
/// Silent frames in front of each sound. Loops start behind them, so only a
/// sound that hasn't started has its playhead at zero.
const LEAD_IN: usize = 1;
/// Default spatial-track pool size ([`KiraAudio::new`]). Sources
/// beyond this steal the oldest finished/one-shot slot. Public so a
/// host opting into [`KiraAudio::with_options`] extras can keep the
/// default pool without restating a magic number.
pub const DEFAULT_POOL: usize = 24;
/// WT.3 — the listener-lowpass cutoff floor: keeps a legal (finite)
/// but absurd host value from pushing the master filter into the
/// subsonic.
const LISTENER_LOWPASS_FLOOR_HZ: f32 = 40.0;

fn tween(duration: Duration) -> Tween {
    Tween {
        duration,
        easing: Easing::Linear,
        ..Default::default()
    }
}

/// World position → kira's `mint` f32 vector. **Caveat:**
/// this truncates f64 world coords to f32 — at coordinates in the
/// thousands the spatialization position is accurate to ~centimetres,
/// which is inaudible; very large worlds (10^6+ units) would want a
/// listener-relative rebase first.
fn mint_pos(p: DVec3) -> mint::Vector3<f32> {
    p.as_vec3().into()
}

/// Whether every value is usable. A single NaN or infinity that reaches a
/// filter or the reverb would silence it for good.
fn finite<const N: usize>(values: [f32; N]) -> bool {
    values.iter().all(|v| v.is_finite())
}

fn usable(acoustics: &SourceAcoustics) -> bool {
    finite([
        acoustics.gain_db,
        acoustics.lowpass_cutoff_hz,
        acoustics.reverb_send_db,
    ])
}

/// Linear reverb-return amplitude (`0..=1`) → send-track volume. On an
/// aux send the reverb runs fully wet, so the room's wetness is the
/// send LEVEL, not a dry/wet blend: `0` ⇒ silent return (dry room),
/// louder ⇒ wetter.
fn mix_to_db(mix: f32) -> Decibels {
    if mix <= 1e-4 {
        Decibels::SILENCE
    } else {
        Decibels((20.0 * mix.log10()).max(Decibels::SILENCE.0))
    }
}

/// One pooled spatial track: its handle, its lowpass filter handle,
/// and the currently-playing sound (kept so loops can be stopped — the
/// spatial track itself has no `stop`).
struct PoolTrack {
    track: SpatialTrackHandle,
    filter: FilterHandle,
    sound: Option<StaticSoundHandle>,
}

impl PoolTrack {
    /// How to change a parameter: smoothly, but at once while the sound
    /// hasn't started. Fading there would begin at the level of the track's
    /// previous sound.
    fn tween(&self) -> Tween {
        let waiting = self.sound.as_ref().is_some_and(|s| s.position() == 0.0);
        tween(if waiting { Duration::ZERO } else { FAST_TWEEN })
    }

    /// Set the occlusion parameters. Non-finite ones are ignored.
    fn apply(&mut self, send: SendTrackId, acoustics: &SourceAcoustics, tween: Tween) {
        let &SourceAcoustics {
            gain_db,
            lowpass_cutoff_hz,
            reverb_send_db,
            ..
        } = acoustics;
        if !usable(acoustics) {
            return;
        }
        self.track.set_volume(Decibels(gain_db), tween);
        self.filter.set_cutoff(f64::from(lowpass_cutoff_hz), tween);
        // kira feeds the send after the track's volume, so take that gain
        // back out.
        let _ = self
            .track
            .set_send(send, Decibels(reverb_send_db - gain_db), tween);
    }
}

/// A [`kira`] 0.12 playback backend. Construct with [`KiraAudio::new`]
/// (opens the default output device) and drive it through [`AudioOut`].
pub struct KiraAudio {
    // Ownership anchor: dropping the manager tears down the audio
    // thread. Native hosts can also poll it for output errors.
    #[cfg_attr(target_arch = "wasm32", allow(dead_code))]
    manager: AudioManager<Backend>,
    capture: capture::Control,
    /// The reverb aux send — its VOLUME is the room wetness (the reverb
    /// itself runs fully wet on the bus). Driven by `apply_listener`.
    send: SendTrackHandle,
    listener: kira::listener::ListenerHandle,
    send_id: SendTrackId,
    reverb: ReverbHandle,
    /// WT.3 — the listener lowpass on the MAIN track: dulls the whole
    /// mix (every voice AND the reverb tail — both route through the
    /// master) when the listener submerges. OPT-IN
    /// ([`Self::with_options`]) — a biquad on the master is not an
    /// identity even "fully open" (attenuation + phase shift near the
    /// cutoff, DSP work per sample), so waterless hosts must not pay
    /// for it; `None` makes [`AudioOut::set_listener_lowpass`] a
    /// no-op (the trait's documented fallback).
    listener_filter: Option<FilterHandle>,
    /// WT.3 — the last cutoff actually sent to the filter. Guards the
    /// per-frame drive pattern: re-sending an unchanged target every
    /// frame would RESTART the 120 ms tween each time (kira's
    /// `Parameter::set` semantics), stretching the dunk into an
    /// asymptotic ~3× smear — exactly the lag the per-frame method
    /// exists to avoid.
    listener_cutoff: f32,
    tracks: Vec<PoolTrack>,
    pool: SourcePool,
    sounds: Vec<StaticSoundData>,
}

// A biquad fed silence can spend the rest of the session processing
// subnormal feedback. Keep its state normal without changing the thread's
// floating point mode. Remove the inaudible seed after the final mix.
enum FilterGuard {
    Seed,
    Silence,
}

impl kira::effect::EffectBuilder for FilterGuard {
    type Handle = ();
    fn build(self) -> (Box<dyn kira::effect::Effect>, ()) {
        (Box::new(self), ())
    }
}

impl kira::effect::Effect for FilterGuard {
    fn process(&mut self, frames: &mut [Frame], _: f64, _: &kira::info::Info) {
        match self {
            Self::Seed => {
                // Balanced pairs have no DC component, even in odd-sized blocks.
                let bias = Frame::new(1e-19, 1e-19);
                for pair in frames.as_chunks_mut::<2>().0 {
                    pair[0] += bias;
                    pair[1] -= bias;
                }
            }
            Self::Silence => {
                for frame in frames {
                    if frame.left.abs().max(frame.right.abs()) < 1e-14 {
                        *frame = Frame::ZERO;
                    }
                }
            }
        }
    }
}

impl KiraAudio {
    /// Open the default audio device and build the reverb send + the
    /// spatial-track pool (24 voices; [`with_capacity`](Self::with_capacity)
    /// for another size).
    ///
    /// # Errors
    /// Propagates the backend error if the device or any mixer resource
    /// can't be created.
    pub fn new() -> Result<Self, Box<dyn std::error::Error>> {
        Self::with_capacity(DEFAULT_POOL)
    }

    /// [`KiraAudio::new`] with an explicit voice-pool size.
    ///
    /// # Errors
    /// As [`KiraAudio::new`].
    pub fn with_capacity(pool: usize) -> Result<Self, Box<dyn std::error::Error>> {
        Self::with_options(pool, false)
    }

    /// [`KiraAudio::with_capacity`] plus the WT.3 **listener lowpass**
    /// opt-in. With `listener_lowpass = true` one filter is built into
    /// the MAIN track (it can only be added at construction in kira),
    /// so [`AudioOut::set_listener_lowpass`] dulls everything
    /// downstream — the spatial voice pool AND the reverb send both
    /// mix into the master. Opt-in because a master biquad is not an
    /// identity even fully open (attenuation + phase shift near the
    /// cutoff, per-sample DSP): hosts without water keep the exact
    /// pre-WT.3 master path and inherit the trait's no-op.
    ///
    /// # Errors
    /// As [`KiraAudio::new`].
    pub fn with_options(
        pool: usize,
        listener_lowpass: bool,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        Self::open(pool, listener_lowpass, AudioManagerSettings::default())
    }

    /// Open the default spatial pool with a preferred device period in frames.
    /// Hosts with a large audio quantum can outlast the default two-period
    /// ALSA queue. Keep the system's device, channel count and sample rate.
    /// Fall back to the device defaults if the requested period is rejected.
    ///
    /// # Errors
    /// As [`KiraAudio::new`].
    #[cfg(not(test))]
    pub fn with_output_buffer(frames: u32) -> Result<Self, Box<dyn std::error::Error>> {
        use kira::backend::cpal::cpal::{
            self,
            traits::{DeviceTrait, HostTrait},
        };
        let mut settings = AudioManagerSettings::<Backend>::default();
        if let Some(device) = cpal::default_host().default_output_device()
            && let Ok(default) = device.default_output_config()
        {
            let mut config = default.config();
            config.buffer_size = cpal::BufferSize::Fixed(frames);
            settings.backend_settings.config = Some(config);
            if let Ok(audio) = Self::open(DEFAULT_POOL, false, settings) {
                return Ok(audio);
            }
        }
        Self::new()
    }

    fn open(
        pool: usize,
        listener_lowpass: bool,
        mut settings: AudioManagerSettings<Backend>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let listener_filter = listener_lowpass.then(|| {
            settings.main_track_builder.add_effect(
                FilterBuilder::new()
                    .mode(FilterMode::LowPass)
                    .cutoff(f64::from(crate::LISTENER_LOWPASS_OPEN_HZ)),
            )
        });
        settings.main_track_builder.add_effect(FilterGuard::Silence);
        let capture = settings.main_track_builder.add_effect(capture::Tap);
        let mut manager = AudioManager::<Backend>::new(settings)?;
        let listener = manager.add_listener(
            mint_pos(DVec3::ZERO),
            mint::Quaternion::from([0.0, 0.0, 0.0, 1.0]),
        )?;

        // One shared reverb on an aux send. The reverb runs FULLY WET
        // (`Mix(1.0)`) because it's a parallel send bus — any dry
        // component here would re-add a copy of each source's dry
        // signal to the master (louder + comb-filtered, the classic
        // aux-bus mistake). Room wetness is the send-track VOLUME
        // instead, which starts silent (dry) and rises in enclosed
        // spaces via `apply_listener`.
        let mut send_builder = SendTrackBuilder::new().volume(Decibels::SILENCE);
        let reverb = send_builder.add_effect(
            ReverbBuilder::new()
                .feedback(0.6)
                .damping(0.4)
                .mix(Mix(1.0)),
        );
        let send = manager.add_send_track(send_builder)?;
        let send_id = send.id();

        // Spatial attenuation range: intentionally INSIDE the occlusion
        // budget (`AcousticsConfig::max_distance`, default 128) — a
        // source is fully distance-attenuated by 96 before occlusion
        // stops marching at 128.
        let distances = SpatialTrackDistances {
            min_distance: 1.0,
            max_distance: 96.0,
        };

        let mut tracks = Vec::with_capacity(pool.max(1));
        for _ in 0..pool.max(1) {
            let mut builder = SpatialTrackBuilder::new()
                .distances(distances)
                .with_send(send_id, Decibels(0.0));
            builder.add_effect(FilterGuard::Seed);
            let filter = builder.add_effect(
                FilterBuilder::new()
                    .mode(FilterMode::LowPass)
                    .cutoff(f64::from(crate::OPEN_CUTOFF_HZ)),
            );
            let track = manager.add_spatial_sub_track(&listener, mint_pos(DVec3::ZERO), builder)?;
            tracks.push(PoolTrack {
                track,
                filter,
                sound: None,
            });
        }

        let pool_len = tracks.len();
        Ok(Self {
            manager,
            capture,
            send,
            listener,
            send_id,
            reverb,
            listener_filter,
            listener_cutoff: crate::LISTENER_LOWPASS_OPEN_HZ,
            tracks,
            pool: SourcePool::new(pool_len),
            sounds: Vec::new(),
        })
    }

    /// Record the spatial stereo mix, including the reverb return, starting
    /// with the next audio callback. A new capture replaces the previous
    /// reader. Returns None if an earlier request is still in flight.
    pub fn capture_mix(&mut self) -> Option<MixCapture> {
        self.capture.capture()
    }

    /// Drain recoverable notifications and return the first output failure
    /// that warrants reopening the device. Native hosts can poll once per
    /// frame. Playback on a different device needs newly registered sounds.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn take_output_error(&mut self) -> Option<String> {
        std::iter::from_fn(|| self.manager.backend_mut().pop_error())
            .find(|error| needs_reopen(error.kind()))
            .map(|error| error.to_string())
    }

    /// Convert a mono [`SoundBuffer`] to kira's stereo-frame static
    /// data (mono duped to both channels). Looping is applied per play
    /// in [`start`](Self::start), not baked here.
    fn to_static(sound: &SoundBuffer) -> StaticSoundData {
        let lead_in = std::iter::repeat_n(Frame::ZERO, LEAD_IN);
        let samples = sound.samples.iter().map(|&s| Frame::new(s, s));
        let frames: Arc<[Frame]> = lead_in.chain(samples).collect();
        StaticSoundData {
            sample_rate: sound.sample_rate,
            frames,
            settings: StaticSoundSettings::default(),
            slice: None,
        }
    }

    /// Shared body of `play` / `play_loop`: allocate a pool slot, point
    /// its track at `at`, set its occlusion params **instantly** (from
    /// `initial`, else fully clear), and start the sound. Setting at
    /// `tween(Duration::ZERO)` before `play` is the fix for one-shots whose envelope
    /// outruns a 120 ms occlusion ramp — the voice is already muffled
    /// when it sounds.
    fn start(
        &mut self,
        sound: SoundKey,
        at: DVec3,
        looping: bool,
        initial: Option<&SourceAcoustics>,
    ) -> Option<SourceId> {
        let clear = SourceAcoustics::clear(&AcousticsConfig::default());
        let acoustics = initial.unwrap_or(&clear);
        if !(at.as_vec3().is_finite() && usable(acoustics)) {
            return None;
        }
        let data = self.sounds.get(sound.0)?.start_time(START_DELAY);
        // kira would hang on an empty loop.
        if looping && data.frames.len() == LEAD_IN {
            return None;
        }
        let tracks = &self.tracks;
        let (idx, id) = self.pool.allocate(looping, |i| {
            // A one-shot slot is finished when its track has no sounds.
            tracks[i].track.num_sounds() == 0
        })?;
        let data = if looping {
            data.loop_region(Region {
                start: PlaybackPosition::Samples(LEAD_IN),
                end: EndPosition::EndOfAudio,
            })
        } else {
            data
        };
        let slot = &mut self.tracks[idx];
        // If this slot was STOLEN from a still-playing voice, silence
        // the old sound first — dropping a `StaticSoundHandle` does NOT
        // stop it in kira, so "steal" must actually cut (a quick fade
        // to avoid a click). A finished/reused voice's handle is a
        // harmless no-op.
        if let Some(mut old) = slot.sound.take() {
            old.stop(tween(STEAL_TWEEN));
        }
        slot.track.set_position(mint_pos(at), tween(Duration::ZERO));
        // Instant initial occlusion (or clear) — no ramp on a fresh voice.
        slot.apply(self.send_id, acoustics, tween(Duration::ZERO));
        slot.sound = slot.track.play(data).ok();
        if slot.sound.is_none() {
            self.pool.release(id);
            return None;
        }
        Some(id)
    }
}

impl AudioOut for KiraAudio {
    fn register(&mut self, sound: &SoundBuffer) -> SoundKey {
        self.sounds.push(Self::to_static(sound));
        SoundKey(self.sounds.len() - 1)
    }

    fn set_listener(&mut self, pos: DVec3, orientation: DQuat) {
        let q = orientation.as_quat();
        if !(pos.as_vec3().is_finite() && q.is_finite()) {
            return;
        }
        self.listener.set_position(mint_pos(pos), tween(FAST_TWEEN));
        self.listener.set_orientation(
            mint::Quaternion::from([q.x, q.y, q.z, q.w]),
            tween(FAST_TWEEN),
        );
    }

    fn play(
        &mut self,
        sound: SoundKey,
        at: DVec3,
        initial: Option<&SourceAcoustics>,
    ) -> Option<SourceId> {
        self.start(sound, at, false, initial)
    }

    fn play_loop(
        &mut self,
        sound: SoundKey,
        at: DVec3,
        initial: Option<&SourceAcoustics>,
    ) -> Option<SourceId> {
        self.start(sound, at, true, initial)
    }

    fn stop(&mut self, id: SourceId) {
        if let Some(idx) = self.pool.release(id) {
            if let Some(sound) = self.tracks[idx].sound.as_mut() {
                sound.stop(tween(FAST_TWEEN));
            }
            self.tracks[idx].sound = None;
        }
    }

    fn set_source_position(&mut self, id: SourceId, pos: DVec3) {
        if !pos.as_vec3().is_finite() {
            return;
        }
        if let Some(idx) = self.pool.slot_of(id) {
            let slot = &mut self.tracks[idx];
            let tween = slot.tween();
            slot.track.set_position(mint_pos(pos), tween);
        }
    }

    fn apply_source(&mut self, id: SourceId, acoustics: &SourceAcoustics) {
        if let Some(idx) = self.pool.slot_of(id) {
            let slot = &mut self.tracks[idx];
            let tween = slot.tween();
            slot.apply(self.send_id, acoustics, tween);
        }
    }

    fn set_source_pitch(&mut self, id: SourceId, factor: f32) {
        if !factor.is_finite() {
            return;
        }
        let Some(idx) = self.pool.slot_of(id) else {
            return;
        };
        // AU2.2 — Doppler: the playback rate IS the pitch factor; the
        // fast tween keeps a flyby from zippering.
        let slot = &mut self.tracks[idx];
        let tween = slot.tween();
        if let Some(sound) = slot.sound.as_mut() {
            sound.set_playback_rate(f64::from(factor), tween);
        }
    }

    fn set_listener_lowpass(&mut self, cutoff_hz: f32) {
        // `clamp` keeps NaN. Hold the current muffle instead.
        if !cutoff_hz.is_finite() {
            return;
        }
        let Some(filter) = self.listener_filter.as_mut() else {
            return; // built without the master filter — the trait no-op
        };
        let cutoff = cutoff_hz.clamp(LISTENER_LOWPASS_FLOOR_HZ, crate::LISTENER_LOWPASS_OPEN_HZ);
        // Per-frame drive dedup: re-sending an unchanged target
        // RESTARTS the 120 ms tween every frame (~14% of the remaining
        // gap per frame at 60 fps ⇒ the dunk smears to ~3×). Only a
        // CHANGED target starts a tween. Exact f32 compare on purpose:
        // both sides went through the same clamp.
        if cutoff == self.listener_cutoff {
            return;
        }
        self.listener_cutoff = cutoff;
        // The FAST tween on purpose: a head-dip is an event, and a
        // slow ramp smears it.
        filter.set_cutoff(f64::from(cutoff), tween(FAST_TWEEN));
    }

    fn apply_listener(&mut self, acoustics: &ListenerAcoustics) {
        let &ListenerAcoustics {
            reverb_feedback,
            reverb_damping,
            reverb_mix,
            ..
        } = acoustics;
        if !finite([reverb_feedback, reverb_damping, reverb_mix]) {
            return;
        }
        let t = tween(ENV_TWEEN);
        // Reverb CHARACTER (decay/damping) tweens on the effect; room
        // WETNESS is the aux-send level (the reverb itself stays fully
        // wet — see `KiraAudio::with_capacity`).
        self.reverb.set_feedback(f64::from(reverb_feedback), t);
        self.reverb.set_damping(f64::from(reverb_damping), t);
        self.send.set_volume(mix_to_db(reverb_mix), t);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn needs_reopen(kind: ErrorKind) -> bool {
    !matches!(
        kind,
        ErrorKind::Xrun | ErrorKind::DeviceChanged | ErrorKind::RealtimeDenied
    )
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use kira::backend::Renderer;

    use super::*;

    const RATE: u32 = 48_000;

    /// A kira backend that renders on request.
    pub struct Offline(Option<Renderer>);

    impl kira::backend::Backend for Offline {
        type Settings = ();
        type Error = Infallible;

        fn setup((): (), _: usize) -> Result<(Self, u32), Infallible> {
            Ok((Self(None), RATE))
        }

        fn start(&mut self, renderer: Renderer) -> Result<(), Infallible> {
            self.0 = Some(renderer);
            Ok(())
        }
    }

    impl Offline {
        #[cfg(not(target_arch = "wasm32"))]
        #[allow(clippy::unused_self)]
        pub fn pop_error(&mut self) -> Option<kira::backend::cpal::cpal::Error> {
            None
        }
    }

    /// The next `ms` milliseconds of stereo output.
    fn render(audio: &mut KiraAudio, ms: usize) -> Vec<f32> {
        let renderer = audio.manager.backend_mut().0.as_mut().expect("started");
        let mut out = vec![0.0; RATE as usize / 1000 * ms * 2];
        for block in out.chunks_mut(256) {
            renderer.on_start_processing();
            renderer.process(block, 2);
        }
        out
    }

    #[test]
    fn capture_matches_the_stereo_master_and_restarts_at_zero() {
        let mut audio = KiraAudio::new().unwrap();
        let k = audio.register(&crate::synth::bell(RATE));
        audio.play(k, DVec3::X, None).unwrap();
        render(&mut audio, 30);
        for _ in 0..2 {
            let mut mix = audio.capture_mix().unwrap();
            let played = render(&mut audio, 125);
            let mut got = Vec::new();
            while let Some(block) = mix.pop() {
                assert_eq!(block.sample_rate(), RATE);
                assert_eq!(block.position(), got.len() as u64 / 2);
                got.extend_from_slice(block.stereo().as_flattened());
            }
            assert!(rms(&played) > 0.001);
            assert_eq!(played, got);
            drop(mix);
            render(&mut audio, 20);
        }
    }

    #[test]
    fn capture_can_replace_a_live_reader_and_rejects_pending_requests() {
        let mut audio = KiraAudio::new().unwrap();
        let mut first = audio.capture_mix().unwrap();
        assert!(audio.capture_mix().is_none());
        render(&mut audio, 10);
        assert!(first.pop().is_some());
        while first.pop().is_some() {}
        let mut next = audio.capture_mix().unwrap();
        render(&mut audio, 10);
        assert_eq!(next.pop().unwrap().position(), 0);
        assert!(first.pop().is_none());
    }

    #[test]
    fn capture_overrun_preserves_the_next_block_timestamp() {
        let mut audio = KiraAudio::new().unwrap();
        let mut mix = audio.capture_mix().unwrap();
        render(&mut audio, 2300);
        let mut buffered = 0;
        while let Some(block) = mix.pop() {
            buffered += block.stereo().len();
        }
        let elapsed = RATE as usize * 23 / 10;
        assert!(buffered > 0 && buffered < elapsed);
        render(&mut audio, 10);
        assert_eq!(mix.pop().unwrap().position(), elapsed as u64);
    }

    fn rms(samples: &[f32]) -> f32 {
        (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
    }

    #[test]
    fn idle_filters_return_to_digital_silence_after_a_burst() {
        let mut audio = KiraAudio::new().unwrap();
        let k = audio.register(&SoundBuffer {
            samples: vec![0.4; 2400],
            sample_rate: RATE,
        });
        for _ in 0..DEFAULT_POOL {
            audio.play(k, DVec3::X, None).unwrap();
        }
        assert!(rms(&render(&mut audio, 100)) > 0.1);
        assert!(render(&mut audio, 50).iter().all(|&x| x == 0.0));
    }

    fn clear() -> SourceAcoustics {
        SourceAcoustics::clear(&AcousticsConfig::default())
    }

    const ROOM: ListenerAcoustics = ListenerAcoustics {
        mean_free_path: 20.0,
        openness: 0.0,
        reverb_feedback: 0.8,
        reverb_damping: 0.2,
        reverb_mix: 0.5,
    };

    /// The reverb left over after a click has stopped.
    fn reverb_tail(acoustics: &SourceAcoustics) -> f32 {
        let mut audio = KiraAudio::with_capacity(1).unwrap();
        audio.apply_listener(&ROOM);
        render(&mut audio, 1100);
        let click = audio.register(&SoundBuffer {
            sample_rate: RATE,
            samples: vec![0.5; 480],
        });
        audio.play(click, DVec3::X, Some(acoustics)).unwrap();
        rms(&render(&mut audio, 300)[200 * 2 * 48..])
    }

    /// kira feeds the reverb after the track's volume, so the occlusion gain
    /// must not count twice.
    #[test]
    fn the_reverb_send_has_its_own_level() {
        let muffled = SourceAcoustics {
            gain_db: -24.0,
            reverb_send_db: -12.0,
            ..clear()
        };
        let db = 20.0 * (reverb_tail(&muffled) / reverb_tail(&clear())).log10();
        assert!((db + 12.0).abs() < 0.1, "{db} dB");
    }

    /// A muffled sound must not start at the level of the one before it.
    #[test]
    fn a_new_sound_starts_at_its_own_level() {
        let muffled = SourceAcoustics {
            gain_db: -40.0,
            ..clear()
        };
        let mut audio = KiraAudio::with_capacity(1).unwrap();
        let click = audio.register(&SoundBuffer {
            sample_rate: RATE,
            samples: vec![0.5; 480],
        });
        let mut peak = |acoustics: &SourceAcoustics| {
            audio.play(click, DVec3::X, Some(acoustics)).unwrap();
            render(&mut audio, 100).into_iter().fold(0.0, f32::max)
        };
        let loud = peak(&clear());
        assert!(loud > 0.1);
        assert!(peak(&muffled) < loud * 0.02);
    }

    /// A host may update a voice in the frame that starts it.
    #[test]
    fn updates_before_the_first_block_are_instant() {
        let muffled = SourceAcoustics {
            gain_db: -40.0,
            ..clear()
        };
        type Start = fn(&mut KiraAudio, SoundKey, &SourceAcoustics) -> Option<SourceId>;
        let starts: [Start; 2] = [
            |audio, sound, acoustics| audio.play(sound, DVec3::X, Some(acoustics)),
            |audio, sound, acoustics| audio.play_loop(sound, DVec3::X, Some(acoustics)),
        ];
        for start in starts {
            let peak = |initial: &SourceAcoustics, update: fn(&mut KiraAudio, SourceId)| {
                let mut audio = KiraAudio::with_capacity(1).unwrap();
                let click = audio.register(&SoundBuffer {
                    sample_rate: RATE,
                    samples: vec![0.5; 480],
                });
                let id = start(&mut audio, click, initial).unwrap();
                update(&mut audio, id);
                render(&mut audio, 100).into_iter().fold(0.0, f32::max)
            };
            let quiet = peak(&muffled, |_, _| {});
            let again = peak(&muffled, |audio, id| {
                let muffled = SourceAcoustics {
                    gain_db: -40.0,
                    ..clear()
                };
                audio.apply_source(id, &muffled);
            });
            assert!((again / quiet - 1.0).abs() < 0.01, "{again} {quiet}");
            // Too far away to be heard.
            let far = peak(&clear(), |audio, id| {
                audio.set_source_position(id, DVec3::X * 200.0);
            });
            assert_eq!(far, 0.0);
        }
    }

    /// Later updates still fade, or they would crackle.
    #[test]
    fn updates_of_a_playing_sound_fade() {
        let mut audio = KiraAudio::with_capacity(1).unwrap();
        let hum = audio.register(&crate::synth::hum(RATE));
        let id = audio.play_loop(hum, DVec3::X, None).unwrap();
        render(&mut audio, 100);
        let silent = SourceAcoustics {
            gain_db: -60.0,
            ..clear()
        };
        audio.apply_source(id, &silent);
        render(&mut audio, 10);
        assert!(rms(&render(&mut audio, 30)) > 0.01);
        render(&mut audio, 100);
        assert!(rms(&render(&mut audio, 40)) < 0.001);
    }

    /// Wherever the loop is, also right where it wraps.
    #[test]
    fn updates_of_a_short_loop_fade() {
        let silent = SourceAcoustics {
            gain_db: -60.0,
            ..clear()
        };
        for samples in [1, 48, 479, 480] {
            for start in 8..40 {
                let mut audio = KiraAudio::with_capacity(1).unwrap();
                let tick = audio.register(&SoundBuffer {
                    sample_rate: RATE,
                    samples: vec![0.5; samples],
                });
                let id = audio.play_loop(tick, DVec3::X, None).unwrap();
                for _ in 0..start {
                    render(&mut audio, 1);
                }
                audio.apply_source(id, &silent);
                // Even an instant change takes a block to arrive.
                render(&mut audio, 10);
                let level = rms(&render(&mut audio, 30));
                assert!(level > 0.01, "{samples} samples, {start} ms: {level}");
            }
        }
    }

    /// The silent lead-in is not part of the loop.
    #[test]
    fn a_constant_loop_has_no_gaps() {
        let mut audio = KiraAudio::with_capacity(1).unwrap();
        let tick = audio.register(&SoundBuffer {
            sample_rate: RATE,
            samples: vec![0.5; 100],
        });
        audio.play_loop(tick, DVec3::X, None).unwrap();
        render(&mut audio, 100);
        let out = render(&mut audio, 100);
        // The sound comes from the side, so the channels differ.
        for frame in out.as_chunks::<2>().0 {
            assert!((frame[0] - out[0]).abs() < 1e-3 && (frame[1] - out[1]).abs() < 1e-3);
        }
        assert!(rms(&out) > 0.1);
    }

    #[test]
    fn an_empty_sound_doesn_t_loop() {
        let mut audio = KiraAudio::with_capacity(1).unwrap();
        let nothing = audio.register(&SoundBuffer {
            sample_rate: RATE,
            samples: Vec::new(),
        });
        assert_eq!(audio.play_loop(nothing, DVec3::X, None), None);
        audio.play(nothing, DVec3::X, None).unwrap();
        render(&mut audio, 50);
    }

    #[test]
    fn a_sound_with_invalid_settings_doesn_t_play() {
        let mut audio = KiraAudio::with_capacity(1).unwrap();
        let hum = audio.register(&crate::synth::hum(RATE));
        let id = audio.play(hum, DVec3::X, None).unwrap();
        for invalid in [f32::NAN, f32::INFINITY] {
            let acoustics = SourceAcoustics {
                lowpass_cutoff_hz: invalid,
                ..clear()
            };
            assert_eq!(audio.play(hum, DVec3::X, Some(&acoustics)), None);
            assert_eq!(audio.play_loop(hum, DVec3::X, Some(&acoustics)), None);
        }
        assert!(audio.pool.slot_of(id).is_some(), "the voice is not taken");
    }

    #[test]
    fn loops_play_until_stopped() {
        let mut audio = KiraAudio::with_capacity(1).unwrap();
        let hum = audio.register(&crate::synth::hum(RATE));
        // Past the end of the one-second buffer.
        let id = audio.play_loop(hum, DVec3::X, None).unwrap();
        render(&mut audio, 1100);
        assert!(rms(&render(&mut audio, 300)) > 0.01);
        audio.stop(id);
        render(&mut audio, 150);
        assert_eq!(rms(&render(&mut audio, 50)), 0.0);
        audio.play(hum, DVec3::X, None).unwrap();
        render(&mut audio, 1100);
        assert_eq!(rms(&render(&mut audio, 50)), 0.0, "one-shots end");
    }

    #[test]
    fn pitch_scales_the_playback_rate() {
        let mut audio = KiraAudio::with_capacity(1).unwrap();
        let hum = audio.register(&crate::synth::hum(RATE));
        let id = audio.play_loop(hum, DVec3::X, None).unwrap();
        audio.set_source_pitch(id, 2.0);
        render(&mut audio, 200);
        let left: Vec<f32> = render(&mut audio, 100).into_iter().step_by(2).collect();
        let rises = left
            .windows(2)
            .filter(|w| w[0] <= 0.0 && w[1] > 0.0)
            .count();
        // 220 and 223 Hz, an octave up, for a tenth of a second.
        assert!((43..=46).contains(&rises), "{rises}");
    }

    /// Setting the same target every frame must not restart the tween.
    #[test]
    fn the_listener_lowpass_settles_while_driven_every_frame() {
        let mut audio = KiraAudio::with_options(1, true).unwrap();
        let hum = audio.register(&crate::synth::hum(RATE));
        audio.play_loop(hum, DVec3::X, None).unwrap();
        render(&mut audio, 50);
        let mut target = || {
            for _ in 0..13 {
                audio.set_listener_lowpass(40.0);
                render(&mut audio, 10);
            }
            rms(&render(&mut audio, 1000))
        };
        let (dunked, settled) = (target(), target());
        assert!((dunked / settled - 1.0).abs() < 0.05, "{dunked} {settled}");
    }

    #[test]
    fn half_the_reverb_mix_is_six_decibels_less() {
        assert!((mix_to_db(0.5).0 + 6.02).abs() < 0.01);
        assert_eq!(mix_to_db(0.0), Decibels::SILENCE);
    }

    #[test]
    fn a_loop_that_fails_to_start_frees_its_voice() {
        let mut audio = KiraAudio::with_capacity(1).unwrap();
        let hum = audio.register(&crate::synth::hum(RATE));
        // Nothing renders, so the stolen sounds pile up to kira's limit.
        while audio.play(hum, DVec3::X, None).is_some() {}
        assert_eq!(audio.play_loop(hum, DVec3::X, None), None);
        render(&mut audio, 100);
        assert!(audio.play(hum, DVec3::X, None).is_some());
    }

    /// One NaN inside a filter or the reverb would silence it for good.
    #[test]
    fn non_finite_parameters_are_ignored() {
        type Case = (&'static str, fn(&mut KiraAudio, SourceId, SoundKey));
        const NAN_SOURCE: SourceAcoustics = SourceAcoustics {
            transmission: f32::NAN,
            gain_db: f32::NAN,
            lowpass_cutoff_hz: f32::NAN,
            reverb_send_db: f32::NAN,
        };
        let cases: [Case; 7] = [
            ("source", |a, id, _| a.apply_source(id, &NAN_SOURCE)),
            ("initial", |a, _, hum| {
                a.play(hum, DVec3::X, Some(&NAN_SOURCE));
            }),
            ("play position", |a, _, hum| {
                a.play(hum, DVec3::NAN, None);
            }),
            ("position", |a, id, _| {
                a.set_source_position(id, DVec3::INFINITY);
            }),
            ("pitch", |a, id, _| a.set_source_pitch(id, f32::NAN)),
            ("listener", |a, _, _| a.set_listener(DVec3::NAN, DQuat::NAN)),
            ("room", |a, _, _| {
                a.apply_listener(&ListenerAcoustics {
                    reverb_feedback: f32::NAN,
                    reverb_mix: f32::NAN,
                    ..ROOM
                });
            }),
        ];
        for (name, poison) in cases {
            let mut audio = KiraAudio::with_options(2, true).unwrap();
            audio.apply_listener(&ROOM);
            let hum = audio.register(&crate::synth::hum(RATE));
            let id = audio.play_loop(hum, DVec3::X, None).unwrap();
            render(&mut audio, 50);
            poison(&mut audio, id, hum);
            audio.set_listener_lowpass(f32::NAN);
            render(&mut audio, 200);
            // Valid values again: the sound must be there.
            audio.apply_source(id, &clear());
            audio.apply_listener(&ROOM);
            audio.set_source_position(id, DVec3::X);
            audio.set_source_pitch(id, 1.0);
            audio.set_listener(DVec3::ZERO, DQuat::IDENTITY);
            render(&mut audio, 200);
            let level = rms(&render(&mut audio, 200));
            assert!(level > 0.01, "{name}: level {level}");
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn keep_a_live_stream_after_an_underrun_or_automatic_reroute() {
        for kind in [
            ErrorKind::Xrun,
            ErrorKind::DeviceChanged,
            ErrorKind::RealtimeDenied,
        ] {
            assert!(!needs_reopen(kind));
        }
        for kind in [
            ErrorKind::BackendError,
            ErrorKind::DeviceNotAvailable,
            ErrorKind::StreamInvalidated,
        ] {
            assert!(needs_reopen(kind));
        }
    }
}
