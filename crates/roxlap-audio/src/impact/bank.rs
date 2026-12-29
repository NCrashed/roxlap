use super::{Cue, Effect, Pair, Size};
use crate::{
    SoundBuffer,
    synth::{contact, masonry},
};
use glam::DVec3;
use std::time::Duration;

impl Effect {
    fn voice(self) -> Self {
        match self {
            Self::Strike(pair) => Self::Contact(pair, Size::Block),
            other => other,
        }
    }

    /// Number of distinct pre-rendered variations.
    #[must_use]
    pub fn takes(self) -> usize {
        match self {
            Self::Projectile => 7,
            Self::Collapse => 5,
            Self::Contact(..) | Self::Strike(_) => 4,
        }
    }

    /// Synthesize a mono 48 kHz variation. The index wraps. Call during
    /// loading or on a worker, outside the audio callback.
    #[must_use]
    pub fn clip(self, variant: usize) -> SoundBuffer {
        let variant = variant % self.takes();
        let seed = variant as u32 + 1;
        match self {
            Self::Contact(pair, Size::Chip) => contact::spatial(pair, 0.55, seed),
            Self::Contact(pair, Size::Block) | Self::Strike(pair) => {
                contact::spatial(pair, 1., seed)
            }
            Self::Projectile => masonry::projectile(variant),
            Self::Collapse => masonry::collapse(variant),
        }
    }

    // Peak-limited short knocks carry less energy than sustained rings.
    fn trim(self) -> f32 {
        let (Self::Strike(pair) | Self::Contact(pair, _)) = self else {
            return 1.;
        };
        match pair {
            Pair::WoodStone => 1.9,
            Pair::WoodSoil | Pair::WoodWood => 1.48,
            Pair::CeramicStone | Pair::CeramicSoil => 1.23,
            _ => 1.,
        }
    }

    fn radius_m(self) -> f32 {
        match self {
            Self::Projectile | Self::Strike(_) => 10.9375,
            Self::Collapse => 19.375,
            Self::Contact(_, Size::Chip) => 7.8125,
            Self::Contact(_, Size::Block) => 14.6875,
        }
    }
}

/// Listener scale, linear audibility floor and independent voice intervals.
/// Set the intervals to zero to disable time limits. Landings still compete
/// for one slot within each frame.
#[derive(Clone, Copy, Debug)]
pub struct Mix {
    /// World units per metre. Defaults to one.
    pub units_per_meter: f32,
    /// Ignore quieter sounds before advancing a take or blocking a voice.
    pub min_gain: f32,
    /// Minimum time between audible landings.
    pub landing_gap: Duration,
    /// Minimum time between audible projectile hits.
    pub strike_gap: Duration,
    /// Minimum time between structural failures.
    pub collapse_gap: Duration,
    /// Keep landings out of the attack of a structural failure.
    pub after_collapse: Duration,
}

impl Default for Mix {
    fn default() -> Self {
        Self {
            units_per_meter: 1.,
            min_gain: 0.008,
            landing_gap: Duration::from_millis(320),
            strike_gap: Duration::from_millis(165),
            collapse_gap: Duration::from_millis(540),
            after_collapse: Duration::from_millis(220),
        }
    }
}

impl Mix {
    /// Audible linear gain after distance and material compensation.
    /// Invalid positions, gains and distance scales are silent.
    #[must_use]
    pub fn level(&self, cue: Cue, eye: DVec3) -> Option<f32> {
        if self.units_per_meter <= 0. || !self.units_per_meter.is_finite() {
            return None;
        }
        let distance = eye.distance(cue.at) as f32 / (cue.effect.radius_m() * self.units_per_meter);
        let level = 0.68 * cue.gain * cue.effect.trim() / (1. + distance * distance);
        (level.is_finite() && level > 0. && level >= self.min_gain).then_some(level)
    }
}

#[derive(Default)]
struct Deadlines {
    strike: Duration,
    collapse: Duration,
    landing: Duration,
}

impl Deadlines {
    fn admit(&mut self, kind: Effect, now: Duration, mix: &Mix) -> bool {
        let (deadline, gap) = match kind {
            Effect::Projectile | Effect::Strike(_) => (&mut self.strike, mix.strike_gap),
            Effect::Collapse => (&mut self.collapse, mix.collapse_gap),
            Effect::Contact(..) => (&mut self.landing, mix.landing_gap),
        };
        if now < *deadline {
            return false;
        }
        *deadline = now.saturating_add(gap);
        if kind == Effect::Collapse {
            self.landing = self.landing.max(now.saturating_add(mix.after_collapse));
        }
        true
    }
}

struct Takes<T> {
    effect: Effect,
    clips: Vec<T>,
    next: usize,
}

/// Reusable sound buffers, backend handles or custom variations. Own one
/// bank per playback timeline. No synthesis or allocation during playback.
pub struct Bank<T> {
    /// Change parameters before processing a frame.
    pub mix: Mix,
    voices: Vec<Takes<T>>,
    deadlines: Deadlines,
}

impl<T> Bank<T> {
    /// Pre-render and register all variations once. Use `|clip| clip` for
    /// offline mixing, or register each buffer with your audio backend.
    #[must_use]
    pub fn new(mut register: impl FnMut(SoundBuffer) -> T) -> Self {
        Self::from_fn(|effect, i| register(effect.clip(i)))
    }

    /// Supply your own sounds or handles by effect and zero-based take.
    /// Strikes reuse the corresponding block handles and rotation.
    #[must_use]
    pub fn from_fn(mut create: impl FnMut(Effect, usize) -> T) -> Self {
        let effects = [Effect::Projectile, Effect::Collapse].into_iter().chain(
            contact::ALL
                .into_iter()
                .flat_map(|p| [Size::Chip, Size::Block].map(|s| Effect::Contact(p, s))),
        );
        let voices = effects
            .map(|effect| Takes {
                effect,
                next: 0,
                clips: (0..effect.takes()).map(|i| create(effect, i)).collect(),
            })
            .collect();
        Self {
            voices,
            mix: Mix::default(),
            deadlines: Deadlines::default(),
        }
    }

    /// Reset the timeline after a load or seek without rebuilding buffers.
    pub fn reset(&mut self) {
        self.deadlines = Deadlines::default();
        for v in &mut self.voices {
            v.next = 0;
        }
    }

    fn select(&mut self, cue: Cue, gain: f32, now: Duration) -> Option<Voice<'_, T>> {
        if !self.deadlines.admit(cue.effect, now, &self.mix) {
            return None;
        }
        let voice = self
            .voices
            .iter_mut()
            .find(|v| v.effect == cue.effect.voice())?;
        let sound = &voice.clips[voice.next];
        voice.next = (voice.next + 1) % voice.clips.len();
        Some(Voice {
            sound,
            at: cue.at,
            gain,
        })
    }

    /// Begin a batch at a monotonic playback time. Use this when interleaving
    /// material sounds with other events. Call [`Frame::finish`] after the last.
    pub fn frame(&mut self, eye: DVec3, now: Duration) -> Frame<'_, T> {
        Frame {
            bank: self,
            eye,
            now,
            best: None,
        }
    }

    /// Process all ticks received in a frame. Accept projectile hits and
    /// collapses first, then the loudest remaining landing at the listener.
    pub fn play_frame(
        &mut self,
        eye: DVec3,
        now: Duration,
        cues: impl IntoIterator<Item = Cue>,
        mut play: impl FnMut(Voice<'_, T>),
    ) {
        let mut frame = self.frame(eye, now);
        for cue in cues {
            if let Some(v) = frame.push(cue) {
                play(v);
            }
        }
        if let Some(v) = frame.finish() {
            play(v);
        }
    }
}

/// A selected take ready for spatial playback.
#[derive(Debug)]
pub struct Voice<'a, T> {
    /// Registered handle or mono buffer.
    pub sound: &'a T,
    /// World-space source position.
    pub at: DVec3,
    /// Linear amplitude at the listener before optional occlusion.
    pub gain: f32,
}

/// Streaming form of [`Bank::play_frame`]. Only the best landing is held.
#[must_use]
pub struct Frame<'a, T> {
    bank: &'a mut Bank<T>,
    eye: DVec3,
    now: Duration,
    best: Option<(Cue, f32)>,
}
impl<'a, T> Frame<'a, T> {
    /// Return an immediate voice or remember a competing landing.
    pub fn push(&mut self, cue: Cue) -> Option<Voice<'_, T>> {
        let level = self.bank.mix.level(cue, self.eye)?;
        if !matches!(cue.effect, Effect::Contact(..)) {
            return self.bank.select(cue, level, self.now);
        }
        if self.best.is_none_or(|(_, old)| level > old) {
            self.best = Some((cue, level));
        }
        None
    }

    /// Resolve the pending landing after all collapses had a chance to mask it.
    #[must_use]
    pub fn finish(self) -> Option<Voice<'a, T>> {
        let (cue, level) = self.best?;
        self.bank.select(cue, level, self.now)
    }
}
