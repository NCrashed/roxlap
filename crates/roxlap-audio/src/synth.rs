//! AU.2 — procedurally synthesized demo sounds (house pattern: no
//! binary assets; the Doom demo synthesizes its GIFs, we synthesize
//! our bleeps). Deterministic — the noise source is a fixed LCG — so
//! buffers are testable byte-for-byte and identical across runs.
//!
//! Retro engine, retro bleeps: these read as programmer art on
//! purpose. Real assets can replace them at the playback layer (the
//! kira backend also accepts encoded files via its own loaders).

pub mod contact;
pub(crate) mod masonry;
mod resonator;
pub use resonator::{Formant, finish_one_shot};
pub mod stone;
#[cfg(test)]
mod test_support;

// A band-pass section driven by random pressure. Using a real bandwidth
// keeps slow mass motion distinct from the buzz of a pitched oscillator.
#[derive(Clone, Copy)]
struct Band {
    gain: f32,
    p1: f32,
    p2: f32,
    z1: f32,
    z2: f32,
}
impl Band {
    fn new(hz: f32, q: f32) -> Self {
        let omega = TAU * hz / (stone::RATE as f32);
        let alpha = omega.sin() / (2. * q);
        Self {
            gain: alpha / (1. + alpha),
            p1: 2. * omega.cos() / (1. + alpha),
            p2: (alpha - 1.) / (1. + alpha),
            z1: 0.,
            z2: 0.,
        }
    }
    fn tick(&mut self, x: f32) -> f32 {
        let y = self.gain * x + self.z1;
        self.z1 = self.p1 * y + self.z2;
        self.z2 = self.p2 * y - self.gain * x;
        y
    }
}
fn energy(x: &[f32]) -> f64 {
    x.iter().map(|&v| f64::from(v).powi(2)).sum()
}

fn piece_size(size: f32) -> f32 {
    if size.is_finite() {
        size.clamp(0.5, 1.2)
    } else {
        1.
    }
}

fn downmix(frames: Vec<[f32; 2]>) -> SoundBuffer {
    let mut samples: Vec<_> = frames.into_iter().map(|[l, r]| l.midpoint(r)).collect();
    let peak = samples.iter().copied().map(f32::abs).fold(0., f32::max);
    let rms = (energy(&samples) / samples.len() as f64).sqrt() as f32;
    let gain = (0.105 / rms).min(0.90 / peak);
    for s in &mut samples {
        *s *= gain;
    }
    SoundBuffer {
        samples,
        sample_rate: stone::RATE,
    }
}

/// Deterministic excitation for procedural sound effects. Seed each take
/// independently so a change of playback order never changes its timbre.
pub struct Noise(u32);

impl Noise {
    /// Start a reproducible 32-bit noise sequence.
    #[must_use]
    pub const fn new(seed: u32) -> Self {
        Self(seed)
    }

    /// Uniform noise in the half-open interval `[0, 1)`.
    pub fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / 16_777_216.
    }

    /// Bipolar white noise in `[-1, 1)`.
    pub fn white(&mut self) -> f32 {
        2. * self.unit() - 1.
    }

    fn vary(&mut self, amount: f32) -> f32 {
        1. + amount * self.white()
    }
}

use std::f32::consts::TAU;

/// A mono PCM buffer in `-1..=1` floats — the backend-agnostic sound
/// asset the [`crate::AudioOut`] trait registers.
#[derive(Debug, Clone, PartialEq)]
pub struct SoundBuffer {
    /// Samples per second.
    pub sample_rate: u32,
    /// Mono samples, `-1..=1`.
    pub samples: Vec<f32>,
}

impl SoundBuffer {
    /// Buffer duration in seconds.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn duration(&self) -> f32 {
        self.samples.len() as f32 / self.sample_rate as f32
    }
}

/// Fixed-seed LCG noise in `-1..=1` (Numerical Recipes constants) —
/// deterministic across runs and platforms.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        // Top 24 bits → [-1, 1).
        #[allow(clippy::cast_precision_loss)]
        let v = ((self.0 >> 40) as f32) / 8_388_608.0;
        v - 1.0
    }
}

/// `ms` milliseconds of `sample(t)`, with `t` in seconds.
#[allow(clippy::cast_precision_loss)]
fn render(sample_rate: u32, ms: usize, mut sample: impl FnMut(f32) -> f32) -> SoundBuffer {
    let len = sample_rate as usize * ms / 1000;
    SoundBuffer {
        sample_rate,
        samples: (0..len)
            .map(|i| sample(i as f32 / sample_rate as f32))
            .collect(),
    }
}

/// A plasma-shot transient: a sharp noise burst with a fast downward
/// pitch sweep, ~120 ms.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn shot(sample_rate: u32) -> SoundBuffer {
    let mut rng = Lcg(0x5EED_0001);
    let mut phase = 0.0f32;
    render(sample_rate, 120, |t| {
        // 1400 Hz → 300 Hz sweep under an exponential decay, plus a
        // noise tail for the "crack".
        let f = 1400.0 * (-t * 18.0).exp() + 300.0;
        phase += TAU * f / sample_rate as f32;
        let env = (-t * 30.0).exp();
        ((phase.sin() * 0.7 + rng.next() * 0.3) * env).clamp(-1.0, 1.0)
    })
}

/// An impact boom: a low sine thump plus a noise tail, ~500 ms —
/// the carve explosion.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn impact(sample_rate: u32) -> SoundBuffer {
    let mut rng = Lcg(0x5EED_0002);
    let mut phase = 0.0f32;
    render(sample_rate, 500, |t| {
        let f = 120.0 * (-t * 6.0).exp() + 45.0;
        phase += TAU * f / sample_rate as f32;
        let thump = phase.sin() * (-t * 7.0).exp();
        let rumble = rng.next() * (-t * 4.0).exp() * 0.35;
        (thump * 0.8 + rumble).clamp(-1.0, 1.0)
    })
}

/// A bronze bell struck once. Slightly split resonances beat against one
/// another as the upper modes decay into the low hum. Four seconds of mono PCM.
#[must_use]
pub fn bell(sample_rate: u32) -> SoundBuffer {
    // Frequency, onset amplitude, decay rate in inverse seconds.
    const MODES: [(f32, f32, f32); 9] = [
        (174.0, 0.125, 1.10),
        (346.5, 0.18, 1.24),
        (347.7, 0.11, 1.38),
        (414.3, 0.12, 1.65),
        (521.8, 0.06, 2.4),
        (696.0, 0.16, 2.1),
        (699.1, 0.08, 2.65),
        (1025.0, 0.07, 3.8),
        (1542.0, 0.05, 6.4),
    ];
    let mut noise = Lcg(0xBE11);
    render(sample_rate, 4000, |t| {
        let ring: f32 = MODES
            .iter()
            .map(|&(hz, gain, decay)| gain * (TAU * hz * t).sin() * (-decay * t).exp())
            .sum();
        let strike = noise.next() * 0.15 * (-190. * t).exp();
        (ring + strike) * (1. - (-1100. * t).exp()) * ((4. - t) * 20.).min(1.)
    })
}

/// A crystal hum: a softly beating detuned sine pair, seamlessly
/// loopable (both partials complete an integer number of cycles).
#[must_use]
pub fn hum(sample_rate: u32) -> SoundBuffer {
    // Loop length 1 s ⇒ integer frequencies loop seamlessly. 220 Hz +
    // 223 Hz beats at 3 Hz — a slow shimmer.
    render(sample_rate, 1000, |t| {
        ((TAU * 220.0 * t).sin() + (TAU * 223.0 * t).sin()) * 0.25
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 44_100;

    #[test]
    fn buffers_have_expected_shapes() {
        let s = shot(SR);
        assert!((s.duration() - 0.12).abs() < 0.01);
        let i = impact(SR);
        assert!((i.duration() - 0.5).abs() < 0.01);
        let h = hum(SR);
        assert!((h.duration() - 1.0).abs() < 0.01);
        for b in [&s, &i, &h] {
            assert!(!b.samples.is_empty());
            assert!(
                b.samples.iter().all(|v| (-1.0..=1.0).contains(v)),
                "samples stay in range"
            );
            assert!(
                b.samples.iter().any(|v| v.abs() > 0.05),
                "buffer is not silence"
            );
        }
    }

    #[test]
    fn hum_loops_seamlessly() {
        // Both partials are integer Hz over a 1 s buffer, so the loop
        // wrap (last → first sample) continues the waveform: the jump
        // must be no bigger than a typical adjacent-sample step.
        let h = hum(SR);
        let wrap = (h.samples[0] - h.samples[h.samples.len() - 1]).abs();
        let step = (h.samples[1] - h.samples[0]).abs();
        assert!(
            wrap <= step * 2.0 + 1e-4,
            "loop wrap jump {wrap} vs adjacent step {step}"
        );
    }

    #[test]
    fn deterministic() {
        assert_eq!(shot(SR), shot(SR));
        assert_eq!(impact(SR), impact(SR));
        assert_eq!(hum(SR), hum(SR));
    }
    #[test]
    fn bell_has_a_clear_onset_and_a_long_fading_tail() {
        let sound = super::bell(24_000);
        assert_eq!(sound.sample_rate, 24_000);
        assert_eq!(sound.samples.len(), 96_000);
        assert_eq!(sound.samples[0], 0.);
        // Pin the seeded hammer transient and the fade into silence.
        assert!((0.114..0.118).contains(&sound.samples[33]));
        let peak = |part: &[f32]| part.iter().map(|s| s.abs()).fold(0., f32::max);
        assert!(sound.samples.iter().all(|s| s.is_finite() && s.abs() <= 1.));
        assert!(peak(&sound.samples[..1200]) > 0.35);
        assert!(peak(&sound.samples[24_000..]) > 0.03);
        assert!(peak(&sound.samples[84_000..]) < 0.01);
        assert!(peak(&sound.samples[95_990..]) < 0.00005);
    }
}
