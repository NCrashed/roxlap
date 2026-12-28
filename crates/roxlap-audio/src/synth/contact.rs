//! Procedural two-surface impacts at 48 kHz. Render on a worker and
//! register several takes before playback. No audio files are read.
use super::{Noise, SoundBuffer, stone};
use std::f32::consts::TAU;

#[cfg(test)]
mod tests;
mod voices;

/// Distinct acoustic responses. A hard backing excites the struck object,
/// soil absorbs its ring and two resonant objects excite one another.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pair {
    /// Hard rock.
    Granite,
    /// Porous rock.
    Sandstone,
    /// Rock on earth.
    Soil,
    /// Timber on paving.
    WoodStone,
    /// Timber on earth.
    WoodSoil,
    /// Two wooden pieces.
    WoodWood,
    /// Fired clay on paving.
    CeramicStone,
    /// Fired clay on earth.
    CeramicSoil,
    /// Fired clay on timber.
    CeramicWood,
    /// Two pieces of pottery.
    CeramicCeramic,
    /// Glass on paving.
    GlassStone,
    /// Glass on earth.
    GlassSoil,
    /// Glass on timber.
    GlassWood,
    /// Glass on fired clay.
    GlassCeramic,
    /// Two pieces of glass.
    GlassGlass,
}

use Pair::{
    CeramicCeramic, CeramicSoil, CeramicStone, CeramicWood, GlassCeramic, GlassGlass, GlassSoil,
    GlassStone, GlassWood, Granite, Sandstone, Soil, WoodSoil, WoodStone, WoodWood,
};

/// All responses for pre-rendering a bank.
pub const ALL: [Pair; 15] = [
    Granite,
    Sandstone,
    Soil,
    WoodStone,
    WoodSoil,
    WoodWood,
    CeramicStone,
    CeramicSoil,
    CeramicWood,
    CeramicCeramic,
    GlassStone,
    GlassSoil,
    GlassWood,
    GlassCeramic,
    GlassGlass,
];

/// Stereo preview. Size 1 is a full piece and 0.55 a small chip.
/// Sizes are clamped to 0.5–1.2. Non-finite sizes default to 1.
#[must_use]
pub fn render(pair: Pair, size: f32, seed: u32) -> Vec<[f32; 2]> {
    let take = |ms, width, play: fn(&mut Strike, Pair)| {
        let (ms, width) = if matches!(pair, WoodSoil | CeramicSoil | GlassSoil) {
            (810., 0.095)
        } else {
            (ms, width)
        };
        let mut s = Strike::new(size, seed, ms);
        play(&mut s, pair);
        s.finish(width)
    };
    match pair {
        Granite => stone::render(stone::Pair::Granite, size, seed),
        Sandstone => stone::render(stone::Pair::Sandstone, size, seed),
        Soil => stone::render(stone::Pair::Soil, size, seed),
        WoodSoil | WoodStone | WoodWood => take(220., 0.19, Strike::wood),
        CeramicSoil | CeramicStone | CeramicWood | CeramicCeramic => take(660., 0.40, Strike::clay),
        GlassSoil | GlassStone | GlassGlass | GlassWood | GlassCeramic => {
            take(500., 0.55, Strike::glass)
        }
    }
}

/// Mono direct sound for a positional voice. Set gain and distance at playback.
#[must_use]
pub fn spatial(pair: Pair, size: f32, seed: u32) -> SoundBuffer {
    super::downmix(render(pair, size, seed))
}

struct Strike {
    rng: Noise,
    direct: Vec<f32>,
    pitch: f32,
    scale: f32,
}

impl Strike {
    fn new(size: f32, seed: u32, duration_ms: f32) -> Self {
        let size = super::piece_size(size);
        let mut rng = Noise::new(seed.wrapping_mul(0x9e37_79b9));
        let scale = size.powf(0.78);
        let pitch = rng.vary(0.044) * size.powf(-0.74);
        Self {
            rng,
            direct: vec![0.; (duration_ms * 48. * scale) as usize],
            pitch,
            scale,
        }
    }

    // Mode triples are frequency (Hz), amplitude decay time (ms) and gain.
    // Rotate a damped phasor. Only the initial step needs trigonometry.
    fn modes(&mut self, time: f32, gain: f32, pitch: f32, damping: f32, modes: &[(f32, f32, f32)]) {
        let start = (time * 48. * self.scale) as usize;
        for &(hz, decay, level) in modes {
            let rate = hz * self.pitch * pitch * self.rng.vary(0.006);
            let tau = decay * 48. * self.scale * damping * self.rng.vary(0.075);
            let loss = (-1. / tau).exp();
            let (sin, cos) = (TAU * rate / stone::RATE as f32).sin_cos();
            let (s, c) = (loss * sin, loss * cos);
            let (mut x, mut y) = (gain * level * self.rng.vary(0.10), 0.);
            for sample in self.direct.iter_mut().skip(start).take((tau * 7.) as usize) {
                *sample += y;
                (x, y) = (x * c - y * s, x * s + y * c);
            }
        }
    }

    // Short, noisy excitations keep the onset distinct from the ringing body.
    fn grain(&mut self, time: f32, hz: f32, decay: f32, level: f32) {
        let mut filter = super::Band::new(hz * self.pitch, 1.15);
        let start = (time * 48. * self.scale) as usize;
        let tau = decay * 48. * self.scale;
        let loss = (-1. / tau).exp();
        let mut gain = level;
        for sample in self.direct.iter_mut().skip(start).take((tau * 6.) as usize) {
            *sample += gain * filter.tick(self.rng.white());
            gain *= loss;
        }
    }

    // Short reflections are side-only. Folding to mono always recovers
    // the direct strike without comb filtering or losing the first transient.
    fn finish(mut self, width: f32) -> Vec<[f32; 2]> {
        let mut side = vec![0.; self.direct.len()];
        for (ms, gain) in [(0.7, 0.78), (2.4, -0.5), (5.7, 0.38), (11.8, -0.24)] {
            let delay = (48. * ms * self.rng.vary(0.18)) as usize;
            for (dst, src) in side[delay..].iter_mut().zip(&self.direct) {
                *dst += gain * src;
            }
        }
        let balance = width * (super::energy(&self.direct) / super::energy(&side)).sqrt() as f32;
        let end = side.len() - 1;
        let mut peak = 0_f32;
        let mut frames: Vec<_> = self
            .direct
            .into_iter()
            .zip(side)
            .enumerate()
            .map(|(i, (m, s))| {
                let fade = (i as f32 / 6.).min(1.) * ((end - i) as f32 / 1250.).min(1.);
                let (a, b) = (fade * m, fade * balance * s);
                peak = peak.max(a.abs() + b.abs());
                [a + b, a - b]
            })
            .collect();
        for sample in frames.iter_mut().flatten() {
            *sample *= 0.9 / peak;
        }
        frames
    }
}
