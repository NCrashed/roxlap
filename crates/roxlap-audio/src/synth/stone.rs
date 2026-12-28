//! Procedural stone contacts, 48 kHz stereo. No input audio or third-party crates.
//! Use [`render`] for a stereo mix or [`spatial`] for a positional source.
//! Build a few variants on a worker before playback. Rendering allocates
//! temporary filter buffers and is not suitable for an audio callback.
use std::f32::consts::{PI, TAU};

/// Output sample rate in Hz.
pub const RATE: u32 = 48_000;
type Frame = [f32; 2];

/// The three distinct surface responses of the stone synthesizer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Pair {
    /// Hard stone against hard stone.
    Granite,
    /// Brittle, porous stone shedding grains.
    Sandstone,
    /// Stone landing on yielding soil.
    Soil,
}
use Pair::{Granite, Sandstone, Soil};

#[cfg(test)]
mod tests;

use super::Noise;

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
        let omega = TAU * hz / (RATE as f32);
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

// Each pulse describes a physical phase, in milliseconds. Use a short
// cosine attack and a smooth decay. Slide the event dates between takes.
type Pulse = (f32, f32, f32, f32); // peak, rise, decay, gain
type Spectrum = &'static [(f32, f32, f32)]; // centre Hz, Q, relative amplitude

fn swell(dst: &mut [f32], time: f32, rise: f32, decay: f32, gain: f32) {
    let peak = (time * 48.) as usize;
    let start = peak.saturating_sub((rise * 48.) as usize);
    let loss = (-1. / (decay * 48.)).exp();
    let mut value = gain;
    for (i, s) in dst
        .iter_mut()
        .enumerate()
        .skip(start)
        .take((48. * (rise + decay * 6.)) as usize)
    {
        if i < peak {
            let phase = (peak - i) as f32 / (rise * 48.);
            *s += gain * (0.5 + 0.5 * (PI * phase).cos());
        } else {
            *s += value;
            value *= loss;
        }
    }
}

struct Synth {
    rng: Noise,
    out: Vec<Frame>,
    size: f32,
    pitch: f32,
    space: f32,
    shift: f32,
    scatter: bool,
}

impl Synth {
    fn new(pair: Pair, size: f32, seed: u32) -> Self {
        let (duration, width) = match pair {
            Granite => (1.76, 0.98),
            Sandstone => (1.76, 0.345),
            Soil => (1.28, 0.049),
        };
        let mut rng = Noise::new(seed.wrapping_mul(0x9e37_79b9).wrapping_add(7097));
        let size = if size.is_finite() {
            size.clamp(0.5, 1.2)
        } else {
            1.
        };
        let pitch = rng.vary(0.047) * size.powf(-0.74);
        let scale = size.powf(0.78);
        Self {
            rng,
            out: vec![[0.; 2]; (duration * RATE as f32 * scale) as usize],
            size: scale,
            pitch,
            space: width,
            shift: (seed % 97) as f32 * 2.71,
            scatter: matches!(pair, Granite),
        }
    }

    fn envelope(&mut self, pulses: &[Pulse], grain: f32) -> Vec<f32> {
        let mut env = vec![0.; self.out.len()];
        for &(t, attack, decay, gain) in pulses {
            // Nearby layers follow the same slip or crack on this take.
            let motion = (t * 0.017 + self.shift).sin() + 0.18 * self.rng.white();
            let time = (t + motion * (0.048 * t).min(26.)) * self.size;
            let peak = gain * self.rng.vary(0.09);
            swell(
                &mut env,
                time,
                attack * self.size,
                decay * self.rng.vary(0.07) * self.size,
                peak,
            );
        }
        // Random interlocking grains break the envelope into small scrapes.
        if grain > 0. {
            let mut rough = vec![0.; env.len()];
            let mut t = 0.;
            while t < env.len() as f32 / 48. {
                t += grain * (0.18 + 1.6 * self.rng.unit());
                let gain = self.rng.unit().powi(2);
                swell(&mut rough, t, grain * 0.19, grain * 0.48, gain);
            }
            for (s, m) in env.iter_mut().zip(rough) {
                *s *= 0.35 + 2.7 * m;
            }
        }
        env
    }

    // Build independent resonances. Normalise their energy before applying
    // the event shape so bandwidth controls colour independently of gain.
    fn bed(&mut self, spectrum: Spectrum) -> Vec<f32> {
        let mut bed = vec![0.; self.out.len()];
        let mut tmp = vec![0.; bed.len()];
        for &(hz, q, weight) in spectrum {
            let centre = (hz * self.pitch * self.rng.vary(0.034)).min(17_500.);
            let mut band = Band::new(centre, q);
            let mut second = band;
            // Start the low bands at equilibrium, even for an instant hit.
            for _ in 0..(2. * RATE as f32 / centre) as usize {
                second.tick(band.tick(self.rng.white()));
            }
            for v in &mut tmp {
                *v = second.tick(band.tick(self.rng.white()));
            }
            let gain = weight / (energy(&tmp) as f32).sqrt();
            for (a, b) in bed.iter_mut().zip(&tmp) {
                *a += b * gain;
            }
        }
        bed
    }

    fn layer(&mut self, sound: Spectrum, pulses: &[Pulse], db: f32, width: f32, grain_ms: f32) {
        let env = self.envelope(pulses, grain_ms);
        let mut mid = self.bed(sound);
        let mut side = self.bed(sound);
        let spread = self.space * width;
        for ((m, s), e) in mid.iter_mut().zip(&mut side).zip(env) {
            *m *= e;
            *s *= e;
        }
        let gain = 10f32.powf(db / 20.);
        let mid_gain = gain / (energy(&mid) as f32).sqrt();
        let side_gain = gain * spread / (energy(&side) as f32).sqrt();
        // Let dense stone open out from direct contact into scattered reflections.
        let open = self.scatter;
        for (i, ((frame, m), s)) in self.out.iter_mut().zip(mid).zip(side).enumerate() {
            let phase = ((i as f32 / (48. * self.size) - 170.) / 260.).clamp(0., 1.);
            let diffuse = if open { 0.8 + 0.50 * phase } else { 1. };
            frame[0] += m * mid_gain + s * side_gain * diffuse;
            frame[1] += m * mid_gain - s * side_gain * diffuse;
        }
    }
    fn finish(mut self) -> Vec<Frame> {
        if self.scatter {
            // Pressure from a massive slab has very little treble above 4 kHz.
            for _ in 0..3 {
                let mut low = [0.; 2];
                for frame in &mut self.out {
                    for (s, m) in frame.iter_mut().zip(&mut low) {
                        *m += 0.57 * (*s - *m);
                        *s = *m;
                    }
                }
            }
        }
        let end = self.out.len() - 1;
        let peak = self.out.iter().flatten().fold(0f32, |p, x| p.max(x.abs()));
        for (i, frame) in self.out.iter_mut().enumerate() {
            let fade = (i as f32 / 62.).min(1.) * ((end - i) as f32 / 3250.).min(1.);
            for s in frame {
                *s *= 0.90 * fade / peak;
            }
        }
        self.out
    }
}

/// Render stereo frames. The same seed gives the same take. Size 1 is a
/// large block and 0.55 a smaller fragment. Sizes are clamped to 0.5–1.2,
/// and non-finite sizes use 1. The host sets distance and impact level.
#[must_use]
pub fn render(pair: Pair, size: f32, seed: u32) -> Vec<[f32; 2]> {
    let mut s = Synth::new(pair, size, seed);
    match pair {
        Granite => s.granite(),
        Sandstone => s.sandstone(),
        Soil => s.soil(),
    }
    s.finish()
}

impl Synth {
    // Two massive, hard surfaces. The first edge catches, the load grows
    // and slides across a second set of ridges, then the space opens up.
    fn granite(&mut self) {
        self.layer(
            &[(49., 3.7, 1.), (34., 1.4, 0.5), (70., 2.2, 0.44)],
            &[
                (156., 126., 153., 0.85),
                (246., 83., 94., 0.6),
                (365., 47., 115., 0.36),
                (605., 158., 133., 0.34),
                (746., 57., 112., 0.24),
            ],
            -2.0,
            0.96,
            0.,
        );
        self.layer(
            &[
                (91., 1.4, 1.),
                (151., 3.2, 0.65),
                (192., 1.7, 0.73),
                (274., 2.1, 0.4),
            ],
            &[
                (97., 70., 55., 0.92),
                (153., 47., 104., 1.),
                (221., 34., 92., 0.47),
                (351., 46., 96., 0.89),
                (556., 82., 143., 0.32),
                (676., 61., 174., 0.47),
            ],
            -6.1,
            0.71,
            0.,
        );
        self.layer(
            &[
                (360., 1.5, 0.78),
                (467., 2., 0.57),
                (705., 1.8, 0.82),
                (1080., 1.2, 0.56),
            ],
            &[
                (104., 48., 56., 0.55),
                (155., 22., 81., 1.13),
                (248., 20., 76., 0.34),
                (345., 20., 99., 0.8),
                (523., 32., 123., 0.44),
                (663., 18., 69., 0.35),
                (803., 18., 104., 0.30),
                (1158., 27., 51., 0.18),
            ],
            -10.7,
            1.08,
            7.,
        );
        // Fracture ridges are distinct from the soft tail. Suppress the
        // bright end rather than adding a broad white-noise click.
        self.layer(
            &[
                (1050., 1.7, 0.70),
                (1320., 2.4, 0.9),
                (1650., 2.4, 0.92),
                (2370., 1.7, 0.42),
            ],
            &[
                (107., 30., 37., 0.45),
                (156., 12., 32., 1.13),
                (216., 10., 46., 0.68),
                (257., 8., 38., 0.46),
                (333., 23., 42., 0.90),
                (471., 23., 83., 0.4),
                (536., 7., 35., 0.48),
                (641., 11., 55., 0.27),
                (804., 17., 70., 0.47),
                (1154., 27., 69., 0.17),
            ],
            -12.14,
            1.46,
            8.,
        );
        self.layer(
            &[(3440., 2.85, 1.), (2830., 2.4, 0.75)],
            &[
                (153., 106., 237., 1.),
                (338., 69., 190., 0.51),
                (742., 110., 166., 0.16),
            ],
            -34.6,
            1.3,
            3.8,
        );
    }

    // Porous stone. Short bright fractures arrive before the full weight,
    // with an uneven shower of grains outlasting the settling block.
    fn sandstone(&mut self) {
        self.layer(
            &[
                (30., 2.5, 1.05),
                (42., 2.2, 0.82),
                (58., 2., 0.79),
                (77., 1.65, 0.48),
            ],
            &[
                (90., 67., 123., 0.67),
                (200., 73., 154., 0.9),
                (370., 82., 116., 0.71),
                (462., 59., 124., 0.48),
                (560., 86., 104., 0.31),
                (768., 94., 111., 0.34),
            ],
            -0.8,
            0.88,
            0.,
        );
        self.layer(
            &[
                (99., 2.6, 1.),
                (132., 1.8, 0.58),
                (246., 2.5, 0.63),
                (397., 1.6, 0.48),
            ],
            &[
                (53., 26., 43., 1.36),
                (94., 21., 87., 0.77),
                (209., 43., 121., 0.51),
                (279., 14., 96., 0.29),
                (409., 48., 93., 0.37),
            ],
            -10.9,
            1.1,
            0.,
        );
        self.layer(
            &[
                (510., 1.3, 0.34),
                (893., 2.1, 0.64),
                (1130., 4.5, 1.0),
                (1530., 2.3, 0.63),
            ],
            &[
                (53., 23., 26., 1.08),
                (91., 11., 29., 0.98),
                (163., 10., 49., 0.36),
                (249., 15., 42., 0.29),
                (280., 8., 23., 0.68),
                (456., 28., 93., 0.16),
            ],
            -10.65,
            1.33,
            4.7,
        );
        self.layer(
            &[
                (1340., 1.7, 1.),
                (1600., 3.4, 0.98),
                (2220., 2.2, 0.64),
                (3150., 1.7, 0.29),
            ],
            &[
                (52., 19., 62., 1.),
                (92., 14., 51., 0.51),
                (159., 9., 45., 0.63),
                (274., 28., 39., 0.74),
                (398., 84., 116., 0.24),
                (568., 39., 103., 0.16),
                (665., 10., 20., 0.39),
            ],
            -15.1,
            1.38,
            4.,
        );
        self.layer(
            &[
                (3580., 1.45, 0.67),
                (5700., 1.3, 0.82),
                (9400., 1.3, 1.),
                (14400., 1.4, 0.95),
            ],
            &[
                (86., 51., 48., 0.31),
                (278., 132., 221., 0.46),
                (436., 115., 246., 0.78),
                (542., 65., 145., 0.55),
                (688., 75., 154., 0.48),
                (779., 49., 144., 0.38),
                (941., 88., 121., 0.29),
            ],
            -21.7,
            2.1,
            1.9,
        );
    }

    // Cushioning soil: immediate displacement, loose grit dragged across
    // the ground, then a few separated pebbles. Very little stereo spread.
    fn soil(&mut self) {
        self.layer(
            &[
                (21., 2., 1.12),
                (43., 1.65, 0.77),
                (63., 2.5, 1.),
                (83., 1.8, 0.46),
            ],
            &[
                (5., 5., 56., 1.68),
                (43., 32., 53., 0.61),
                (121., 32., 69., 0.42),
                (278., 110., 110., 0.33),
                (375., 64., 91., 0.34),
                (626., 122., 108., 0.17),
            ],
            -1.6,
            0.83,
            0.,
        );
        self.layer(
            &[
                (108., 1.8, 0.78),
                (166., 1.7, 0.73),
                (230., 2.5, 0.56),
                (415., 1.3, 0.89),
            ],
            &[
                (4., 4., 34., 1.04),
                (48., 23., 48., 0.67),
                (118., 29., 51., 0.88),
                (210., 47., 143., 0.24),
                (291., 27., 94., 0.20),
                (453., 21., 44., 0.43),
                (665., 30., 98., 0.22),
                (974., 14., 76., 0.1),
            ],
            -9.0,
            0.91,
            0.,
        );
        self.layer(
            &[
                (490., 1.6, 0.58),
                (667., 2.8, 1.),
                (912., 1.45, 0.68),
                (1310., 2.4, 0.72),
            ],
            &[
                (3., 3., 15., 1.26),
                (30., 13., 37., 0.90),
                (69., 10., 32., 0.71),
                (116., 14., 32., 0.59),
                (225., 15., 36., 0.46),
                (357., 15., 42., 0.64),
                (409., 9., 65., 0.16),
                (563., 14., 46., 0.19),
                (669., 20., 49., 0.21),
                (927., 21., 81., 0.15),
            ],
            -9.15,
            0.85,
            5.1,
        );
        self.layer(
            &[(1360., 1.8, 0.84), (1580., 2.9, 0.87), (2710., 3., 1.)],
            &[
                (4., 4., 14., 1.),
                (66., 8., 22., 0.44),
                (116., 3., 20., 0.32),
                (224., 7., 19., 0.22),
                (364., 6., 14., 1.43),
                (421., 5., 32., 0.27),
                (508., 7., 19., 0.29),
                (564., 4., 33., 0.25),
                (692., 7., 29., 0.095),
                (937., 22., 74., 0.16),
            ],
            -12.1,
            1.08,
            3.8,
        );
        self.layer(
            &[(3820., 1.9, 0.82), (6590., 1.13, 0.62), (8450., 2.3, 0.78)],
            &[
                (2., 2., 6., 1.3),
                (74., 7., 20., 0.12),
                (221., 135., 250., 0.081),
                (361., 9., 24., 0.16),
                (602., 137., 232., 0.038),
            ],
            -23.7,
            1.81,
            2.3,
        );
    }
}

/// Render the direct, mono component for a spatial voice. Retain the
/// stereo take's timing and timbre and restore headroom independently of
/// stereo width. Scale the voice at playback according to impact energy.
#[must_use]
pub fn spatial(pair: Pair, size: f32, seed: u32) -> super::SoundBuffer {
    let mut samples: Vec<_> = render(pair, size, seed)
        .into_iter()
        .map(|[l, r]| l.midpoint(r))
        .collect();
    let peak = samples.iter().copied().map(f32::abs).fold(0., f32::max);
    let rms = (energy(&samples) / samples.len() as f64).sqrt() as f32;
    let gain = (0.105 / rms).min(0.90 / peak);
    for s in &mut samples {
        *s *= gain;
    }
    super::SoundBuffer {
        samples,
        sample_rate: RATE,
    }
}
