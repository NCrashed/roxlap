//! Offline synthesis, reused for device playback and the tour soundtrack.
//! Short individual voices and a separate massed cheer for the arena.
mod masonry;
mod voices;
use super::{Effect, RATE, SoundBuffer};
use std::f32::consts::{PI, TAU};
const HZ: f32 = RATE as f32;

struct Noise(u32);
impl Noise {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / 16_777_216.
    }
    fn white(&mut self) -> f32 {
        2. * self.unit() - 1.
    }
}

struct Formant {
    a: f32,
    b: f32,
    x: f32,
    y: f32,
}
impl Formant {
    fn new(freq: f32, bw: f32) -> Self {
        let r = (-PI * bw / HZ).exp();
        Self {
            a: 2. * r * (TAU * freq / HZ).cos(),
            b: r * r,
            x: 0.,
            y: 0.,
        }
    }
    fn feed(&mut self, input: f32) -> f32 {
        let v = input + self.a * self.x - self.b * self.y;
        self.y = self.x;
        self.x = v;
        v
    }
}

fn syllable(
    samples: &mut [f32],
    noise: &mut Noise,
    pitch: f32,
    duration: f32,
    vowel: [f32; 2],
    gain: f32,
) {
    let mut low = Formant::new(vowel[0], 110.);
    let mut high = Formant::new(vowel[1], 160.);
    let mut phase = noise.unit();
    let glide = noise.white() * 0.16;
    for (i, s) in samples
        .iter_mut()
        .take((HZ * duration) as usize)
        .enumerate()
    {
        let t = i as f32 / HZ;
        let x = t / duration;
        let envelope = (x * 9.).min(1.) * ((1. - x) * 4.).min(1.);
        let bend = 0.16 * (x * PI).sin() + glide * x + 0.026 * (t * 38.).sin();
        phase += pitch * (1. + bend) / HZ;
        let pulse = phase.floor();
        phase -= pulse;
        let breath = noise.white() * (0.012 + 0.18 * (-t * 95.).exp());
        *s += gain * envelope * (low.feed(pulse + breath) + 1.4 * high.feed(pulse + breath));
    }
}

fn cheer(buf: &mut [f32], noise: &mut Noise) {
    for _ in 0..32 {
        let pitch = 105. + noise.unit() * 123.;
        let start = noise.unit() * 0.47;
        let length = 0.44 + noise.unit() * 0.83;
        let vowel = [420. + noise.unit() * 460., 1080. + noise.unit() * 1210.];
        let f = pitch * (1.8 + noise.white() * 0.17);
        let gain = 0.4 + noise.unit() * 0.6;
        syllable(
            &mut buf[(start * HZ) as usize..],
            noise,
            f,
            length,
            vowel,
            gain,
        );
    }
    clap(buf, noise);
}

fn clap(buf: &mut [f32], noise: &mut Noise) {
    for _ in 0..110 {
        let offset = (noise.unit() * HZ * 1.52) as usize;
        let mut bump = Formant::new(870. + noise.unit() * 630., 600.);
        for (i, v) in buf[offset..].iter_mut().take(2250).enumerate() {
            let w = noise.white();
            *v += (bump.feed(w) * 0.95 + 20. * w) * (-0.002 * i as f32).exp();
        }
    }
}

fn steel(t: f32, noise: &mut Noise, scale: f32) -> f32 {
    let mut v = noise.white() * (-t * 55.).exp() * 2.2;
    for (freq, decay) in [
        (842., 12.),
        (1531., 5.),
        (2471., 4.),
        (3930., 14.),
        (5087., 18.),
    ] {
        v += (t * TAU * freq * scale).sin() * (-t * decay).exp();
    }
    v
}

fn eruption(buf: &mut [f32], noise: &mut Noise, effect: Effect) {
    if effect == Effect::Rush {
        return rush(buf, noise);
    }
    let mut bass = Formant::new(58. + noise.unit() * 29., 44.);
    let mut mid = Formant::new(286., 241.);
    let mut crack = Formant::new(1100., 700.);
    let mut roll = 0.;
    for (i, s) in buf.iter_mut().enumerate() {
        let t = i as f32 / HZ;
        let w = noise.white();
        roll += 0.009 * (w - roll);
        let deep = bass.feed(w) * 0.001;
        let grit = mid.feed(w) * 0.018 + crack.feed(w) * 0.052;
        *s = match effect {
            Effect::Boom => {
                (deep + grit * 0.52 + 18. * roll) * (-1.35 * t).exp() + w * 3. * (-t * 18.).exp()
            }
            _ => {
                (deep * 0.25 + grit * 0.6 + roll * 19.)
                    * (t * 1.38).sin()
                    * (1. + 0.26 * (t * 13.).sin())
            }
        };
    }
}

// The bow of the surge is a short pressure pulse under a band of wind.
// Sweep the band down as the front passes, leaving a granular ash tail.
fn rush(buf: &mut [f32], noise: &mut Noise) {
    let mut bass = Formant::new(69., 48.);
    let mut wind = 0.;
    let mut low = 0.;
    let mut grit = 0.;
    for (i, sample) in buf.iter_mut().enumerate() {
        let dt = i as f32 / HZ - 0.72;
        let edge = (-dt.abs() * if dt < 0. { 3.8 } else { 2.4 }).exp();
        let pitch = 0.032 + 0.15 / (1. + (dt * 12.).exp());
        let w = noise.white();
        wind += pitch * (w - wind);
        low += 0.016 * (wind - low);
        if noise.unit() < 0.0007 {
            grit = noise.unit();
        }
        grit *= 0.998;
        let roar = 5. * (wind - low) + w * (0.11 + 0.54 * grit);
        let pulse = bass.feed(w) * 0.0015 * (0.31 + (-dt.abs() * 14.).exp());
        *sample = edge * (roar + pulse) * (1. + 0.11 * (dt * 33.).sin());
    }
}

pub(super) fn takes(effect: Effect) -> usize {
    match effect {
        Effect::Market => voices::TRADERS.len(),
        Effect::Cry => voices::CALLS.len(),
        Effect::Wilhelm => 1,
        Effect::Stone => 7,
        Effect::Collapse => 5,
        Effect::Landing => 6,
        _ => 2,
    }
}

fn duration(effect: Effect, variant: usize) -> f32 {
    match effect {
        Effect::Market => 1.36,
        Effect::Steel => 0.75,
        Effect::Stone => 0.46 + 0.006 * variant as f32,
        Effect::Landing => 1.16 + 0.041 * variant as f32,
        Effect::Collapse => 2.42 + 0.12 * variant as f32,
        Effect::Cry => voices::CALLS[variant].seconds,
        _ => 2.25,
    }
}

pub(super) fn clip(effect: Effect, variant: usize) -> SoundBuffer {
    if effect == Effect::Wilhelm {
        // Sunset Editorial / USC, CC0. Source and conversion in wilhelm.md.
        let samples = include_bytes!("wilhelm.s16le")
            .chunks_exact(2)
            .map(|s| f32::from(i16::from_le_bytes([s[0], s[1]])) / 32768.)
            .collect();
        return SoundBuffer {
            samples,
            sample_rate: RATE,
        };
    }
    let mut samples = render(effect, variant);
    finish(&mut samples);
    SoundBuffer {
        samples,
        sample_rate: RATE,
    }
}

fn render(effect: Effect, variant: usize) -> Vec<f32> {
    let mut noise = Noise(1987 + variant as u32 * 777);
    let secs = duration(effect, variant);
    let mut samples = vec![0.; (HZ * secs) as usize];
    match effect {
        Effect::Cheer => cheer(&mut samples, &mut noise),
        Effect::Market => voices::phrase(&mut samples, &mut noise, variant),
        Effect::Cry => voices::CALLS[variant].render(&mut samples, &mut noise),
        Effect::Steel => clang(&mut samples, &mut noise, variant),
        Effect::Stone | Effect::Landing => {
            masonry::impact(&mut samples, &mut noise, effect == Effect::Landing);
        }
        Effect::Collapse => masonry::collapse(&mut samples, &mut noise),
        _ => eruption(&mut samples, &mut noise, effect),
    }
    samples
}

fn clang(samples: &mut [f32], noise: &mut Noise, variant: usize) {
    for (i, v) in samples.iter_mut().enumerate() {
        *v = steel(i as f32 / HZ, noise, 0.92 + variant as f32 * 0.135);
    }
}

fn finish(samples: &mut [f32]) {
    let peak = samples.iter().copied().map(f32::abs).fold(0.01, f32::max);
    let len = samples.len();
    for (i, v) in samples.iter_mut().enumerate() {
        let fade = (i as f32 / 64.).min(1.) * ((len - i - 1) as f32 / 1800.).min(1.);
        *v = (*v * 1.65 / peak).tanh() * fade;
    }
}
