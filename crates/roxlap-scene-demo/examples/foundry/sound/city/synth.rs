//! Offline synthesis, reused for device playback and the tour soundtrack.
//! Short individual voices and a separate massed cheer for the arena.
mod voices;
use super::{Effect, RATE, SoundBuffer};
use roxlap_audio::synth::{Formant, Noise, finish_one_shot};
use std::f32::consts::{PI, TAU};
const HZ: f32 = RATE as f32;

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
// Two overlapping takes. Deep rolling water carries irregular splashes
// and a thin airborne spray. Both envelopes reach zero at the ends.
fn torrent(buf: &mut [f32], noise: &mut Noise) {
    let (mut swell, mut surf, mut foam, mut splash) = (0., 0., 0., 0.);
    let length = (buf.len() - 1) as f32;
    for (i, s) in buf.iter_mut().enumerate() {
        let t = i as f32 / HZ;
        let white = noise.white();
        swell += 0.012 * (white - swell);
        surf += 0.043 * (white - surf);
        foam += 0.36 * (white - foam);
        if noise.unit() < 0.00029 {
            splash = noise.unit();
        }
        splash *= 0.9996;
        let roar = swell * 7.2 + (surf - swell) * 2.1;
        let spray = (foam - surf) * (0.23 + 0.65 * splash) + white * 0.055;
        *s = (t * 4.3).sin().mul_add(0.09, 0.91) * (roar + spray) * (PI * i as f32 / length).sin();
    }
}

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
        _ => 2,
    }
}

fn duration(effect: Effect, variant: usize) -> f32 {
    match effect {
        Effect::Market => 1.36,
        Effect::Steel => 0.75,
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
    finish_one_shot(&mut samples);
    SoundBuffer {
        samples,
        sample_rate: RATE,
    }
}

fn render(effect: Effect, variant: usize) -> Vec<f32> {
    let mut noise = Noise::new(1987 + variant as u32 * 777);
    let secs = duration(effect, variant);
    let mut samples = vec![0.; (HZ * secs) as usize];
    match effect {
        Effect::Torrent => torrent(&mut samples, &mut noise),
        Effect::Cheer => cheer(&mut samples, &mut noise),
        Effect::Market => voices::phrase(&mut samples, &mut noise, variant),
        Effect::Cry => voices::CALLS[variant].render(&mut samples, &mut noise),
        Effect::Steel => clang(&mut samples, &mut noise, variant),
        _ => eruption(&mut samples, &mut noise, effect),
    }
    samples
}

fn clang(samples: &mut [f32], noise: &mut Noise, variant: usize) {
    for (i, v) in samples.iter_mut().enumerate() {
        *v = steel(i as f32 / HZ, noise, 0.92 + variant as f32 * 0.135);
    }
}
