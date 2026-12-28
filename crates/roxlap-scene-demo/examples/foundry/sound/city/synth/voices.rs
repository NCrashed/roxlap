//! One speaker per cue. The glottal source has a short closing phase,
//! a breath component and independent cycle jitter. Two sets of formants
//! crossfade as the mouth opens or closes, without a periodic vibrato.
use super::{Formant, HZ, Noise, PI};

// Fundamental frequency in Hz and syllable count for each speaker.
pub(super) const TRADERS: [(f32, usize); 6] = [
    (121., 4),
    (189., 2),
    (143., 3),
    (165., 4),
    (105., 3),
    (212., 2),
];

pub(super) struct Voice {
    pub seconds: f32,
    pitch: [f32; 3],
    vowels: [usize; 2],
    air: f32,
}

const fn voice(seconds: f32, pitch: [f32; 3], vowels: [usize; 2], air: f32) -> Voice {
    Voice {
        seconds,
        pitch,
        vowels,
        air,
    }
}

// Startled intake, falling shout, short grunt, higher call, then a
// different contour and register for the far side of the square.
pub(super) const CALLS: [Voice; 8] = [
    voice(0.33, [143., 244., 176.], [3, 0], 0.50),
    voice(0.71, [290., 424., 254.], [1, 0], 0.24),
    voice(0.39, [192., 156., 103.], [0, 2], 0.36),
    voice(0.86, [218., 364., 403.], [2, 1], 0.31),
    voice(0.57, [157., 281., 137.], [0, 3], 0.29),
    voice(0.44, [412., 354., 245.], [1, 2], 0.47),
    voice(0.77, [171., 226., 180.], [3, 0], 0.19),
    voice(0.62, [235., 466., 351.], [0, 1], 0.32),
];

struct Vowel(Formant, Formant, Formant);
impl Vowel {
    fn new(index: usize, scale: f32) -> Self {
        let [a, b, c] = [
            [790., 1180., 2680.],
            [510., 1960., 2660.],
            [460., 840., 2390.],
            [340., 1430., 2220.],
        ][index];
        Self(
            Formant::new(a * scale, 110.),
            Formant::new(b * scale, 145.),
            Formant::new(c * scale, 240.),
        )
    }

    fn feed(&mut self, src: f32) -> f32 {
        self.0.feed(src) + 1.45 * self.1.feed(src) + 1.13 * self.2.feed(src)
    }
}

impl Voice {
    pub fn render(&self, buf: &mut [f32], noise: &mut Noise) {
        let [start, peak, end] = self.pitch;
        let scale = (0.83 + start / 1000.).min(1.18);
        let [mut a, mut b] = self.vowels.map(|v| Vowel::new(v, scale));
        let turn = 0.18 + noise.unit() * 0.29;
        let mut phase = 0.;
        let mut jitter = 1.;
        let len = buf.len() as f32;
        for (i, s) in buf.iter_mut().enumerate() {
            let t = i as f32 / len;
            let f = if t < turn {
                start + (peak - start) * (t / turn)
            } else {
                peak + (end - peak) * ((t - turn) / (1. - turn))
            };
            phase += f * jitter / HZ;
            if phase >= 1. {
                phase -= 1.;
                jitter = 1. + noise.white() * (0.015 + self.air * 0.08);
            }
            let pulse = glottis(phase);
            let breath = noise.white() * (self.air + 0.62 * (-t * 24.).exp() + 0.22 * t * t);
            let source = pulse * (t * 13.).min(1.) * (1. - t * t) + breath;
            let blend = (t * 1.65).min(1.);
            let body = a.feed(source) * (1. - blend) + b.feed(source) * blend;
            let envelope = (t * 17.).min(1.) * ((1. - t) * 2.8).min(1.);
            *s = body * envelope;
        }
    }
}

fn glottis(phase: f32) -> f32 {
    if phase < 0.46 {
        (PI * phase / 0.46).sin()
    } else if phase < 0.63 {
        -2.7 * (PI * (phase - 0.46) / 0.17).sin()
    } else {
        0.
    }
}

pub(super) fn phrase(buf: &mut [f32], noise: &mut Noise, index: usize) {
    let (pitch, count) = TRADERS[index];
    let mut offset = 0;
    for i in 0..count {
        let seconds = 0.11 + 0.13 * noise.unit();
        let base = pitch * (1. + 0.12 * noise.white());
        let target = base * (0.94 + 0.19 * noise.white());
        let vowels = [(index + i) % 4, (index + 2 * i + 1) % 4];
        let syllable = voice(seconds, [base, base * 1.08, target], vowels, 0.16);
        let end = offset + (seconds * HZ) as usize;
        syllable.render(&mut buf[offset..end], noise);
        offset = end + ((0.016 + 0.06 * noise.unit()) * HZ) as usize;
    }
}
