//! Offline stone impacts. Excite the block, then return a darker, scattered
//! copy from the surrounding walls. No filters run on the audio thread.
use super::{Formant, HZ, Noise, PI, TAU};

// A noisy resonance with approximately constant power across sizes. The
// bandwidth sets the roughness without turning the blocks into pitched bells.
struct Mode {
    filter: Formant,
    gain: f32,
}

impl Mode {
    fn new(hz: f32, width: f32) -> Self {
        Self {
            filter: Formant::new(hz, width),
            gain: (TAU * hz / HZ).sin() * (12. * PI * width / HZ).sqrt(),
        }
    }

    fn ring(&mut self, w: f32) -> f32 {
        self.filter.feed(w) * self.gain
    }
}

// A large block displaces air for much longer than its hard faces chatter.
// The three bands lose energy at different rates.
fn block(buf: &mut [f32], noise: &mut Noise, start: f32, hz: f32, gain: f32) {
    let mut body = Mode::new(hz, hz * 0.41);
    let mut stone = Mode::new(hz * (1.8 + noise.unit()), hz * 0.66);
    let mut face = Mode::new(340. + 3.7 * hz + 310. * noise.unit(), 325.);
    let splinter = 840. + noise.unit() * 1090.;
    let mut snap = Mode::new(splinter, 175.);
    let decay = 4. + hz * 0.038;
    let loss = (-decay / HZ).exp();
    let mut env = gain;
    let mut edge = gain;
    let mut crack = gain;
    let len = (HZ * 6. / decay) as usize;
    for sample in buf.iter_mut().skip((start * HZ) as usize).take(len) {
        let w = noise.white();
        *sample += env * body.ring(w)
            + edge * 0.85 * stone.ring(w)
            + crack * (1.13 * face.ring(w) + 0.64 * snap.ring(w) + 0.29 * w);
        env *= loss;
        edge *= loss * loss;
        crack *= 0.9991;
    }
}

// Four different return paths. Mix their low-passed echoes with an
// orthogonal reflection so repeated bounces grow denser and lose treble.
fn courtyard(buf: &mut [f32], noise: &mut Noise, feedback: f32) {
    let delays = [0.029, 0.043, 0.061, 0.079].map(|s| ((s + noise.unit() * 0.007) * HZ) as usize);
    let mut lines = delays.map(|len| vec![0.; len]);
    let mut wall = [0.; 4];
    for (i, sample) in buf.iter_mut().enumerate() {
        let index = delays.map(|n| i % n);
        for k in 0..4 {
            wall[k] += 0.14 * (lines[k][index[k]] - wall[k]);
        }
        let sum = wall.iter().sum::<f32>();
        for k in 0..4 {
            lines[k][index[k]] = *sample + feedback * (wall[k] - 0.5 * sum);
        }
        *sample += 0.235 * sum;
    }
}

pub(super) fn impact(buf: &mut [f32], noise: &mut Noise, landing: bool) {
    // A landing has a deeper fundamental, a slower rebound and a last
    // softer knock as the block settles back on its edge.
    let (hz, feedback) = if landing {
        (53. + noise.unit() * 26., 0.76)
    } else {
        (88. + noise.unit() * 39., 0.63)
    };
    block(buf, noise, 0., hz, 1.);
    if landing {
        let t = 0.063 + noise.unit() * 0.079;
        block(buf, noise, t, hz * 1.65, 0.55);
        block(buf, noise, t * 2.67, hz * 2.31, 0.23);
    } else {
        let t = 0.011 + noise.unit() * 0.019;
        block(buf, noise, t, hz * 2.8, 0.47);
    }
    courtyard(buf, noise, feedback);
}

pub(super) fn collapse(buf: &mut [f32], noise: &mut Noise) {
    let fall = 0.109 + 0.156 * noise.unit();
    let mut air = Mode::new(51., 29.);
    let mut roll = Mode::new(115., 83.);
    for (i, sample) in buf.iter_mut().enumerate() {
        let t = i as f32 / HZ;
        let w = noise.white();
        let envelope = (t / fall).min(1.) * (-1.84 * (t - fall).max(0.)).exp();
        *sample = envelope * (0.55 * air.ring(w) + 0.41 * roll.ring(w));
    }
    block(buf, noise, 0., 142., 0.92);
    block(buf, noise, fall, 61., 1.28);
    // Fewer, individually audible boulders as the pile settles.
    let mut t = fall;
    for i in 0..8 {
        t += 0.055 + (0.108 + 0.021 * i as f32) * noise.unit();
        let hz = 59. + noise.unit().powi(2) * 157.;
        block(buf, noise, t, hz, 0.84 * (1. - i as f32 * 0.105));
    }
    courtyard(buf, noise, 0.78);
}

#[cfg(test)]
mod tests {
    use super::super::{Effect, clip, takes};
    use super::HZ;

    // The impact should still have weight after the initial crack.
    // Two 220 Hz poles approximate the low band in a device-free test.
    fn bass_power(samples: &[f32]) -> f32 {
        let (mut a, mut b) = (0., 0.);
        let mut energy = 0.;
        for &s in samples {
            a += 0.028 * (s - a);
            b += 0.028 * (a - b);
            energy += b * b;
        }
        energy / samples.len() as f32
    }

    #[test]
    fn masonry_retains_a_low_tail_after_the_attack() {
        for effect in [Effect::Stone, Effect::Landing, Effect::Collapse] {
            for i in 0..takes(effect) {
                let s = clip(effect, i).samples;
                let range = |ms: usize| HZ as usize * ms / 1000;
                let (attack, tail) = if effect == Effect::Collapse {
                    (0..range(500), range(800)..range(1350))
                } else {
                    (0..range(80), range(180)..range(330))
                };
                let ratio = bass_power(&s[tail]) / bass_power(&s[attack]);
                assert!(ratio > 0.012, "{effect:?} take {i}: tail {ratio}");
                let power = s.iter().map(|x| x * x).sum::<f32>() / s.len() as f32;
                assert!(bass_power(&s) > 0.25 * power, "{effect:?} take {i}");
            }
        }
    }
}
