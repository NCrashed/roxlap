//! Procedural masonry. A strike is a short crack with a handful of chips.
//! A failure has a delayed mass landing, rolling dust and a thinning tail.
use super::{HZ, Noise, TAU};

// A short broadband attack followed by two damped, inharmonic modes.
// A different stone size changes both pitch and decay.
fn knock(buf: &mut [f32], noise: &mut Noise, start: f32, hz: f32, gain: f32) {
    let ratio = 1.53 + noise.unit() * 0.84;
    let decay = 13. + 0.065 * hz;
    let len = (HZ * 6. / decay) as usize;
    let mut low = 0.;
    let mut phase = 0.;
    let mut env = 1.;
    let loss = (-decay / HZ).exp();
    let mut edge = 1.;
    let step = hz * TAU / HZ;
    for sample in buf.iter_mut().skip((start * HZ) as usize).take(len) {
        let w = noise.white();
        low += (0.055 + step.min(0.7)) * (w - low);
        phase += step * (1. + 0.65 * edge);
        let ring = phase.sin() + 0.45 * (phase * ratio).sin();
        *sample += gain * (env * (0.31 * ring + low * 1.5) + edge * w * 0.71);
        env *= loss;
        edge *= 0.991;
    }
}

fn scatter(buf: &mut [f32], noise: &mut Noise, start: f32, span: f32, count: usize) {
    for _ in 0..count {
        let t = noise.unit().powi(2);
        let size = noise.unit();
        let hz = 360. + size * size * 3100.;
        let gain = (1. - 0.77 * t) * (0.13 + noise.unit() * 0.32);
        knock(buf, noise, start + t * span, hz, gain);
    }
}

pub(super) fn impact(buf: &mut [f32], noise: &mut Noise) {
    let body = 105. + noise.unit() * 108.;
    let crack = 370. + noise.unit() * 490.;
    knock(buf, noise, 0., body, 1.);
    knock(buf, noise, 0.002, crack, 0.74);
    let count = 5 + (noise.unit() * 9.) as usize;
    scatter(buf, noise, 0.009, 0.27, count);
}

pub(super) fn landing(buf: &mut [f32], noise: &mut Noise) {
    let mass = 49. + noise.unit() * 37.;
    knock(buf, noise, 0., mass, 1.25);
    knock(buf, noise, 0.017, mass * 1.53, 0.64);
    scatter(buf, noise, 0.037, 0.49, 18);
}

pub(super) fn collapse(buf: &mut [f32], noise: &mut Noise) {
    let landing = 0.09 + 0.21 * noise.unit();
    let mut low = 0.;
    let mut rumble = 0.;
    let mut dust = 0.;
    for (i, sample) in buf.iter_mut().enumerate() {
        let t = i as f32 / HZ;
        let w = noise.white();
        low += 0.021 * (w - low);
        rumble += 0.006 * (low - rumble);
        dust += 0.12 * (w - dust);
        let roll = (t / landing).min(1.) * (-2.9 * (t - landing).max(0.)).exp();
        *sample = roll * (9. * rumble + 1.9 * low + 0.45 * dust);
    }
    knock(buf, noise, 0., 230., 0.79);
    for _ in 0..9 {
        let t = landing + noise.unit().powi(2) * 0.67;
        let hz = 46. + 103. * noise.unit();
        knock(buf, noise, t, hz, 1.16 - t);
    }
    scatter(buf, noise, 0., 0.21, 13);
    scatter(buf, noise, landing, 1.28, 92);
}
