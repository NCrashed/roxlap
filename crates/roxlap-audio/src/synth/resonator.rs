use std::f32::consts::{PI, TAU};

const HZ: f32 = super::stone::RATE as f32;

/// Two-pole formant resonator for 48 kHz procedural effects. Initialise
/// once per band and pass successive excitation samples to [`Self::feed`].
pub struct Formant {
    a: f32,
    b: f32,
    x: f32,
    y: f32,
}
impl Formant {
    /// Frequency and bandwidth in Hz. Use positive values below 24 kHz.
    #[must_use]
    pub fn new(freq: f32, bw: f32) -> Self {
        let r = (-PI * bw / HZ).exp();
        Self {
            a: 2. * r * (TAU * freq / HZ).cos(),
            b: r * r,
            x: 0.,
            y: 0.,
        }
    }
    /// Advance the filter by one sample.
    pub fn feed(&mut self, input: f32) -> f32 {
        let v = input + self.a * self.x - self.b * self.y;
        self.y = self.x;
        self.x = v;
        v
    }
}

/// Peak-normalise a mono 48 kHz one-shot, softly limit the attack and
/// apply short fades at both ends. Use before registering the buffer.
pub fn finish_one_shot(samples: &mut [f32]) {
    let peak = samples.iter().copied().map(f32::abs).fold(0.01, f32::max);
    let len = samples.len();
    for (i, v) in samples.iter_mut().enumerate() {
        let fade = (i as f32 / 64.).min(1.) * ((len - i - 1) as f32 / 1800.).min(1.);
        *v = (*v * 1.65 / peak).tanh() * fade;
    }
}
