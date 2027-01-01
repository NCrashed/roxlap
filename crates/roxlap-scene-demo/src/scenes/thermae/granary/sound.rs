//! Short overlapping, independently seeded takes. The output worker owns
//! device recovery. Neither synthesis nor device discovery blocks a frame.
use super::bin::Bin;
use glam::DVec3;
use roxlap_audio::{
    AcousticsConfig, AudioOut, KiraAudio, SoundBuffer, SoundKey, SourceAcoustics,
    listener_orientation,
    output::Output,
    synth::{Noise, contact},
};
use roxlap_fluids::granular::{Bulk, FULL};

fn rustle(bulk: Bulk, seed: u32) -> SoundBuffer {
    let mut random = Noise::new(seed);
    let mut low = 0.;
    let mut tick = 0.;
    let mut phase = 0.;
    let mut frequency = 0.;
    let (chance, body, hiss) = match bulk {
        Bulk::Wheat => (0.016, 0.22, 0.045),
        Bulk::Sand => (0.08, 0.05, 0.13),
    };
    let samples = (0..9600)
        .map(|i| {
            let noise = random.white();
            low += 0.28 * (noise - low);
            if random.unit() < chance {
                tick = random.unit() * body;
                phase = 0.;
                frequency = 0.11 + random.unit() * 0.52;
            }
            phase += frequency;
            tick *= 0.958;
            let envelope = (std::f32::consts::PI * i as f32 / 9600.).sin().powi(2);
            (tick * f32::sin(phase) + 0.17 * low + (noise - low) * hiss) * envelope
        })
        .collect();
    SoundBuffer {
        sample_rate: 48000,
        samples,
    }
}

struct Device {
    audio: KiraAudio,
    grains: [[SoundKey; 5]; 2],
    wood: SoundKey,
}
impl Device {
    fn open() -> Result<Self, String> {
        let mut audio = KiraAudio::with_output_buffer(2048).map_err(|e| e.to_string())?;
        let grains = [Bulk::Wheat, Bulk::Sand]
            .map(|bulk| std::array::from_fn(|i| audio.register(&rustle(bulk, 27 + i as u32))));
        let wood = audio.register(&contact::spatial(contact::Pair::WoodWood, 0.9, 73));
        Ok(Self {
            audio,
            grains,
            wood,
        })
    }
    fn play(&mut self, key: SoundKey, at: [f32; 3], gain: f32) {
        let mut params = SourceAcoustics::clear(&AcousticsConfig::default());
        params.gain_db = 20. * gain.log10();
        self.audio.play(
            key,
            DVec3::from_array(at.map(f64::from)) / 16.,
            Some(&params),
        );
    }
}

pub struct Sound {
    output: Option<Output<Device>>,
    sum: [u64; 2],
}
impl Sound {
    pub fn new() -> Self {
        Self {
            output: Output::start(Device::open).ok(),
            sum: [0; 2],
        }
    }
    pub fn listen(&mut self, cam: roxlap_core::Camera) {
        let Some(output) = &mut self.output else {
            return;
        };
        let Some(d) = output.get() else { return };
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(reason) = d.audio.take_output_error() {
            output.failed(reason);
            return;
        }
        let orientation =
            listener_orientation(cam.right.into(), cam.down.into(), cam.forward.into());
        d.audio
            .set_listener(DVec3::from_array(cam.pos) / 16., orientation);
    }
    pub fn step(&mut self, i: usize, b: &Bin, at: [f32; 3], cut: Option<[f32; 3]>) {
        let Some(d) = self.output.as_mut().and_then(Output::get) else {
            return;
        };
        if let Some(p) = cut {
            d.play(d.wood, p, if b.broken { 0.96 } else { 0.52 });
        }
        self.sum[i] += b.flow.out / 3 + b.flow.floor + b.flow.tray;
        if b.tick.is_multiple_of(6) {
            let flux = std::mem::take(&mut self.sum[i]) as f32 / FULL as f32;
            if flux >= 0.1 {
                let key = d.grains[i][b.tick as usize / 6 % 5];
                d.play(key, at, (flux / 60.).sqrt().min(1.));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_takes_are_distinct_bounded_and_fade_at_the_seams() {
        let wheat = rustle(Bulk::Wheat, 42);
        assert_ne!(wheat, rustle(Bulk::Wheat, 43));
        assert_ne!(wheat, rustle(Bulk::Sand, 42));
        for b in [wheat, rustle(Bulk::Sand, 42)] {
            assert_eq!(b.duration(), 0.2);
            assert!(b.samples[0].abs() < 0.0001 && b.samples.last().unwrap().abs() < 0.0001);
            assert!(b.samples.iter().all(|v| v.abs() < 1.));
            assert!(b.samples.iter().any(|v| v.abs() > 0.1));
        }
    }
}
