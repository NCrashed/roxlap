//! One synthesized strike, reused by the spatial backend and offline tour.
use crate::play::Strike;
#[cfg(feature = "audio")]
use roxlap_audio::{AudioOut, KiraAudio, SoundKey, listener_orientation};
use roxlap_audio::{SoundBuffer, synth};

const RATE: u32 = 48_000;

// The spatial backend measures distance in metres. Occlusion uses scene units.
#[cfg(any(feature = "audio", test))]
fn metres(position: glam::DVec3) -> glam::DVec3 {
    position / crate::play::SCALE
}

#[cfg(any(feature = "audio", test))]
fn response(
    scene: &roxlap_scene::Scene,
    listener: glam::DVec3,
    strike: Strike,
) -> roxlap_audio::SourceAcoustics {
    let mut params = roxlap_audio::source_acoustics(
        scene,
        strike.at,
        listener,
        &roxlap_audio::AcousticsConfig::default(),
    );
    params.gain_db += 20. * strike.gain.log10();
    params
}

#[cfg(feature = "audio")]
pub struct Playback {
    audio: KiraAudio,
    bell: SoundKey,
}

#[cfg(feature = "audio")]
impl Playback {
    pub fn open() -> Option<Self> {
        let mut audio = KiraAudio::new()
            .map_err(|e| eprintln!("Foundry audio disabled ({e})"))
            .ok()?;
        let bell = audio.register(&synth::bell(RATE));
        Some(Self { audio, bell })
    }

    pub fn update(&mut self, play: &crate::play::Playground, strike: Option<Strike>) {
        let cam = play.camera();
        let listener = glam::DVec3::from_array(cam.pos);
        let orientation =
            listener_orientation(cam.right.into(), cam.down.into(), cam.forward.into());
        self.audio.set_listener(metres(listener), orientation);
        if let Some(strike) = strike {
            let params = response(&play.scene, listener, strike);
            self.audio.play(self.bell, metres(strike.at), Some(&params));
        }
    }
}

pub struct Recording {
    bell: SoundBuffer,
    mono: Vec<f32>,
}
impl Recording {
    pub fn new(frames: usize) -> Self {
        Self {
            bell: synth::bell(RATE),
            mono: vec![0.; frames * (RATE as usize / 30)],
        }
    }

    pub fn add(&mut self, tick: usize, strike: Strike) {
        let start = tick * (RATE as usize / 60);
        eprintln!(
            "Clapper tick {tick} at {} gain {:.3}",
            strike.at, strike.gain
        );
        for (out, &sample) in self.mono[start..].iter_mut().zip(&self.bell.samples) {
            *out += strike.gain * sample;
        }
    }

    fn pcm(self) -> Vec<u8> {
        self.mono
            .into_iter()
            .flat_map(|s| s.clamp(-1., 1.).to_le_bytes())
            .collect()
    }
    pub fn save(self, dir: &std::path::Path) -> std::io::Result<()> {
        std::fs::write(dir.join("bell.f32le"), self.pcm())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_audio_converts_distance_and_applies_impact_gain() {
        let strike = Strike {
            at: glam::DVec3::Y * 64.,
            gain: 0.5,
        };
        assert_eq!(metres(strike.at), glam::DVec3::Y * 4.);
        let heard = response(&roxlap_scene::Scene::new(), glam::DVec3::ZERO, strike);
        assert!((heard.gain_db + 6.02).abs() < 0.01);
    }
    #[test]
    fn recording_tracks_physics_ticks_and_overlapping_impacts() {
        let mut out = Recording::new(3);
        let strike = Strike {
            at: glam::DVec3::ZERO,
            gain: 0.25,
        };
        out.add(1, strike);
        out.add(1, strike);
        assert_eq!(out.mono.len(), 4800);
        assert!(out.mono[..800].iter().all(|&s| s == 0.));
        assert!(
            out.mono[800..]
                .iter()
                .zip(&out.bell.samples)
                .all(|(&sample, &bell)| (sample - bell * 0.5).abs() < 1e-6)
        );
        let sample = out.mono[833];
        assert_eq!(&out.pcm()[3332..3336], &sample.to_le_bytes());
    }
}
