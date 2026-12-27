//! One synthesized strike, reused by the spatial backend and offline tour.
#[cfg(feature = "foundry-audio")]
mod output;
use crate::play::Strike;
#[cfg(feature = "foundry-audio")]
use roxlap_audio::{AudioOut, KiraAudio, SoundKey, listener_orientation};
use roxlap_audio::{SoundBuffer, synth};

const RATE: u32 = 48_000;

pub fn wants_playback(interactive: bool, mut args: impl Iterator<Item = String>) -> bool {
    interactive && !args.any(|a| matches!(a.as_str(), "--mute" | "--silent"))
}

// The spatial backend measures distance in metres. Occlusion uses scene units.
#[cfg(any(feature = "foundry-audio", test))]
fn metres(position: glam::DVec3) -> glam::DVec3 {
    position / crate::play::SCALE
}

#[cfg(any(feature = "foundry-audio", test))]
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

#[cfg(feature = "foundry-audio")]
pub struct Playback {
    output: output::Output<(KiraAudio, SoundKey)>,
}

#[cfg(feature = "foundry-audio")]
impl Playback {
    pub fn open() -> Option<Self> {
        output::Output::start(|| {
            let mut audio = KiraAudio::new().map_err(|e| e.to_string())?;
            let bell = audio.register(&synth::bell(RATE));
            Ok((audio, bell))
        })
        .map(|output| Self { output })
        .inspect_err(|e| eprintln!("Foundry could not start audio worker ({e})"))
        .ok()
    }

    pub fn update(
        &mut self,
        scene: &roxlap_scene::Scene,
        cam: &roxlap_core::Camera,
        strike: Option<Strike>,
    ) {
        let Some((audio, bell)) = self.output.get() else {
            return;
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(reason) = audio.take_output_error() {
            self.output.failed(reason);
            return;
        }
        let listener = glam::DVec3::from_array(cam.pos);
        let orientation =
            listener_orientation(cam.right.into(), cam.down.into(), cam.forward.into());
        audio.set_listener(metres(listener), orientation);
        if let Some(strike) = strike {
            let params = response(scene, listener, strike);
            if audio
                .play(*bell, metres(strike.at), Some(&params))
                .is_none()
            {
                eprintln!("Foundry could not start bell voice");
            }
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
    fn only_audible_interactive_runs_open_a_device() {
        let args = || ["foundry", "--cpu"].into_iter().map(String::from);
        assert!(wants_playback(true, args()));
        assert!(!wants_playback(false, args()));
        for mute in ["--mute", "--silent"] {
            assert!(!wants_playback(true, args().chain([mute.into()])));
        }
    }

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
