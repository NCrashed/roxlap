//! Offline stereo mix at the scripted camera, one update per captured frame.
use super::{Bank, Cue, RATE};
use glam::DVec3;
use roxlap_audio::SoundBuffer;
use roxlap_core::Camera;
use std::{io, path::Path};

pub(crate) struct Mix {
    bank: Bank<SoundBuffer>,
    samples: Vec<[f32; 2]>,
    cursor: usize,
    passage: super::Passage,
}
impl Mix {
    pub fn new(frames: usize) -> Self {
        Self {
            bank: Bank::new(|clip| clip),
            samples: vec![[0.; 2]; frames * (RATE / 30) as usize],
            cursor: 0,
            passage: super::Passage::default(),
        }
    }
    pub fn add(&mut self, camera: Camera, wave: Option<usize>, cues: Vec<Cue>) {
        let eye = DVec3::from_array(camera.pos);
        let rush = self.passage.hear(wave, eye);
        let events = cues.into_iter().chain(rush.into_iter().flatten());
        let now = std::time::Duration::from_secs_f64(self.cursor as f64 / f64::from(RATE));
        self.bank.play(
            eye,
            now,
            events,
            |roxlap_audio::impact::Voice { at, gain, sound }| {
                let pan = (at - eye).normalize_or_zero().dot(camera.right.into()) as f32;
                let weights = [
                    (1. - pan * 0.86).sqrt() * gain,
                    (1. + pan * 0.86).sqrt() * gain,
                ];
                for (out, &v) in self.samples[self.cursor..].iter_mut().zip(&sound.samples) {
                    out[0] += v * weights[0];
                    out[1] += v * weights[1];
                }
            },
        );
        self.cursor += (RATE / 30) as usize;
    }
    pub fn save(self, dir: &Path) -> io::Result<()> {
        let bytes: Vec<_> = self
            .samples
            .into_iter()
            .flatten()
            .flat_map(|s| s.tanh().to_le_bytes())
            .collect();
        std::fs::write(dir.join("city.f32le"), bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::super::Effect;
    use super::*;
    #[test]
    fn tour_cues_start_at_the_right_frame_on_the_right_side() {
        let mut mix = Mix::new(6);
        let cam = Camera::from_yaw_pitch([0.; 3], 0., 0.);
        mix.add(cam, None, vec![]);
        mix.add(
            cam,
            None,
            vec![Cue::new(Effect::Steel, cam.right.into(), 0.55)],
        );
        let sample = (RATE / 30) as usize;
        assert!(mix.samples[..sample].iter().all(|v| *v == [0.; 2]));
        let energy = |side: usize| {
            mix.samples[sample..]
                .iter()
                .map(|v| v[side].abs())
                .sum::<f32>()
        };
        assert!(energy(1) > energy(0) * 2. && energy(0) > 1.);
        let dir = tempfile::tempdir().unwrap();
        mix.save(dir.path()).unwrap();
        assert_eq!(
            dir.path().join("city.f32le").metadata().unwrap().len(),
            6 * 1600 * 8
        );
    }
}
