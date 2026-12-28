//! Short, overlapping spatial events. No long-lived sources to strand on load.
use crate::props::city::eruption::{VENT, arrival_at};
use glam::DVec3;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Effect {
    Market,
    Steel,
    Cheer,
    Cry,
    Boom,
    Stone,
    Ash,
    Rush,
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cue {
    pub effect: Effect,
    pub at: DVec3,
    pub gain: f32,
}
impl Cue {
    pub fn new(effect: Effect, at: DVec3, gain: f32) -> Self {
        Self { effect, at, gain }
    }
    pub fn collapse(at: DVec3) -> Self {
        Self::new(Effect::Stone, at - DVec3::Z * 8., 0.46)
    }
}

pub(crate) fn volcano(tick: Option<usize>, out: &mut Vec<Cue>) {
    let Some(t) = tick else { return };
    if t == 0 || ((42..=366).contains(&t) && (t - 42) % 72 == 0) {
        out.push(Cue::new(Effect::Boom, VENT, if t == 0 { 1. } else { 0.51 }));
    }
    if (150..=940).contains(&t) && t % 56 == 0 {
        out.push(Cue::new(
            Effect::Ash,
            DVec3::new(t as f64 - 630., 0., 89.),
            0.55,
        ));
    }
}

// Two overlapping passes on opposite sides of the listener. Track the
// front relative to the actual camera, including free-moving tour cameras.
#[derive(Default)]
pub(super) struct Passage {
    played: [bool; 2],
}

impl Passage {
    pub fn hear(&mut self, tick: Option<usize>, eye: DVec3) -> [Option<Cue>; 2] {
        let Some(t) = tick else {
            self.played = [false; 2];
            return [None; 2];
        };
        let front = arrival_at(eye);
        let away = (eye - VENT).with_z(0.).normalize_or_zero();
        // The rush peaks 0.72 s after onset. Offset the two peaks by
        // half a second and allow a missed frame without replaying on F9.
        std::array::from_fn(|i| {
            let (lead, offset, gain) = [(58, -26., 0.99), (28, 29., 0.86)][i];
            if self.played[i] || t + lead < front {
                return None;
            }
            self.played[i] = true;
            (t + lead < front + 32).then(|| Cue::new(Effect::Rush, eye + away * offset, gain))
        })
    }
}

mod recording;
mod synth;
use super::{RATE, SoundBuffer};
pub(crate) use recording::Mix;

const ALL: [Effect; 8] = [
    Effect::Market,
    Effect::Steel,
    Effect::Cheer,
    Effect::Cry,
    Effect::Boom,
    Effect::Stone,
    Effect::Ash,
    Effect::Rush,
];

pub(super) struct Bank<T> {
    clips: [[T; 2]; ALL.len()],
    variant: [usize; ALL.len()],
}

impl<T> Bank<T> {
    pub fn new(mut register: impl FnMut(SoundBuffer) -> T) -> Self {
        let clips = ALL.map(|effect| std::array::from_fn(|i| register(synth::clip(effect, i))));
        Self {
            clips,
            variant: [0; ALL.len()],
        }
    }
    pub fn next(&mut self, kind: Effect) -> &T {
        let index = kind as usize;
        let v = self.variant[index];
        self.variant[index] ^= 1;
        &self.clips[index][v]
    }
}

impl Cue {
    pub fn level(&self, eye: DVec3) -> f32 {
        let radius = match self.effect {
            Effect::Boom => 1150.,
            Effect::Ash => 520.,
            Effect::Stone => 280.,
            Effect::Cry => 225.,
            Effect::Market => 138.,
            _ => 154.,
        };
        let distance = eye.distance(self.at) as f32 / radius;
        0.68 * self.gain / (1. + distance * distance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn city_sources_have_finite_distinct_takes_and_clean_ends() {
        let mut bank = Bank::new(|clip| clip);
        for effect in ALL {
            let sound = bank.next(effect).clone();
            assert_ne!(sound, *bank.next(effect));
            assert_eq!(sound.sample_rate, 48000);
            assert!(sound.samples.iter().all(|v| v.abs() <= 1.));
            assert_eq!(sound.samples[0], 0.);
            assert_eq!(*sound.samples.last().unwrap(), 0.);
            assert!(sound.samples.iter().any(|v| v.abs() > 0.2));
        }
    }

    #[test]
    fn the_wave_passes_each_listener_once_in_radial_order() {
        for eye in [DVec3::new(-232., 0., 45.), DVec3::new(89., 326., 93.)] {
            let front = arrival_at(eye);
            let mut pass = Passage::default();
            let mut heard = vec![];
            for tick in (0..1140).step_by(3) {
                for cue in pass.hear(Some(tick), eye).into_iter().flatten() {
                    heard.push((tick, (cue.at - eye).dot(eye - VENT)));
                }
            }
            assert_eq!(heard.len(), 2);
            assert!(heard[0].1 < 0. && heard[1].1 > 0.);
            assert!((front - 58..=front - 56).contains(&heard[0].0));
            assert!((front - 28..=front - 26).contains(&heard[1].0));
            pass.hear(None, eye);
            assert!(pass.hear(Some(front - 58), eye)[0].is_some());
            assert!(
                Passage::default()
                    .hear(Some(front + 20), eye)
                    .iter()
                    .all(Option::is_none)
            );
        }
    }

    #[test]
    fn the_vent_carries_across_town_and_the_ash_moves() {
        let mut events = vec![];
        for tick in 0..1140 {
            volcano(Some(tick), &mut events);
        }
        assert!(events[0].level(DVec3::ZERO) > 0.5);
        let x: Vec<_> = events
            .iter()
            .filter(|e| e.effect == Effect::Ash)
            .map(|e| e.at.x)
            .collect();
        assert!(x[0] < -300. && x.last().unwrap() > &150.);
    }
}
