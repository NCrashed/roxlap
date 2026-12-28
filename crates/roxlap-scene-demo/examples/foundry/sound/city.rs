//! Short, overlapping spatial events. No long-lived sources to strand on load.
use crate::props::city::eruption::VENT;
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

mod recording;
mod synth;
use super::{RATE, SoundBuffer};
pub(crate) use recording::Mix;

const ALL: [Effect; 7] = [
    Effect::Market,
    Effect::Steel,
    Effect::Cheer,
    Effect::Cry,
    Effect::Boom,
    Effect::Stone,
    Effect::Ash,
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
