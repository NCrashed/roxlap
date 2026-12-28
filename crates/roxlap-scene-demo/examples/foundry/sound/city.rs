//! Short, overlapping spatial events. No long-lived sources to strand on load.
use crate::props::city::eruption::{VENT, arrival_at};
use glam::DVec3;
use roxlap_audio::synth::contact::{self, Pair};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Size {
    Chip,
    Block,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Effect {
    Market,
    Steel,
    Cheer,
    Cry,
    Boom,
    Ball,
    Ash,
    Rush,
    Wilhelm,
    Collapse,
    Contact(Pair, Size),
    Strike(Pair),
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
        Self::new(Effect::Collapse, at - DVec3::Z * 8., 0.43)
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

fn effects() -> impl Iterator<Item = Effect> {
    [
        Effect::Market,
        Effect::Steel,
        Effect::Cheer,
        Effect::Cry,
        Effect::Boom,
        Effect::Ball,
        Effect::Ash,
        Effect::Rush,
        Effect::Wilhelm,
        Effect::Collapse,
    ]
    .into_iter()
    .chain(
        contact::ALL
            .into_iter()
            .flat_map(|pair| [Size::Chip, Size::Block].map(|size| Effect::Contact(pair, size))),
    )
}

struct Takes<T> {
    effect: Effect,
    clips: Vec<T>,
    next: usize,
}

pub(super) struct Bank<T> {
    voices: Vec<Takes<T>>,
    next_cry: Duration,
    next_hit: Duration,
    next_collapse: Duration,
    next_landing: Duration,
    played_wilhelm: bool,
}

impl<T> Bank<T> {
    pub fn new(mut register: impl FnMut(SoundBuffer) -> T) -> Self {
        let voices = effects()
            .map(|effect| Takes {
                effect,
                next: 0,
                clips: (0..synth::takes(effect))
                    .map(|i| register(synth::clip(effect, i)))
                    .collect(),
            })
            .collect();
        Self {
            voices,
            next_cry: Duration::ZERO,
            next_hit: Duration::ZERO,
            next_collapse: Duration::ZERO,
            next_landing: Duration::ZERO,
            played_wilhelm: false,
        }
    }
    #[cfg(feature = "foundry-audio")]
    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.next = 0;
        }
        self.next_cry = Duration::ZERO;
        self.next_hit = Duration::ZERO;
        self.next_collapse = Duration::ZERO;
        self.next_landing = Duration::ZERO;
        self.played_wilhelm = false;
    }

    // A single ball may hit several people. A late render frame can also
    // deliver several simulation ticks together. Only consume audible takes.
    pub fn at(&mut self, kind: Effect, now: Duration) -> Option<&T> {
        let (deadline, millis) = match kind {
            Effect::Ball | Effect::Strike(_) => (&mut self.next_hit, 165),
            Effect::Collapse => (&mut self.next_collapse, 540),
            Effect::Contact(..) => (&mut self.next_landing, 320),
            Effect::Cry => (&mut self.next_cry, 1000),
            Effect::Wilhelm if self.played_wilhelm => return None,
            Effect::Wilhelm => (&mut self.next_cry, 1250),
            _ => return Some(self.next(kind)),
        };
        if now < *deadline {
            return None;
        }
        *deadline = now + Duration::from_millis(millis);
        self.started(kind, now);
        Some(self.next(kind))
    }

    fn started(&mut self, kind: Effect, now: Duration) {
        self.played_wilhelm |= kind == Effect::Wilhelm;
        if kind == Effect::Collapse {
            // Let the break speak before the first block hits the ground.
            self.next_landing = self.next_landing.max(now + Duration::from_millis(220));
        }
    }

    fn next(&mut self, kind: Effect) -> &T {
        let kind = match kind {
            Effect::Strike(pair) => Effect::Contact(pair, Size::Block),
            other => other,
        };
        let voice = self
            .voices
            .iter_mut()
            .find(|v| v.effect == kind)
            .expect("registered city effect");
        let v = voice.next;
        voice.next = (v + 1) % voice.clips.len();
        &voice.clips[v]
    }
}

impl Size {
    fn radius(self) -> f32 {
        match self {
            Self::Chip => 125.,
            Self::Block => 235.,
        }
    }
}
impl Effect {
    // Peak-limited short knocks have much less energy than a sustained
    // ring. Apply the same trim to shots and landings in both mixers.
    fn trim(self) -> f32 {
        let (Effect::Strike(pair) | Effect::Contact(pair, _)) = self else {
            return 1.;
        };
        match pair {
            Pair::WoodStone => 1.9,
            Pair::WoodSoil | Pair::WoodWood => 1.48,
            Pair::CeramicStone | Pair::CeramicSoil => 1.23,
            _ => 1.,
        }
    }

    fn radius(self) -> f32 {
        match self {
            Effect::Boom => 1150.,
            Effect::Ash => 520.,
            Effect::Ball | Effect::Strike(_) => 175.,
            Effect::Collapse => 310.,
            Effect::Contact(_, size) => size.radius(),
            Effect::Cry | Effect::Wilhelm => 225.,
            Effect::Market => 105.,
            _ => 154.,
        }
    }
}

impl Cue {
    pub fn level(&self, eye: DVec3) -> f32 {
        let radius = self.effect.radius();
        let distance = eye.distance(self.at) as f32 / radius;
        let mut gain = 0.68 * self.gain * self.effect.trim() / (1. + distance * distance);
        if matches!(self.effect, Effect::Cheer | Effect::Steel) {
            // Let the arena recede behind the market's quiet intervals.
            gain /= distance.max(1.).powi(2);
        }
        gain
    }
}

// Physics snapshots can batch several ticks. The closest loud contact wins
// the shared slot, and a distant cue cannot spend it before a nearby impact.
// Process structural failures first so their brief masking interval also
// applies to contacts in the same frame. No allocation or sorting.
pub(super) fn audible(
    eye: DVec3,
    events: impl Iterator<Item = Cue>,
) -> impl Iterator<Item = (Cue, f32)> {
    let mut best: Option<(Cue, f32)> = None;
    events
        .map(Some)
        .chain(std::iter::once(None))
        .filter_map(move |event| {
            let Some(cue) = event else { return best.take() };
            let level = cue.level(eye);
            if level < 0.008 {
                return None;
            }
            if !matches!(cue.effect, Effect::Contact(..)) {
                return Some((cue, level));
            }
            if best.is_none_or(|(_, old)| level > old) {
                best = Some((cue, level));
            }
            None
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_the_loudest_audible_contact_in_a_frame_spends_a_voice() {
        let stone = Effect::Contact(Pair::Granite, Size::Block);
        let grit = Effect::Contact(Pair::Sandstone, Size::Chip);
        let events = [
            Cue::new(stone, DVec3::X * 900., 0.6),
            Cue::new(Effect::Ball, DVec3::Y, 0.3),
            Cue::new(grit, DVec3::X, 0.28),
            Cue::new(stone, DVec3::X * 290., 0.21),
        ];
        let chosen: Vec<_> = audible(DVec3::ZERO, events.into_iter())
            .map(|(cue, _)| cue.effect)
            .collect();
        assert_eq!(chosen, [Effect::Ball, grit]);
        let far = Cue::new(stone, DVec3::X * 8000., 0.24);
        assert_eq!(audible(DVec3::ZERO, [far].into_iter()).count(), 0);
    }
    #[test]
    fn city_sources_have_finite_distinct_takes_and_clean_ends() {
        let mut bank = Bank::new(|clip| clip);
        for effect in effects() {
            let cue = Cue::new(effect, DVec3::ZERO, 1.);
            assert!(cue.level(DVec3::ZERO) > 0.6);
            assert!(cue.level(DVec3::X * 5000.) < 0.05);
            let sound = bank.next(effect).clone();
            if effect != Effect::Wilhelm {
                assert_ne!(sound, *bank.next(effect));
            }
            assert_eq!(sound.sample_rate, 48000);
            assert!(sound.samples.iter().all(|v| v.abs() <= 1.));
            assert_eq!(sound.samples[0], 0.);
            assert_eq!(*sound.samples.last().unwrap(), 0.);
            assert!(sound.samples.iter().any(|v| v.abs() > 0.2));
        }
    }

    #[test]
    fn short_knocks_carry_above_the_market_without_clipping() {
        let level = |effect| Cue::new(effect, DVec3::ZERO, 0.59).level(DVec3::ZERO);
        let hit = level(Effect::Strike(Pair::WoodStone));
        assert!(hit < 1.);
        assert!(hit > 1.6 * level(Effect::Strike(Pair::GlassStone)));
        assert_eq!(hit, level(Effect::Contact(Pair::WoodStone, Size::Block)));
    }

    #[test]
    fn player_strikes_share_material_takes_but_not_the_landing_cooldown() {
        let mut bank = Bank::new(|clip| clip);
        let hit = Effect::Strike(Pair::GlassStone);
        let landing = Effect::Contact(Pair::GlassStone, Size::Block);
        let first = bank.at(landing, Duration::ZERO).unwrap().clone();
        let second = bank.at(hit, Duration::ZERO).unwrap();
        assert_ne!(&first, second);
        assert_eq!(*second, synth::clip(landing, 1));
        assert!(bank.at(Effect::Ball, Duration::from_millis(164)).is_none());
        assert!(bank.at(hit, Duration::from_millis(165)).is_some());
        assert!(bank.at(landing, Duration::from_millis(319)).is_none());
    }

    #[test]
    fn chips_are_short_and_collapses_do_not_rattle_on_every_contact() {
        let mut bank = Bank::new(|clip| clip);
        let hit = bank.at(Effect::Ball, Duration::ZERO).unwrap();
        assert!(hit.samples.len() < RATE as usize / 2);
        assert!(bank.at(Effect::Ball, Duration::from_millis(164)).is_none());
        assert!(bank.at(Effect::Ball, Duration::from_millis(165)).is_some());
        let collapse = Cue::collapse(DVec3::ZERO).effect;
        assert_ne!(collapse, Effect::Ball);
        let start = Duration::from_millis(10);
        let rubble = bank.at(collapse, start).unwrap();
        assert!(rubble.samples.len() > RATE as usize);
        assert!(bank.at(collapse, Duration::from_millis(100)).is_none());
        assert!(bank.at(collapse, Duration::from_millis(680)).is_some());
        assert!(bank.at(Effect::Ball, Duration::from_millis(690)).is_some());
        let stone = Effect::Contact(Pair::Granite, Size::Block);
        let grit = Effect::Contact(Pair::Sandstone, Size::Chip);
        assert!(bank.at(stone, Duration::from_millis(899)).is_none());
        assert!(bank.at(stone, Duration::from_millis(900)).is_some());
        assert!(bank.at(grit, Duration::from_millis(1219)).is_none());
        assert!(bank.at(grit, Duration::from_millis(1220)).is_some());
    }

    #[test]
    fn one_ball_cannot_start_a_chorus_or_silence_the_surge() {
        let mut bank = Bank::new(|_| ());
        assert!(bank.at(Effect::Cry, Duration::ZERO).is_some());
        assert!(bank.at(Effect::Cry, Duration::from_millis(999)).is_none());
        assert!(bank.at(Effect::Rush, Duration::from_millis(999)).is_some());
        assert!(bank.at(Effect::Cry, Duration::from_secs(1)).is_some());
    }

    #[test]
    fn wilhelm_waits_for_a_gap_and_gets_the_whole_line_only_once() {
        use Duration as D;
        let mut bank = Bank::new(|clip| clip);
        assert!(bank.at(Effect::Cry, D::ZERO).is_some());
        assert!(bank.at(Effect::Wilhelm, D::from_millis(999)).is_none());
        let cry = bank.at(Effect::Wilhelm, D::from_secs(1)).unwrap();
        assert_eq!(cry.samples.len(), 60_000);
        assert!(bank.at(Effect::Cry, D::from_millis(2249)).is_none());
        assert!(bank.at(Effect::Cry, D::from_millis(2250)).is_some());
        assert!(bank.at(Effect::Wilhelm, D::from_secs(20)).is_none());
        #[cfg(feature = "foundry-audio")]
        {
            bank.reset();
            assert!(bank.at(Effect::Wilhelm, D::ZERO).is_some());
        }
    }

    #[test]
    fn short_voices_vary_before_repeating() {
        let mut bank = Bank::new(|clip| clip);
        for (effect, count) in [(Effect::Market, 6), (Effect::Cry, 8)] {
            let takes: Vec<_> = (0..count).map(|_| bank.next(effect).clone()).collect();
            assert_eq!(bank.next(effect), &takes[0]);
            for (i, sound) in takes.iter().enumerate() {
                assert!(!takes[..i].contains(sound));
                assert!(sound.samples.len() <= if effect == Effect::Cry { 48000 } else { 67200 });
            }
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
