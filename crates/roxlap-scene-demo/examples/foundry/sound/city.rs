//! Short, overlapping spatial events. No long-lived sources to strand on load.
use crate::props::city::eruption::{VENT, arrival_at};
use glam::DVec3;
use roxlap_audio::impact;
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Effect {
    Market,
    Steel,
    Cheer,
    Cry,
    Boom,
    Ash,
    Rush,
    Torrent,
    Wilhelm,
    Impact(impact::Effect),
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
        impact::Cue::collapse(at - DVec3::Z * 8.).into()
    }
}

impl From<impact::Cue> for Cue {
    fn from(hit: impact::Cue) -> Self {
        Self::new(Effect::Impact(hit.effect), hit.at, hit.gain)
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
        Effect::Ash,
        Effect::Rush,
        Effect::Torrent,
        Effect::Wilhelm,
    ]
    .into_iter()
}

pub(super) struct Bank<T> {
    city: Ambience<T>,
    impacts: impact::Bank<T>,
}

impl<T> Bank<T> {
    pub fn new(mut register: impl FnMut(SoundBuffer) -> T) -> Self {
        let city = Ambience::new(&mut register);
        let mut impacts = impact::Bank::new(register);
        impacts.mix.units_per_meter = crate::play::SCALE as f32;
        Self { city, impacts }
    }

    #[cfg(feature = "foundry-audio")]
    pub fn reset(&mut self) {
        self.city.reset();
        self.impacts.reset();
    }

    // Both live playback and the offline camera hear the same takes in
    // the same order. Only competing landings wait for the end of a frame.
    pub fn play(
        &mut self,
        eye: DVec3,
        now: Duration,
        events: impl Iterator<Item = Cue>,
        mut emit: impl FnMut(impact::Voice<'_, T>),
    ) {
        let mut frame = self.impacts.frame(eye, now);
        for cue in events {
            if let Effect::Impact(effect) = cue.effect {
                if let Some(voice) = frame.push(impact::Cue {
                    effect,
                    at: cue.at,
                    gain: cue.gain,
                }) {
                    emit(voice);
                }
            } else {
                let gain = cue.level(eye);
                if gain >= 0.008
                    && let Some(sound) = self.city.at(cue.effect, now)
                {
                    emit(impact::Voice {
                        sound,
                        at: cue.at,
                        gain,
                    });
                }
            }
        }
        if let Some(voice) = frame.finish() {
            emit(voice);
        }
    }
}

struct Takes<T> {
    effect: Effect,
    clips: Vec<T>,
    next: usize,
}

struct Ambience<T> {
    voices: Vec<Takes<T>>,
    next_cry: Duration,
    played_wilhelm: bool,
}

impl<T> Ambience<T> {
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
            played_wilhelm: false,
        }
    }
    #[cfg(feature = "foundry-audio")]
    pub fn reset(&mut self) {
        for v in &mut self.voices {
            v.next = 0;
        }
        self.next_cry = Duration::ZERO;
        self.played_wilhelm = false;
    }

    // A single ball may hit several people. A late render frame can also
    // deliver several simulation ticks together. Only consume audible takes.
    pub fn at(&mut self, kind: Effect, now: Duration) -> Option<&T> {
        let (deadline, millis) = match kind {
            Effect::Cry => (&mut self.next_cry, 1000),
            Effect::Wilhelm if self.played_wilhelm => return None,
            Effect::Wilhelm => (&mut self.next_cry, 1250),
            _ => return Some(self.next(kind)),
        };
        if now < *deadline {
            return None;
        }
        *deadline = now + Duration::from_millis(millis);
        self.played_wilhelm |= kind == Effect::Wilhelm;
        Some(self.next(kind))
    }

    fn next(&mut self, kind: Effect) -> &T {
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

impl Effect {
    fn radius(self) -> f32 {
        match self {
            Effect::Boom => 1150.,
            Effect::Ash => 520.,
            Effect::Torrent => 590.,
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
        let mut gain = 0.68 * self.gain / (1. + distance * distance);
        if matches!(self.effect, Effect::Cheer | Effect::Steel) {
            // Let the arena recede behind the market's quiet intervals.
            gain /= distance.max(1.).powi(2);
        }
        gain
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn city_ambience_and_impacts_share_the_camera_and_only_landings_wait() {
        let mut bank = Bank::new(|_| ());
        let eye = DVec3::new(1., 2., 3.);
        let at = eye + DVec3::X * 235.;
        let landing = Cue::from(impact::Cue {
            effect: impact::Effect::Contact(impact::Pair::WoodWood, impact::Size::Block),
            at,
            gain: 0.5,
        });
        let market = Cue::new(Effect::Market, eye, 0.2);
        let mut heard = vec![];
        bank.play(
            eye,
            Duration::ZERO,
            [landing, market].into_iter(),
            |voice| {
                heard.push((voice.at, voice.gain));
            },
        );
        assert_eq!(heard.len(), 2);
        assert_eq!(heard[0].0, eye);
        assert_eq!(heard[1].0, at);
        assert!((heard[1].1 - 0.68 * 0.5 * 1.48 / 2.).abs() < 1e-6);
        heard.clear();
        bank.play(
            eye,
            Duration::from_secs(1),
            [landing, Cue::collapse(eye)].into_iter(),
            |voice| {
                heard.push((voice.at, voice.gain));
            },
        );
        assert_eq!(heard.len(), 1);
        assert_eq!(heard[0].0, eye - DVec3::Z * 8.);
        #[cfg(feature = "foundry-audio")]
        {
            bank.reset();
            bank.play(eye, Duration::ZERO, [landing].into_iter(), |voice| {
                heard.push((voice.at, voice.gain));
            });
            assert_eq!(heard.len(), 2);
        }
    }

    #[test]
    fn city_sources_have_finite_distinct_takes_and_clean_ends() {
        let mut bank = Ambience::new(|clip| clip);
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
    fn one_ball_cannot_start_a_chorus_or_silence_the_surge() {
        let mut bank = Ambience::new(|_| ());
        assert!(bank.at(Effect::Cry, Duration::ZERO).is_some());
        assert!(bank.at(Effect::Cry, Duration::from_millis(999)).is_none());
        assert!(bank.at(Effect::Rush, Duration::from_millis(999)).is_some());
        assert!(bank.at(Effect::Cry, Duration::from_secs(1)).is_some());
    }

    #[test]
    fn wilhelm_waits_for_a_gap_and_gets_the_whole_line_only_once() {
        use Duration as D;
        let mut bank = Ambience::new(|clip| clip);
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
        let mut bank = Ambience::new(|clip| clip);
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
