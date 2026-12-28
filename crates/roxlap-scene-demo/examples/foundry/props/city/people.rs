//! The actors share a fixed-step clock with the wave. Scripted and falling
//! bodies publish the same skeleton, including during the handoff.
pub(crate) mod costume;
mod motion;
mod ragdoll;
#[cfg(test)]
mod tests;

use super::eruption::{VENT, arrival_at};
use crate::sound::city::{Cue, Effect};
use glam::DVec3;
use ragdoll::Doll;
use roxlap_scene::Grid;
use serde::{Deserialize, Serialize};
use std::io;

// Four stallholders, four customers, four walkers, two fighters, eighteen fans.
const N: usize = 32;
const SAND: DVec3 = DVec3::new(89., 326., 122.);
const BOUT: u32 = 84;
const CLASH: u32 = 36;

// Pelvis, neck, head, then triples for the arms and legs, left first.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
pub(crate) struct Pose([DVec3; 15]);

#[derive(Default, Serialize, Deserialize)]
pub(crate) struct People {
    clock: u32,
    alarm: bool,
    down: [Option<Box<Doll>>; N],
}

impl People {
    pub fn poses(&self) -> Vec<Pose> {
        (0..N)
            .map(|i| {
                self.down[i].as_ref().map_or_else(
                    || motion::actor(i, self.clock, self.alarm).pose(),
                    |body| body.now,
                )
            })
            .collect()
    }
    pub fn checked(self) -> io::Result<Self> {
        if self.down.iter().flatten().all(|d| d.valid()) {
            Ok(self)
        } else {
            Err(io::Error::other("invalid Helios skeleton"))
        }
    }

    // Sweep the actual Rapier displacement. A stopped shot or one waiting
    // for a terrain page cannot trip a passer-by.
    pub fn strike(
        &mut self,
        scene: &roxlap_scene::Scene,
        from: DVec3,
        to: DVec3,
        out: &mut Vec<Cue>,
    ) {
        let travel = to - from;
        if travel.length() < 2. * crate::play::SCALE * roxlap_physics::DT {
            return;
        }
        for (i, body) in self.down.iter_mut().enumerate() {
            if body.is_some() {
                continue;
            }
            let now = motion::actor(i, self.clock, self.alarm).pose();
            if let Some(at) = now.contact(scene, from, travel) {
                let prev = motion::actor(i, self.clock.wrapping_sub(1), self.alarm).pose();
                let mut doll = Doll::new(&now, prev, DVec3::ZERO, i);
                doll.kick(at, travel);
                *body = Some(Box::new(doll));
                out.push(Cue::new(Effect::Cry, at, 0.46));
            }
        }
    }

    pub fn advance(&mut self, ground: &Grid, wave: Option<usize>, sounds: &mut Vec<Cue>) {
        self.clock = self.clock.wrapping_add(1);
        self.alarm = wave.is_some_and(|t| t >= 150);
        for i in 0..N {
            if let Some(doll) = &mut self.down[i] {
                doll.step(ground);
            } else {
                self.act(i, ground, wave, sounds);
            }
        }
        self.ambience(sounds);
    }

    fn act(&mut self, i: usize, ground: &Grid, wave: Option<usize>, sounds: &mut Vec<Cue>) {
        let actor = motion::actor(i, self.clock, self.alarm);
        let away = (actor.at - VENT).with_z(0.);
        let front = arrival_at(actor.at);
        let swept = wave.is_some_and(|t| t >= front);
        if swept || !actor.supported(ground) {
            let gust = if swept {
                away.normalize_or_zero()
            } else {
                DVec3::ZERO
            };
            let before = motion::actor(i, self.clock.wrapping_sub(1), self.alarm).pose();
            self.down[i] = Some(Box::new(Doll::new(&actor.pose(), before, gust, i)));
        }
        if i % 3 == 0 && wave.is_some_and(|t| t + 45 + i * 3 == front) {
            sounds.push(Cue::new(Effect::Cry, actor.at - DVec3::Z * 18., 0.48));
        }
    }

    fn ambience(&self, out: &mut Vec<Cue>) {
        if self.alarm {
            return;
        }
        let tick = self.clock;
        if tick % 67 == 1 && self.down[..4].iter().any(Option::is_none) {
            let x = (tick / 67 % 4) as f64 * 24. - 30.;
            out.push(Cue::new(Effect::Market, DVec3::new(x, -75., 133.), 0.48));
        }
        if self.down[12..14].iter().any(Option::is_some) {
            return;
        }
        match tick % BOUT {
            CLASH => out.push(Cue::new(Effect::Steel, SAND - DVec3::Z * 19., 0.56)),
            44 if self.down[14..].iter().any(Option::is_none) => {
                let side = if (tick / BOUT).is_multiple_of(2) {
                    1.
                } else {
                    -1.
                };
                out.push(Cue::new(
                    Effect::Cheer,
                    SAND + DVec3::new(side * 57., 30., -32.),
                    0.48,
                ));
            }
            _ => {}
        }
    }
}
