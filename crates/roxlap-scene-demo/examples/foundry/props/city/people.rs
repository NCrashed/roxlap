//! The actors share a fixed-step clock with the wave. Scripted and falling
//! bodies publish the same skeleton, including during the handoff.
pub(crate) mod costume;
mod debris;
mod grip;
mod harbour;
pub(crate) use grip::Grip;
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
    // Port choreography has its own checkpoint record. Helios keeps its
    // original byte layout and its own arena/market schedule.
    #[serde(skip)]
    harbour: Option<Box<harbour::Harbour>>,
    clock: u32,
    alarm: bool,
    down: [Option<Box<Doll>>; N],
    // A projectile can intersect a moving limb for several successive steps.
    #[serde(skip)]
    hit_by_shot: [bool; N],
    #[serde(skip)]
    moving: Vec<(usize, roxlap_physics::BodyState)>,
    #[serde(skip)]
    supports: roxlap_physics::MovingSupports<15>,
    #[serde(skip)]
    rubble: Option<roxlap_scene::GridId>,
}

impl People {
    fn count(&self) -> usize {
        if self.harbour.is_some() {
            harbour::COUNT
        } else {
            N
        }
    }

    pub fn poses(&self) -> Vec<Pose> {
        (0..self.count()).map(|i| self.pose(i)).collect()
    }
    pub fn checked(self) -> io::Result<Self> {
        if self.down.iter().flatten().all(|d| d.valid()) {
            Ok(self)
        } else {
            Err(io::Error::other("invalid resident skeleton"))
        }
    }

    pub fn new_shot(&mut self) {
        self.hit_by_shot.fill(false);
    }

    // One impulse per actor for this shot, including on an already fallen doll.
    pub fn strike(
        &mut self,
        scene: &roxlap_scene::Scene,
        from: DVec3,
        to: DVec3,
        out: &mut Vec<Cue>,
    ) -> bool {
        let travel = to - from;
        if travel.length() < 2. * crate::play::SCALE * roxlap_physics::DT {
            return false;
        }
        let mut hit = false;
        for i in 0..self.count() {
            if self.hit_by_shot[i] {
                continue;
            }
            let now = self.pose(i);
            if let Some(at) = now.contact(scene, from, travel) {
                self.hit_by_shot[i] = true;
                hit = true;
                self.knock(i, at, travel, out);
            }
        }
        hit
    }

    fn actor(&self, i: usize, clock: u32) -> motion::Actor {
        if let Some(port) = &self.harbour {
            return port.actor(i, clock, self.clock);
        }
        if (12..=13).contains(&i)
            && let Some(opponent) = &self.down[25 - i]
        {
            let elapsed = u32::from(opponent.age).saturating_sub(self.clock.wrapping_sub(clock));
            return motion::stand_down(i, clock, elapsed);
        }
        motion::actor(i, clock, self.alarm)
    }

    fn pose(&self, i: usize) -> Pose {
        self.down[i]
            .as_ref()
            .map_or_else(|| self.actor(i, self.clock).pose(), |body| body.now)
    }

    fn knock(&mut self, i: usize, at: DVec3, travel: DVec3, out: &mut Vec<Cue>) {
        if let Some(body) = &mut self.down[i] {
            body.kick(at, travel);
            return;
        }
        let prev = self.actor(i, self.clock.wrapping_sub(1)).pose();
        let mut doll = Doll::new(&self.pose(i), prev, DVec3::ZERO, i);
        doll.kick(at, travel);
        self.down[i] = Some(Box::new(doll));
        out.push(fall_voice(i, self.clock, at).unwrap_or(Cue::new(Effect::Cry, at, 0.46)));
    }

    pub(super) fn advance_city(
        &mut self,
        scene: &roxlap_scene::Scene,
        base: roxlap_scene::GridId,
        wave: Option<usize>,
        front: Option<&super::pressure::Front>,
        sounds: &mut Vec<Cue>,
    ) {
        let rubble = self.rubble.and_then(|id| scene.grid(id));
        self.advance_on(scene.grid(base).unwrap(), rubble, wave, front, sounds);
    }

    fn advance_on(
        &mut self,
        ground: &Grid,
        rubble: Option<&Grid>,
        wave: Option<usize>,
        front: Option<&super::pressure::Front>,
        sounds: &mut Vec<Cue>,
    ) {
        self.clock = self.clock.wrapping_add(1);
        self.alarm = wave.is_some_and(|t| t >= 150);
        for i in 0..self.count() {
            if let Some(doll) = &mut self.down[i] {
                doll.step_on(&mut self.supports, ground, rubble);
            } else {
                self.act(i, ground, wave, front, sounds);
            }
        }
        self.ambience(sounds);
    }

    fn act(
        &mut self,
        i: usize,
        ground: &Grid,
        wave: Option<usize>,
        front: Option<&super::pressure::Front>,
        sounds: &mut Vec<Cue>,
    ) {
        let actor = self.actor(i, self.clock);
        let away = (actor.at - VENT).with_z(0.);
        let arrival = arrival_at(actor.at);
        let exposure = match (wave, front) {
            (Some(t), Some(flow)) if (arrival..arrival + 24).contains(&t) => {
                flow.exposure(actor.at - DVec3::Z * 14.)
            }
            (Some(t), None) if t >= arrival => 1.,
            _ => 0.,
        };
        let swept = exposure > 0.025;
        if swept || !actor.supported(ground) {
            let gust = if swept {
                away.normalize_or_zero() * exposure.sqrt()
            } else {
                DVec3::ZERO
            };
            self.fall(i, &actor, gust, sounds);
            return;
        }
        // A single call at a time, starting uphill and reaching the
        // stands last. The wave can catch a speaker before their turn.
        if let Some(tick) = wave
            && let Some(gain) = warning(i, tick)
        {
            sounds.push(Cue::new(Effect::Cry, actor.at - DVec3::Z * 18., gain));
        }
    }

    fn fall(&mut self, i: usize, actor: &motion::Actor, gust: DVec3, out: &mut Vec<Cue>) {
        let before = self.actor(i, self.clock.wrapping_sub(1)).pose();
        self.down[i] = Some(Box::new(Doll::new(&actor.pose(), before, gust, i)));
        out.extend(fall_voice(i, self.clock, actor.at - DVec3::Z * 18.));
    }

    fn market(&self, out: &mut Vec<Cue>) {
        let tick = self.clock;
        // A vendor calls out, then a different stall or customer answers.
        // Leave quiet gaps even when the camera is inside the market.
        let turns = [(1, 0), (102, 5), (241, 3), (355, 7), (523, 1), (637, 6)];
        if let Some(&(_, i)) = turns.iter().find(|&&(t, _)| t == tick % 789)
            && self.down[i].is_none()
        {
            let at = self.actor(i, tick).at - DVec3::Z * 21.;
            out.push(Cue::new(
                Effect::Market,
                at,
                if i < 4 { 0.26 } else { 0.19 },
            ));
        }
    }

    fn ambience(&self, out: &mut Vec<Cue>) {
        if self.alarm {
            return;
        }
        let tick = self.clock;
        self.market(out);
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

// Roll once on the transition to a doll. The fixed clock makes replay
// deterministic without storing RNG state in a saved city.
fn fall_voice(actor: usize, clock: u32, at: DVec3) -> Option<Cue> {
    (super::coast::grain(actor as i32, clock as i32) < 16).then_some(Cue::new(
        Effect::Wilhelm,
        at,
        0.64,
    ))
}

fn warning(actor: usize, tick: usize) -> Option<f32> {
    match (tick, actor) {
        (178, 8) | (409, 1) | (684, 12) => Some(0.39),
        (254, 5) | (593, 7) | (757, 16) => Some(0.31),
        (340, 9) | (503, 10) => Some(0.43),
        _ => None,
    }
}
