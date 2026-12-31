//! Life along the two colonnades. Each resident reacts to nearby water,
//! so a broken tank can disturb one street while the opposite bank stays calm.
mod current;
use super::super::flood::BED;
use super::{Cue, Doll, Effect, People, motion, ragdoll};
use current::{approaching, swept};
use glam::DVec3;
use roxlap_physics::{
    DT, WaterColumn,
    checkpoint::{Reader, Writer},
};
use roxlap_scene::{Grid, GridId, Scene};
use serde::{Deserialize, Serialize};
use std::{
    f64::consts::{FRAC_PI_2, PI},
    io,
};

pub(super) const COUNT: usize = 20;
const GROUND: f64 = BED as f64;

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Harbour {
    runners: [Option<Flight>; COUNT],
}

#[derive(Serialize, Deserialize)]
struct Flight {
    start: DVec3,
    steps: u16,
    stopped: bool,
}

impl Flight {
    fn distance(&self, previous: bool) -> f64 {
        let t = self
            .steps
            .saturating_sub(u16::from(previous && !self.stopped));
        f64::from(t) * 0.58
    }

    fn actor(&self, tick: u32, previous: bool) -> motion::Actor {
        let d = self.distance(previous);
        let at = self.start - DVec3::X * d;
        let actor = motion::standing(at.x, at.y, at.z, PI);
        let pace = if self.stopped { 0. } else { 1.25 };
        motion::stride(actor, d, pace).alarmed(f64::from(tick) * 0.12)
    }

    fn advance(&mut self, grid: &Grid) {
        let next = self.start - DVec3::X * (self.distance(false) + 5.);
        if next.x < -270.
            || [4., 14., 22.]
                .into_iter()
                .any(|z| grid.voxel_solid((next - DVec3::Z * z).floor().as_ivec3()))
        {
            self.stopped = true;
        }
        if !self.stopped {
            self.steps += 1;
        }
    }

    fn valid(&self) -> bool {
        self.start.is_finite()
            && self.start.z == GROUND
            && self.start.x.abs() < 288.
            && self.start.y.abs() < 192.
            && self.steps < 1024
    }
}

// Patrons facing one another, then ten walkers and two patrolling guards.
// Routes stay in the alleys between the authored building envelopes.
fn local(i: usize, tick: u32) -> motion::Actor {
    let t = f64::from(tick) * DT;
    if i < 8 {
        let (x, y) = [(-45., -39.), (-45., 39.), (3., -37.), (3., 37.)][i % 4];
        let sign = if i < 4 { 1. } else { -1. };
        let person = motion::standing(x, y - sign * 8., GROUND, sign * FRAC_PI_2);
        return motion::gesture(person, t * 2.7 + i as f64 * 1.83);
    }
    let (x, y, r, speed) = ROUTES[i - 8];
    let phase = t * speed + i as f64 * 2.21;
    let yaw = FRAC_PI_2 * (1. - (phase.cos() * 7.).tanh());
    let offset = r * phase.sin();
    motion::stride(
        motion::standing(x + offset, y, GROUND, yaw),
        offset,
        phase.cos(),
    )
}

const ROUTES: [(f64, f64, f64, f64); COUNT - 8] = [
    (-74., -12., 53., 0.44),
    (-83., 21., 46., 0.42),
    (117., -2., 39., 0.56),
    (179., 12., 26., 0.72),
    (-174., -72., 32., 0.51),
    (-174., 72., 34., 0.47),
    (111., -75., 64., 0.33),
    (110., 75., 56., 0.39),
    (42., -53., 30., 0.59),
    (42., 53., 30., 0.68),
    (-155., -98., 76., 0.30),
    (-141., 98., 82., 0.29),
];

impl Harbour {
    pub(super) fn actor(&self, i: usize, clock: u32, now: u32) -> motion::Actor {
        self.runners[i]
            .as_ref()
            .map_or_else(|| local(i, clock), |run| run.actor(clock, clock != now))
    }
}

impl People {
    pub(in crate::props::city) fn port() -> Self {
        Self {
            harbour: Some(Box::default()),
            ..Self::default()
        }
    }

    pub(in crate::props::city) fn save_port(&self, out: &mut Writer) -> io::Result<()> {
        out.write(self)?;
        out.write(self.harbour.as_ref().unwrap())
    }

    pub(in crate::props::city) fn load_port(input: &mut Reader) -> io::Result<Self> {
        let mut people = input.read::<Self>()?.checked()?;
        let harbour = input.read::<Harbour>()?;
        if !harbour.runners.iter().flatten().all(Flight::valid)
            || people.down[COUNT..].iter().any(Option::is_some)
        {
            return Err(io::Error::other("invalid port residents"));
        }
        people.harbour = Some(Box::new(harbour));
        Ok(people)
    }

    #[cfg(test)]
    pub(crate) fn fallen(&self) -> usize {
        self.down.iter().flatten().count()
    }

    pub(in crate::props::city) fn advance_port(
        &mut self,
        scene: &Scene,
        base: GridId,
        water: impl Fn(DVec3) -> Option<WaterColumn>,
        out: &mut Vec<Cue>,
    ) {
        let grid = scene.grid(base).unwrap();
        let rubble = self.rubble.and_then(|id| scene.grid(id));
        self.clock = self.clock.wrapping_add(1);
        for i in 0..COUNT {
            if let Some(doll) = &mut self.down[i] {
                doll.drift(&water);
                doll.step_on(&mut self.supports, grid, rubble);
            } else {
                self.evacuate(i, grid, &water, out);
            }
        }
        if !self.alarm {
            self.market(out);
        }
    }

    fn evacuate(
        &mut self,
        i: usize,
        grid: &Grid,
        water: &impl Fn(DVec3) -> Option<WaterColumn>,
        out: &mut Vec<Cue>,
    ) {
        let actor = self.actor(i, self.clock);
        let at = actor.at;
        let current = water(at);
        if swept(current) || !actor.supported(grid) {
            let gust = current.map_or(DVec3::ZERO, |c| {
                (c.velocity * DT * 0.78).clamp_length_max(1.7)
            });
            self.fall(i, &actor, gust, out);
            return;
        }
        let run = &mut self.harbour.as_mut().unwrap().runners[i];
        if let Some(flight) = run {
            flight.advance(grid);
        } else if approaching(at, water) {
            *run = Some(Flight {
                start: at,
                steps: 0,
                stopped: false,
            });
            self.alarm = true;
            if i.is_multiple_of(3) {
                out.push(Cue::new(Effect::Cry, at - DVec3::Z * 19., 0.48));
            }
        }
    }
}

impl Doll {
    // Change Verlet velocity, leaving the bone solver and all contact
    // projections in charge of the actual displacement.
    fn drift(&mut self, water: &impl Fn(DVec3) -> Option<WaterColumn>) {
        let mut wet = false;
        for (i, (at, prev)) in self.now.0.iter().zip(&mut self.prev.0).enumerate() {
            if let Some(column) = water(*at) {
                wet |= current::pull(column, ragdoll::radius(i), *at, prev);
            }
        }
        if wet {
            self.wake();
        }
    }
}

#[cfg(test)]
impl super::Pose {
    pub(crate) fn head(self) -> DVec3 {
        self.0[2]
    }
    pub(crate) fn pelvis(self) -> DVec3 {
        self.0[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::props::city::flood;

    #[test]
    fn dry_routes_clear_the_port_for_a_full_patrol() {
        let (scene, _, _) = flood::build().unwrap();
        let grid = scene.grids().next().unwrap().1;
        for tick in (0..1500).step_by(5) {
            for i in 0..COUNT {
                let actor = local(i, tick);
                assert!(actor.supported(grid));
                for joint in &actor.pose().0[..3] {
                    assert!(
                        !grid.voxel_solid(joint.floor().as_ivec3()),
                        "route {i} at {tick}: {joint:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_doll_rises_and_drifts_with_the_local_current() {
        let (scene, _, _) = flood::build().unwrap();
        let grid = scene.grids().next().unwrap().1;
        let mut supports = roxlap_physics::MovingSupports::default();
        let pose = motion::standing(10., 0., GROUND, PI).pose();
        let mut doll = Doll::new(&pose, pose, DVec3::ZERO, 0);
        let channel = |_| Some(WaterColumn::new(GROUND - 41., GROUND, DVec3::NEG_X * 65.));
        for _ in 0..150 {
            doll.drift(&channel);
            doll.step_on(&mut supports, grid, None);
        }
        let p = doll.now.pelvis();
        assert!(doll.valid() && p.x < -45. && p.z < GROUND - 23., "{p:?}");
        let before = doll.prev;
        doll.drift(&|_| None);
        assert_eq!(before, doll.prev);
    }

    #[test]
    fn a_running_person_stops_before_a_wall() {
        let (scene, _, _) = flood::build().unwrap();
        let grid = scene.grids().next().unwrap().1;
        let mut run = Flight {
            start: DVec3::new(0., -50., GROUND),
            steps: 0,
            stopped: false,
        };
        run.advance(grid);
        assert!(run.distance(false) > run.distance(true));
        for _ in 0..400 {
            run.advance(grid);
        }
        assert!(run.stopped && run.distance(false) < 100.);
        assert_eq!(run.distance(false), run.distance(true));
    }
}
