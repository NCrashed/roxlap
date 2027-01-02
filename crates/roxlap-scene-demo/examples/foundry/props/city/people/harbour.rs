//! Life along the two colonnades. Each resident reacts to nearby water,
//! so a broken tank can disturb one street while the opposite bank stays calm.
mod current;
mod escape;
use super::super::flood::BED;
use super::{Cue, Doll, Effect, People, motion, ragdoll};
use current::{approaching, swept};
use escape::{Flight, Routes};
use glam::DVec3;
use roxlap_physics::{
    DT, WaterColumn,
    checkpoint::{Reader, Writer},
};
use roxlap_scene::{Grid, GridId, Scene};
use serde::{Deserialize, Serialize};
use std::{f64::consts::FRAC_PI_2, io};

pub(super) const COUNT: usize = 20;
const GROUND: f64 = BED as f64;

#[derive(Default, Serialize, Deserialize)]
pub(super) struct Harbour {
    runners: [Option<Flight>; COUNT],
    #[serde(skip)]
    routes: Routes,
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
    pub(in crate::props::city) fn port(grid: &Grid) -> Self {
        Self {
            harbour: Some(Box::new(Harbour {
                routes: Routes::new(grid),
                ..Harbour::default()
            })),
            ..Self::default()
        }
    }

    pub(in crate::props::city) fn save_port(&self, out: &mut Writer) -> io::Result<()> {
        out.write(self)?;
        out.write(self.harbour.as_ref().unwrap())
    }

    pub(in crate::props::city) fn restore_port(
        &mut self,
        input: &mut Reader,
        version: u32,
    ) -> io::Result<()> {
        let mut people = input.read::<Self>()?.checked()?;
        let mut harbour = if version == 4 {
            Harbour {
                runners: escape::upgrade(input.read()?),
                ..Harbour::default()
            }
        } else {
            input.read::<Harbour>()?
        };
        if !harbour.runners.iter().flatten().all(Flight::valid)
            || people.down[COUNT..].iter().any(Option::is_some)
        {
            return Err(io::Error::other("invalid port residents"));
        }
        harbour.routes = std::mem::take(&mut self.harbour.as_mut().unwrap().routes);
        people.harbour = Some(Box::new(harbour));
        *self = people;
        Ok(())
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
        self.advance_street(scene, base, water, out, true);
    }
    pub(in crate::props::city) fn advance_dune(
        &mut self,
        scene: &Scene,
        base: GridId,
        water: impl Fn(DVec3) -> Option<WaterColumn>,
        out: &mut Vec<Cue>,
    ) {
        self.advance_street(scene, base, water, out, false);
    }
    fn advance_street(
        &mut self,
        scene: &Scene,
        base: GridId,
        water: impl Fn(DVec3) -> Option<WaterColumn>,
        out: &mut Vec<Cue>,
        buoyant: bool,
    ) {
        let grid = scene.grid(base).unwrap();
        let rubble = self.rubble.and_then(|id| scene.grid(id));
        self.clock = self.clock.wrapping_add(1);
        if !buoyant && self.clock.is_multiple_of(60) {
            self.harbour.as_mut().unwrap().routes = Routes::avoiding(grid, |p| swept(water(p)));
        }
        for i in 0..COUNT {
            if let Some(doll) = &mut self.down[i] {
                if buoyant {
                    doll.drift(&water);
                }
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
        let harbour = self.harbour.as_mut().unwrap();
        let run = &mut harbour.runners[i];
        if let Some(flight) = run {
            flight.advance(grid, &harbour.routes);
        } else if approaching(at, water) {
            *run = Some(Flight::new(at));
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
    use std::f64::consts::PI;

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
    fn evacuees_can_climb_the_steps_and_pass_between_temple_columns() {
        let (scene, _, _) = flood::build().unwrap();
        let grid = scene.grids().next().unwrap().1;
        let routes = Routes::new(grid);
        for y in [0., -12., 21., -30.] {
            let mut runner = Flight::new(DVec3::new(-135., y, GROUND));
            for tick in 0..300 {
                runner.advance(grid, &routes);
                let actor = runner.actor(tick, false);
                assert!(actor.supported(grid));
                for joint in &actor.pose().0[..3] {
                    assert!(
                        !grid.voxel_solid(joint.floor().as_ivec3()),
                        "intersected {joint:?}"
                    );
                }
            }
            let at = runner.actor(300, false).at;
            assert!(at.x < -178. && at.z == GROUND - 6., "from {y}: {at:?}");
        }
    }
    #[test]
    fn v4_runners_resume_at_their_last_westward_step() {
        #[derive(Serialize)]
        struct RunnerV4 {
            start: DVec3,
            steps: u16,
            stopped: bool,
        }
        let (scene, _, _) = flood::build().unwrap();
        let grid = scene.grids().next().unwrap().1;
        let mut people = People::port(grid);
        let before = people.poses();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v4");
        let mut out = Writer::create(&path).unwrap();
        out.write(&people).unwrap();
        let mut old: [Option<RunnerV4>; COUNT] = std::array::from_fn(|_| None);
        old[0] = Some(RunnerV4 {
            start: DVec3::new(-8., 0., GROUND),
            steps: 100,
            stopped: true,
        });
        old[1] = Some(RunnerV4 {
            start: DVec3::new(-15., 12., GROUND),
            steps: 50,
            stopped: false,
        });
        out.write(&old).unwrap();
        out.commit().unwrap();
        let mut saved = Reader::open(&path).unwrap();
        people.restore_port(&mut saved, 4).unwrap();
        saved.finish().unwrap();
        assert_eq!(&people.poses()[2..], &before[2..]);
        assert!((people.actor(0, 0).at.x + 66.).abs() < 1e-8);
        assert!((people.actor(1, 0).at.x + 44.).abs() < 1e-8);
        assert!((people.actor(1, u32::MAX).at.x + 43.42).abs() < 1e-8);
    }

    #[test]
    fn each_patrol_has_a_dry_route_out_of_the_floodplain_or_up_the_temple() {
        let (scene, _, _) = flood::build().unwrap();
        let grid = scene.grids().next().unwrap().1;
        let routes = Routes::new(grid);
        for tick in [0, 250, 500, 700] {
            for i in 0..COUNT {
                let from = local(i, tick).at;
                let mut flight = Flight::new(from);
                for _ in 0..1050 {
                    flight.advance(grid, &routes);
                }
                let at = flight.actor(1000, false).at;
                assert!(
                    at.x <= -259. || (at.x < -176. && at.z == GROUND - 6.),
                    "route {i} tick {tick} {from:?} to {at:?}"
                );
            }
        }
    }
}
