//! Shared simulation for the window and the headless traversal tests.
use crate::{
    architecture,
    props::{Kind, Works},
};
use glam::DVec3;
use roxlap_core::Camera;
use roxlap_physics::{Anchor, Body, BodyId, Config, DT, Hit, PhysicsWorld, Shape};
use roxlap_scene::Scene;
use std::io;

const MASS: f64 = 72.;
const START: DVec3 = DVec3::new(-143., 0., 146.);
const SCALE: f64 = 16.;
const HALF_HEIGHT: f64 = 14.;
const REACH: f64 = 5. * SCALE;

#[derive(Default)]
pub struct Controls {
    pub forward: f64,
    pub right: f64,
    pub jump: bool,
    pub release: bool,
    pub push: f64,
}

pub struct Playground {
    pub scene: Scene,
    world: PhysicsWorld,
    pub works: Works,
    walker: BodyId,
    pub yaw: f64,
    pub pitch: f64,
    driven: bool,
}
fn walker(world: &mut PhysicsWorld) -> io::Result<BodyId> {
    world.spawn(Body {
        shape: Shape::UprightCapsule {
            radius: 5.,
            half_segment: HALF_HEIGHT - 5.,
        },
        ..Body::ball(START, 5., MASS)
    })
}

impl Playground {
    pub fn new() -> io::Result<Self> {
        let scene = architecture::build();
        let mut world = PhysicsWorld::new(Config {
            units_per_meter: SCALE,
            max_in_flight: 4,
            ..Config::default()
        })?;
        let works = Works::install(&mut world)?;
        let walker = walker(&mut world)?;
        let p = Self {
            scene,
            world,
            works,
            walker,
            yaw: 0.,
            pitch: 0.03,
            driven: false,
        };
        Ok(p)
    }
    pub fn sync(
        &self,
        r: &mut roxlap_render::SceneRenderer,
        instances: &[roxlap_render::SpriteInstanceId],
    ) {
        self.works.sync(&self.world, r, instances);
    }

    fn centre(&self) -> DVec3 {
        self.world.body(self.walker).unwrap().position
    }
    pub fn camera(&self) -> Camera {
        Camera::from_yaw_pitch(
            (self.centre() - DVec3::Z * 11.).to_array(),
            self.yaw,
            self.pitch,
        )
    }
    fn target(&self) -> Option<(BodyId, Hit)> {
        let cam = self.camera();
        let hit = self
            .world
            .ray(cam.pos.into(), cam.forward.into(), REACH, Some(self.walker))?;
        Some((hit.body?, hit))
    }
    pub fn aimed(&self) -> Option<Kind> {
        self.works.kind(self.target()?.0)
    }

    pub fn can_release(&self) -> bool {
        self.works.latch.is_some()
            && self.centre().x > 106.
            && self
                .centre()
                .distance(DVec3::new(f64::from(architecture::HAMMER_X), 0., 150.))
                < 68.
    }

    fn drive(&mut self, input: &mut Controls) -> io::Result<()> {
        if std::mem::take(&mut input.release)
            && self.can_release()
            && let Some(latch) = self.works.latch.take()
        {
            self.world.disconnect(latch);
        }
        let player = self.world.body(self.walker).unwrap();
        let (s, c) = self.yaw.sin_cos();
        let dir = DVec3::new(
            input.forward * c - input.right * s,
            input.forward * s + input.right * c,
            0.,
        );
        let wish = dir.clamp_length_max(1.) * 3.6 * SCALE;
        let grounded = self
            .world
            .ray(
                player.position,
                DVec3::Z,
                HALF_HEIGHT + 1.5,
                Some(self.walker),
            )
            .is_some_and(|hit| hit.normal.z < -0.65);
        let mut change = (wish - player.velocity.with_z(0.))
            .clamp_length_max(if grounded { 28. } else { 6. } * DT * SCALE);
        if std::mem::take(&mut input.jump) && grounded {
            change.z = -4.4 * SCALE;
        }
        if change.length_squared() > 1e-8 {
            self.world.apply_impulse(self.walker, change * MASS)?;
        }
        let push = std::mem::take(&mut input.push);
        if push != 0.
            && let Some((id, hit)) = self.target()
        {
            let impulse = DVec3::from_array(self.camera().forward) * push * 78. * SCALE;
            self.world.apply_impulse_at(id, impulse, hit.point)?;
        }
        Ok(())
    }

    pub fn tick(&mut self, input: &mut Controls) -> io::Result<bool> {
        // Never repeat a jump or a drive impulse on a stalled tick.
        if !self.driven {
            self.drive(input)?;
            self.driven = true;
        }
        let nearby = Anchor {
            center: self.centre(),
            radius: 115.,
        };
        if !self.world.step(&self.scene, &[nearby])?.advanced {
            return Ok(false);
        }
        self.driven = false;
        if self.centre().z > 212. {
            self.world.remove(self.walker);
            self.walker = walker(&mut self.world)?;
            self.yaw = 0.;
            self.pitch = 0.03;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(p: &mut Playground, c: &mut Controls, n: usize) {
        let start = std::time::Instant::now();
        for _ in 0..n {
            while !p.tick(c).unwrap() {
                assert!(start.elapsed().as_secs() < 15);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }
    #[test]
    fn walk_across_loaded_planks_push_gate_and_find_balance_beam() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 180);
        let ground = |p: &Playground| {
            p.world
                .ray(DVec3::new(4., 0., 110.), DVec3::Z, 70., Some(p.walker))
                .unwrap()
        };
        let rest = ground(&p);
        assert_eq!(p.works.kind(rest.body.unwrap()), Some(Kind::Deck));
        c.forward = 1.;
        run(&mut p, &mut c, 155);
        let loaded = ground(&p);
        assert!(p.centre().x.abs() < 9. && p.centre().z < 163.);
        assert!(loaded.point.z > rest.point.z + 0.12);
        run(&mut p, &mut c, 80);
        assert!(p.centre().x > 65., "{:?}", p.centre());
        assert_eq!(p.aimed(), Some(Kind::Gate));
        c.push = 1.;
        let door = p.target().unwrap().0;
        run(&mut p, &mut c, 54);
        assert!(p.world.body(door).unwrap().rotation.to_scaled_axis().z < -1.);
        assert!(p.centre().x > 107., "{:?}", p.centre());
        p.yaw = 0.0;
        p.pitch = 0.30;
        assert_eq!(p.aimed(), Some(Kind::Balance));
        let beam = p.target().unwrap().0;
        c.forward = 0.;
        assert!(p.can_release());
        let cargo = p
            .world
            .ray(
                DVec3::new(f64::from(architecture::HAMMER_X), -20., 95.),
                DVec3::Z,
                60.,
                None,
            )
            .unwrap()
            .body
            .unwrap();
        assert_eq!(p.works.kind(cargo), Some(Kind::Cargo));
        let initial = p.world.body(cargo).unwrap().position.z;
        let mut peak = initial;
        let mut angle = 0_f64;
        c.release = true;
        for _ in 0..100 {
            run(&mut p, &mut c, 1);
            peak = peak.min(p.world.body(cargo).unwrap().position.z);
            angle = angle.max(p.world.body(beam).unwrap().rotation.to_scaled_axis().x);
        }
        assert!(!p.can_release());
        assert!(angle > 0.15, "{angle}");
        assert!(initial - peak > 12., "launch {}", initial - peak);
    }
    #[test]
    fn bell_and_cargo_are_reachable_and_movable_from_spawn() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 90);
        for (yaw, kind) in [(-0.61, Kind::Bell), (0.51, Kind::Cargo)] {
            p.yaw = yaw;
            assert_eq!(p.aimed(), Some(kind));
            let (id, _) = p.target().unwrap();
            let start = p.world.body(id).unwrap().position;
            c.push = if kind == Kind::Bell { -1. } else { 1. };
            run(&mut p, &mut c, 18);
            let dx = p.world.body(id).unwrap().position.x - start.x;
            if kind == Kind::Bell {
                assert!(dx < -2.);
            } else {
                assert!(dx > 2.);
            }
        }
    }

    #[test]
    fn jump_then_walk_off_the_ledge_and_respawn() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 10);
        c.jump = true;
        run(&mut p, &mut c, 20);
        assert!(p.centre().z < START.z - 10.);
        run(&mut p, &mut c, 60);
        assert!((p.centre().z - START.z).abs() < 0.1);
        c.forward = -1.;
        let first = p.walker;
        for _ in 0..110 {
            run(&mut p, &mut c, 1);
            if p.walker != first {
                break;
            }
        }
        assert!(p.world.body(first).is_none());
        assert_eq!(p.centre(), START);
    }
}
