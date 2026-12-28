//! Run missed player periods locally, after a successful dynamic step.
//! Other bodies only receive impulses from the full step.
use crate::{Anchor, BodyId, DT, PhysicsWorld, invalid, raw, rp, vec};
use glam::{DVec2, DVec3};
use roxlap_scene::Scene;
use std::io;

/// Horizontal velocity controller for a dynamic [upright capsule](crate::Shape::UprightCapsule).
/// All distances are expressed in world units.
#[derive(Clone, Copy, Debug)]
pub struct WalkerDrive {
    /// Target horizontal velocity in units per second.
    pub target: DVec2,
    /// Maximum acceleration on the ground, in units per second squared.
    pub ground_acceleration: f64,
    /// Maximum acceleration in the air, in units per second squared.
    pub air_acceleration: f64,
    /// Distance from the capsule centre to the end of the downward probe.
    pub ground_reach: f64,
}

impl WalkerDrive {
    /// Maximum extra periods per world step. Including that step this
    /// allows up to a quarter of a second of player motion at 60 Hz.
    pub const MAX_CATCH_UP: u32 = 14;

    /// Change in horizontal velocity over one fixed step.
    #[must_use]
    pub fn delta(self, velocity: DVec3, grounded: bool) -> DVec3 {
        let acceleration = if grounded {
            self.ground_acceleration
        } else {
            self.air_acceleration
        };
        (self.target - velocity.truncate())
            .clamp_length_max(acceleration * DT)
            .extend(0.)
    }

    fn validate(self) -> io::Result<()> {
        let rates = [
            self.ground_acceleration,
            self.air_acceleration,
            self.ground_reach,
        ];
        if !self.target.is_finite() || !rates.into_iter().all(|v| v.is_finite() && v >= 0.) {
            return Err(invalid("invalid walker drive"));
        }
        Ok(())
    }
}

fn grounded(sim: &rp::PhysicsWorld, id: rp::RigidBodyHandle, distance: f64) -> bool {
    // A round foot can rest on an uphill edge while the centre ray
    // falls into the lower tread. A 45° staircase can have an individual
    // contact as steep as 60° where it touches the next riser.
    let body = &sim.bodies[id];
    let foot = body.colliders()[0];
    let capsule = sim.colliders[foot].shape().as_capsule().unwrap();
    if distance >= capsule.half_height() + capsule.radius
        && sim
            .contact_pairs_with(foot)
            .flat_map(rp::ContactPair::solver_manifolds)
            .any(|m| crate::carries(m, id, 0.5))
    {
        return true;
    }
    let ray = rp::Ray::new(body.translation(), rp::Vector::Z);
    sim.cast_ray_and_get_normal(
        &ray,
        distance,
        true,
        rp::QueryFilter::default().exclude_rigid_body(id),
    )
    .is_some_and(|(_, hit)| hit.normal.z < -0.65)
}

// A rounded foot on the edge of a stair gets a downhill component from
// the normal impulse every step. Let the solver counter it at rest. Keep
// locomotion frictionless so the capsule can climb edges and slide past walls.
fn drive_capsule(
    sim: &mut rp::PhysicsWorld,
    walker: rp::RigidBodyHandle,
    drive: WalkerDrive,
    supported: bool,
    jump: f64,
) {
    let body = &mut sim.bodies[walker];
    let grip = supported && drive.target == DVec2::ZERO && jump == 0.;
    let collider = &mut sim.colliders[body.colliders()[0]];
    // Hold even the steepest supported tread (tan 60° ≈ 1.73).
    let friction = if grip { 1.8 } else { 0. };
    if collider.friction() != friction {
        collider.set_friction(friction);
        collider.set_friction_combine_rule(if grip {
            rp::CoefficientCombineRule::Max
        } else {
            rp::CoefficientCombineRule::Min
        });
        // Rapier 0.36 recycles manifolds even after set_friction. Invalidate
        // just this foot on transitions so the solver drops the old brake.
        collider.set_shape(collider.shared_shape().clone());
    }
    let mut delta = drive.delta(vec(body.linvel()), supported);
    if supported {
        delta.z = -jump;
    }
    if delta.length_squared() > 1e-8 {
        body.set_linvel(body.linvel() + raw(delta), true);
    }
}

fn neighbourhood(
    sim: &rp::PhysicsWorld,
    id: BodyId,
    shape: &rp::Collider,
    region: Anchor,
) -> (rp::PhysicsWorld, rp::RigidBodyHandle) {
    let body = &sim.bodies[id.0];
    let mut local = rp::PhysicsWorld::new();
    local.integration_parameters = sim.integration_parameters;
    local.gravity = sim.gravity;
    let capsule = rp::RigidBodyBuilder::dynamic()
        .translation(body.translation())
        .linvel(body.linvel())
        .lock_rotations()
        .ccd_enabled(true);
    let collider = rp::ColliderBuilder::new(shape.shared_shape().clone())
        .mass(body.mass())
        .friction(0.)
        .friction_combine_rule(rp::CoefficientCombineRule::Min);
    let (walker, _) = local.insert(capsule, collider);
    let bounds = rp::Aabb::from_half_extents(raw(region.center), rp::Vector::splat(region.radius));
    let filter = rp::QueryFilter::default()
        .exclude_rigid_body(id.0)
        .exclude_sensors();
    for (_, obstacle) in sim.intersect_aabb_conservative(bounds, filter) {
        let fixed = rp::ColliderBuilder::new(obstacle.shared_shape().clone())
            .friction(obstacle.friction())
            .friction_combine_rule(obstacle.friction_combine_rule())
            .position(*obstacle.position());
        local.insert_collider(fixed, None);
    }
    (local, walker)
}

impl PhysicsWorld {
    /// Drive an upright capsule before one world step. A positive `jump`
    /// adds upward speed only on support. Pass zero to stay on the ground.
    /// A stopped walker uses friction to hold its footing on stair edges.
    /// Returns false for a missing or disabled body.
    ///
    /// # Errors
    /// Rejects invalid drive settings, jump speeds and non-capsule bodies.
    pub fn drive_walker(&mut self, id: BodyId, drive: WalkerDrive, jump: f64) -> io::Result<bool> {
        drive.validate()?;
        if !jump.is_finite() || jump < 0. {
            return Err(invalid("invalid walker jump speed"));
        }
        let Some(body) = self.sim.bodies.get(id.0).filter(|b| b.is_enabled()) else {
            return Ok(false);
        };
        self.walker_shape(body)?;
        let supported = grounded(&self.sim, id.0, drive.ground_reach);
        drive_capsule(&mut self.sim, id.0, drive, supported, jump);
        Ok(true)
    }

    /// Advance only an upright capsule over missed fixed periods immediately
    /// after a full world step, before editing the scene. The full step owns
    /// jumping and two-way impulses. The extra steps share nearby shapes at
    /// their last solved poses and use the same gravity, contact solver and CCD.
    /// No time advances for other bodies, impacts or destruction budgets.
    ///
    /// Returns false for a missing or inactive walker or if the swept region
    /// is still streaming. Callers should discard that debt.
    ///
    /// # Errors
    /// Rejects invalid drive settings, other shapes and more than 14 extra
    /// periods (a quarter of a second including the full step).
    pub fn catch_up_walker(
        &mut self,
        scene: &Scene,
        id: BodyId,
        drive: WalkerDrive,
        periods: u32,
    ) -> io::Result<bool> {
        drive.validate()?;
        if periods > WalkerDrive::MAX_CATCH_UP {
            return Err(invalid("too many player catch-up steps"));
        }
        let Some(body) = self.sim.bodies.get(id.0).filter(|b| b.is_enabled()) else {
            return Ok(false);
        };
        let (handle, region) = self.walker_region(body, drive, periods)?;
        if !self.terrain.ready_for(scene, region)? {
            return Ok(false);
        }
        if periods != 0 {
            self.replay_walk(id, handle, region, drive, periods);
        }
        Ok(true)
    }

    fn walker_shape(&self, body: &rp::RigidBody) -> io::Result<(rp::ColliderHandle, f64)> {
        let [handle] = body.colliders() else {
            return Err(invalid("expected a single walker collider"));
        };
        let collider = &self.sim.colliders[*handle];
        let Some(capsule) = collider.shape().as_capsule() else {
            return Err(invalid("expected an upright capsule"));
        };
        Ok((*handle, capsule.half_height() + capsule.radius))
    }

    fn walker_region(
        &self,
        body: &rp::RigidBody,
        drive: WalkerDrive,
        periods: u32,
    ) -> io::Result<(rp::ColliderHandle, Anchor)> {
        let (handle, half_height) = self.walker_shape(body)?;
        let seconds = f64::from(periods) * DT;
        let speed =
            body.linvel().length() + drive.target.length() + self.sim.gravity.length() * seconds;
        let region = Anchor {
            center: vec(body.translation()),
            radius: drive.ground_reach.max(half_height)
                + seconds * speed
                + self.sim.integration_parameters.length_unit * 0.01,
        };
        Ok((handle, region))
    }

    fn replay_walk(
        &mut self,
        id: BodyId,
        handle: rp::ColliderHandle,
        region: Anchor,
        drive: WalkerDrive,
        periods: u32,
    ) {
        let (mut local, walker) = neighbourhood(&self.sim, id, &self.sim.colliders[handle], region);
        for step in 0..periods {
            let supported = if step == 0 {
                grounded(&self.sim, id.0, drive.ground_reach)
            } else {
                grounded(&local, walker, drive.ground_reach)
            };
            drive_capsule(&mut local, walker, drive, supported, 0.);
            local.step();
        }
        let result = &local.bodies[walker];
        let b = &mut self.sim.bodies[id.0];
        b.set_translation(result.translation(), true);
        b.set_linvel(result.linvel(), true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Body, Config, Shape};
    use glam::IVec3;
    use roxlap_scene::{GridTransform, VoxColor};

    const DRIVE: WalkerDrive = WalkerDrive {
        target: DVec2::new(12., 0.),
        ground_reach: 1.1,
        ground_acceleration: 60.,
        air_acceleration: 12.,
    };

    fn player(world: &mut PhysicsWorld) -> BodyId {
        world
            .spawn(Body {
                shape: Shape::UprightCapsule {
                    half_segment: 0.6,
                    radius: 0.4,
                },
                velocity: DVec3::X * 12.,
                ..Body::ball(DVec3::ZERO, 0.4, 70.)
            })
            .unwrap()
    }

    fn step(world: &mut PhysicsWorld, scene: &Scene) {
        let area = Anchor {
            center: DVec3::ZERO,
            radius: 12.,
        };
        let start = std::time::Instant::now();
        while !world.pump(scene, &[area]).unwrap().is_ready() {
            assert!(start.elapsed().as_secs() < 5);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(world.step(scene, &[area]).unwrap().advanced);
    }

    #[test]
    fn drive_brakes_to_the_target_without_mutating_vertical_speed() {
        let v = DVec3::new(12.5, 0., -4.);
        assert_eq!(DRIVE.delta(v, true), DVec3::new(-0.5, 0., 0.));
        assert_eq!(DRIVE.delta(v, false), DVec3::new(-0.2, 0., 0.));
        assert_eq!(DRIVE.delta(DVec3::ZERO, true), DVec3::X);
    }

    #[test]
    fn climb_voxel_slope_from_rest_and_stop_at_wall() {
        let mut scene = Scene::new();
        let grid = scene.add_grid(GridTransform::identity());
        let solid = Some(VoxColor::rgb(190, 160, 105));
        let g = scene.grid_mut(grid).unwrap();
        for x in -18i32..=62 {
            let z = 60 - x.clamp(0, 40);
            g.set_rect(IVec3::new(x, -10, z), IVec3::new(x, 10, 64), solid);
        }
        g.set_rect(IVec3::new(56, -10, -20), IVec3::new(60, 10, 20), solid);
        let mut world = PhysicsWorld::with_paged_terrain(Config {
            units_per_meter: 16.,
            ..Default::default()
        })
        .unwrap();
        let id = world
            .spawn(Body {
                shape: Shape::UprightCapsule {
                    radius: 5.,
                    half_segment: 9.,
                },
                ..Body::ball(DVec3::new(8., 0., 34.5), 5., 70.)
            })
            .unwrap();
        let drive = WalkerDrive {
            target: DVec2::X * 57.6,
            ground_reach: 15.5,
            ground_acceleration: 448.,
            air_acceleration: 96.,
        };
        let area = Anchor {
            center: DVec3::new(20., 0., 30.),
            radius: 95.,
        };
        while !world.pump(&scene, &[area]).unwrap().is_ready() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let idle = WalkerDrive {
            target: DVec2::ZERO,
            ..drive
        };
        for _ in 0..30 {
            world.drive_walker(id, idle, 0.).unwrap();
            assert!(world.step(&scene, &[area]).unwrap().advanced);
        }
        let stop = world.body(id).unwrap().position;
        for _ in 0..120 {
            world.drive_walker(id, idle, 0.).unwrap();
            assert!(world.step(&scene, &[area]).unwrap().advanced);
        }
        assert!(
            stop.x > 7. && stop.distance(world.body(id).unwrap().position) < 0.2,
            "slid downhill at rest: {stop:?} -> {:?}",
            world.body(id).unwrap().position
        );
        for _ in 0..150 {
            world.drive_walker(id, drive, 0.).unwrap();
            assert!(world.step(&scene, &[area]).unwrap().advanced);
        }
        let at = world.body(id).unwrap().position;
        assert!(
            (50.5..51.2).contains(&at.x) && (5.8..6.2).contains(&at.z),
            "{at:?}"
        );
    }

    #[test]
    fn extra_steps_stop_at_the_wall_and_follow_a_removed_floor() {
        let mut scene = Scene::new();
        let grid = scene.add_grid(GridTransform::identity());
        let solid = Some(VoxColor::rgb(190, 160, 105));
        let g = scene.grid_mut(grid).unwrap();
        g.set_rect(IVec3::new(-2, -2, 1), IVec3::new(5, 2, 1), solid);
        g.set_rect(IVec3::new(2, -2, -3), IVec3::new(2, 2, 0), solid);
        let mut world = PhysicsWorld::with_paged_terrain(Config::default()).unwrap();
        let id = player(&mut world);
        step(&mut world, &scene);
        assert!(world.catch_up_walker(&scene, id, DRIVE, 14).unwrap());
        let pos = world.body(id).unwrap().position;
        assert!((pos.x - 1.6).abs() < 0.03 && pos.z.abs() < 0.03, "{pos:?}");
        scene
            .grid_mut(grid)
            .unwrap()
            .set_rect(IVec3::new(-2, -2, 1), IVec3::new(5, 2, 1), None);
        // Until the edit has been baked we cannot advance on an obsolete floor.
        assert!(!world.catch_up_walker(&scene, id, DRIVE, 5).unwrap());
        assert_eq!(world.body(id).unwrap().position, pos);
        step(&mut world, &scene);
        assert!(world.catch_up_walker(&scene, id, DRIVE, 14).unwrap());
        assert!(world.body(id).unwrap().position.z > 0.25);
    }

    #[test]
    fn a_dynamic_obstacle_blocks_the_walker_without_an_extra_world_impulse() {
        let scene = Scene::new();
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let id = player(&mut world);
        let wall = world
            .spawn(Body::cuboid(DVec3::X * 2., DVec3::new(0.05, 2., 2.), 50.))
            .unwrap();
        step(&mut world, &scene);
        let before = world.body(wall).unwrap();
        assert!(world.catch_up_walker(&scene, id, DRIVE, 14).unwrap());
        let after = world.body(wall).unwrap();
        assert_eq!(
            (after.position, after.velocity),
            (before.position, before.velocity)
        );
        let pos = world.body(id).unwrap().position;
        assert!((pos.x - 1.55).abs() < 0.03 && pos.z > 0.25, "{pos:?}");
        // The next shared step still lets the capsule push this body.
        world.apply_impulse(id, DVec3::X * 200.).unwrap();
        step(&mut world, &scene);
        assert!(world.body(wall).unwrap().velocity.x > 0.);
    }

    #[test]
    fn walker_rejects_bad_drives_and_cannot_replay_on_a_reused_handle() {
        let scene = Scene::new();
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let id = player(&mut world);
        let invalid = WalkerDrive {
            target: DVec2::NAN,
            ..DRIVE
        };
        assert!(world.drive_walker(id, invalid, 0.).is_err());
        assert!(world.drive_walker(id, DRIVE, -1.).is_err());
        assert!(world.drive_walker(id, DRIVE, f64::NAN).is_err());
        assert!(world.drive_walker(id, DRIVE, 0.).unwrap());
        assert!(world.catch_up_walker(&scene, id, invalid, 1).is_err());
        assert!(
            world
                .catch_up_walker(
                    &scene,
                    id,
                    WalkerDrive {
                        ground_reach: -0.5,
                        ..DRIVE
                    },
                    1
                )
                .is_err()
        );
        assert!(world.catch_up_walker(&scene, id, DRIVE, 15).is_err());
        world.remove(id);
        let ball = world.spawn(Body::ball(DVec3::ZERO, 0.4, 1.)).unwrap();
        assert!(!world.drive_walker(id, DRIVE, 0.).unwrap());
        assert!(world.drive_walker(ball, DRIVE, 0.).is_err());
        assert!(!world.catch_up_walker(&scene, id, DRIVE, 1).unwrap());
        assert!(world.catch_up_walker(&scene, ball, DRIVE, 1).is_err());
    }
}
