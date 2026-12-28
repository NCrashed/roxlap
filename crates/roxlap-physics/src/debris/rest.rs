//! An opt-in resting pile can stop participating in an awake island while
//! retaining its body, pose, editable volume and collider handles.
use crate::{BodyId, DT, PhysicsWorld, rp};
use glam::IVec3;
use rapier3d_f64::parry::bounding_volume::{Aabb, BoundingVolume};
use roxlap_scene::GridId;

pub(crate) struct Rest {
    bounds: Aabb,
    supports: Vec<(rp::ColliderHandle, rp::Pose)>,
}

impl Rest {
    fn stable(&self, world: &PhysicsWorld) -> bool {
        self.supports.iter().all(|(h, pose)| {
            world.sim.colliders.get(*h).is_some_and(|c| {
                c.position() == pose && c.parent().is_none_or(|p| world.resting.contains_key(&p))
            })
        })
    }
}

fn carries(m: &rp::ContactManifold, body: rp::RigidBodyHandle) -> bool {
    let up = if m.data.rigid_body1 == Some(body) {
        m.data.normal.z
    } else {
        -m.data.normal.z
    };
    up > 0.55
        && m.data
            .solver_contacts
            .iter()
            .any(|c| m.points[c.contact_indices()[0] as usize].data.impulse > 0.)
}

impl PhysicsWorld {
    /// Is this stone at rest on a tracked set of supports?
    #[must_use]
    pub fn resting_debris(&self, id: BodyId) -> bool {
        self.resting.contains_key(&id.0)
    }

    fn support_pose(
        &self,
        other: rp::ColliderHandle,
        ground: &impl Fn(GridId, IVec3) -> bool,
    ) -> Option<rp::Pose> {
        // A terrain patch or fracture may already have removed this
        // collider. Rapier retires the old contact pair on the next step.
        let c = self.sim.colliders.get(other)?;
        let stable = match c.parent() {
            Some(p) => self.resting.contains_key(&p),
            None => {
                let (grid, _, lo, _, _) = self.terrain.owner(other)?;
                ground(grid, lo)
            }
        };
        stable.then_some(*c.position())
    }

    fn rest_supports(&self, id: BodyId, ground: impl Fn(GridId, IVec3) -> bool) -> Option<Rest> {
        let b = &self.sim.bodies[id.0];
        let mut supports = Vec::new();
        for &h in b.colliders() {
            for pair in self.sim.contact_pairs_with(h) {
                if !pair.solver_manifolds().iter().any(|m| carries(m, id.0)) {
                    continue;
                }
                let other = if pair.collider1 == h {
                    pair.collider2
                } else {
                    pair.collider1
                };
                let pose = self.support_pose(other, &ground)?;
                supports.push((other, pose));
            }
        }
        if supports.is_empty() {
            return None;
        }
        let bounds = b
            .colliders()
            .iter()
            .map(|&h| self.sim.colliders[h].compute_aabb())
            .reduce(|a, b| a.merged(&b))?;
        Some(Rest { bounds, supports })
    }

    fn quiet(&self, id: BodyId) -> bool {
        let Some(b) = self.sim.bodies.get(id.0) else {
            return false;
        };
        let speed = self.sim.integration_parameters.length_unit * 0.09;
        b.is_dynamic()
            && b.is_enabled()
            && !b.is_sleeping()
            && b.activation().time_since_can_sleep >= 0.18
            && b.linvel().length_squared() <= speed * speed
            && b.angvel().length_squared() <= 0.04
    }

    /// After a solved tick, make a nearly motionless free stone part of a
    /// reversible pile. The predicate admits terrain by grid and lower corner
    /// of its collision page (whole chunk if not using paged terrain).
    /// Only actual upward reactions on accepted terrain or other rested
    /// stones count. Call only for debris that need not transmit live loads.
    ///
    /// The body retains its colliders but resists slow nudges. An edit, grab,
    /// impulse, fast approach or change of support makes it dynamic again.
    /// Returns true only on the transition into rest.
    pub fn rest_debris(&mut self, id: BodyId, ground: impl Fn(GridId, IVec3) -> bool) -> bool {
        if !self.quiet(id)
            || self.attached(id)
            || self
                .fractures
                .get(&id)
                .is_some_and(|f| f.strong_count() > 0)
        {
            return false;
        }
        let Some(rest) = self.rest_supports(id, ground) else {
            return false;
        };
        let b = &mut self.sim.bodies[id.0];
        b.sleep();
        b.set_body_type(rp::RigidBodyType::Fixed, false);
        self.resting.insert(id.0, rest);
        true
    }

    // Wake before the impulse is solved. CCD and fracture then see the
    // normal, two-sided contact, including on the very first impact tick.
    fn approaches(&self, active: &crate::joint::Active) -> Vec<Aabb> {
        let mut paths = Vec::new();
        let unit = self.sim.integration_parameters.length_unit;
        for &id in active {
            let b = &self.sim.bodies[id];
            if !b.is_dynamic() || b.is_sleeping() {
                continue;
            }
            for &h in b.colliders() {
                let c = &self.sim.colliders[h];
                let at = c.shape().compute_aabb(b.position());
                let radius = at.half_extents().length() + at.center().distance(b.center_of_mass());
                let spin = b.angvel().length() * radius;
                if b.linvel().length() + spin > 1.25 * unit {
                    let end = at.translated(b.linvel() * DT);
                    paths.push(at.merged(&end).loosened(spin * DT + unit * 0.02));
                }
            }
        }
        paths
    }

    pub(crate) fn wake_piles(&mut self, active: &crate::joint::Active) {
        if self.resting.is_empty() {
            return;
        }
        let paths = self.approaches(active);
        let mut wake: Vec<_> = self
            .resting
            .iter()
            .filter(|(_, r)| paths.iter().any(|a| a.intersects(&r.bounds)))
            .map(|(&id, _)| id)
            .collect();
        loop {
            for id in wake.drain(..) {
                self.movable(id);
            }
            // Removing one support can release an entire stack. Do this
            // before stepping even when the terrain page was just retired.
            wake.extend(
                self.resting
                    .iter()
                    .filter(|(_, r)| !r.stable(self))
                    .map(|(&id, _)| id),
            );
            if wake.is_empty() {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Anchor, Body, BodyId, Config, PhysicsWorld};
    use glam::{DVec3, IVec3};
    use roxlap_scene::{GridTransform, Scene, VoxColor};

    const NEAR: Anchor = Anchor {
        center: DVec3::ZERO,
        radius: 32.,
    };

    fn step(w: &mut PhysicsWorld, scene: &Scene) {
        let start = std::time::Instant::now();
        while !w.step(scene, &[NEAR]).unwrap().advanced {
            assert!(start.elapsed().as_secs() < 5);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    fn cube() -> crate::VoxelVolume {
        let mut v = crate::VoxelVolume::default();
        for i in 0..8 {
            v.set_voxel(
                IVec3::new(i & 1, (i >> 1) & 1, i >> 2),
                Some(VoxColor::rgb(3, 5, 7)),
            );
        }
        v
    }

    fn stack() -> (PhysicsWorld, Scene, [BodyId; 2]) {
        let mut scene = Scene::new();
        let base = scene.add_grid(GridTransform::identity());
        scene.grid_mut(base).unwrap().set_rect(
            IVec3::new(0, 0, 6),
            IVec3::new(8, 8, 7),
            Some(VoxColor::rgb(3, 5, 7)),
        );
        let mut w = PhysicsWorld::with_paged_terrain(Config::default()).unwrap();
        let shape = cube().bake(DVec3::ONE, 1.).unwrap().unwrap();
        let pieces = [5., 3.].map(|z| {
            w.spawn_voxels(
                DVec3::new(4., 4., z),
                glam::DQuat::IDENTITY,
                DVec3::ZERO,
                &shape,
                0.625,
            )
            .unwrap()
        });
        for _ in 0..80 {
            step(&mut w, &scene);
            for id in pieces {
                w.rest_debris(id, |grid, _| grid == base);
            }
            if pieces.iter().all(|&id| w.resting_debris(id)) {
                return (w, scene, pieces);
            }
        }
        panic!("stack did not settle");
    }

    #[test]
    fn debris_rest_survives_residency_and_goes_to_disk_with_its_volume() {
        use crate::{Debris, DebrisConfig, DebrisState, DebrisStream};
        let (mut w, _, [low, _]) = stack();
        let mut stream = DebrisStream::new(DebrisConfig {
            prefetch: 2.,
            retain: 5.,
            max_in_flight: 2,
        })
        .unwrap();
        let mut volume = cube();
        let shape = volume.bake(DVec3::ONE, 1.).unwrap().unwrap();
        for (center, expected) in [
            (DVec3::ZERO, DebrisState::Static),
            (DVec3::X * 100., DebrisState::Unloaded),
        ] {
            stream
                .pump(&mut w, &[Anchor { center, ..NEAR }], |_| unreachable!())
                .unwrap();
            let stone = Debris {
                body: low,
                volume: &mut volume,
                shape: &shape,
                kg_per_cell: 0.625,
                tag: (),
            };
            assert_eq!(stream.park(&mut w, stone).unwrap(), expected);
        }
        assert!(!w.resting_debris(low));
        assert!(w.body(low).is_none());
        assert_eq!(stream.archived(), 1);
    }

    #[test]
    fn debris_rest_returns_to_resident_physics_when_a_grab_pins_it() {
        use crate::{Attachment, DebrisState, Joint};
        let (mut w, _, [_, id]) = stack();
        let at = w.body(id).unwrap().position;
        let joint = w
            .connect(
                Attachment::World(at),
                Attachment::Local(id, DVec3::ZERO),
                Joint::Ball,
            )
            .unwrap();
        assert_eq!(w.resident_debris(id, w.attached(id)), DebrisState::Pinned);
        assert!(!w.resting_debris(id));
        assert!(w.disconnect(joint));
        assert_eq!(w.resident_debris(id, w.attached(id)), DebrisState::Resident);
    }

    #[test]
    fn debris_rest_rejects_a_support_removed_after_the_last_solve() {
        let (mut w, _, [low, high]) = stack();
        w.movable(high.0);
        w.remove(low);
        assert!(w.rest_supports(high, |_, _| true).is_none());
    }

    #[test]
    fn debris_rest_undercut_releases_the_whole_column_before_the_next_step() {
        let (mut w, mut scene, ids) = stack();
        step(&mut w, &scene);
        assert!(ids.iter().all(|&id| w.resting_debris(id)));
        let (_, g) = scene.grids_mut().next().unwrap();
        g.set_rect(IVec3::new(0, 0, 6), IVec3::new(8, 8, 7), None);
        step(&mut w, &scene);
        for id in ids {
            assert!(!w.resting_debris(id));
            assert!(w.body(id).unwrap().velocity.z > 0.);
            assert!(!w.rest_debris(id, |_, _| true));
        }
    }

    #[test]
    fn debris_rest_wakes_for_a_fast_swept_hit_and_a_direct_push() {
        let (mut w, scene, [low, high]) = stack();
        let mut ball = Body::ball(DVec3::new(4., 4., 1.), 0.5, 10.);
        ball.velocity = DVec3::Z * 38.;
        w.spawn(ball).unwrap();
        step(&mut w, &scene);
        assert!(!w.resting_debris(high));
        assert!(w.resting_debris(low));
        w.apply_impulse(low, DVec3::X).unwrap();
        assert!(!w.resting_debris(low));
        assert!(w.body(low).unwrap().velocity.x > 0.);
        w.remove(high);
        assert!(!w.rest_debris(high, |_, _| true));
    }
}
