//! Optional contact sampling. Read velocities before solving and impulses afterwards.
use crate::{Anchor, BodyId, PhysicsWorld, Step, invalid, rp, vec};
use glam::{DQuat, DVec3};
use roxlap_scene::Scene;
use std::{collections::HashMap, io};

/// One solved contact on one dynamic body. Two moving bodies get opposite sides
/// of the same contact. Points and normals use the body's local frame at impact.
#[derive(Clone, Copy, Debug)]
pub struct Impact {
    /// Body receiving the impact.
    pub body: BodyId,
    /// Other participant, or None for terrain.
    pub other: Option<BodyId>,
    /// Contact point relative to the body pivot, in world units.
    pub point: DVec3,
    /// Outward normal in the body's local axes.
    pub normal: DVec3,
    /// Normal impulse at this contact point, in N·s.
    pub impulse: f64,
    /// Relative approach speed along the normal before solving, in m/s.
    pub speed: f64,
}

impl Impact {
    fn key(&self, units: f64) -> impl Ord + use<> {
        // Quantize only the comparison key. Different manifolds at the same
        // seam can differ by micrometres and a small angular error.
        let bin = |p: DVec3| (p * 10_000.).round().as_i64vec3().to_array();
        (
            self.body.0.into_raw_parts(),
            self.other.map(|b| b.0.into_raw_parts()),
            bin(self.point / units),
            bin(self.normal),
        )
    }
}

struct Motion {
    center: DVec3,
    rotation: DQuat,
    velocity: DVec3,
    spin: DVec3,
}

impl Motion {
    fn at(&self, arm: DVec3) -> DVec3 {
        self.velocity + self.spin.cross(self.rotation * arm)
    }
}

/// Reusable scratch space and events for [`PhysicsWorld::step_with_impacts`].
/// The default speed floor is 0.5 m/s to exclude static loads and gentle settling.
pub struct Impacts {
    min_speed: f64,
    before: HashMap<rp::RigidBodyHandle, Motion>,
    events: Vec<Impact>,
}

impl Default for Impacts {
    fn default() -> Self {
        Self::new(0.5).unwrap()
    }
}

impl Impacts {
    /// Filter out contacts approaching more slowly than this many metres per second.
    ///
    /// # Errors
    /// The minimum speed must be nonnegative and finite.
    pub fn new(min_speed: f64) -> io::Result<Self> {
        if !min_speed.is_finite() || min_speed < 0. {
            return Err(invalid("invalid minimum impact speed"));
        }
        Ok(Self {
            min_speed,
            before: HashMap::new(),
            events: Vec::new(),
        })
    }

    /// Contacts from this tick. Replaced on every call, even on a terrain stall.
    #[must_use]
    pub fn as_slice(&self) -> &[Impact] {
        &self.events
    }

    fn snapshot(&mut self, sim: &rp::PhysicsWorld) {
        self.before.clear();
        for (id, body) in sim.bodies.iter() {
            if body.is_enabled() && body.is_dynamic() {
                self.before.insert(
                    id,
                    Motion {
                        center: vec(body.local_center_of_mass()),
                        rotation: DQuat::from_array(body.rotation().to_array()),
                        velocity: vec(body.linvel()),
                        spin: vec(body.angvel()),
                    },
                );
            }
        }
    }

    fn collect(&mut self, sim: &rp::PhysicsWorld) {
        let units = sim.integration_parameters.length_unit;
        for pair in sim.contact_pairs() {
            for m in pair.solver_manifolds() {
                let ids = [m.data.rigid_body1, m.data.rigid_body2];
                for contact in &m.data.solver_contacts {
                    let i = contact.contact_indices()[0] as usize;
                    let impulse = m.points[i].data.impulse / units;
                    if impulse > 0. {
                        self.record(
                            ids,
                            [vec(contact.anchor1), vec(contact.anchor2)],
                            vec(m.data.normal),
                            impulse,
                            units,
                        );
                    }
                }
            }
        }
        // Two terrain chunks or neighbouring collider pages can both carry
        // part of the impulse at the same point. Keep the strongest anchor.
        self.events.sort_unstable_by(|a, b| {
            a.key(units)
                .cmp(&b.key(units))
                .then_with(|| b.impulse.total_cmp(&a.impulse))
        });
        self.events.dedup_by(|next, prev| {
            if next.key(units) != prev.key(units) {
                return false;
            }
            prev.impulse += next.impulse;
            true
        });
    }

    fn record(
        &mut self,
        ids: [Option<rp::RigidBodyHandle>; 2],
        arms: [DVec3; 2],
        normal: DVec3,
        impulse: f64,
        units: f64,
    ) {
        let bodies = ids.map(|id| id.and_then(|id| self.before.get(&id)));
        let velocity = |i: usize| bodies[i].map_or(DVec3::ZERO, |b| b.at(arms[i]));
        let speed = (velocity(0) - velocity(1)).dot(normal) / units;
        if speed <= 0. || speed < self.min_speed {
            return;
        }
        for (i, outward) in [normal, -normal].into_iter().enumerate() {
            if let Some(b) = bodies[i] {
                self.events.push(Impact {
                    body: BodyId(ids[i].unwrap()),
                    other: ids[1 - i].map(BodyId),
                    point: b.center + arms[i],
                    normal: b.rotation.conjugate() * outward,
                    impulse,
                    speed,
                });
            }
        }
    }
}

impl PhysicsWorld {
    /// Advance like [`Self::step`], also collecting impacts before any edits.
    /// Apply fracture to each affected volume once after a successful tick.
    ///
    /// # Errors
    /// Propagates terrain streaming failures just like [`Self::step`].
    pub fn step_with_impacts(
        &mut self,
        scene: &Scene,
        anchors: &[Anchor],
        out: &mut Impacts,
    ) -> io::Result<Step> {
        out.events.clear();
        let step = self.prepare_step(scene, anchors)?;
        if step.advanced {
            out.snapshot(&self.sim);
            self.sim.step();
            out.collect(&self.sim);
        }
        Ok(step)
    }
}
