//! Constraints, activation of connected mechanisms and first-person interaction.
mod save;
use crate::{Anchor, BodyId, PhysicsWorld, invalid, positive, raw, rp, vec};
use glam::DVec3;
use std::{collections::HashSet, io};

/// A fixed point in the world or a point relative to a body's origin, in its local axes.
#[derive(Clone, Copy, Debug)]
pub enum Attachment {
    /// World coordinates, independent of streamed grids.
    World(DVec3),
    /// Body handle and local offset (world units).
    Local(BodyId, DVec3),
}

/// By default connected neighbours ignore each other's contacts. All lengths are in world units.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum Joint {
    /// Coincident anchors with free relative rotation.
    Ball,
    /// A damped spring between two points. Rotation is unconstrained.
    /// The three linear drives use the first attachment's frame.
    PointSpring {
        /// Acceleration per unit of error, in inverse seconds squared.
        stiffness: f64,
        /// Velocity feedback, in inverse seconds.
        damping: f64,
        /// Force limit on each axis, in kg × world units / second squared.
        max_force: f64,
    },
    /// Unilateral tether. Has no collision geometry along the line.
    Rope {
        /// Maximum separation of the two attachment points.
        length: f64,
    },
    /// A single rotational degree of freedom. Start with aligned frames.
    Hinge {
        /// Same unit axis in each attachment's local frame.
        axis: DVec3,
        /// Minimum and maximum signed relative angles in radians.
        limits: [f64; 2],
    },
}

/// Generational constraint handle. Removing either body also removes the joint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct JointId(rp::ImpulseJointHandle);

/// Nearest intersection with the simulated geometry.
#[derive(Clone, Copy, Debug)]
pub struct Hit {
    /// Dynamic body or `None` for terrain.
    pub body: Option<BodyId>,
    /// Point on the ray in world coordinates.
    pub point: DVec3,
    /// World-space surface normal. May be zero for an inside start.
    pub normal: DVec3,
}

fn spring(stiffness: f64, damping: f64, max_force: f64) -> io::Result<rp::GenericJoint> {
    if ![stiffness, damping, max_force].into_iter().all(positive) {
        return Err(invalid(
            "expected positive finite stiffness, damping and force limit",
        ));
    }
    use rp::JointAxis::{LinX, LinY, LinZ};
    let mut joint = rp::GenericJoint::new(rp::JointAxesMask::empty());
    for axis in [LinX, LinY, LinZ] {
        joint
            .set_motor_position(axis, 0., stiffness, damping)
            .set_motor_max_force(axis, max_force);
    }
    Ok(joint)
}

fn hinge(axis: DVec3, [lo, hi]: [f64; 2]) -> io::Result<rp::GenericJoint> {
    if !axis.is_normalized() || !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Err(invalid(
            "expected a unit hinge axis and ordered finite limits",
        ));
    }
    Ok(rp::RevoluteJointBuilder::new(raw(axis))
        .limits([lo, hi])
        .into())
}

impl Joint {
    fn build(self, a: DVec3, b: DVec3) -> io::Result<rp::GenericJoint> {
        let mut joint: rp::GenericJoint = match self {
            Self::PointSpring {
                stiffness,
                damping,
                max_force,
            } => spring(stiffness, damping, max_force)?,
            Self::Ball => rp::SphericalJointBuilder::new().into(),
            Self::Rope { length } if positive(length) => rp::RopeJointBuilder::new(length).into(),
            Self::Hinge { axis, limits } => hinge(axis, limits)?,
            Self::Rope { .. } => return Err(invalid("expected a positive finite rope length")),
        };
        joint
            .set_local_anchor1(raw(a))
            .set_local_anchor2(raw(b))
            .set_contacts_enabled(false);
        Ok(joint)
    }
}

pub(super) type Active = HashSet<rp::RigidBodyHandle>;

impl PhysicsWorld {
    fn attachment(&self, end: Attachment) -> io::Result<(rp::RigidBodyHandle, DVec3)> {
        let (id, point) = match end {
            Attachment::Local(id, point) => (id.0, point),
            Attachment::World(point) => (self.fixed, point),
        };
        if !point.is_finite() || !self.sim.bodies.contains(id) {
            return Err(invalid("expected a live body and finite attachment"));
        }
        Ok((id, point))
    }

    /// Pin a picked point on a body without moving it first. Both ends
    /// start at the world-space hit. The world pin is always the first end.
    /// Use [`Joint::PointSpring`] for dragging and [`Self::move_pin`] to
    /// update the target. [`Self::disconnect`] releases the object.
    ///
    /// ```
    /// use roxlap_physics::{Body, Config, Joint, PhysicsWorld};
    /// use glam::DVec3;
    /// let mut world = PhysicsWorld::new(Config::default())?;
    /// let body = world.spawn(Body::ball(DVec3::ZERO, 1., 1.))?;
    /// let grab = world.pin_at(body, DVec3::X, Joint::PointSpring {
    ///     stiffness: 400., damping: 34., max_force: 650.,
    /// })?;
    /// world.move_pin(grab, DVec3::X * 2.)?;
    /// let [target, corner] = world.joint_points(grab).unwrap();
    /// assert_eq!(target - corner, DVec3::X);
    /// assert!(world.disconnect(grab));
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// # Errors
    /// Rejects expired bodies, non-finite points and invalid joint settings.
    pub fn pin_at(&mut self, id: BodyId, point: DVec3, joint: Joint) -> io::Result<JointId> {
        let body = self.body(id).ok_or_else(|| invalid("expired body"))?;
        let local = body.rotation.conjugate() * (point - body.position);
        self.connect(
            Attachment::World(point),
            Attachment::Local(id, local),
            joint,
        )
    }

    /// Current endpoints in world space, in connection order. Resolve
    /// them again after a split to follow a pin transferred to a fragment.
    /// An expired joint or body returns `None`.
    #[must_use]
    pub fn joint_points(&self, id: JointId) -> Option<[DVec3; 2]> {
        let [a, b] = self.joint_attachments(id)?.map(|end| match end {
            Attachment::World(point) => Some(point),
            Attachment::Local(body, offset) => {
                self.body(body).map(|p| p.position + p.rotation * offset)
            }
        });
        Some([a?, b?])
    }

    /// Connect a body to a world pin or a second body. Use coincident anchors
    /// for hinges and ball joints to avoid a large initial correction.
    ///
    /// # Errors
    /// Returns an error for expired, identical or invalid endpoints or joint parameters.
    pub fn connect(&mut self, a: Attachment, b: Attachment, joint: Joint) -> io::Result<JointId> {
        let (a, p) = self.attachment(a)?;
        let (b, q) = self.attachment(b)?;
        if a == b {
            return Err(invalid("a joint needs two distinct bodies"));
        }
        let joint = joint.build(p, q)?;
        self.movable(a);
        self.movable(b);
        Ok(JointId(self.sim.insert_impulse_joint(a, b, joint)))
    }

    /// Current endpoints, in the same order as [`Self::connect`]. A cut can
    /// transfer a local endpoint to a fragment, or remove the link entirely.
    #[must_use]
    pub fn joint_attachments(&self, id: JointId) -> Option<[Attachment; 2]> {
        let j = self.sim.impulse_joints.get(id.0)?;
        let end = |body, point| {
            if body == self.fixed {
                Attachment::World(vec(point))
            } else {
                Attachment::Local(BodyId(body), vec(point))
            }
        };
        Some([
            end(j.body1(), j.data.local_anchor1()),
            end(j.body2(), j.data.local_anchor2()),
        ])
    }

    /// Allow contacts between the two linked bodies, e.g. a bell and its clapper.
    /// Returns false for an expired joint.
    pub fn set_joint_contacts(&mut self, id: JointId, enabled: bool) -> bool {
        let Some(joint) = self.sim.impulse_joints.get_mut(id.0, true) else {
            return false;
        };
        joint.data.set_contacts_enabled(enabled);
        true
    }

    /// Total normal impulse of the last solved contact in kg × world units / second.
    /// Returns zero for missing or separated bodies.
    #[must_use]
    pub fn contact_impulse(&self, a: BodyId, b: BodyId) -> f64 {
        let Some(body) = self.sim.bodies.get(a.0) else {
            return 0.;
        };
        body.colliders()
            .iter()
            .flat_map(|&h| {
                self.sim.contact_pairs_with(h).filter(move |pair| {
                    let other = if pair.collider1 == h {
                        pair.collider2
                    } else {
                        pair.collider1
                    };
                    self.sim.colliders.get(other).and_then(rp::Collider::parent) == Some(b.0)
                })
            })
            .map(rp::ContactPair::total_impulse_magnitude)
            .sum()
    }

    /// Change the first, world-space attachment of a joint. Wakes its body.
    /// Returns false for an expired joint. Use small steps for rigid constraints.
    ///
    /// # Errors
    /// Requires a finite point and a joint created with `Attachment::World` first.
    pub fn move_pin(&mut self, id: JointId, point: DVec3) -> io::Result<bool> {
        if !point.is_finite() {
            return Err(invalid("expected a finite point"));
        }
        let Some(link) = self.sim.impulse_joints.get(id.0) else {
            return Ok(false);
        };
        if link.body1() != self.fixed {
            return Err(invalid("the first attachment is not a world pin"));
        }
        self.sim
            .impulse_joints
            .get_mut(id.0, true)
            .unwrap()
            .data
            .set_local_anchor1(raw(point));
        Ok(true)
    }

    /// Transfer the world end of a joint to a newly detached body. Keep
    /// the world-space anchor and axes, joint handle, limits and contact rule.
    /// Later voxel cuts can move the endpoint again with [`Self::rebuild_volume`].
    /// Returns false for an expired joint.
    ///
    /// # Errors
    /// Rejects a missing body, a joint without a world pin or a self-link.
    pub fn transfer_pin(&mut self, id: JointId, body: BodyId) -> io::Result<bool> {
        let joints = &mut self.sim.impulse_joints;
        let Some(link) = joints.get(id.0) else {
            return Ok(false);
        };
        let (a, b) = (link.body1(), link.body2());
        let first = a == self.fixed;
        let (a, b) = if first {
            (body.0, b)
        } else if b == self.fixed {
            (a, body.0)
        } else {
            return Err(invalid("joint has no world pin"));
        };
        if a == b {
            return Err(invalid("a joint needs two distinct bodies"));
        }
        let fragment = self
            .sim
            .bodies
            .get(body.0)
            .ok_or_else(|| invalid("expired body"))?;
        let link = joints
            .set_bodies(id.0, a, b, true)
            .ok_or_else(|| invalid("expired joint"))?;
        let frame = if first {
            &mut link.data.local_frame1
        } else {
            &mut link.data.local_frame2
        };
        *frame = fragment.position().inverse() * *frame;
        self.movable(body.0);
        Ok(true)
    }

    /// Break a connection, waking the attached bodies. False for an expired handle.
    pub fn disconnect(&mut self, id: JointId) -> bool {
        self.sim.remove_impulse_joint(id.0).is_some()
    }

    /// Apply an impulse at a world-space point, including its torque.
    /// Returns false for an expired handle.
    ///
    /// # Errors
    /// Rejects non-finite impulses and points.
    pub fn apply_impulse_at(
        &mut self,
        id: BodyId,
        impulse: DVec3,
        point: DVec3,
    ) -> io::Result<bool> {
        if !impulse.is_finite() || !point.is_finite() {
            return Err(invalid("expected finite impulse and point"));
        }
        let Some(body) = self.movable(id.0) else {
            return Ok(false);
        };
        body.apply_impulse_at_point(raw(impulse), raw(point), true);
        Ok(true)
    }

    /// Cast against the latest completed simulation step, stopping at terrain too.
    /// Optionally skip the observer's body. Zero or invalid rays yield no hit.
    #[must_use]
    pub fn ray(
        &self,
        origin: DVec3,
        direction: DVec3,
        range: f64,
        exclude: Option<BodyId>,
    ) -> Option<Hit> {
        if !origin.is_finite() || !positive(range) {
            return None;
        }
        let ray = rp::Ray::new(raw(origin), raw(direction.try_normalize()?));
        let filter = rp::QueryFilter {
            exclude_rigid_body: exclude.map(|b| b.0),
            ..Default::default()
        };
        let (id, hit) = self
            .sim
            .cast_ray_and_get_normal(&ray, range, true, filter)?;
        Some(Hit {
            body: self.sim.colliders[id].parent().map(BodyId),
            point: vec(ray.point_at(hit.time_of_impact)),
            normal: vec(hit.normal),
        })
    }

    // A long prop or a freshly separated tip may be near the player
    // while the original pivot is several chunks away.
    fn near_anchor(&self, b: &rp::RigidBody, anchors: &[Anchor]) -> bool {
        b.colliders().iter().any(|&h| {
            let bounds = self.sim.colliders[h].shape().compute_aabb(b.position());
            anchors
                .iter()
                .any(|a| a.contains(a.center.clamp(vec(bounds.mins), vec(bounds.maxs))))
        })
    }

    // Traverse disabled links too. The shared fixed pin must never connect unrelated mechanisms.
    pub(super) fn active(&self, anchors: &[Anchor]) -> Active {
        let mut active = Active::new();
        let mut stack = Vec::new();
        for (id, b) in self.sim.bodies.iter() {
            if id != self.fixed && self.near_anchor(b, anchors) {
                active.insert(id);
                stack.push(id);
            }
        }
        while let Some(id) = stack.pop() {
            for (a, b, _, _) in self.sim.impulse_joints.attached_joints(id) {
                let other = if a == id { b } else { a };
                if other != self.fixed && active.insert(other) {
                    stack.push(other);
                }
            }
        }
        active
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Body, Config};
    use glam::DQuat;

    #[test]
    fn grab_keeps_the_picked_corner_when_the_world_pin_moves() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut b = Body::cuboid(DVec3::new(1., 2., 3.), DVec3::ONE, 1.);
        b.rotation = DQuat::from_rotation_z(0.58);
        let id = world.spawn(b).unwrap();
        let p = b.position + b.rotation * DVec3::ONE;
        let spring = Joint::PointSpring {
            stiffness: 300.,
            damping: 30.,
            max_force: 60.,
        };
        assert!(world.pin_at(id, DVec3::NAN, spring).is_err());
        let grab = world.pin_at(id, p, spring).unwrap();
        assert!(
            world
                .joint_points(grab)
                .unwrap()
                .iter()
                .all(|q| q.distance(p) < 1e-10)
        );
        let target = p + DVec3::Z;
        assert!(world.move_pin(grab, target).unwrap());
        let [pin, corner] = world.joint_points(grab).unwrap();
        assert_eq!(pin, target);
        assert!(corner.distance(p) < 1e-10);
        assert!(world.remove(id));
        assert!(world.joint_points(grab).is_none());
        assert!(world.pin_at(id, p, spring).is_err());
    }
}
