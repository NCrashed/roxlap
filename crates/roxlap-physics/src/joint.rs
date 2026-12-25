//! Constraints, activation of connected mechanisms and first-person interaction.
use crate::{Anchor, BodyId, PhysicsWorld, invalid, positive, raw, rp, vec};
use glam::DVec3;
use std::{collections::HashSet, io};

/// A fixed point in the world or a point relative to a body's centre, in its local axes.
#[derive(Clone, Copy, Debug)]
pub enum Attachment {
    /// World coordinates, independent of streamed grids.
    World(DVec3),
    /// Body handle and local offset (world units).
    Local(BodyId, DVec3),
}

/// Connected neighbours ignore each other's contacts. All lengths are in world units.
#[derive(Clone, Copy, Debug)]
pub enum Joint {
    /// Coincident anchors with free relative rotation.
    Ball,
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

impl Joint {
    fn build(self, a: DVec3, b: DVec3) -> io::Result<rp::GenericJoint> {
        let mut joint: rp::GenericJoint = match self {
            Self::Ball => rp::SphericalJointBuilder::new().into(),
            Self::Rope { length } if positive(length) => rp::RopeJointBuilder::new(length).into(),
            Self::Hinge {
                axis,
                limits: [lo, hi],
            } if axis.is_normalized() && lo.is_finite() && hi.is_finite() && lo < hi => {
                rp::RevoluteJointBuilder::new(raw(axis))
                    .limits([lo, hi])
                    .into()
            }
            _ => {
                return Err(invalid(
                    "expected a positive length or a unit hinge axis and ordered finite limits",
                ));
            }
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
        Ok(JointId(self.sim.insert_impulse_joint(
            a,
            b,
            joint.build(p, q)?,
        )))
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
        let Some(body) = self.sim.bodies.get_mut(id.0) else {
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

    // Traverse disabled links too. The shared fixed pin must never connect unrelated mechanisms.
    pub(super) fn active(&self, anchors: &[Anchor]) -> Active {
        let mut active = Active::new();
        let mut stack = Vec::new();
        for (id, b) in self.sim.bodies.iter() {
            if b.is_dynamic() && anchors.iter().any(|a| a.contains(vec(b.translation()))) {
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
