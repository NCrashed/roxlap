//! Remap live mechanisms through host body order. Keep both local frames
//! because a cut can transfer a pin to an already rotated fragment.
use super::{BodyId, Joint, JointId, PhysicsWorld, rp, vec};
use crate::{
    checkpoint::{Reader, Writer, damaged},
    pose,
};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, io};

#[derive(Serialize, Deserialize)]
struct End {
    index: Option<usize>,
    point: DVec3,
    rotation: DQuat,
}

impl End {
    fn resolve(&self, ids: &[BodyId], w: &PhysicsWorld) -> io::Result<rp::RigidBodyHandle> {
        if !self.rotation.is_normalized() || !self.point.is_finite() {
            return Err(damaged());
        }
        let Some(i) = self.index else {
            return Ok(w.fixed);
        };
        let body = ids.get(i).ok_or_else(damaged)?.0;
        w.sim
            .bodies
            .contains(body)
            .then_some(body)
            .ok_or_else(damaged)
    }
}

#[derive(Serialize, Deserialize)]
struct Link {
    kind: Joint,
    ends: [End; 2],
    contacts: bool,
}

fn constraint(j: &rp::GenericJoint) -> Option<Joint> {
    if !j.motor_axes.is_empty() {
        // Mouse springs represent current input, not a permanent mechanism.
        return None;
    }
    if let Some(hinge) = j.as_revolute() {
        let limits = hinge.limits()?;
        return Some(Joint::Hinge {
            axis: DVec3::X,
            limits: [limits.min, limits.max],
        });
    }
    if let Some(rope) = j.as_rope() {
        return Some(Joint::Rope {
            length: rope.max_distance(),
        });
    }
    j.as_spherical().map(|_| Joint::Ball)
}

impl Link {
    fn install(self, w: &mut PhysicsWorld, ids: &[BodyId]) -> io::Result<JointId> {
        let [a, b] = self.ends;
        let x = a.resolve(ids, w)?;
        let y = b.resolve(ids, w)?;
        if x == y {
            return Err(damaged());
        }
        let mut joint = self.kind.build(a.point, b.point)?;
        joint.local_frame1 = pose(a.point, a.rotation);
        joint.local_frame2 = pose(b.point, b.rotation);
        joint.set_contacts_enabled(self.contacts);
        Ok(JointId(w.sim.insert_impulse_joint(x, y, joint)))
    }
}

impl PhysicsWorld {
    /// Write hinges, ropes and ball joints between listed props and world pins.
    /// Returns handles in file order for host data. Point springs are transient.
    ///
    /// # Errors
    /// The checkpoint could not be written.
    pub fn save_joints(&self, ids: &[BodyId], out: &mut Writer) -> io::Result<Vec<JointId>> {
        let indices: HashMap<_, _> = ids.iter().enumerate().map(|(i, id)| (id.0, i)).collect();
        let end = |body, frame: rp::Pose| {
            let index = if body == self.fixed {
                None
            } else {
                Some(*indices.get(&body)?)
            };
            Some(End {
                index,
                point: vec(frame.translation),
                rotation: DQuat::from_array(frame.rotation.to_array()),
            })
        };
        let (handles, links): (Vec<_>, Vec<_>) = self
            .sim
            .impulse_joints
            .iter()
            .filter_map(|(id, j)| {
                let kind = constraint(&j.data)?;
                let ends = [
                    end(j.body1(), j.data.local_frame1)?,
                    end(j.body2(), j.data.local_frame2)?,
                ];
                Some((
                    JointId(id),
                    Link {
                        kind,
                        ends,
                        contacts: j.data.contacts_enabled(),
                    },
                ))
            })
            .unzip();
        out.write(&links)?;
        Ok(handles)
    }

    /// Recreate the saved links, passing the fresh body IDs in save order.
    /// Returns fresh handles in the order returned by [Self::save_joints].
    ///
    /// # Errors
    /// On invalid link data or missing bodies, discard the candidate world.
    pub fn load_joints(&mut self, ids: &[BodyId], input: &mut Reader) -> io::Result<Vec<JointId>> {
        input
            .read::<Vec<Link>>()?
            .into_iter()
            .map(|link| link.install(self, ids))
            .collect()
    }
}
