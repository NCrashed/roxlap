//! A lower contact count for loose debris. Keep only boxes entirely
//! occupied by stone, so changing detail cannot push neighbours apart.
use super::{Block, VoxelShape, compact};
use crate::{BodyId, PhysicsWorld, rp};
use std::sync::Arc;

// This tag belongs to the single replacement collider. Exact parts have
// their normal default tag again after a cut, edit or stream restore.
const PROXY: u128 = u128::from_be_bytes(*b"roxlap debris v1");

fn volume(b: &Block) -> u32 {
    (b.hi - b.lo).as_uvec3().element_product()
}

// Keep the largest box, then prefer substantial patches far from existing
// contacts. Picking only the largest runs tips long tapered pieces over.
fn spread_contacts(boxes: &mut [Block], limit: usize) {
    let mut scores = vec![f64::INFINITY; boxes.len()];
    for i in 1..limit {
        let last = boxes[i - 1];
        let mut best = i;
        for (j, b) in boxes.iter().enumerate().skip(i) {
            let center = (b.hi.as_dvec3() + b.lo.as_dvec3()) * 0.5;
            let closest = center.clamp(last.lo.as_dvec3(), last.hi.as_dvec3());
            let score = center.distance_squared(closest) * f64::from(volume(b)).sqrt();
            scores[j] = scores[j].min(score);
            if scores[j] > scores[best] {
                best = j;
            }
        }
        boxes.swap(i, best);
        scores.swap(i, best);
    }
}

impl VoxelShape {
    fn debris_boxes(&self, limit: usize) -> Vec<Block> {
        // Reunite runs split at page boundaries before merging their faces.
        let mut runs: Vec<_> = self.runs().copied().collect();
        runs.sort_unstable_by_key(|r| (r.lo.x, r.lo.y, r.lo.z));
        runs.dedup_by(|next, prev| {
            if next.lo != prev.lo.with_z(prev.hi.z) {
                return false;
            }
            prev.hi.z = next.hi.z;
            true
        });
        let mut boxes = compact(runs);
        boxes.sort_by_key(|b| std::cmp::Reverse(volume(b)));
        // A broad slab needs very few contacts. An irregular piece gets
        // more boxes so we don't reduce a whole staircase to one tread.
        let mut covered = 0;
        let mut keep = 0;
        for b in &boxes {
            covered += volume(b);
            keep += 1;
            if keep >= 3 && covered >= self.count() - self.count() / 4 {
                break;
            }
        }
        if keep > limit {
            spread_contacts(&mut boxes, limit);
        }
        boxes.truncate(keep.min(limit));
        boxes
    }

    fn debris_collider(&self, limit: usize) -> rp::SharedShape {
        let parts = self
            .debris_boxes(limit)
            .into_iter()
            .map(|b| b.part(self.scale, self.pivot))
            .collect();
        rp::SharedShape::compound(parts)
    }
}

impl PhysicsWorld {
    /// Whether this body still uses the reduced contact geometry installed by
    /// [`Self::simplify_debris`]. Editing the volume restores exact contacts.
    #[must_use]
    pub fn simplified_debris(&self, id: BodyId) -> bool {
        self.sim
            .bodies
            .get(id.0)
            .and_then(|b| b.colliders().first())
            .is_some_and(|&h| self.sim.colliders[h].user_data == PROXY)
    }

    fn matches_debris(&self, handles: &[rp::ColliderHandle], shape: &VoxelShape) -> bool {
        handles.len() == shape.parts.len()
            && handles.iter().all(|&h| {
                let current = self.sim.colliders[h].shared_shape();
                shape
                    .parts
                    .iter()
                    .any(|part| Arc::ptr_eq(&part.shape.0, &current.0))
            })
    }

    /// Replace the current voxel pages of one free body with a compound of
    /// interior boxes. Retains the exact mass, centre of mass and inertia.
    /// Resting fragments can sleep after 0.22 s of low motion.
    /// Small surface details may no longer collide. Keep the original shape
    /// for picking and edits. Use [`Self::set_voxel_shape`] to restore it.
    ///
    /// Call between steps with the exact snapshot used to create or rebuild
    /// the body. Stale shapes, joint endpoints and inactive bodies are skipped.
    pub fn simplify_debris(&mut self, id: BodyId, shape: &VoxelShape) -> bool {
        self.simplify_debris_with_limit(id, shape, std::num::NonZeroUsize::MAX)
    }

    /// Like [`Self::simplify_debris`], with a hard limit on interior boxes.
    /// Use for distant debris in a crowded scene. Thin or concave parts may
    /// lose contact, so restore exact geometry before close interaction.
    pub fn simplify_debris_with_limit(
        &mut self,
        id: BodyId,
        shape: &VoxelShape,
        limit: std::num::NonZeroUsize,
    ) -> bool {
        let Some(body) = self.sim.bodies.get(id.0) else {
            return false;
        };
        if !body.is_dynamic() || body.is_sleeping() || !body.is_enabled() || self.attached(id) {
            return false;
        }
        let handles = body.colliders();
        if !self.matches_debris(handles, shape) {
            return false;
        }
        let material = *self.sim.colliders[handles[0]].material();
        let collider = rp::ColliderBuilder::new(shape.debris_collider(limit.get()))
            .mass_properties(body.mass_properties().local_mprops)
            .friction(material.friction)
            .friction_combine_rule(material.friction_combine_rule)
            .user_data(PROXY);
        // Removing the first collider invalidates the borrowed handle slice.
        let old = handles.to_vec();
        for h in old {
            self.sim.remove_collider(h);
        }
        self.sim.insert_collider(collider, Some(id.0));
        self.sim.bodies[id.0].recompute_mass_properties_from_colliders(&self.sim.colliders);
        let activation = self.sim.bodies[id.0].activation_mut();
        activation.normalized_linear_threshold = 0.11;
        activation.time_until_sleep = 0.22;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Attachment, BodyId, Config, Joint, PhysicsWorld, VoxelVolume};
    use glam::{DQuat, DVec3, IVec3};
    use roxlap_scene::VoxColor;

    #[test]
    fn debris_solver_iterations_preserve_defaults_and_reject_zero() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        assert_eq!(world.sim.integration_parameters.num_solver_iterations, 8);
        world.set_solver_iterations(4).unwrap();
        assert!(world.set_solver_iterations(0).is_err());
        assert_eq!(world.sim.integration_parameters.num_solver_iterations, 4);
    }

    fn column() -> (PhysicsWorld, BodyId, VoxelShape) {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut v = VoxelVolume::default();
        for z in -20i32..=19 {
            let r = if z.abs_diff(-1i32) <= 1 { 4 } else { 3 };
            for x in -r..=r {
                for y in -r..=r {
                    v.set_voxel(IVec3::new(x, y, z), Some(VoxColor::rgb(3, 5, 6)));
                }
            }
        }
        let shape = v.bake(DVec3::splat(1.5), 0.75).unwrap().unwrap();
        let id = world
            .spawn_voxels(DVec3::Y, DQuat::IDENTITY, DVec3::X, &shape, 0.1)
            .unwrap();
        (world, id, shape)
    }

    #[test]
    fn limited_stair_ties_keep_the_first_equal_support() {
        let block = |x| super::Block {
            lo: IVec3::new(x, 0, 0),
            hi: IVec3::new(x + 1, 1, 1),
        };
        let mut row = [block(0), block(-2), block(2)];
        super::spread_contacts(&mut row, 2);
        assert_eq!(row[1].lo.x, -2);
    }

    #[test]
    fn limited_stair_contacts_span_the_fragment_and_stay_inside_it() {
        let mut v = VoxelVolume::default();
        for x in 0..32 {
            for y in 0..6 {
                for z in 0..=x {
                    v.set_voxel(IVec3::new(x, y, z), Some(VoxColor::rgb(3, 5, 6)));
                }
            }
        }
        let shape = v.bake(DVec3::ZERO, 1.).unwrap().unwrap();
        assert!(shape.debris_boxes(usize::MAX).len() > 6);
        let boxes = shape.debris_boxes(6);
        assert_eq!(boxes.len(), 6);
        assert!(boxes.iter().any(|b| b.lo.x < 6));
        assert!(boxes.iter().any(|b| b.hi.x == 32));
        assert!(boxes.iter().all(|b| b.hi.z <= b.lo.x + 1));
    }

    #[test]
    fn debris_proxy_reduces_contacts_and_preserves_pose_mass_and_editing() {
        let (mut world, id, shape) = column();
        let before = &world.sim.bodies[id.0];
        let count = before.colliders().len();
        let mass = before.mass_properties().local_mprops;
        let pose = *before.position();
        assert!(count > 1);
        assert!(world.simplify_debris(id, &shape));
        assert!(!world.simplify_debris(id, &shape));
        let b = &world.sim.bodies[id.0];
        assert_eq!(b.colliders().len(), 1);
        assert!(
            b.activation().time_until_sleep < rp::RigidBodyActivation::default_time_until_sleep()
        );
        assert_eq!(b.mass_properties().local_mprops, mass);
        assert_eq!(*b.position(), pose);
        assert_eq!(world.body(id).unwrap().velocity, DVec3::X);
        assert!(world.set_voxel_shape(id, &shape, 0.1).unwrap());
        assert_eq!(world.sim.bodies[id.0].colliders().len(), count);
        assert_eq!(
            world.sim.bodies[id.0].activation().time_until_sleep,
            rp::RigidBodyActivation::default_time_until_sleep()
        );
        assert!(world.simplify_debris(id, &shape));
        world.remove(id);
        assert!(!world.simplify_debris(id, &shape));
    }

    #[test]
    fn debris_proxy_declines_an_unrelated_snapshot_or_attached_body() {
        let (mut world, id, shape) = column();
        let (_, _, other) = column();
        assert!(!world.simplify_debris(id, &other));
        world
            .connect(
                Attachment::World(DVec3::ZERO),
                Attachment::Local(id, DVec3::ZERO),
                Joint::Ball,
            )
            .unwrap();
        assert!(!world.simplify_debris(id, &shape));
        assert_eq!(world.sim.bodies[id.0].colliders().len(), shape.parts.len());
    }
}
