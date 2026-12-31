//! Contact detail is transient. Edits and restored stones start exact.
//! Keep a gap between the two distances so walking along the edge of a
//! pile won't keep rebuilding the same contacts.
use super::{Kind, Prop, Works};
use glam::DVec3;
use roxlap_physics::{BodyId, PhysicsWorld};
use std::{io, num::NonZeroUsize};

const FAR_BOXES: NonZeroUsize = NonZeroUsize::new(6).unwrap();

impl Works {
    pub fn resting_stones(&self, world: &PhysicsWorld) -> usize {
        self.props
            .iter()
            .filter(|p| world.resting_debris(p.id))
            .count()
    }

    pub fn exact_contact(&self, world: &mut PhysicsWorld, id: BodyId) -> io::Result<()> {
        if world.simplified_debris(id)
            && let Some(p) = self.props.iter().find(|p| p.id == id)
        {
            world.set_voxel_shape(id, &p.volume.shape, p.volume.kg_per_cell)?;
        }
        Ok(())
    }

    pub fn update_contacts(&self, world: &mut PhysicsWorld, eye: DVec3) -> io::Result<()> {
        if self.secondary.is_none() || self.exact_debris {
            return Ok(());
        }
        let busy = self.fragments() >= 24 || self.debris_pressure() > 0;
        world.set_solver_iterations(if busy { 4 } else { 8 })?;
        self.refresh_contacts(world, eye, busy)
    }

    fn refresh_contacts(&self, world: &mut PhysicsWorld, eye: DVec3, busy: bool) -> io::Result<()> {
        let mut changes = 0;
        for prop in self
            .props
            .iter()
            .filter(|p| p.fragment && p.kind == Kind::DEBRIS)
        {
            if self.update_contact(world, prop, eye, busy)? {
                changes += 1;
                if changes == 6 {
                    break;
                }
            }
        }
        Ok(())
    }

    fn update_contact(
        &self,
        world: &mut PhysicsWorld,
        prop: &Prop,
        eye: DVec3,
        busy: bool,
    ) -> io::Result<bool> {
        let Some(b) = world.body(prop.id) else {
            return Ok(false);
        };
        let distance = b.position.distance_squared(eye);
        if world.simplified_debris(prop.id) {
            if distance < 32. * 32. {
                self.exact_contact(world, prop.id)?;
                return Ok(true);
            }
        } else if busy
            && distance > 52. * 52.
            && world.simplify_debris_with_limit(
                prop.id,
                &prop.volume.shape,
                self.far_boxes.unwrap_or(FAR_BOXES),
            )
        {
            world.set_damping(prop.id, 0., 0.7)?;
            return Ok(true);
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use crate::props::Works;
    use glam::{DVec3, IVec3};
    use roxlap_physics::{Config, PhysicsWorld};

    #[test]
    fn debris_contact_range_limits_changes_and_restores_nearby_shapes() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut works = Works {
            secondary: Some(0),
            ..Works::default()
        };
        let ids: Vec<_> = (0..24)
            .map(|i| works.drop_test_stone(&mut world, IVec3::new(0, i * 8, 0)))
            .collect();
        let count = |w: &PhysicsWorld| ids.iter().filter(|&&id| w.simplified_debris(id)).count();
        works.exact_debris = true;
        works.update_contacts(&mut world, DVec3::X * 64.).unwrap();
        assert_eq!(count(&world), 0);
        works.exact_debris = false;
        works.update_contacts(&mut world, DVec3::X * 64.).unwrap();
        assert_eq!(count(&world), 6);
        for _ in 0..3 {
            works.update_contacts(&mut world, DVec3::X * 64.).unwrap();
        }
        works.update_contacts(&mut world, DVec3::X * 32.).unwrap();
        assert_eq!(count(&world), 24);
        works.update_contacts(&mut world, DVec3::ZERO).unwrap();
        assert_eq!(count(&world), 20);
        assert!(world.simplified_debris(ids[4]));
        works.update_contacts(&mut world, DVec3::X * 52.).unwrap();
        assert!(!world.simplified_debris(ids[0]));
        works.exact_contact(&mut world, ids[23]).unwrap();
        assert!(!world.simplified_debris(ids[23]));
    }
}
