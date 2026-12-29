//! Check the fitted cells against bodies at the instant of the handoff.
//! The last broad phase can miss fresh spawns, parked bodies and edits.
use super::Stone;
use crate::{BodyId, PhysicsWorld, pose, raw, rp};
use glam::DVec3;
use rapier3d_f64::parry::{
    bounding_volume::BoundingVolume,
    query::intersection_test,
    shape::{Cuboid, Shape},
};
use roxlap_scene::GridTransform;

struct Clearance<'a> {
    stone: &'a Stone,
    grid: rp::Pose,
    bounds: rp::Aabb,
    scale: f64,
    voxel: Cuboid,
}

impl Stone {
    pub(super) fn blocker(
        &self,
        world: &PhysicsWorld,
        source: BodyId,
        t: GridTransform,
    ) -> Option<BodyId> {
        let scale = t.voxel_world_size;
        let grid = pose(t.origin, t.rotation);
        let bounds = rp::Aabb::new(
            raw(self.lo.as_dvec3() * scale),
            raw((self.hi.as_dvec3() + DVec3::ONE) * scale),
        )
        .transform_by(&grid);
        // Flush faces and ordinary solver slop are safe. Cap the inset for
        // games whose voxel scale is very small relative to a physics metre.
        let skin = world
            .sim
            .integration_parameters
            .allowed_linear_error()
            .min(0.01 * scale);
        let check = Clearance {
            stone: self,
            grid,
            bounds,
            scale,
            voxel: Cuboid::new(rp::Vector::splat(0.5 * scale - skin)),
        };
        world.sim.bodies.iter().find_map(|(id, body)| {
            (id != source.0 && check.blocks(world, BodyId(id), body)).then_some(BodyId(id))
        })
    }
}

impl Clearance<'_> {
    fn blocks(&self, world: &PhysicsWorld, id: BodyId, body: &rp::RigidBody) -> bool {
        // A simplified collision proxy can omit a tip that will come back
        // as soon as the player walks up to the pile.
        if let Some(full) = world.simplified.get(&id) {
            return full
                .parts
                .iter()
                .any(|part| self.intersects(body.position(), &*part.shape));
        }
        body.colliders().iter().any(|&h| {
            let c = &world.sim.colliders[h];
            let at = *body.position() * c.position_wrt_parent().unwrap();
            !c.is_sensor() && self.intersects(&at, c.shape())
        })
    }

    fn intersects(&self, at: &rp::Pose, shape: &dyn Shape) -> bool {
        if !self.bounds.intersects(&shape.compute_aabb(at)) {
            return false;
        }
        let local = self.grid.inv_mul(at);
        let bounds = shape.compute_aabb(&local);
        self.stone.cells.iter().any(|p| {
            let center = raw((p.as_dvec3() + DVec3::splat(0.5)) * self.scale);
            if !bounds.intersects(&rp::Aabb::from_half_extents(
                center,
                self.voxel.half_extents,
            )) {
                return false;
            }
            let cell = rp::Pose::from_translation(center);
            intersection_test(&cell, &self.voxel, &local, shape)
                .map_or(true, |hit| hit.intersecting)
        })
    }
}
