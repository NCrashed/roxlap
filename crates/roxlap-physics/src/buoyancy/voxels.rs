use super::{
    Anchor, BodyId, DQuat, DVec3, HashSet, Load, PhysicsWorld, Sample, Scene, WaterColumn, io, rp,
    vec,
};
use crate::{Impacts, Step, VoxelShape};

/// A uniformly dense solid. Supply the current shape after edits or splits.
/// Density controls draft independently of the mass used for collisions.
#[derive(Clone, Copy)]
pub struct BuoyantVoxels<'a> {
    /// Dynamic body to sample.
    pub body: BodyId,
    /// Occupied volume in the body's local coordinates.
    pub shape: &'a VoxelShape,
    /// Mean material density in kilograms per cubic metre.
    pub density: f64,
}

impl BuoyantVoxels<'_> {
    fn load(
        &self,
        body: &rp::RigidBody,
        gravity: DVec3,
        water: &mut impl FnMut(DVec3) -> Option<WaterColumn>,
    ) -> Load {
        let rotation = DQuat::from_array(body.rotation().to_array());
        let vertical = rotation.inverse() * DVec3::Z;
        let volume = f64::from(self.shape.count()) * self.shape.scale.powi(3);
        let mut load = Load::default();
        for [lo, hi] in self
            .shape
            .local_boxes_in(DVec3::NEG_INFINITY, DVec3::INFINITY)
        {
            // One probe for a chip, up to 3 per long axis. Weight each by
            // occupied volume, independent of how the mesher split the solid.
            let n = ((hi - lo) / (2. * self.shape.scale))
                .ceil()
                .clamp(DVec3::ONE, DVec3::splat(3.));
            let cell = (hi - lo) / n;
            let weight = cell.element_product() / volume;
            let sample = Sample {
                body,
                gravity,
                weight,
                volume: body.mass() * weight / self.density,
                radius: (vertical * cell).length() * 0.5,
            };
            for offset in centres(n.as_uvec3()) {
                let point = vec(body.translation()) + rotation * (lo + offset * cell);
                if let Some(column) = water(point) {
                    sample.add(&mut load, point, column);
                }
            }
        }
        load
    }
}

fn centres(n: glam::UVec3) -> impl Iterator<Item = DVec3> {
    (0..n.x).flat_map(move |x| {
        (0..n.y)
            .flat_map(move |y| (0..n.z).map(move |z| glam::UVec3::new(x, y, z).as_dvec3() + 0.5))
    })
}

impl PhysicsWorld {
    /// Step with lift, current drag and torque on voxel solids and collect
    /// impacts in the same step. Water is read-only. Samples use the exact
    /// merged boxes even when the collision representation is simplified.
    /// Skips duplicate, expired, disabled or static bodies and invalid densities.
    ///
    /// # Errors
    /// As for [Self::step_with_impacts].
    pub fn step_with_voxel_buoyancy<'a>(
        &mut self,
        scene: &Scene,
        anchors: &[Anchor],
        out: &mut Impacts,
        solids: impl IntoIterator<Item = BuoyantVoxels<'a>>,
        mut water: impl FnMut(DVec3) -> Option<WaterColumn>,
    ) -> io::Result<Step> {
        let mut seen = HashSet::new();
        let step = self.step_collecting(scene, anchors, out, |world| {
            let gravity = vec(world.sim.gravity);
            for solid in solids {
                if !crate::positive(solid.density) || !seen.insert(solid.body) {
                    continue;
                }
                if let Some(body) = world.sim.bodies.get_mut(solid.body.0)
                    && body.is_enabled()
                    && body.is_dynamic()
                {
                    solid
                        .load(body, gravity, &mut water)
                        .apply_to_fragment(body, gravity);
                }
            }
        })?;
        self.clear_buoyancy(seen);
        Ok(step)
    }
}
