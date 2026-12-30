//! Sample a water surface at rotating bodies' displaced volume. Nothing
//! here owns the water grid or assumes a particular fluid solver.
use crate::{Anchor, BodyId, DT, PhysicsWorld, Scene, io, raw, rp, vec};
use glam::{DQuat, DVec3};
use std::collections::HashSet;
mod parcel;
mod voxels;
pub use voxels::BuoyantVoxels;

/// A vertical span in +Z-down world coordinates at the requested XY.
/// A sampler can select a span by Z for stacked pools.
#[derive(Clone, Copy, Debug)]
pub struct WaterColumn {
    /// Top of the water in world units.
    pub surface_z: f64,
    /// Lower boundary in world units.
    pub bed_z: f64,
    /// Local current in world units per second.
    pub velocity: DVec3,
    /// Effective density in kilograms per cubic metre. Use zero for
    /// free-falling streams that transfer drag without hydrostatic lift.
    pub density: f64,
    /// Drag rate (inverse seconds) for a fully submerged body. Zero also
    /// disables vertical damping at the free surface.
    pub drag: f64,
}

impl WaterColumn {
    /// Fresh water with a drag rate of 6 per second.
    #[must_use]
    pub fn new(surface_z: f64, bed_z: f64, velocity: DVec3) -> Self {
        Self {
            surface_z,
            bed_z,
            velocity,
            density: 1000.,
            drag: 6.,
        }
    }

    fn valid(self) -> bool {
        self.velocity.is_finite()
            && self.surface_z.is_finite()
            && self.bed_z.is_finite()
            && self.density.is_finite()
            && self.density >= 0.
            && self.drag.is_finite()
            && self.drag >= 0.
    }

    fn fraction(self, z: f64, r: f64) -> f64 {
        let hi = (z + r).min(self.bed_z);
        let lo = (z - r).max(self.surface_z);
        (hi - lo).max(0.) / (2. * r)
    }
}

// One load for the whole body. All points see the same pre-step velocity.
#[derive(Default)]
struct Load {
    linear: DVec3,
    torque: DVec3,
}
impl Load {
    fn apply_to_fragment(self, body: &mut rp::RigidBody, gravity: DVec3) {
        // A resting stone can support the remaining weight on the bed.
        // Only a current or net upward lift should wake it.
        let wake = self.linear.z < -gravity.z * body.mass()
            || self.linear.truncate().length() > body.mass() * gravity.length() * 0.05;
        if body.is_sleeping() && !wake {
            return;
        }
        // Balance gravity during each solver substep. A single impulse
        // changes position even when the final velocity is exactly zero.
        self.apply(body, wake);
    }

    fn apply(self, body: &mut rp::RigidBody, wake: bool) {
        if self.linear.is_finite() && self.torque.is_finite() {
            body.add_force(raw(self.linear), wake);
            body.add_torque(raw(self.torque), wake);
        }
    }
}

struct Sample<'a> {
    body: &'a rp::RigidBody,
    gravity: DVec3,
    volume: f64,
    weight: f64,
    radius: f64,
}

impl Sample<'_> {
    fn add(&self, load: &mut Load, point: DVec3, water: WaterColumn) {
        if !water.valid() {
            return;
        }
        let wet = water.fraction(point.z, self.radius);
        if wet == 0. {
            return;
        }
        let lift = -self.gravity * (water.density * self.volume);
        let relative = water.velocity - vec(self.body.velocity_at_point(raw(point)));
        let mass = self.body.mass() * self.weight;
        let drag = wet * (1. - (-water.drag * DT).exp());
        let mut fraction = DVec3::splat(drag);
        // Shallow hulls have little wetted drag. At the waterline the
        // change in lift per unit depth is a spring stiffness. Dampen
        // only the remaining normal speed, never reverse it.
        if water.drag > 0. && (point.z - water.surface_z).abs() < self.radius {
            let stiffness = -lift.z / (2. * self.radius);
            let rate = 2. * (stiffness / mass).sqrt();
            fraction.z += (1. - drag) * (1. - (-rate * DT).exp());
        }
        let force = lift * wet + relative * fraction * (mass / DT);
        load.linear += force;
        load.torque += (point - vec(self.body.center_of_mass())).cross(force);
    }
}

fn probes() -> impl Iterator<Item = DVec3> {
    let offsets = [-1., 0., 1.];
    offsets.into_iter().flat_map(move |x| {
        offsets
            .into_iter()
            .flat_map(move |y| offsets.into_iter().map(move |z| DVec3::new(x, y, z)))
    })
}

fn load(
    body: &rp::RigidBody,
    half: DVec3,
    scale: f64,
    gravity: DVec3,
    water: &mut impl FnMut(DVec3) -> Option<WaterColumn>,
) -> Load {
    let rotation = DQuat::from_array(body.rotation().to_array());
    let cell = half * (2. / 3.);
    let sample = Sample {
        body,
        gravity,
        volume: (cell / scale).element_product(),
        weight: 1. / 27.,
        // Match the projected variance of a rotated sample with a vertical interval.
        radius: ((rotation.inverse() * DVec3::Z) * cell).length() * 0.5,
    };
    let mut load = Load::default();
    for offset in probes() {
        let point = vec(body.translation()) + rotation * (offset * cell);
        if let Some(column) = water(point) {
            sample.add(&mut load, point, column);
        }
    }
    load
}

impl PhysicsWorld {
    /// Step like [Self::step], sampling water only when the step will advance.
    /// Each selected dynamic cuboid receives lift, drag and torque from 27
    /// subsamples. Return `None` for dry space. The surface is read-only.
    /// Skips expired, suspended, duplicate and non-box bodies.
    ///
    /// # Errors
    /// As for [Self::step].
    pub fn step_with_buoyancy(
        &mut self,
        scene: &Scene,
        anchors: &[Anchor],
        boxes: &[BodyId],
        mut water: impl FnMut(DVec3) -> Option<WaterColumn>,
    ) -> io::Result<crate::Step> {
        let step = self.prepare_step(scene, anchors)?;
        if step.advanced {
            let mut seen = HashSet::with_capacity(boxes.len());
            for &id in boxes {
                if seen.insert(id) {
                    self.float_box(id, &mut water);
                }
            }
            self.sim.step();
            self.clear_buoyancy(seen);
        }
        Ok(step)
    }

    // Rapier retains user forces until cleared, including on dry steps.
    fn clear_buoyancy(&mut self, bodies: HashSet<BodyId>) {
        for id in bodies {
            if let Some(b) = self.sim.bodies.get_mut(id.0) {
                b.reset_forces(false);
                b.reset_torques(false);
            }
        }
    }

    fn float_box(&mut self, id: BodyId, water: &mut impl FnMut(DVec3) -> Option<WaterColumn>) {
        let Some(body) = self.sim.bodies.get_mut(id.0) else {
            return;
        };
        if !body.is_enabled() || !body.is_dynamic() {
            return;
        }
        let &[handle] = body.colliders() else {
            return;
        };
        let Some(shape) = self.sim.colliders[handle].shape().as_cuboid() else {
            return;
        };
        let scale = self.sim.integration_parameters.length_unit;
        load(
            body,
            vec(shape.half_extents),
            scale,
            vec(self.sim.gravity),
            water,
        )
        .apply(body, true);
    }
}

#[cfg(test)]
mod tests;
