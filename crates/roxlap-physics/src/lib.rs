//! Optional native rigid-body simulation in Roxlap world coordinates (+Z down).
//!
//! Pass the current player and any other active regions to [`PhysicsWorld::step`].
//! A dedicated CPU worker cooks only the requested chunks. [`PhysicsWorld::pump`]
//! can prepare the same regions without advancing time, including before a teleport.
//! Use [`PhysicsWorld::step_with_impacts`] and [`PhysicsWorld::fracture_volume`]
//! for contact-driven cuts with per-voxel [`FractureMaterial`] rules.
//! For large volumes, [`PhysicsWorld::fracture_async`] prepares the pieces off-thread.
//! Use [`Impacts::terrain`] with [`TerrainChipping::apply`] to extract
//! chips from marked regions of fixed terrain.
//! Use [`Masonry`] for local bearing loads, shear, torque and arch thrust.
//! [`Destruction`] streams registered structures and publishes bounded releases.
//! [`checkpoint::Journal`] saves changed terrain and host records in the background.
//! Read [`PhysicsWorld::voxel_pressures`] for contact loads on loose bodies.
//! Use [`LoadGraph`] for sustained overload and redistribution between supports.
//! Use [`TerrainBrush`] to carve terrain and detach unsupported islands by hand.
//! Use [`TerrainDemolition`] for scripted cuts through several supports at once.
//! Pass free fragments to [`DebrisStream`] for reversible sleep and disk paging.
//! [`RubbleLayer`] merges sleeping stones into editable terrain on resident ground.
//! See the `foundry`, `physics_lab` and `newtons_cradle` examples.

mod buoyancy;
pub use buoyancy::{BuoyantVoxels, WaterColumn};
mod budget;
pub use budget::SimulationBudget;
pub mod checkpoint;
mod debris;
mod supports;
pub use supports::{JointContacts, MovingSupports};
mod settling;
pub use settling::{SettlingConfig, SettlingPass};
mod simulation;
mod walker;
mod worker;
pub use debris::{Debris, DebrisConfig, DebrisState, DebrisStatus, DebrisStream, RestoredDebris};
pub use simulation::{Simulation, SimulationFrame, SimulationThread};
pub use walker::WalkerDrive;
pub use worker::DestructionStats;
mod geometry;
pub use geometry::{VolumeSplit, VoxelPiece, VoxelShape, VoxelVolume};
pub use roxlap_scene::VoxelHit;
mod chips;
pub use chips::{
    AsyncDemolition, ChipLimits, ChipMaterial, FractureAction, RubbleBudget, RubbleLayer,
    RubbleOutcome, RubblePolicy, TerrainBrush, TerrainChipping, TerrainCut, TerrainDemolition,
    TerrainFragments, TerrainMaterials, TerrainPiece, TerrainVoxel,
};
mod district;
pub use district::{
    Destruction, DestructionBudget, DestructionStep, Fallen, Release, StructureConfig, StructureId,
};
mod masonry;
pub use masonry::{Arch, AsyncMasonry, Bearing, Masonry, MasonryMaterial};
mod structure;
pub use structure::{LoadGraph, MemberLoad, MemberState};
mod pressure;
pub use pressure::VoxelPressure;
mod impact;
pub use impact::{Impact, Impacts, TerrainImpact, TerrainLoad};
mod damage;
pub use damage::{
    AsyncFracture, Crack, Fracture, FractureBudget, FractureMaterial, FractureQueue, patterns,
};
mod joint;
pub use joint::{Attachment, Hit, Joint, JointId};
mod terrain;

use glam::{DQuat, DVec3};
use rapier3d_f64::prelude as rp;
use roxlap_scene::{Scene, Solidity};
use std::io;
use terrain::Terrain;
pub use terrain::TerrainStatus;

/// Fixed duration of one successful step, in seconds.
pub const DT: f64 = 1.0 / 60.0;
const GRAVITY: f64 = 9.81;

// An upward normal only counts when this contact actually carried load.
fn carries(m: &rp::ContactManifold, body: rp::RigidBodyHandle, min_up: f64) -> bool {
    let up = if m.data.rigid_body1 == Some(body) {
        m.data.normal.z
    } else {
        -m.data.normal.z
    };
    up > min_up
        && m.data
            .solver_contacts
            .iter()
            .any(|c| m.points[c.contact_indices()[0] as usize].data.impulse > 0.)
}

/// One world-space sphere. Overlapping anchors share terrain and bodies.
/// A zero radius requests the point and any chunks touching it.
#[derive(Clone, Copy, Debug)]
pub struct Anchor {
    /// Centre in scene coordinates.
    pub center: DVec3,
    /// Radius in world units, independent of each grid's voxel scale.
    pub radius: f64,
}

impl Anchor {
    fn contains(self, point: DVec3) -> bool {
        self.center.distance_squared(point) <= self.radius * self.radius
    }
}

/// World settings. Use the same solidity policy as the character controller.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// World units per metre. Gravity and contact tolerances scale together.
    pub units_per_meter: f64,
    /// Maximum queued, running and undrained chunk builds combined.
    pub max_in_flight: usize,
    /// Exposed colour filter and bedrock policy. Also used for local terrain edits.
    pub solidity: Solidity,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            units_per_meter: 1.,
            max_in_flight: 2,
            solidity: Solidity::default(),
        }
    }
}

/// Generational handle scoped to the world that created it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BodyId(rp::RigidBodyHandle);

/// Shape dimensions in world units.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub enum Shape {
    /// Half extents along the three local axes.
    Cuboid(DVec3),
    /// Sphere radius.
    Ball(f64),
    /// Rotation-locked Z capsule. Starts frictionless. [`PhysicsWorld::drive_walker`]
    /// enables grip when standing still on a support.
    UprightCapsule {
        /// Half the distance between the hemisphere centres.
        half_segment: f64,
        /// Radius of both caps and the cylinder.
        radius: f64,
    },
}

/// Initial state of a freely moving solid.
#[derive(Clone, Copy, Debug)]
pub struct Body {
    /// Centre of mass.
    pub position: DVec3,
    /// Unit quaternion, local to world.
    pub rotation: DQuat,
    /// World units per second.
    pub velocity: DVec3,
    /// Collision geometry.
    pub shape: Shape,
    /// Kilograms.
    pub mass: f64,
}

const SOLID_FRICTION: f64 = 0.7;

impl Body {
    /// A box initially at rest. Dimensions are half extents.
    #[must_use]
    pub fn cuboid(position: DVec3, half_extents: DVec3, mass: f64) -> Self {
        Self {
            position,
            rotation: DQuat::IDENTITY,
            velocity: DVec3::ZERO,
            shape: Shape::Cuboid(half_extents),
            mass,
        }
    }

    /// A sphere initially at rest.
    #[must_use]
    pub fn ball(position: DVec3, radius: f64, mass: f64) -> Self {
        Self {
            shape: Shape::Ball(radius),
            ..Self::cuboid(position, DVec3::ONE, mass)
        }
    }

    fn collider(self) -> io::Result<rp::ColliderBuilder> {
        let shape = match self.shape {
            Shape::Cuboid(h) if h.is_finite() && h.min_element() > 0. => {
                rp::ColliderBuilder::cuboid(h.x, h.y, h.z)
            }
            Shape::Ball(r) if positive(r) => rp::ColliderBuilder::ball(r),
            Shape::UprightCapsule {
                half_segment,
                radius,
            } if positive(half_segment) && positive(radius) && self.rotation == DQuat::IDENTITY => {
                return Ok(rp::ColliderBuilder::capsule_z(half_segment, radius)
                    .mass(self.mass)
                    .friction(0.)
                    .friction_combine_rule(rp::CoefficientCombineRule::Min));
            }
            _ => {
                return Err(invalid(
                    "expected finite positive dimensions and an upright capsule",
                ));
            }
        };
        Ok(shape.mass(self.mass).friction(SOLID_FRICTION))
    }
}

/// Current simulation pose, directly usable for sprite transforms.
#[derive(Clone, Copy, Debug)]
pub struct BodyState {
    /// World-space body origin. A voxel edit may shift the centre of mass relative to this pivot.
    pub position: DVec3,
    /// Local to world orientation.
    pub rotation: DQuat,
    /// Linear velocity in world units per second.
    pub velocity: DVec3,
    /// At rest in the solver.
    pub sleeping: bool,
    /// Outside all active mechanisms on the last completed tick.
    pub suspended: bool,
}

/// Result of requesting one fixed tick.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    /// False while terrain needed for the next movement is cold. No time elapsed.
    pub advanced: bool,
    /// Streaming progress after this call.
    pub terrain: TerrainStatus,
}

fn positive(v: f64) -> bool {
    v.is_finite() && v > 0.
}
fn invalid(reason: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, reason.to_owned())
}
fn vec(v: rp::Vector) -> DVec3 {
    DVec3::from_array(v.to_array())
}
fn raw(v: DVec3) -> rp::Vector {
    rp::Vector::from_array(v.to_array())
}
fn pose(pos: DVec3, rot: DQuat) -> rp::Pose {
    rp::Pose::from_parts(raw(pos), rp::Rotation::from_array(rot.to_array()))
}

/// One independent simulation, with no renderer or window dependency.
pub struct PhysicsWorld {
    sim: rp::PhysicsWorld,
    terrain: Terrain,
    demolition: worker::Worker,
    // At most one current fracture per body, without retaining its snapshot.
    fractures: std::collections::HashMap<BodyId, std::sync::Weak<()>>,
    resting: std::collections::HashMap<rp::RigidBodyHandle, debris::rest::Rest>,
    // Shared exact pages while the solver uses a subset of the boxes.
    simplified: std::collections::HashMap<BodyId, VoxelShape>,
    fixed: rp::RigidBodyHandle,
}

impl PhysicsWorld {
    /// Start a dedicated terrain worker. The world owns the worker's input channel.
    ///
    /// # Errors
    /// Invalid scale or job limit, or the operating system could not start a thread.
    pub fn new(config: Config) -> io::Result<Self> {
        if !positive(config.units_per_meter) || config.max_in_flight == 0 {
            return Err(invalid("expected positive world scale and job limit"));
        }
        let mut sim = rp::PhysicsWorld::new();
        sim.gravity = rp::Vector::Z * (GRAVITY * config.units_per_meter);
        sim.integration_parameters.dt = DT;
        sim.integration_parameters.length_unit = config.units_per_meter;
        sim.integration_parameters.num_solver_iterations = 8;
        let fixed = sim.insert_body(rp::RigidBodyBuilder::fixed());
        Ok(Self {
            fixed,
            sim,
            terrain: Terrain::new(config)?,
            demolition: worker::Worker::default(),
            fractures: std::collections::HashMap::new(),
            resting: std::collections::HashMap::new(),
            simplified: std::collections::HashMap::new(),
        })
    }

    /// Use one collider per occupied 16³ terrain page. A chip can then
    /// replace just the affected pages while keeping other contacts alive.
    ///
    /// # Errors
    /// Same as [`Self::new`].
    pub fn with_paged_terrain(config: Config) -> io::Result<Self> {
        let mut world = Self::new(config)?;
        world.terrain.paged = true;
        Ok(world)
    }

    /// Insert a dynamic solid. An anchor touching its bounds activates it.
    ///
    /// # Errors
    /// Rejects invalid dimensions, mass, pose or velocity.
    pub fn spawn(&mut self, body: Body) -> io::Result<BodyId> {
        let rb = Self::dynamic(body.position, body.rotation, body.velocity, body.mass)?;
        let rb = if matches!(body.shape, Shape::UprightCapsule { .. }) {
            rb.lock_rotations()
        } else {
            rb
        };
        Ok(BodyId(self.sim.insert(rb, body.collider()?).0))
    }

    /// Spawn a dynamic body directly from baked voxel pages, using the
    /// same friction and continuous collision detection as a solid box.
    /// The position is the world position of the shape's bake pivot.
    ///
    /// # Errors
    /// Rejects invalid poses, velocities and non-positive or non-finite mass.
    pub fn spawn_voxels(
        &mut self,
        position: DVec3,
        rotation: DQuat,
        velocity: DVec3,
        shape: &VoxelShape,
        kg_per_cell: f64,
    ) -> io::Result<BodyId> {
        let mass = kg_per_cell * f64::from(shape.count());
        let rb = Self::dynamic(position, rotation, velocity, mass)?;
        let id = BodyId(self.sim.insert_body(rb));
        let material = rp::ColliderMaterial {
            friction: SOLID_FRICTION,
            ..Default::default()
        };
        self.install_parts(id, shape, kg_per_cell, material);
        Ok(id)
    }

    fn dynamic(
        position: DVec3,
        rotation: DQuat,
        velocity: DVec3,
        mass: f64,
    ) -> io::Result<rp::RigidBodyBuilder> {
        if !position.is_finite()
            || !velocity.is_finite()
            || !rotation.is_normalized()
            || !positive(mass)
        {
            return Err(invalid(
                "expected a finite pose and velocity, unit rotation and positive mass",
            ));
        }
        Ok(rp::RigidBodyBuilder::dynamic()
            .pose(pose(position, rotation))
            .linvel(raw(velocity))
            .ccd_enabled(true))
    }

    /// Read the last solved pose. Removed handles return `None`.
    #[must_use]
    pub fn body(&self, id: BodyId) -> Option<BodyState> {
        let b = self.sim.bodies.get(id.0)?;
        Some(BodyState {
            position: vec(b.translation()),
            rotation: DQuat::from_array(b.rotation().to_array()),
            velocity: vec(b.linvel()),
            sleeping: b.is_sleeping(),
            suspended: !b.is_enabled(),
        })
    }

    /// Update a body's colliders, preserving its origin, velocity and links.
    /// For constant density pass the original mass divided by its occupied cell count.
    /// Returns false for expired handles. Scene queries update on the next step.
    ///
    /// # Errors
    /// The resulting mass must be positive and finite.
    pub fn set_voxel_shape(
        &mut self,
        id: BodyId,
        voxels: &VoxelShape,
        kg_per_cell: f64,
    ) -> io::Result<bool> {
        let mass = kg_per_cell * f64::from(voxels.count());
        if !positive(mass) {
            return Err(invalid("invalid voxel mass"));
        }
        let Some(body) = self.sim.bodies.get(id.0) else {
            return Ok(false);
        };
        let material = *self.sim.colliders[body.colliders()[0]].material();
        if self.simplified_debris(id) {
            let activation = self.sim.bodies[id.0].activation_mut();
            activation.time_until_sleep = rp::RigidBodyActivation::default_time_until_sleep();
            activation.normalized_linear_threshold =
                rp::RigidBodyActivation::default_normalized_linear_threshold();
        }
        self.movable(id.0);
        self.install_parts(id, voxels, kg_per_cell, material);
        Ok(true)
    }

    fn install_parts(
        &mut self,
        id: BodyId,
        voxels: &VoxelShape,
        kg_per_cell: f64,
        material: rp::ColliderMaterial,
    ) {
        use std::{collections::HashMap, sync::Arc};
        self.fractures.remove(&id);
        self.simplified.remove(&id);
        // Cached pages retain the same shape allocation. Keep the corresponding
        // live collider and its contact history even when a sibling was edited.
        let key = |shape: &rp::SharedShape| Arc::as_ptr(&shape.0).cast::<()>();
        let mut old: HashMap<_, _> = self.sim.bodies[id.0]
            .colliders()
            .iter()
            .map(|&h| (key(self.sim.colliders[h].shared_shape()), h))
            .collect();
        for part in voxels.parts.iter() {
            let mass = kg_per_cell * f64::from(part.count);
            if let Some(h) = old.remove(&key(&part.shape)) {
                if self.sim.colliders[h].mass() != mass {
                    self.sim.colliders[h].set_mass(mass);
                }
                continue;
            }
            let collider = rp::ColliderBuilder::new(part.shape.clone())
                .mass(mass)
                .friction(material.friction)
                .friction_combine_rule(material.friction_combine_rule);
            let h = self.sim.insert_collider(collider, Some(id.0));
            terrain::wake_near(&mut self.sim, h);
        }
        // Keep Rapier handle recycling independent of the hash seed and allocation addresses.
        let mut removed: Vec<_> = old.into_values().collect();
        removed.sort_unstable_by_key(|h| h.into_raw_parts());
        for h in removed {
            terrain::wake_near(&mut self.sim, h);
            self.sim.remove_collider(h);
        }
        let body = &mut self.sim.bodies[id.0];
        body.recompute_mass_properties_from_colliders(&self.sim.colliders);
        body.wake_up(true);
    }

    /// Set constraint solver iterations per fixed step (default 8).
    /// Lower counts save time at the cost of more compliant contacts and joints.
    ///
    /// # Errors
    /// Zero would prevent the solver from advancing.
    pub fn set_solver_iterations(&mut self, count: usize) -> io::Result<()> {
        if count == 0 {
            return Err(invalid("expected a positive solver iteration count"));
        }
        self.sim.integration_parameters.num_solver_iterations = count;
        Ok(())
    }

    /// Set linear and angular damping rates in inverse seconds. Zero leaves
    /// that motion undamped. Returns false for an expired body.
    ///
    /// # Errors
    /// Both rates must be finite and nonnegative.
    pub fn set_damping(&mut self, id: BodyId, linear: f64, angular: f64) -> io::Result<bool> {
        if ![linear, angular]
            .into_iter()
            .all(|v| v.is_finite() && v >= 0.)
        {
            return Err(invalid("expected finite nonnegative damping rates"));
        }
        let Some(b) = self.sim.bodies.get_mut(id.0) else {
            return Ok(false);
        };
        b.set_linear_damping(linear);
        b.set_angular_damping(angular);
        Ok(true)
    }

    /// Apply a centre-of-mass impulse in kg × world units / second.
    /// Wakes the target. Returns false if the handle has expired.
    ///
    /// # Errors
    /// Rejects non-finite impulses without changing the body.
    pub fn apply_impulse(&mut self, id: BodyId, impulse: DVec3) -> io::Result<bool> {
        if !impulse.is_finite() {
            return Err(invalid("expected a finite impulse"));
        }
        let Some(body) = self.movable(id.0) else {
            return Ok(false);
        };
        body.apply_impulse(raw(impulse), true);
        Ok(true)
    }

    /// Delete a body and its shape. Returns false for an expired handle.
    pub fn remove(&mut self, id: BodyId) -> bool {
        self.fractures.remove(&id);
        self.resting.remove(&id.0);
        self.simplified.remove(&id);
        self.sim.remove_body(id.0).is_some()
    }

    /// Refresh terrain without advancing time. Retry until `is_ready()` before teleporting.
    /// Keep the current anchors in the list while adding a destination.
    ///
    /// # Errors
    /// Reports invalid inputs, worker failure or unreadable archive data.
    pub fn pump(&mut self, scene: &Scene, anchors: &[Anchor]) -> io::Result<TerrainStatus> {
        let active = self.active(anchors);
        self.terrain.pump(&mut self.sim, scene, anchors, &active)
    }

    /// Attempt exactly one [`DT`] tick. Use a fixed-step accumulator and cap catch-up.
    /// A joint-connected group freezes only when all its bounds leave the spheres.
    ///
    /// # Errors
    /// Propagates [`Self::pump`] errors without stepping.
    pub fn step(&mut self, scene: &Scene, anchors: &[Anchor]) -> io::Result<Step> {
        let step = self.prepare_step(scene, anchors)?;
        if step.advanced {
            self.sim.step();
        }
        Ok(step)
    }

    fn prepare_step(&mut self, scene: &Scene, anchors: &[Anchor]) -> io::Result<Step> {
        let active = self.active(anchors);
        let terrain = self.terrain.pump(&mut self.sim, scene, anchors, &active)?;
        let advanced = terrain.blocking == 0;
        if advanced {
            self.demolition.commits = 0;
            self.wake_piles(&active);
            self.activate(&active);
        }
        Ok(Step { advanced, terrain })
    }

    fn activate(&mut self, active: &joint::Active) {
        let changes: Vec<_> = self
            .sim
            .bodies
            .iter()
            .filter_map(|(id, b)| {
                let wake = active.contains(&id);
                let enabled = b.is_fixed() || wake;
                (enabled != b.is_enabled()
                    || (wake && b.is_fixed() && !self.resting.contains_key(&id)))
                .then_some((id, enabled))
            })
            .collect();
        for (id, enabled) in changes {
            let b = self.movable(id).unwrap();
            b.set_enabled(enabled);
            if enabled {
                b.wake_up(true);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reentering_the_active_region_resets_sleep_and_keeps_ccd() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let id = world.spawn(Body::ball(DVec3::ZERO, 0.2, 1.)).unwrap();
        world.sim.bodies[id.0].sleep();
        world.activate(&world.active(&[]));
        world.activate(&world.active(&[Anchor {
            center: DVec3::ZERO,
            radius: 1.,
        }]));
        let b = &world.sim.bodies[id.0];
        assert!(!b.is_sleeping());
        assert_eq!(b.activation().time_since_can_sleep, 0.);
        assert!(b.is_ccd_enabled());
    }

    #[test]
    fn changing_shape_restarts_the_sleep_timer_before_the_next_step() {
        use roxlap_scene::{Grid, GridTransform, VoxColor};
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let id = world.spawn(Body::ball(DVec3::ZERO, 1., 2.)).unwrap();
        let mut grid = Grid::new(GridTransform::identity());
        grid.set_voxel(glam::IVec3::ZERO, Some(VoxColor(0x80ff_9988)));
        let v = VoxelShape::from_chunk(grid.chunk(glam::IVec3::ZERO).unwrap(), DVec3::ZERO, 1.)
            .unwrap()
            .unwrap();
        world.sim.bodies[id.0].activation_mut().time_since_can_sleep = 1.;
        world.set_voxel_shape(id, &v, 1.).unwrap();
        assert_eq!(world.sim.bodies[id.0].activation().time_since_can_sleep, 0.);
    }
}

#[cfg(test)]
mod patch_tests {
    use super::*;
    use glam::IVec3;
    use roxlap_scene::VoxColor;
    use std::sync::Arc;

    #[test]
    fn one_edit_replaces_only_the_dirty_collider_and_repaint_keeps_all_contacts() {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let body = world.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
        let mut v = VoxelVolume::default();
        for x in 0..48 {
            v.set_voxel(IVec3::X * x, Some(VoxColor(0x8077_6655)));
        }
        let rebuild = |w: &mut PhysicsWorld, v: &VoxelVolume| {
            assert_eq!(
                w.rebuild_volume(body, v, DVec3::ZERO, 1., 2.)
                    .unwrap()
                    .len(),
                1
            );
        };
        let shapes = |w: &PhysicsWorld| {
            w.sim.bodies[body.0]
                .colliders()
                .iter()
                .map(|&h| (h, w.sim.colliders[h].shared_shape().clone()))
                .collect::<Vec<_>>()
        };
        let initial = v.bake(DVec3::ZERO, 1.).unwrap().unwrap();
        world.set_voxel_shape(body, &initial, 2.).unwrap();
        let original = shapes(&world);
        rebuild(&mut world, &v);
        let before = shapes(&world);
        assert_eq!(before.len(), 3);
        assert_eq!(original.len(), 3);
        v.set_voxel(IVec3::new(22, 1, 0), Some(VoxColor(0x8077_6655)));
        rebuild(&mut world, &v);
        let after = shapes(&world);
        let reused = |first: &[(rp::ColliderHandle, rp::SharedShape)],
                      second: &[(rp::ColliderHandle, rp::SharedShape)]| {
            first
                .iter()
                .filter(|(h, s)| {
                    second
                        .iter()
                        .any(|(k, t)| h == k && Arc::ptr_eq(&s.0, &t.0))
                })
                .count()
        };
        assert_eq!(reused(&original, &before), 3);
        assert_eq!(reused(&before, &after), 2);
        assert!((world.sim.bodies[body.0].mass() - 98.).abs() < 1e-8);
        v.set_voxel(IVec3::X, Some(VoxColor(0x80ff_1122)));
        rebuild(&mut world, &v);
        assert_eq!(reused(&after, &shapes(&world)), 3);
        world
            .rebuild_volume(body, &v, DVec3::ZERO, 1., 0.5)
            .unwrap();
        assert_eq!(reused(&after, &shapes(&world)), 3);
        assert!((world.sim.bodies[body.0].mass() - 24.5).abs() < 1e-8);
        world.rebuild_volume(body, &v, DVec3::ONE, 0.5, 1.).unwrap();
        assert_eq!(reused(&after, &shapes(&world)), 0);
        assert!((world.sim.bodies[body.0].mass() - 49.).abs() < 1e-8);
    }
}
