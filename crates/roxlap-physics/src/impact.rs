//! Optional contact sampling. Read velocities before solving and impulses afterwards.
use crate::{Anchor, BodyId, PhysicsWorld, Step, invalid, rp, vec};
use glam::{DQuat, DVec3, IVec3};
use roxlap_scene::{GridId, GridTransform, Scene, SceneInstance};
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

/// The terrain side of a collision, captured before either body is edited.
#[derive(Clone, Copy, Debug)]
pub struct TerrainImpact {
    /// Dynamic body that struck the surface.
    pub body: BodyId,
    /// Owning grid, even when two grids overlap.
    pub grid: GridId,
    /// Chunk that supplied the contact.
    pub chunk: IVec3,
    /// Struck cell in signed grid coordinates.
    pub cell: IVec3,
    /// Dominant outward face in grid coordinates.
    pub normal: IVec3,
    /// World-space point on the fixed surface.
    pub point: DVec3,
    /// Normal impulse in N·s.
    pub impulse: f64,
    /// Closing speed in m/s.
    pub speed: f64,
    pub(crate) scene: SceneInstance,
    pub(crate) version: u64,
    pub(crate) transform: GridTransform,
}

impl TerrainImpact {
    fn key(&self, units: f64) -> impl Ord + use<> {
        (
            self.grid,
            self.body.0.into_raw_parts(),
            self.normal.to_array(),
            (self.point * (10_000. / units))
                .round()
                .as_i64vec3()
                .to_array(),
        )
    }

    /// Available normal work estimate in joules, for sizing a damage mask.
    #[must_use]
    pub fn energy(&self) -> f64 {
        self.impulse * self.speed * 0.5
    }
}

/// One slow contact transmitting weight to a fixed grid, separate from impacts.
#[derive(Clone, Copy, Debug)]
pub struct TerrainLoad {
    /// Dynamic body touching the grid.
    pub body: BodyId,
    /// Grid receiving the reaction.
    pub grid: GridId,
    /// Supported contact on the grid, in signed voxel coordinates.
    pub cell: IVec3,
    /// Compressive component along local +Z, in newtons.
    pub force_n: f64,
}

struct Contact {
    ids: [Option<rp::RigidBodyHandle>; 2],
    colliders: [rp::ColliderHandle; 2],
    arms: [DVec3; 2],
    normal: DVec3,
    impulse: f64,
}

impl Contact {
    fn terrain(&self, world: &PhysicsWorld, scene: &Scene, speed: f64) -> Option<TerrainImpact> {
        let i = self.ids.iter().position(Option::is_none)?;
        let (grid, chunk, lo, hi, version) = world.terrain.owner(self.colliders[i])?;
        let transform = scene.grid(grid)?.transform;
        let point = self.arms[i];
        let n = transform.rotation.conjugate() * [self.normal, -self.normal][i];
        let axis = n.abs().max_position();
        let normal = IVec3::AXES[axis] * n[axis].signum() as i32;
        let cell = (transform.world_to_local(point) - n * 1e-5)
            .floor()
            .as_ivec3()
            .clamp(lo, hi);
        Some(TerrainImpact {
            body: BodyId(self.ids[1 - i]?),
            grid,
            chunk,
            cell,
            normal,
            point,
            impulse: self.impulse,
            speed,
            scene: scene.instance(),
            version,
            transform,
        })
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
    ground: Vec<TerrainImpact>,
    loads: Option<Vec<TerrainLoad>>,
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
            ground: Vec::new(),
            loads: None,
        })
    }

    /// Contacts from this tick. Replaced on every call, even on a terrain stall.
    #[must_use]
    pub fn as_slice(&self) -> &[Impact] {
        &self.events
    }

    /// Impacts on fixed terrain in the last successful step.
    #[must_use]
    pub fn terrain(&self) -> &[TerrainImpact] {
        &self.ground
    }

    /// Also sample slow terrain contacts, including resting stacks. A fast
    /// landing belongs to the impact stream only. Use the default speed floor
    /// or another positive threshold to separate the two.
    #[must_use]
    pub fn with_terrain_loads(mut self) -> Self {
        self.loads = Some(Vec::new());
        self
    }

    /// Downward reactions on fixed terrain in the last successful step.
    /// Filter by grid before feeding [`crate::Masonry::set_loads`]. Do not add
    /// body mass again. Empty on a stalled step or when sampling is disabled.
    #[must_use]
    pub fn terrain_loads(&self) -> &[TerrainLoad] {
        self.loads.as_deref().unwrap_or_default()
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

    fn collect(&mut self, world: &PhysicsWorld, scene: &Scene) {
        let sim = &world.sim;
        let units = sim.integration_parameters.length_unit;
        for pair in sim.contact_pairs() {
            for m in pair.solver_manifolds() {
                let ids = [m.data.rigid_body1, m.data.rigid_body2];
                for contact in &m.data.solver_contacts {
                    let i = contact.contact_indices()[0] as usize;
                    let impulse = m.points[i].data.impulse / units;
                    if impulse > 0. {
                        let contact = Contact {
                            ids,
                            colliders: [pair.collider1, pair.collider2],
                            arms: [vec(contact.anchor1), vec(contact.anchor2)],
                            normal: vec(m.data.normal),
                            impulse,
                        };
                        self.record(&contact, world, scene, units);
                    }
                }
            }
        }
        self.coalesce(units);
    }

    fn coalesce(&mut self, units: f64) {
        self.ground.sort_unstable_by(|a, b| {
            a.key(units)
                .cmp(&b.key(units))
                .then_with(|| b.impulse.total_cmp(&a.impulse))
                .then_with(|| a.cell.to_array().cmp(&b.cell.to_array()))
        });
        self.ground.dedup_by(|next, prev| {
            if next.key(units) != prev.key(units) {
                return false;
            }
            prev.impulse += next.impulse;
            true
        });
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

    fn record(&mut self, contact: &Contact, world: &PhysicsWorld, scene: &Scene, units: f64) {
        let Contact {
            ids,
            arms,
            normal,
            impulse,
            ..
        } = *contact;
        let bodies = ids.map(|id| id.and_then(|id| self.before.get(&id)));
        let velocity = |i: usize| bodies[i].map_or(DVec3::ZERO, |b| b.at(arms[i]));
        let speed = (velocity(0) - velocity(1)).dot(normal) / units;
        if speed <= 0. || speed < self.min_speed {
            if let Some(loads) = &mut self.loads
                && let Some(hit) = contact.terrain(world, scene, speed)
                && hit.normal == IVec3::NEG_Z
                && self.before.contains_key(&hit.body.0)
            {
                let outward = if ids[0].is_none() { normal } else { -normal };
                let vertical = -(hit.transform.rotation.conjugate() * outward).z;
                loads.push(TerrainLoad {
                    body: hit.body,
                    grid: hit.grid,
                    cell: hit.cell,
                    force_n: vertical * impulse / crate::DT,
                });
            }
            return;
        }
        if let Some(hit) = contact.terrain(world, scene, speed) {
            self.ground.push(hit);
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
        self.step_collecting(scene, anchors, out, |_| {})
    }

    pub(super) fn step_collecting(
        &mut self,
        scene: &Scene,
        anchors: &[Anchor],
        out: &mut Impacts,
        before: impl FnOnce(&mut Self),
    ) -> io::Result<Step> {
        out.events.clear();
        out.ground.clear();
        if let Some(loads) = &mut out.loads {
            loads.clear();
        }
        let step = self.prepare_step(scene, anchors)?;
        if step.advanced {
            before(self);
            out.snapshot(&self.sim);
            self.sim.step();
            out.collect(self, scene);
        }
        Ok(step)
    }
}
