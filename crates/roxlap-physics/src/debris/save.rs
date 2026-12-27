//! Both the live props and the cold stream store editable volumes. Handles,
//! broad-phase state and derived voxel colliders belong to the new world.
use super::{
    BodyId, Bounds, DebrisStream, Entry, PhysicsWorld, RestoredDebris, Volume, VoxelShape,
    VoxelVolume, invalid, rp, storage::Record,
};
use crate::{
    Body, SOLID_FRICTION, Shape,
    checkpoint::{Reader, Writer, damaged},
    raw, vec,
};
use glam::{DQuat, DVec3};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::io;

#[derive(Serialize, Deserialize)]
struct Motion {
    position: DVec3,
    rotation: DQuat,
    velocity: DVec3,
    spin: DVec3,
    damping: [f64; 2],
    asleep: bool,
}

impl Motion {
    fn new(b: &rp::RigidBodyBuilder) -> Self {
        Self {
            position: vec(b.position.translation),
            rotation: DQuat::from_array(b.position.rotation.to_array()),
            velocity: vec(b.linvel),
            spin: vec(b.angvel),
            damping: [b.linear_damping, b.angular_damping],
            asleep: b.sleeping,
        }
    }

    fn build(&self, mass: f64) -> io::Result<rp::RigidBodyBuilder> {
        if !self.spin.is_finite() || !self.damping.iter().all(|&d| d >= 0. && d.is_finite()) {
            return Err(damaged());
        }
        Ok(
            PhysicsWorld::dynamic(self.position, self.rotation, self.velocity, mass)?
                .angvel(raw(self.spin))
                .linear_damping(self.damping[0])
                .angular_damping(self.damping[1])
                .sleeping(self.asleep),
        )
    }
}

#[derive(Serialize, Deserialize)]
struct Solid {
    motion: Motion,
    primitive: Option<Shape>,
    pivot: DVec3,
    scale: f64,
    density: f64,
    cells: Vec<u8>,
}

impl Solid {
    fn capture(
        volume: &Volume,
        body: &rp::RigidBodyBuilder,
        density: f64,
        primitive: Option<Shape>,
    ) -> io::Result<Self> {
        let mut cells = Vec::new();
        volume.encode(&mut cells)?;
        Ok(Self {
            motion: Motion::new(body),
            primitive,
            pivot: volume.1,
            scale: volume.2,
            density,
            cells,
        })
    }

    fn decode<T>(&self, tag: T) -> io::Result<(Entry<T>, Volume)> {
        let count = self.cells.len() / 17;
        if count == 0
            || !self.cells.len().is_multiple_of(17)
            || !self.pivot.is_finite()
            || !crate::positive(self.scale)
        {
            return Err(damaged());
        }
        let body = self.motion.build(self.density * count as f64)?;
        let volume = Volume::decode(&self.cells[..], &(count, self.pivot, self.scale))?;
        let entry = Entry {
            previous: BodyId(rp::RigidBodyHandle::invalid()),
            tag,
            pivot: self.pivot,
            scale: self.scale,
            density: self.density,
            body,
            material: rp::ColliderMaterial {
                friction: SOLID_FRICTION,
                ..Default::default()
            },
        };
        Ok((entry, volume))
    }
}

pub(super) fn builder(b: &rp::RigidBody) -> rp::RigidBodyBuilder {
    rp::RigidBodyBuilder::dynamic()
        .pose(*b.position())
        .linvel(b.linvel())
        .angvel(b.angvel())
        .linear_damping(b.linear_damping())
        .angular_damping(b.angular_damping())
        .locked_axes(b.locked_axes())
        .ccd_enabled(b.is_ccd_enabled())
}

impl PhysicsWorld {
    /// Save a live editable prop with its motion, pivot, density and collision
    /// model. The host writes any tags separately, in the same order.
    ///
    /// # Errors
    /// Rejects stale handles, mismatched volumes and I/O errors.
    pub fn save_voxels(
        &self,
        id: BodyId,
        volume: &VoxelVolume,
        shape: &VoxelShape,
        density: f64,
        out: &mut Writer,
    ) -> io::Result<()> {
        let b = self
            .sim
            .bodies
            .get(id.0)
            .ok_or_else(|| invalid("missing body to save"))?;
        if volume.cells().len() != shape.count() as usize || !crate::positive(density) {
            return Err(invalid("invalid saved volume"));
        }
        let collider = self.sim.colliders[b.colliders()[0]].shape();
        let primitive = collider
            .as_ball()
            .map(|s| Shape::Ball(s.radius))
            .or_else(|| {
                collider
                    .as_cuboid()
                    .map(|s| Shape::Cuboid(vec(s.half_extents)))
            });
        let volume = Volume(volume.clone(), shape.pivot, shape.scale);
        out.write(&Solid::capture(
            &volume,
            &builder(b).sleeping(b.is_sleeping()),
            density,
            primitive,
        )?)
    }

    /// Rebuild one editable prop. The previous handle is invalid across worlds.
    ///
    /// # Errors
    /// Invalid motion, geometry or a malformed checkpoint.
    pub fn load_voxels(&mut self, input: &mut Reader) -> io::Result<RestoredDebris<()>> {
        let record: Solid = input.read()?;
        let (entry, data) = record.decode(())?;
        let (volume, shape) = data.prepare()?;
        let Some(primitive) = record.primitive else {
            return Ok(entry.restore(self, volume, shape));
        };
        let collider = Body {
            position: record.motion.position,
            rotation: record.motion.rotation,
            velocity: record.motion.velocity,
            shape: primitive,
            mass: record.density * f64::from(shape.count()),
        }
        .collider()?;
        let body = BodyId(self.sim.insert(entry.body, collider).0);
        Ok(RestoredDebris {
            previous: entry.previous,
            body,
            tag: (),
            volume,
            shape,
            pivot: entry.pivot,
            scale: entry.scale,
            kg_per_cell: entry.density,
        })
    }
}

impl<T> DebrisStream<T> {
    /// Stream cold bodies into a checkpoint, converting each host tag to
    /// a portable value. Save resident bodies with [PhysicsWorld::save_voxels].
    ///
    /// # Errors
    /// A failed cache read or checkpoint write aborts the export.
    pub fn save<U: Serialize>(&self, out: &mut Writer, tag: impl Fn(&T) -> U) -> io::Result<()> {
        out.write(&self.archived())?;
        self.cache.visit(|entry, bounds, volume| {
            let record = Solid::capture(&volume, &entry.body, entry.density, None)?;
            out.write(&(tag(&entry.tag), bounds.lower(), bounds.upper(), record))
        })
    }

    /// Restore into a new stream. No rigid bodies are spawned until requested.
    /// Use stable tags to identify them after the restart.
    ///
    /// # Errors
    /// On invalid data, a nonempty stream or a cache error, discard this stream.
    pub fn load<U: DeserializeOwned>(
        &mut self,
        input: &mut Reader,
        tag: impl Fn(U) -> io::Result<T>,
    ) -> io::Result<()> {
        if self.archived() != 0 {
            return Err(invalid("expected a fresh debris stream"));
        }
        for _ in 0..input.read::<usize>()? {
            self.load_entry(input, &tag)?;
        }
        Ok(())
    }

    fn load_entry<U: DeserializeOwned>(
        &mut self,
        input: &mut Reader,
        tag: &impl Fn(U) -> io::Result<T>,
    ) -> io::Result<()> {
        let (value, lo, hi, record): (U, [f64; 3], [f64; 3], Solid) = input.read()?;
        if !DVec3::from(lo).is_finite() || !DVec3::from(hi).is_finite() {
            return Err(damaged());
        }
        let (entry, data) = record.decode(tag(value)?)?;
        self.cache.seed(Bounds::from_corners(lo, hi), entry, data)
    }
}
