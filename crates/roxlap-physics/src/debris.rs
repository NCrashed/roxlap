//! Reversible residency for opt-in, editable voxel fragments. The host owns
//! live bodies and render handles. A stream owns only the pieces it unloaded.
mod storage;

use crate::{Anchor, BodyId, PhysicsWorld, VoxelShape, VoxelVolume, invalid, positive, rp};
use glam::DVec3;
use rstar::{
    PointDistance, RTree,
    primitives::{GeomWithData, Rectangle},
};
use std::{
    collections::{BTreeMap, HashMap},
    io,
    sync::mpsc,
};
use storage::{Job, Reply, Worker};

/// Distances are margins beyond each anchor's radius, in scene units.
#[derive(Clone, Copy, Debug)]
pub struct DebrisConfig {
    /// Start speculative reads this far outside the active region.
    pub prefetch: f64,
    /// Unload beyond this larger margin to avoid oscillation at a boundary.
    pub retain: f64,
    /// Upper bound on queued, running and undrained loads and stores together.
    pub max_in_flight: usize,
}

/// Offer a live fragment after pumping. Only offer disposable body handles
/// whose complete collision geometry comes from this volume and shape.
pub struct Debris<'a, T> {
    /// Live handle, invalidated only on [unload](DebrisState::Unloaded).
    pub body: BodyId,
    /// Moved to the worker on unload, leaving an empty volume in its place.
    pub volume: &'a mut VoxelVolume,
    /// Latest baked collision geometry.
    pub shape: &'a VoxelShape,
    /// Density used on the current body.
    pub kg_per_cell: f64,
    /// Small host value kept in memory, e.g. a stable gameplay ID.
    pub tag: T,
}

impl<T> Debris<'_, T> {
    pub(crate) fn validate(&self) -> io::Result<()> {
        let count = self.shape.count();
        if self.volume.cells().len() != count as usize
            || !positive(self.kg_per_cell * f64::from(count))
        {
            return Err(invalid("invalid debris volume or mass"));
        }
        Ok(())
    }
}

/// A fresh body and its editable source. Recreate visual instances on receipt.
pub struct RestoredDebris<T> {
    /// Expired handle for remapping host references.
    pub previous: BodyId,
    /// Fresh handle, already fitted with the rebuilt colliders.
    pub body: BodyId,
    /// Original host value.
    pub tag: T,
    /// All cells, including interior colours and material IDs.
    pub volume: VoxelVolume,
    /// Geometry baked by the worker.
    pub shape: VoxelShape,
    /// Unchanged local pivot.
    pub pivot: DVec3,
    /// World units per cell.
    pub scale: f64,
    /// Original density.
    pub kg_per_cell: f64,
}

/// Result of offering a body to [park](DebrisStream::park).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DebrisState {
    /// Remains a dynamic body under normal anchor activation rules.
    Resident,
    /// Sleeping outside all active regions. Same handle and fixed colliders.
    Static,
    /// A joint (including a spring grip) prevents unloading or freezing.
    Pinned,
    /// Drop host geometry and remove render instances. The stream now owns it.
    Unloaded,
}

/// Progress for this set of anchors.
#[derive(Clone, Copy, Debug, Default)]
pub struct DebrisStatus {
    /// Loads and stores not yet drained.
    pub in_flight: usize,
    /// Missing pieces in the active and prefetch regions combined.
    pub pending: usize,
    /// Missing pieces directly touching an anchor. Retry before advancing.
    pub blocking: usize,
    /// Failed writes kept in RAM. New stores pause until these are restored.
    pub memory_fallbacks: usize,
}
impl DebrisStatus {
    /// True when all requested pieces are resident, including prefetch.
    #[must_use]
    pub fn is_ready(self) -> bool {
        self.pending == 0
    }
}

type Bounds = Rectangle<[f64; 3]>;
type Indexed = GeomWithData<Bounds, u64>;

fn bounds(world: &PhysicsWorld, body: &rp::RigidBody) -> Bounds {
    use rapier3d_f64::parry::bounding_volume::BoundingVolume;
    let aabb = body
        .colliders()
        .iter()
        .map(|&id| {
            world.sim.colliders[id]
                .shape()
                .compute_aabb(body.position())
        })
        .reduce(|a, b| a.merged(&b))
        .expect("voxel body has colliders");
    Bounds::from_corners(aabb.mins.to_array(), aabb.maxs.to_array())
}

fn gap(rect: &Bounds, anchors: &[Anchor]) -> f64 {
    anchors
        .iter()
        .map(|a| rect.distance_2(&a.center.to_array()).sqrt() - a.radius)
        .fold(f64::INFINITY, f64::min)
}

struct Entry<T> {
    previous: BodyId,
    tag: T,
    bounds: Bounds,
    pivot: DVec3,
    scale: f64,
    density: f64,
    body: rp::RigidBodyBuilder,
    material: rp::ColliderMaterial,
    busy: bool,
    fallback: bool,
}

impl<T> Entry<T> {
    fn restore(
        self,
        world: &mut PhysicsWorld,
        volume: VoxelVolume,
        shape: VoxelShape,
    ) -> RestoredDebris<T> {
        let id = BodyId(world.sim.insert_body(self.body));
        world.install_parts(id, &shape, self.density, self.material);
        RestoredDebris {
            previous: self.previous,
            body: id,
            tag: self.tag,
            volume,
            shape,
            pivot: self.pivot,
            scale: self.scale,
            kg_per_cell: self.density,
        }
    }
}

/// One session cache per physics world. Dropping the stream discards cold
/// pieces and releases its temporary files. Tags never cross the worker boundary.
pub struct DebrisStream<T> {
    config: DebrisConfig,
    anchors: Vec<Anchor>,
    cold: HashMap<u64, Entry<T>>,
    index: RTree<Indexed>,
    serial: u64,
    worker: Worker,
    in_flight: usize,
    fallbacks: usize,
}

fn disconnected() -> io::Error {
    io::Error::other("debris worker stopped")
}

impl<T> DebrisStream<T> {
    /// Start a dedicated worker.
    ///
    /// # Errors
    /// Requires finite margins with `0 <= prefetch < retain`, a positive job
    /// limit and an available worker thread.
    pub fn new(config: DebrisConfig) -> io::Result<Self> {
        Self::in_directory(config, std::env::temp_dir())
    }

    /// Use a host-selected cache directory, e.g. on disk when the system
    /// temporary directory is memory-backed. A failed write uses the bounded
    /// fallback reported by [`DebrisStatus::memory_fallbacks`].
    ///
    /// # Errors
    /// Same as [`Self::new`]. The worker opens files on demand.
    pub fn in_directory(
        config: DebrisConfig,
        dir: impl Into<std::path::PathBuf>,
    ) -> io::Result<Self> {
        if !(config.prefetch >= 0. && config.prefetch < config.retain && config.retain.is_finite())
            || config.max_in_flight == 0
        {
            return Err(invalid("invalid debris margins or worker limit"));
        }
        Ok(Self {
            config,
            anchors: Vec::new(),
            cold: HashMap::new(),
            index: RTree::new(),
            serial: 0,
            worker: Worker::spawn(dir.into())?,
            in_flight: 0,
            fallbacks: 0,
        })
    }

    /// Pieces owned by the stream, including outstanding transfers.
    #[must_use]
    pub fn archived(&self) -> usize {
        self.cold.len()
    }

    /// Call for each opted-in fragment after [pumping](Self::pump), before
    /// stepping. Use the same anchors for both. Ignore important objects by
    /// never offering them. Live joints always protect both endpoints.
    ///
    /// # Errors
    /// Rejects expired handles, mismatched cell counts, invalid mass
    /// and worker failure without taking the volume.
    pub fn park(
        &mut self,
        world: &mut PhysicsWorld,
        fragment: Debris<'_, T>,
    ) -> io::Result<DebrisState> {
        let id = fragment.body.0;
        let body = world
            .sim
            .bodies
            .get(id)
            .ok_or_else(|| invalid("expired debris body"))?;
        fragment.validate()?;
        let pinned = world.attached(fragment.body);
        let rect = bounds(world, body);
        let distance = gap(&rect, &self.anchors);
        if pinned || distance <= 0. {
            if body.is_fixed() {
                world.movable(id);
            }
            return Ok(if pinned {
                DebrisState::Pinned
            } else {
                DebrisState::Resident
            });
        }
        if self.can_unload(distance) {
            self.unload(world, fragment, rect)?;
            return Ok(DebrisState::Unloaded);
        }
        Ok(world.park_idle(id))
    }

    fn can_unload(&self, distance: f64) -> bool {
        distance > self.config.retain
            && self.in_flight < self.config.max_in_flight
            && self.fallbacks == 0
    }

    fn unload(
        &mut self,
        world: &mut PhysicsWorld,
        fragment: Debris<'_, T>,
        rect: Bounds,
    ) -> io::Result<()> {
        let b = &world.sim.bodies[fragment.body.0];
        let body = rp::RigidBodyBuilder::dynamic()
            .pose(*b.position())
            .linvel(b.linvel())
            .angvel(b.angvel())
            .linear_damping(b.linear_damping())
            .angular_damping(b.angular_damping())
            .locked_axes(b.locked_axes())
            .ccd_enabled(b.is_ccd_enabled());
        let material = *world.sim.colliders[b.colliders()[0]].material();
        let key = self.serial;
        let job = Job::Store(key, std::mem::take(fragment.volume));
        if let Err(mpsc::SendError(Job::Store(_, volume))) = self.worker.tx.send(job) {
            *fragment.volume = volume;
            return Err(disconnected());
        }
        self.cold.insert(
            key,
            Entry {
                previous: fragment.body,
                tag: fragment.tag,
                bounds: rect,
                pivot: fragment.shape.pivot,
                scale: fragment.shape.scale,
                density: fragment.kg_per_cell,
                body,
                material,
                busy: true,
                fallback: false,
            },
        );
        self.index.insert(Indexed::new(rect, key));
        self.serial += 1;
        self.in_flight += 1;
        world.remove(fragment.body);
        Ok(())
    }

    fn finish(
        &mut self,
        world: &mut PhysicsWorld,
        key: u64,
        reply: Reply,
        restore: &mut impl FnMut(RestoredDebris<T>),
    ) -> io::Result<()> {
        self.in_flight -= 1;
        let entry = self.cold.get_mut(&key).unwrap();
        entry.busy = false;
        match reply {
            Reply::Stored(fallback) => {
                entry.fallback = fallback;
                self.fallbacks += usize::from(fallback);
            }
            Reply::Loaded(result) => {
                let (volume, shape) = result?;
                // The player may have cancelled a prefetch during the read.
                if gap(&entry.bounds, &self.anchors) <= self.config.prefetch {
                    let entry = self.cold.remove(&key).unwrap();
                    self.index.remove(&Indexed::new(entry.bounds, key));
                    self.fallbacks -= usize::from(entry.fallback);
                    restore(entry.restore(world, volume, shape));
                    self.worker
                        .tx
                        .send(Job::Forget(key))
                        .map_err(|_| disconnected())?;
                }
            }
        }
        Ok(())
    }

    fn requested(&self) -> Vec<(u64, f64)> {
        let mut wanted = BTreeMap::<u64, f64>::new();
        for a in &self.anchors {
            let at = a.center.to_array();
            let radius = a.radius + self.config.prefetch;
            for leaf in self.index.locate_within_distance(at, radius * radius) {
                let distance = leaf.distance_2(&at).sqrt() - a.radius;
                let best = wanted.entry(leaf.data).or_insert(distance);
                *best = best.min(distance);
            }
        }
        let mut wanted: Vec<_> = wanted.into_iter().collect();
        wanted.sort_by(|a, b| a.1.total_cmp(&b.1));
        wanted
    }

    /// Poll transfers without waiting. Prioritize active pieces over speculative
    /// reads. Keep polling while `blocking > 0` without advancing the simulation.
    /// For teleport preparation include both locations and wait for `is_ready`.
    ///
    /// # Errors
    /// Invalid anchors, a stopped worker or an unreadable file. Failed reads
    /// stay indexed for retry. Already delivered restores remain valid.
    pub fn pump(
        &mut self,
        world: &mut PhysicsWorld,
        anchors: &[Anchor],
        mut restore: impl FnMut(RestoredDebris<T>),
    ) -> io::Result<DebrisStatus> {
        if anchors
            .iter()
            .any(|a| !(a.center.is_finite() && a.radius >= 0. && a.radius.is_finite()))
        {
            return Err(invalid("invalid debris anchor"));
        }
        self.anchors.clear();
        self.anchors.extend_from_slice(anchors);
        self.receive(world, &mut restore)?;
        self.request_reads()
    }

    fn receive(
        &mut self,
        world: &mut PhysicsWorld,
        restore: &mut impl FnMut(RestoredDebris<T>),
    ) -> io::Result<()> {
        loop {
            match self.worker.rx.try_recv() {
                Ok((key, reply)) => self.finish(world, key, reply, restore)?,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return Err(disconnected()),
            }
        }
        Ok(())
    }

    fn request_reads(&mut self) -> io::Result<DebrisStatus> {
        let wanted = self.requested();
        let blocking = wanted.iter().take_while(|(_, d)| *d <= 0.).count();
        let pending = wanted.len();
        for (key, _) in wanted {
            if self.in_flight == self.config.max_in_flight {
                break;
            }
            let entry = self.cold.get_mut(&key).unwrap();
            if !entry.busy {
                self.worker
                    .tx
                    .send(Job::Load(key, entry.pivot, entry.scale))
                    .map_err(|_| disconnected())?;
                entry.busy = true;
                self.in_flight += 1;
            }
        }
        Ok(DebrisStatus {
            pending,
            blocking,
            in_flight: self.in_flight,
            memory_fallbacks: self.fallbacks,
        })
    }
}

impl PhysicsWorld {
    pub(crate) fn attached(&self, id: BodyId) -> bool {
        self.sim
            .impulse_joints
            .attached_joints(id.0)
            .next()
            .is_some()
    }

    /// Retire a disposable fragment and return its final pose and velocity for
    /// particle effects. Returns `None` without changing the world if the
    /// handle expired or any joint (including a grab) still needs the body.
    /// Call after a split has transferred its attachments to the new pieces.
    #[must_use]
    pub fn remove_if_unattached(&mut self, id: BodyId) -> Option<crate::BodyState> {
        let state = self.body(id)?;
        if self.attached(id) {
            return None;
        }
        self.remove(id);
        Some(state)
    }

    fn park_idle(&mut self, id: rp::RigidBodyHandle) -> DebrisState {
        let body = &self.sim.bodies[id];
        if body.is_fixed() {
            return DebrisState::Static;
        }
        if !body.is_sleeping() {
            return DebrisState::Resident;
        }
        let parked = &mut self.sim.bodies[id];
        parked.set_enabled(true);
        parked.set_body_type(rp::RigidBodyType::Fixed, false);
        DebrisState::Static
    }

    // All fixed bodies except the shared pin are parked, reversible voxel solids.
    pub(super) fn movable(&mut self, id: rp::RigidBodyHandle) -> Option<&mut rp::RigidBody> {
        let body = self.sim.bodies.get_mut(id)?;
        if id != self.fixed && body.is_fixed() {
            body.set_body_type(rp::RigidBodyType::Dynamic, true);
        }
        Some(body)
    }
}
