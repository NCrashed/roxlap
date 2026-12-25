use super::{
    GridTransform, PhysicsWorld, Scene, TerrainDemolition, TerrainFragments, TerrainMaterials, io,
};
use crate::{invalid, worker::Work};
use std::sync::{
    Arc,
    mpsc::{self, Receiver, TryRecvError},
};

type Prepare<T> = Box<dyn FnOnce(&TerrainFragments, GridTransform) -> io::Result<T> + Send>;
type Output<T> = (TerrainFragments, T);

enum Stage<T> {
    Planning(Prepare<T>),
    Preparing {
        pending: Option<Work>,
        reply: Receiver<io::Result<Output<T>>>,
    },
    Finished,
}

/// A cut whose fragments are prepared on a background thread before commit.
/// Created by [`TerrainDemolition::prepare_async`]. Dropping the handle cancels
/// publication. A running callback may finish, but its result will be discarded.
pub struct AsyncDemolition<T> {
    job: TerrainDemolition,
    stage: Stage<T>,
    live: Arc<()>,
}

impl TerrainDemolition {
    /// Prepare collision shapes, CPU models or other application data off-thread.
    /// The callback receives the intact plan and grid transform. It should only
    /// produce data, as changes to the scene can invalidate it at any time.
    /// One worker per world runs callbacks serially, with one queued slot.
    /// Additional jobs retain their plans and retry on subsequent polls.
    #[must_use]
    pub fn prepare_async<T: Send + 'static>(
        self,
        prepare: impl FnOnce(&TerrainFragments, GridTransform) -> io::Result<T> + Send + 'static,
    ) -> AsyncDemolition<T> {
        AsyncDemolition {
            job: self,
            stage: Stage::Planning(Box::new(prepare)),
            live: Arc::new(()),
        }
    }
}

impl<T: Send + 'static> AsyncDemolition<T> {
    /// False for stale, completed or failed preparations.
    #[must_use]
    pub fn is_current(&self, scene: &Scene) -> bool {
        self.job.is_current(scene)
    }

    fn schedule(&mut self, cut: TerrainFragments) {
        let Stage::Planning(prepare) = std::mem::replace(&mut self.stage, Stage::Finished) else {
            unreachable!()
        };
        let transform = self.job.transform;
        let live = Arc::downgrade(&self.live);
        let (send, reply) = mpsc::sync_channel(1);
        let work = move || {
            if live.upgrade().is_some() {
                let result = prepare(&cut, transform).map(|data| (cut, data));
                let _ = send.send(result);
            }
        };
        self.stage = Stage::Preparing {
            pending: Some(Box::new(work)),
            reply,
        };
    }

    /// Advance the same support search as [`TerrainDemolition::poll`] without
    /// waiting for the worker. Use the same world and material map throughout.
    /// Only `Some` commits the cut and returns its matching prepared data.
    ///
    /// # Errors
    /// Reports invalid or stale jobs, failed reads, worker or callback errors.
    /// No terrain is carved on error.
    pub fn poll(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &TerrainMaterials,
        visits: usize,
    ) -> io::Result<Option<(TerrainFragments, T)>> {
        if matches!(self.stage, Stage::Planning(_)) {
            let Some(cut) = self.job.plan_step(world, scene, materials, visits)? else {
                return Ok(None);
            };
            self.schedule(cut);
        } else {
            self.job.validate(scene, visits)?;
        }
        let (mut cut, data) = match self.collect(world) {
            Ok(None) => return Ok(None),
            Ok(Some(output)) => output,
            Err(error) => {
                self.stage = Stage::Finished;
                self.job.reads = None;
                return Err(error);
            }
        };
        self.stage = Stage::Finished;
        self.job.commit(world, scene, materials, &mut cut);
        Ok(Some((cut, data)))
    }

    fn collect(&mut self, world: &mut PhysicsWorld) -> io::Result<Option<Output<T>>> {
        let Stage::Preparing { pending, reply } = &mut self.stage else {
            return Err(invalid("completed demolition"));
        };
        if let Some(task) = pending.take() {
            *pending = world.demolition.submit(task)?;
            return Ok(None);
        }
        match reply.try_recv() {
            Ok(result) => result.map(Some),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => {
                Err(io::Error::other("demolition preparation failed"))
            }
        }
    }
}
