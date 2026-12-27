//! Bake the complete replacement in local coordinates before touching Rapier.
use super::{
    BodyId, Fracture, FractureMaterial, Impact, PhysicsWorld, VoxelShape, VoxelVolume, invalid,
    positive,
};
use crate::worker::Task;
use std::{io, sync::Arc, task::Poll};

struct Prepared<T> {
    cut: Fracture,
    data: Vec<T>,
}

type Completed<T> = Fracture<(BodyId, T)>;

/// One body-local cut in progress. Created by [`PhysicsWorld::fracture_async`].
/// Dropping the handle prevents publication. A running callback may finish.
#[must_use = "poll the fracture to install its pieces"]
pub struct AsyncFracture<T> {
    body: BodyId,
    source: VoxelVolume,
    shape: VoxelShape,
    density: f64,
    task: Option<Task<Option<Prepared<T>>>>,
}

impl PhysicsWorld {
    /// Prepare one contact, e.g. from [`crate::FractureQueue::next_batch`], on
    /// the bounded worker shared with terrain demolition. The original body
    /// remains live. Starting a new job on the same body supersedes the old one.
    ///
    /// The material lookup runs on the worker. `prepare` takes ownership of
    /// each separated volume and its matching collider, largest first. Use it
    /// to prepare host models or just return `Ok((grid, shape))`. Neither
    /// callback should publish anything. Poll even on ticks without impacts.
    ///
    /// # Errors
    /// Rejects an expired body, invalid mass or failure to start the worker.
    pub fn fracture_async<T: Send + 'static>(
        &mut self,
        hit: Impact,
        grid: &VoxelVolume,
        shape: &VoxelShape,
        kg_per_cell: f64,
        lookup: impl Fn(u8) -> Option<FractureMaterial<'static>> + Send + 'static,
        prepare: impl FnMut(VoxelVolume, VoxelShape) -> io::Result<T> + Send + 'static,
    ) -> io::Result<AsyncFracture<T>> {
        self.validate_fracture(hit.body, shape, kg_per_cell)?;
        let snapshot = grid.clone();
        let geometry = shape.clone();
        let mut task = Task::new(move || bake(hit, snapshot, &geometry, &lookup, prepare));
        task.submit(&mut self.demolition)?;
        self.fractures.insert(hit.body, task.ticket());
        Ok(AsyncFracture {
            body: hit.body,
            source: grid.clone(),
            shape: shape.clone(),
            density: kg_per_cell,
            task: Some(task),
        })
    }
}

fn bake<T>(
    hit: Impact,
    mut grid: VoxelVolume,
    shape: &VoxelShape,
    lookup: &impl Fn(u8) -> Option<FractureMaterial<'static>>,
    mut prepare: impl FnMut(VoxelVolume, VoxelShape) -> io::Result<T>,
) -> io::Result<Option<Prepared<T>>> {
    if !positive(hit.impulse) {
        return Ok(None);
    }
    let Some((crack, rule)) = shape.strike(&grid, hit, lookup) else {
        return Ok(None);
    };
    let Some(removed) = grid.carve(crack, rule) else {
        return Ok(None);
    };
    let pieces = grid.pieces(hit.body, shape);
    let data = if let [only] = pieces.as_slice() {
        vec![prepare(grid, only.shape.clone())?]
    } else {
        pieces
            .iter()
            .map(|p| prepare(p.to_volume(&grid), p.shape.clone()))
            .collect::<io::Result<_>>()?
    };
    Ok(Some(Prepared {
        cut: Fracture {
            crack,
            removed,
            pieces,
        },
        data,
    }))
}

impl<T: Send + 'static> AsyncFracture<T> {
    /// Stable source handle, including while its host array is being reordered.
    #[must_use]
    pub fn body(&self) -> BodyId {
        self.body
    }

    /// Check once without waiting. Pass the body's current volume and shape.
    /// `Ready(None)` ends a missed or stale cut, including edits, unloads,
    /// rebakes and superseded jobs. Motion and changes to joints are allowed.
    /// On `Ready(Some(cut))` replace the host data immediately, in the same
    /// tick. Each piece is a live body ID paired with the callback result.
    ///
    /// # Errors
    /// A failed worker, failed callback or repeated poll after completion
    /// returns an error. No partial split is installed.
    pub fn poll(
        &mut self,
        world: &mut PhysicsWorld,
        grid: &VoxelVolume,
        shape: &VoxelShape,
    ) -> io::Result<Poll<Option<Completed<T>>>> {
        let mut task = self
            .task
            .take()
            .ok_or_else(|| invalid("completed fracture"))?;
        if !world
            .fractures
            .get(&self.body)
            .is_some_and(|t| t.ptr_eq(&task.ticket()))
        {
            return Ok(Poll::Ready(None));
        }
        if !self.source.same_snapshot(grid) || !Arc::ptr_eq(&self.shape.parts, &shape.parts) {
            world.fractures.remove(&self.body);
            return Ok(Poll::Ready(None));
        }
        let reply = task.poll_cut(&mut world.demolition);
        if matches!(reply, Ok(None)) {
            self.task = Some(task);
            return Ok(Poll::Pending);
        }
        world.fractures.remove(&self.body);
        let Some(prepared) = reply?.flatten() else {
            return Ok(Poll::Ready(None));
        };
        let Fracture {
            crack,
            removed,
            pieces,
        } = prepared.cut;
        let live = world.install_pieces(self.body, pieces, self.density)?;
        world.demolition.commits += 1;
        let pieces = live
            .into_iter()
            .map(|p| p.body)
            .zip(prepared.data)
            .collect();
        Ok(Poll::Ready(Some(Fracture {
            crack,
            removed,
            pieces,
        })))
    }
}
