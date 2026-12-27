//! Lazy bounded preparation shared by terrain, structural analysis and bodies.
mod pool;

use crate::{PhysicsWorld, invalid};
use pool::Pool;
use std::{
    io,
    sync::{
        Arc, Weak,
        mpsc::{Receiver, TryRecvError, sync_channel},
    },
};

type Work = Box<dyn FnOnce() + Send>;

/// Per-world counters. Job counts include canceled and failed callbacks
/// once a worker has picked them up. Polling does not reset them.
#[derive(Clone, Copy, Debug, Default)]
pub struct DestructionStats {
    /// Configured number of background threads, started lazily.
    pub workers: usize,
    /// Jobs currently running.
    pub running: usize,
    /// Greatest number of simultaneous jobs since world creation.
    pub peak_running: usize,
    /// Accepted jobs awaiting a worker, excluding retries held by the host.
    pub queued: usize,
    /// Jobs finished since world creation.
    pub completed: u64,
    /// Asynchronous terrain and body edits published since the last successful step.
    pub commits: usize,
}

pub(crate) struct Worker {
    width: usize,
    pool: Option<Pool>,
    limit: usize,
    pub(crate) commits: usize,
}

impl Default for Worker {
    fn default() -> Self {
        Self {
            width: 1,
            pool: None,
            limit: usize::MAX,
            commits: 0,
        }
    }
}

impl Worker {
    fn submit(&mut self, work: Work, priority: bool) -> io::Result<Option<Work>> {
        if self.pool.is_none() {
            self.pool = Some(Pool::spawn(self.width)?);
        }
        Ok(self
            .pool
            .as_ref()
            .unwrap()
            .submit(work, priority, self.width))
    }
}

impl PhysicsWorld {
    /// Set the width of the lazy destruction pool before submitting work.
    /// The default of one preserves serial callbacks. With more workers
    /// independent callbacks can overlap and complete out of order.
    ///
    /// # Errors
    /// Width outside 1..=32, or the pool has already started.
    pub fn set_destruction_workers(&mut self, count: usize) -> io::Result<()> {
        if !(1..=32).contains(&count) || self.demolition.pool.is_some() {
            return Err(invalid(
                "set 1..=32 destruction workers before submitting work",
            ));
        }
        self.demolition.width = count;
        Ok(())
    }

    /// Limit successful asynchronous terrain cuts and body splits together.
    /// A completed physics step renews the allowance. Stalled retries do not.
    /// Zero pauses publication, and the default is unlimited. Keep polling
    /// all handles, including when no further contacts arrive.
    pub fn set_destruction_commit_limit(&mut self, limit: usize) {
        self.demolition.limit = limit;
    }

    /// Configured number of background workers, including before the first job.
    #[must_use]
    pub fn destruction_workers(&self) -> usize {
        self.demolition.width
    }

    /// Current load of the destruction pool and the simulation's commit count.
    #[must_use]
    pub fn destruction_stats(&self) -> DestructionStats {
        let w = &self.demolition;
        let mut stats = DestructionStats {
            workers: w.width,
            commits: w.commits,
            ..Default::default()
        };
        if let Some(pool) = &w.pool {
            pool.sample(&mut stats);
        }
        stats
    }
}

// Keep overflow with the caller. Dropping this handle also cancels a callback
// still waiting in the worker's input channel.
pub(crate) struct Task<T> {
    pending: Option<Work>,
    pub(crate) priority: bool,
    reply: Receiver<io::Result<T>>,
    live: Arc<()>,
}

impl<T: Send + 'static> Task<T> {
    pub(crate) fn new(prepare: impl FnOnce() -> io::Result<T> + Send + 'static) -> Self {
        let (send, reply) = sync_channel(1);
        let live = Arc::new(());
        let ticket = Arc::downgrade(&live);
        let work = move || {
            if ticket.upgrade().is_some() {
                let _ = send.send(prepare());
            }
        };
        Self {
            pending: Some(Box::new(work)),
            priority: false,
            reply,
            live,
        }
    }

    pub(crate) fn ticket(&self) -> Weak<()> {
        Arc::downgrade(&self.live)
    }

    pub(crate) fn submit(&mut self, worker: &mut Worker) -> io::Result<()> {
        if let Some(task) = self.pending.take() {
            self.pending = worker.submit(task, self.priority)?;
        }
        Ok(())
    }

    // Leave ready data in its one-shot channel until it can be installed.
    // Submission and structural analysis continue even on a full tick.
    pub(crate) fn poll_cut(&mut self, worker: &mut Worker) -> io::Result<Option<T>> {
        if worker.commits >= worker.limit {
            self.submit(worker)?;
            return Ok(None);
        }
        self.poll(worker)
    }

    pub(crate) fn poll(&mut self, worker: &mut Worker) -> io::Result<Option<T>> {
        if self.pending.is_some() {
            self.submit(worker)?;
            return Ok(None);
        }
        match self.reply.try_recv() {
            Ok(result) => result.map(Some),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => {
                Err(io::Error::other("destruction preparation failed"))
            }
        }
    }
}
