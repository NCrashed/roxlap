//! One outstanding input batch. Only completed ticks cross the thread boundary.
use super::{BTreeMap, FlowStats, FluidPage, FluidWorld, Pos};
use std::{
    io,
    num::NonZeroUsize,
    sync::mpsc::{self, Receiver, Sender, TryRecvError},
    thread,
};

/// An ordered, lossless delta. A replacement world invalidates all prior pages.
pub struct FlowFrame<R, P = FluidPage> {
    /// Completed simulation tick.
    pub tick: u64,
    /// Host-defined receipts for the input batch applied before this tick.
    pub reply: R,
    /// Zero for command-only batches.
    pub stats: FlowStats,
    /// Number of work allowances consumed, including the first one.
    pub slices: usize,
    /// Clear the previous view before applying the replacements.
    pub reset: bool,
    /// Page coordinates and replacements. None removes a streamed-out page.
    pub pages: Vec<(Pos, Option<P>)>,
}

impl<R, P> FlowFrame<R, P> {
    /// Apply to a reader-owned cache, moving the page buffers without copying.
    pub fn apply_to(self, view: &mut BTreeMap<Pos, P>) -> R {
        if self.reset {
            view.clear();
        }
        for (key, page) in self.pages {
            if let Some(p) = page {
                view.insert(key, p);
            } else {
                view.remove(&key);
            }
        }
        self.reply
    }
}

enum Event<R, P> {
    More,
    Done(FlowFrame<R, P>),
}

/// Background owner of a fluid domain. The callback applies an input at a
/// tick boundary and returns (advance one tick, receipt). In particular,
/// saving or changing residency need not advance time. A unit is a page
/// pass (up to 2048 internal pairs), a border, a bookkeeping visit or an
/// authored pressure path. Networks also yield between survey batches,
/// tap searches, priming attempts, route offers, reservations and transfers.
/// Poll from the frame loop to grant another allowance after the worker yields.
pub struct FlowWorker<I, R, P = FluidPage> {
    input: Sender<I>,
    resume: Sender<()>,
    events: Receiver<Event<R, P>>,
    busy: bool,
}

fn disconnected() -> io::Error {
    io::Error::other("fluid worker stopped")
}

impl<I: Send + 'static, R: Send + 'static> FlowWorker<I, R> {
    /// Start a dedicated thread, returning an error if spawning fails.
    ///
    /// # Errors
    /// Propagates an OS thread creation failure.
    pub fn spawn(
        world: FluidWorld,
        budget: NonZeroUsize,
        apply: impl FnMut(&mut FluidWorld, I) -> (bool, R) + Send + 'static,
    ) -> io::Result<Self> {
        Self::spawn_projected(world, budget, apply, FluidPage::clone)
    }
}

impl<I: Send + 'static, R: Send + 'static, P: Send + 'static> FlowWorker<I, R, P> {
    /// As [`FlowWorker::spawn`], but publish a custom view for each changed
    /// page. The projection runs on the owner after the complete tick and
    /// costs one work unit per page. Evictions arrive as `None` without
    /// calling the projection. Keep any cross-page stitching on the reader.
    ///
    /// # Errors
    /// Propagates an OS thread creation failure.
    pub fn spawn_projected(
        world: FluidWorld,
        budget: NonZeroUsize,
        apply: impl FnMut(&mut FluidWorld, I) -> (bool, R) + Send + 'static,
        project: impl FnMut(&FluidPage) -> P + Send + 'static,
    ) -> io::Result<Self> {
        Self::spawn_projected_with_flow(world, budget, apply, project, |_, _, _, _| {})
    }

    /// Like [Self::spawn_projected], accumulating local water transfers
    /// into the current batch's reply. The callback receives the same
    /// ordered transfers as [FluidWorld::tick_with_flow], including page
    /// seams. It runs only for advancing batches, before page projection.
    ///
    /// # Errors
    /// Returns an error if the worker thread cannot be started.
    pub fn spawn_projected_with_flow(
        mut world: FluidWorld,
        budget: NonZeroUsize,
        mut apply: impl FnMut(&mut FluidWorld, I) -> (bool, R) + Send + 'static,
        mut project: impl FnMut(&FluidPage) -> P + Send + 'static,
        mut meter: impl FnMut(&mut R, Pos, Pos, u32) + Send + 'static,
    ) -> io::Result<Self> {
        // One input or permit per event. No producer can enqueue a second
        // message until the other side has consumed the preceding one.
        let (input, requests) = mpsc::channel();
        let (resume, permit) = mpsc::channel();
        let (send, events) = mpsc::channel();
        thread::Builder::new()
            .name("roxlap-fluids".into())
            .spawn(move || {
                while let Ok(input) = requests.recv() {
                    let (advance, mut reply) = apply(&mut world, input);
                    let mut slices = 1;
                    let mut left = budget.get();
                    let mut work = || {
                        if left == 0 {
                            if send.send(Event::More).is_err() || permit.recv().is_err() {
                                left = usize::MAX;
                                return;
                            }
                            slices += 1;
                            left = budget.get();
                        }
                        left -= 1;
                    };
                    let stats = if advance {
                        world.run(&mut |a, b, q| meter(&mut reply, a, b, q), &mut work, None)
                    } else {
                        FlowStats::default()
                    };
                    let reset = world.dirty.is_none();
                    let pages = world.take_changes(&mut work, &mut project);
                    let frame = FlowFrame {
                        tick: world.tick,
                        reply,
                        stats,
                        slices,
                        reset,
                        pages,
                    };
                    if send.send(Event::Done(frame)).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            input,
            resume,
            events,
            busy: false,
        })
    }

    /// True until the previous receipt has been read.
    #[must_use]
    pub fn busy(&self) -> bool {
        self.busy
    }

    /// Submit without blocking. On backpressure the caller keeps the whole input.
    ///
    /// # Errors
    /// Returns the input if the previous frame is outstanding or the thread exited.
    pub fn submit(&mut self, input: I) -> Result<(), I> {
        if self.busy {
            return Err(input);
        }
        self.input.send(input).map_err(|e| e.0)?;
        self.busy = true;
        Ok(())
    }

    fn receive(&mut self, event: Event<R, P>) -> io::Result<Option<FlowFrame<R, P>>> {
        match event {
            Event::More => {
                self.resume.send(()).map_err(|_| disconnected())?;
                Ok(None)
            }
            Event::Done(frame) => {
                self.busy = false;
                Ok(Some(frame))
            }
        }
    }

    /// Never waits for a tick. Returns an error if the worker has failed.
    ///
    /// # Errors
    /// Reports an unexpected worker shutdown.
    pub fn poll(&mut self) -> io::Result<Option<FlowFrame<R, P>>> {
        match self.events.try_recv() {
            Ok(event) => self.receive(event),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(disconnected()),
        }
    }

    /// Blocking drain for deterministic replays, shutdown and tests.
    ///
    /// # Errors
    /// Reports a missing request or unexpected worker shutdown.
    pub fn wait(&mut self) -> io::Result<FlowFrame<R, P>> {
        while self.busy {
            let event = self.events.recv().map_err(|_| disconnected())?;
            if let Some(frame) = self.receive(event)? {
                return Ok(frame);
            }
        }
        Err(io::Error::other("no fluid batch pending"))
    }
}

impl FluidWorld {
    fn take_changes<P>(
        &mut self,
        work: &mut impl FnMut(),
        project: &mut impl FnMut(&FluidPage) -> P,
    ) -> Vec<(Pos, Option<P>)> {
        let keys = self.dirty.replace(super::BTreeSet::new());
        let snapshot = |key| {
            work();
            (key, self.pages.get(&key).map(&mut *project))
        };
        match keys {
            Some(keys) => keys.into_iter().map(snapshot).collect(),
            None => self.pages.keys().copied().map(snapshot).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn worker_waits_for_permission_before_spending_the_next_slice() {
        let mut world = FluidWorld::default();
        world.set_open([0; 3], true);
        let mut worker = FlowWorker::spawn(world, NonZeroUsize::MIN, |_, ()| (true, ())).unwrap();
        worker.submit(()).unwrap();
        let event = worker.events.recv().unwrap();
        assert!(matches!(event, Event::More));
        assert!(matches!(
            worker
                .events
                .recv_timeout(std::time::Duration::from_millis(20)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        assert!(worker.receive(event).unwrap().is_none());
        assert_eq!(worker.wait().unwrap().tick, 1);
    }
}
