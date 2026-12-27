//! Only queue metadata is shared. Never hold the lock while running or
//! dropping a callback, including on panic and shutdown.
use super::{DestructionStats, Work};
use std::{
    collections::VecDeque,
    io,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Condvar, Mutex},
    thread,
};

#[derive(Default)]
struct Queue {
    ordinary: VecDeque<Work>,
    player: Option<Work>,
    last_player: bool,
    closed: bool,
    running: usize,
    peak: usize,
    completed: u64,
}

impl Queue {
    fn push(&mut self, work: Work, priority: bool, width: usize) -> Option<Work> {
        // Reserve one input slot for direct interaction even under full load.
        if priority {
            if self.player.is_some() {
                return Some(work);
            }
            self.player = Some(work);
        } else {
            if self.running + self.ordinary.len() >= 2 * width {
                return Some(work);
            }
            self.ordinary.push_back(work);
        }
        None
    }

    fn next(&mut self) -> Option<Work> {
        // A stream of player commands cannot starve the load solver.
        let priority = self.player.is_some() && (!self.last_player || self.ordinary.is_empty());
        let work = if priority {
            self.player.take()
        } else {
            self.ordinary.pop_front()
        }?;
        self.last_player = priority;
        self.running += 1;
        self.peak = self.peak.max(self.running);
        Some(work)
    }
}

#[derive(Default)]
struct Shared {
    queue: Mutex<Queue>,
    wake: Condvar,
}

impl Shared {
    fn take(&self) -> Option<Work> {
        let mut q = self.queue.lock().unwrap();
        while !q.closed {
            if let Some(work) = q.next() {
                return Some(work);
            }
            q = self.wake.wait(q).unwrap();
        }
        None
    }

    fn run(&self) {
        while let Some(work) = self.take() {
            // A panicking callback disconnects only its own reply channel.
            let _ = catch_unwind(AssertUnwindSafe(work));
            let mut q = self.queue.lock().unwrap();
            q.running -= 1;
            q.completed += 1;
        }
    }
}

#[derive(Default)]
pub(super) struct Pool(Arc<Shared>);

impl Pool {
    pub(super) fn spawn(width: usize) -> io::Result<Self> {
        let pool = Self::default();
        for index in 0..width {
            let shared = pool.0.clone();
            thread::Builder::new()
                .name(format!("roxlap-demolition-{index}"))
                .spawn(move || shared.run())?;
        }
        Ok(pool)
    }

    pub(super) fn submit(&self, work: Work, priority: bool, width: usize) -> Option<Work> {
        let retry = self.0.queue.lock().unwrap().push(work, priority, width);
        if retry.is_none() {
            self.0.wake.notify_one();
        }
        retry
    }

    pub(super) fn sample(&self, stats: &mut DestructionStats) {
        let q = self.0.queue.lock().unwrap();
        stats.running = q.running;
        stats.peak_running = q.peak;
        stats.queued = q.ordinary.len() + usize::from(q.player.is_some());
        stats.completed = q.completed;
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // A reset must neither wait on application code nor start obsolete work.
        let mut q = self.0.queue.lock().unwrap();
        q.closed = true;
        let canceled = (q.player.take(), std::mem::take(&mut q.ordinary));
        drop(q);
        self.0.wake.notify_all();
        drop(canceled);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn priority_is_bounded_and_alternates_under_sustained_load() {
        let mut q = Queue::default();
        let (send, recv) = std::sync::mpsc::channel();
        let report = |id: u8| -> Work {
            let send = send.clone();
            Box::new(move || send.send(id).unwrap())
        };
        assert!(q.push(report(1), false, 1).is_none());
        assert!(q.push(report(2), false, 1).is_none());
        assert!(q.push(report(3), false, 1).is_some());
        assert!(q.push(report(4), true, 1).is_none());
        assert!(q.push(report(5), true, 1).is_some());
        q.next().unwrap()();
        assert!(q.push(report(6), true, 1).is_none());
        for _ in 0..3 {
            q.next().unwrap()();
        }
        assert_eq!(recv.try_iter().collect::<Vec<_>>(), [4, 1, 6, 2]);
    }
}
