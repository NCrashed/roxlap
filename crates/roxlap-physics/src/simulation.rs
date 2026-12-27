//! A fixed-step owner for simulations with a separate presentation thread.
use crate::DT;
use std::{
    io,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// State owned entirely by a [`SimulationThread`]. Keep graphics handles
/// on the consumer and send poses and pending resource changes in a frame.
pub trait Simulation: Send + 'static {
    /// Accumulated between steps. Replace continuous axes and append actions.
    type Input: Default + Send;
    /// Owned presentation data. May include deltas since the last snapshot.
    type Frame: Send;

    /// Attempt one [`DT`] step. If blocked on streaming, return false and
    /// retain any unapplied input. The next attempt receives only new input.
    ///
    /// # Errors
    /// Return a fatal simulation error to stop the thread and notify the reader.
    fn step(&mut self, input: Self::Input) -> io::Result<bool>;

    /// Called only when the previous frame has been taken. Simulation may
    /// advance several steps between calls, but no snapshot is discarded.
    fn snapshot(&mut self) -> Self::Frame;
}

/// One completed simulation sample.
pub struct SimulationFrame<F> {
    /// Number of successful steps since spawn.
    pub tick: u64,
    /// Wall time of the completed step, before snapshot preparation.
    pub at: Instant,
    /// Host-defined data.
    pub data: F,
}

struct Exchange<S: Simulation> {
    stop: AtomicBool,
    completed: AtomicU64,
    input: Mutex<S::Input>,
    ready: Mutex<Option<SimulationFrame<S::Frame>>>,
}

fn next_step(due: Instant, at: Instant, period: Duration) -> Instant {
    (due + period).max(at.checked_sub(period * 5).unwrap_or(due))
}

// A late real-time host can advance its player through the missed periods
// without asking the entire simulation to replay those same deadlines.
fn coalesce(due: Instant, now: Instant, period: Duration) -> (Instant, u32) {
    let late = now.saturating_duration_since(due);
    let elapsed = late.as_nanos() / period.as_nanos();
    let remainder = late.as_nanos() % period.as_nanos();
    let missed = u32::try_from(elapsed).unwrap_or(u32::MAX);
    (
        now.checked_sub(Duration::from_nanos(remainder as u64))
            .unwrap_or(due),
        missed,
    )
}

type Missed<S> = fn(&mut <S as Simulation>::Input, u32);

impl<S: Simulation> Exchange<S> {
    fn run(&self, mut sim: S, skipped: Option<Missed<S>>) -> io::Result<()> {
        let period = Duration::from_secs_f64(DT);
        let mut due = Instant::now();
        while !self.stop.load(Ordering::Acquire) {
            let wait = due.saturating_duration_since(Instant::now());
            if !wait.is_zero() {
                thread::park_timeout(wait);
                continue;
            }
            let empty = S::Input::default();
            let mut input = std::mem::replace(&mut *self.input.lock().unwrap(), empty);
            let deadline = if let Some(report) = skipped {
                let (deadline, missed) = coalesce(due, Instant::now(), period);
                report(&mut input, missed);
                deadline
            } else {
                due
            };
            if !sim.step(input)? {
                thread::park_timeout(Duration::from_millis(1));
                continue;
            }
            let tick = self.completed.fetch_add(1, Ordering::Relaxed) + 1;
            let at = Instant::now();
            due = if skipped.is_some() {
                deadline + period
            } else {
                // Limit ordinary catch-up to six ticks.
                next_step(deadline, at, period)
            };
            // Only this thread fills the slot. Both expensive operations
            // (physics and snapshot construction) run outside either lock.
            if self.ready.lock().unwrap().is_none() {
                let data = sim.snapshot();
                *self.ready.lock().unwrap() = Some(SimulationFrame { tick, at, data });
            }
        }
        Ok(())
    }
}

/// A fixed 60 Hz simulation with one pending frame and a coalescing inbox.
/// Dropping the owner requests shutdown and joins after the current step.
pub struct SimulationThread<S: Simulation> {
    shared: Arc<Exchange<S>>,
    worker: Option<JoinHandle<io::Result<()>>>,
}

impl<S: Simulation> SimulationThread<S> {
    /// Move the world to its own thread. The first step starts immediately.
    ///
    /// # Errors
    /// Returns the OS error if the worker could not be created.
    pub fn spawn(sim: S) -> io::Result<Self> {
        Self::start(sim, None)
    }

    /// Run one fixed world step per wake-up, reporting any additional elapsed
    /// periods in its input instead of queuing full catch-up steps. The count
    /// is measured from the previous successful step. It replaces the count
    /// on a blocked retry. Consume it only when the step succeeds and bound
    /// work after long pauses. Frame ticks still count actual world steps.
    ///
    /// # Errors
    /// Returns the OS error if the worker could not be created.
    pub fn spawn_coalescing(sim: S, report: fn(&mut S::Input, u32)) -> io::Result<Self> {
        Self::start(sim, Some(report))
    }

    fn start(sim: S, skipped: Option<Missed<S>>) -> io::Result<Self> {
        let shared = Arc::new(Exchange {
            stop: AtomicBool::new(false),
            completed: AtomicU64::default(),
            input: Mutex::default(),
            ready: Mutex::default(),
        });
        let exchange = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("roxlap-simulation".into())
            .spawn(move || exchange.run(sim, skipped))?;
        Ok(Self {
            shared,
            worker: Some(worker),
        })
    }

    /// Number of completed steps, including steps awaiting publication.
    /// This progress counter does not synchronize access to simulation data.
    #[must_use]
    pub fn completed_steps(&self) -> u64 {
        self.shared.completed.load(Ordering::Relaxed)
    }

    /// Edit only the next input packet. Keep this closure short.
    pub fn submit(&mut self, edit: impl FnOnce(&mut S::Input)) {
        edit(&mut self.shared.input.lock().unwrap());
    }

    /// Take a complete sample without waiting for a step, or report a worker error.
    ///
    /// # Errors
    /// Reports a terminal step error or an unexpected worker panic once.
    pub fn try_take(&mut self) -> io::Result<Option<SimulationFrame<S::Frame>>> {
        if self.worker.as_ref().is_some_and(JoinHandle::is_finished) {
            self.join()?;
        }
        Ok(self
            .shared
            .ready
            .try_lock()
            .ok()
            .and_then(|mut slot| slot.take()))
    }

    fn join(&mut self) -> io::Result<()> {
        if let Some(worker) = self.worker.take() {
            worker
                .join()
                .map_err(|_| io::Error::other("simulation thread panicked"))??;
        }
        Ok(())
    }
}

impl<S: Simulation> Drop for SimulationThread<S> {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        if let Some(worker) = &self.worker {
            worker.thread().unpark();
        }
        let _ = self.join();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;

    struct Probe {
        started: mpsc::Sender<u32>,
        gate: mpsc::Receiver<()>,
        total: u32,
        dirty: Vec<u32>,
    }

    impl Simulation for Probe {
        type Input = Vec<u32>;
        type Frame = Vec<u32>;

        fn step(&mut self, input: Self::Input) -> io::Result<bool> {
            self.total += input.iter().sum::<u32>();
            self.started.send(self.total).unwrap();
            match self.gate.recv_timeout(Duration::from_secs(2)) {
                Ok(()) => {
                    self.dirty.push(self.total);
                    Ok(true)
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => Err(io::Error::other("closed gate")),
                Err(mpsc::RecvTimeoutError::Timeout) => panic!("reader waited on a stalled step"),
            }
        }

        fn snapshot(&mut self) -> Self::Frame {
            std::mem::take(&mut self.dirty)
        }
    }

    #[test]
    fn stalled_step_never_blocks_reader_or_loses_unsent_deltas() {
        let (started, ticks) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let mut sim = SimulationThread::spawn(Probe {
            started,
            gate,
            total: 0,
            dirty: Vec::new(),
        })
        .unwrap();
        let step = || ticks.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_eq!(step(), 0);
        assert_eq!(sim.completed_steps(), 0);
        assert!(sim.try_take().unwrap().is_none());
        sim.submit(|input| input.push(2));
        sim.submit(|input| input.push(3));
        release.send(()).unwrap();
        assert_eq!(step(), 5);
        release.send(()).unwrap();
        assert_eq!(step(), 5);
        assert_eq!(sim.completed_steps(), 2);
        let first = sim.try_take().unwrap().unwrap();
        assert_eq!((first.tick, first.data), (1, vec![0]));
        release.send(()).unwrap();
        assert_eq!(step(), 5);
        let last = sim.try_take().unwrap().unwrap();
        assert_eq!((last.tick, last.data), (3, vec![5, 5]));
        drop(release);
        assert_eq!(sim.join().unwrap_err().to_string(), "closed gate");
    }

    #[test]
    fn deadlines_keep_phase_and_cap_debt_after_a_stall() {
        let start = Instant::now();
        let period = Duration::from_secs_f64(DT);
        assert_eq!(next_step(start, start + period * 2, period), start + period);
        assert_eq!(
            next_step(start, start + period * 100, period),
            start + period * 95
        );
    }

    #[test]
    fn coalescing_keeps_phase_and_spends_each_late_period_once() {
        let start = Instant::now();
        let dt = Duration::from_secs_f64(DT);
        let late = start + dt * 3 + dt / 2;
        assert_eq!(coalesce(start, start, dt), (start, 0));
        let (deadline, skipped) = coalesce(start, late, dt);
        assert_eq!((deadline, skipped), (start + dt * 3, 3));
        assert_eq!(coalesce(deadline + dt, start + dt * 4, dt).1, 0);
        // A retry still uses the original deadline.
        assert_eq!(coalesce(start, late + dt, dt).1, 4);
    }

    #[test]
    fn late_thread_reports_elapsed_periods_without_replaying_the_world() {
        struct Slow {
            started: mpsc::Sender<u32>,
            gate: mpsc::Receiver<()>,
        }
        impl Simulation for Slow {
            type Input = u32;
            type Frame = ();
            fn step(&mut self, input: u32) -> io::Result<bool> {
                self.started.send(input).unwrap();
                self.gate
                    .recv_timeout(Duration::from_secs(3))
                    .map_err(|_| io::Error::other("closed gate"))?;
                Ok(true)
            }
            fn snapshot(&mut self) {}
        }
        let (started, calls) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let sim = SimulationThread::spawn_coalescing(Slow { started, gate }, |input, n| *input = n)
            .unwrap();
        let call = || calls.recv_timeout(Duration::from_secs(3)).unwrap();
        call();
        thread::sleep(Duration::from_secs_f64(DT * 4.25));
        release.send(()).unwrap();
        assert!(call() >= 3);
        assert_eq!(sim.completed_steps(), 1);
        drop(release);
    }

    struct Streaming(u32);
    impl Simulation for Streaming {
        type Input = ();
        type Frame = u32;

        fn step(&mut self, (): ()) -> io::Result<bool> {
            self.0 += 1;
            Ok(self.0 >= 4)
        }

        fn snapshot(&mut self) -> u32 {
            self.0
        }
    }

    #[test]
    fn blocked_attempts_do_not_consume_ticks_or_publish_partial_state() {
        let before = Instant::now();
        let mut sim = SimulationThread::spawn(Streaming(0)).unwrap();
        loop {
            if let Some(first) = sim.try_take().unwrap() {
                assert_eq!((first.tick, first.data), (1, 4));
                // Three blocked attempts must back off instead of busy-spinning.
                assert!(first.at.duration_since(before) >= Duration::from_millis(3));
                break;
            }
            assert!(before.elapsed() < Duration::from_secs(3));
            thread::yield_now();
        }
    }
}
