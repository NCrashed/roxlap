//! Native audio device recovery. Use [`Output`] for a movable device
//! controlled by the game loop, or [`DeviceWorker`] when the stream must
//! remain on its owner thread. Dropping either interrupts the retry timer.
use std::{
    fmt::Display,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const FIRST: Duration = Duration::from_millis(100);
const MAX: Duration = Duration::from_secs(4);

fn backoff(previous: Duration, played: Duration) -> Duration {
    if played >= MAX {
        FIRST
    } else {
        (previous * 2).clamp(FIRST, MAX)
    }
}

enum Event<E> {
    Failed(E),
    Stop,
}

/// Single-use notification for a device's terminal error.
pub struct Failure<E>(SyncSender<Event<E>>);

impl<E> Failure<E> {
    /// Tell the owner to close the stream. Never waits for the worker.
    pub fn report(self, reason: E) {
        let _ = self.0.try_send(Event::Failed(reason));
    }
}

/// Keeps a device on a dedicated thread, including creation and teardown.
pub struct DeviceWorker<E> {
    events: SyncSender<Event<E>>,
    online: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl<E: Display + Send + 'static> DeviceWorker<E> {
    /// Open on the worker, retrying after 100 ms up to a four second delay.
    /// The callback can report a failure even before `open` returns.
    ///
    /// # Errors
    /// Returns an error if the worker thread cannot be spawned.
    pub fn start<S>(
        mut open: impl FnMut(Failure<E>) -> Result<S, String> + Send + 'static,
    ) -> std::io::Result<Self> {
        let (events, rx) = mpsc::sync_channel(1);
        let tx = events.clone();
        let online = Arc::new(AtomicBool::new(false));
        let state = online.clone();
        let worker = thread::Builder::new()
            .name("roxlap-audio".into())
            .spawn(move || supervise(&rx, &state, || open(Failure(tx.clone()))))?;
        Ok(Self {
            events,
            online,
            worker: Some(worker),
        })
    }

    /// Whether the most recent open succeeded and no failure has been received.
    #[must_use]
    pub fn connected(&self) -> bool {
        self.online.load(Ordering::Acquire)
    }
}

impl<E> Drop for DeviceWorker<E> {
    fn drop(&mut self) {
        let _ = self.events.send(Event::Stop);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn supervise<S, E: Display>(
    events: &Receiver<Event<E>>,
    online: &AtomicBool,
    mut open: impl FnMut() -> Result<S, String>,
) {
    let mut delay = Duration::ZERO;
    loop {
        let (error, played) = match open() {
            Ok(stream) => {
                let started = Instant::now();
                online.store(true, Ordering::Release);
                let event = events.recv();
                online.store(false, Ordering::Release);
                let Ok(Event::Failed(err)) = event else {
                    return;
                };
                let played = started.elapsed();
                drop(stream);
                (err.to_string(), played)
            }
            Err(error) => (error, Duration::ZERO),
        };
        delay = backoff(delay, played);
        if delay == FIRST {
            eprintln!("Audio unavailable ({error}), retrying output");
        }
        if !wait_for_retry(events, delay) {
            return;
        }
    }
}

fn wait_for_retry<E>(events: &Receiver<Event<E>>, delay: Duration) -> bool {
    loop {
        match events.recv_timeout(delay) {
            // A failed call to play may have already notified the callback.
            Ok(Event::Failed(_)) => {}
            Err(mpsc::RecvTimeoutError::Timeout) => return true,
            _ => return false,
        }
    }
}

/// Open a movable device off the render thread, then use it from the game loop.
pub struct Output<T> {
    current: Option<(T, Failure<String>)>,
    ready: Receiver<(T, Failure<String>)>,
    _worker: DeviceWorker<String>,
}

impl<T: Send + 'static> Output<T> {
    /// Start connecting asynchronously. Call [`Self::get`] on each update.
    ///
    /// # Errors
    /// Returns an error if the worker thread cannot be spawned.
    pub fn start(
        mut connect: impl FnMut() -> Result<T, String> + Send + 'static,
    ) -> std::io::Result<Self> {
        let (tx, ready) = mpsc::channel();
        let worker = DeviceWorker::start(move |failure| {
            let device = connect()?;
            let _ = tx.send((device, failure));
            Ok(())
        })?;
        Ok(Self {
            current: None,
            ready,
            _worker: worker,
        })
    }

    /// Get the connected device without blocking the game loop.
    pub fn get(&mut self) -> Option<&mut T> {
        if self.current.is_none() {
            self.current = self.ready.try_recv().ok();
        }
        self.current.as_mut().map(|(value, _)| value)
    }

    /// Drop the current device before allowing a reconnect. Idle calls do nothing.
    pub fn failed(&mut self, reason: String) {
        if let Some((device, failure)) = self.current.take() {
            drop(device);
            failure.report(reason);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retries_missing_device_then_reopens_only_after_dropping_the_failed_stream() {
        let handle = Arc::new(());
        let probe = handle.clone();
        let mut attempts = 0;
        let mut output = Output::start(move || {
            attempts += 1;
            assert_eq!(Arc::strong_count(&probe), 2);
            if attempts == 1 {
                return Err("unavailable".into());
            }
            Ok((attempts, probe.clone()))
        })
        .unwrap();
        for n in [2, 3] {
            let deadline = Instant::now() + Duration::from_secs(3);
            while output.get().is_none() {
                assert!(Instant::now() < deadline);
                thread::sleep(Duration::from_millis(5));
            }
            assert_eq!(output.get().unwrap().0, n);
            assert_eq!(Arc::strong_count(&handle), 3);
            output.failed("disconnected".into());
            assert!(output.get().is_none());
        }
        drop(output);
        assert_eq!(Arc::strong_count(&handle), 1);
    }

    #[test]
    fn repeated_failures_back_off_until_the_stream_is_stable() {
        let mut delay = Duration::ZERO;
        for ms in [100, 200, 400, 800, 1600, 3200, 4000, 4000] {
            delay = backoff(delay, Duration::from_millis(3999));
            assert_eq!(delay, Duration::from_millis(ms));
        }
        assert_eq!(
            backoff(delay, Duration::from_secs(4)),
            Duration::from_millis(100)
        );
    }
    #[test]
    fn failed_stream_is_closed_before_retrying_even_if_the_device_is_still_absent() {
        let (tx, rx) = mpsc::sync_channel::<Event<&str>>(1);
        let output = Arc::new(());
        let mut attempts = 0;
        supervise(&rx, &AtomicBool::new(false), || {
            attempts += 1;
            assert_eq!(Arc::strong_count(&output), 1);
            match attempts {
                1 => Failure(tx.clone()).report("invalidated"),
                2 => {
                    Failure(tx.clone()).report("gone");
                    return Err("device gone during play".into());
                }
                3 => tx.try_send(Event::Stop).unwrap(),
                _ => panic!("reopened after shutdown"),
            }
            Ok(output.clone())
        });
        assert_eq!(attempts, 3);
        assert_eq!(Arc::strong_count(&output), 1);
    }

    #[test]
    fn shutdown_cancels_a_pending_retry() {
        let (tx, rx) = mpsc::sync_channel::<Event<&str>>(1);
        tx.try_send(Event::Stop).unwrap();
        let mut attempts = 0;
        supervise::<(), _>(&rx, &AtomicBool::new(false), || {
            attempts += 1;
            if attempts > 1 {
                panic!("reopened during shutdown");
            }
            Err("no output".into())
        });
        assert_eq!(attempts, 1);
    }
}
