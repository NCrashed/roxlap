//! Open the default device off the render thread. A successful connection
//! stays on the game thread until it reports a failure or the window closes.
use std::{
    sync::mpsc::{self, Receiver, RecvTimeoutError, Sender},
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

pub(super) struct Output<T> {
    current: Option<T>,
    ready: Receiver<T>,
    retry: Option<Sender<String>>,
    worker: Option<JoinHandle<()>>,
}

impl<T: Send + 'static> Output<T> {
    pub fn start(
        connect: impl FnMut() -> Result<T, String> + Send + 'static,
    ) -> std::io::Result<Self> {
        let (tx, ready) = mpsc::channel();
        let (retry, rx) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("foundry-audio".into())
            .spawn(move || supervise(connect, &tx, &rx))?;
        Ok(Self {
            current: None,
            ready,
            retry: Some(retry),
            worker: Some(worker),
        })
    }

    pub fn get(&mut self) -> Option<&mut T> {
        if self.current.is_none() {
            self.current = self.ready.try_recv().ok();
        }
        self.current.as_mut()
    }

    pub fn failed(&mut self, reason: String) {
        self.current = None;
        let _ = self.retry.as_ref().unwrap().send(reason);
    }
}

impl<T> Drop for Output<T> {
    fn drop(&mut self) {
        // Disconnect also interrupts the retry timer.
        self.retry.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn supervise<T>(
    mut connect: impl FnMut() -> Result<T, String>,
    ready: &Sender<T>,
    retry: &Receiver<String>,
) {
    let mut delay = Duration::ZERO;
    loop {
        let (error, played) = match connect() {
            Ok(output) => {
                if ready.send(output).is_err() {
                    return;
                }
                eprintln!("Foundry audio ready (default output)");
                let started = Instant::now();
                let Ok(reason) = retry.recv() else { return };
                (reason, started.elapsed())
            }
            Err(error) => (error, Duration::ZERO),
        };
        delay = backoff(delay, played);
        if delay == FIRST {
            eprintln!("Foundry audio unavailable ({error}), retrying default output");
        }
        if matches!(
            retry.recv_timeout(delay),
            Err(RecvTimeoutError::Disconnected)
        ) {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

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
}
