//! Keep the window responsive while the driver builds its first scene pipelines.
use crate::StartupLog;
use roxlap_render::ShaderLoader;
use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
    time::Instant,
};

/// A background shader preparation job. The window stays on its owning thread.
/// Call [`Self::finish`] to check the worker result before drawing the scene.
pub struct ShaderWarmup {
    done: Arc<AtomicUsize>,
    total: usize,
    worker: JoinHandle<()>,
}

impl ShaderWarmup {
    /// Start warming the given renderer's pipeline cache.
    ///
    /// # Errors
    /// Returns the OS error if the worker cannot be spawned.
    pub fn start(loader: ShaderLoader, log: StartupLog) -> std::io::Result<Self> {
        let done = Arc::new(AtomicUsize::new(0));
        let shared = done.clone();
        let stages = loader.stages();
        let total = stages.len();
        let worker = thread::Builder::new()
            .name("shaders".into())
            .spawn(move || {
                let mut start = Instant::now();
                log.report(format_args!(
                    "preparing {total} shader stages, starting {:?}",
                    stages[0]
                ));
                loader.prepare(|stage| {
                    let count = shared.fetch_add(1, Ordering::Relaxed) + 1;
                    log.report(format_args!(
                        "shader {count}/{total} {stage:?} ready in {:.2}s",
                        start.elapsed().as_secs_f32()
                    ));
                    if let Some(next) = stages.get(count) {
                        log.report(format_args!("starting {next:?}"));
                    }
                    start = Instant::now();
                });
            })?;
        Ok(Self {
            done,
            total,
            worker,
        })
    }

    /// Completed and total stages for the loading screen.
    #[must_use]
    pub fn progress(&self) -> (usize, usize) {
        (self.done.load(Ordering::Relaxed), self.total)
    }

    /// Whether joining the worker can proceed without waiting on the driver.
    #[must_use]
    pub fn finished(&self) -> bool {
        self.worker.is_finished()
    }

    /// Join the worker.
    ///
    /// # Errors
    /// Returns the panic message if the driver or shader preparation panicked.
    pub fn finish(self) -> Result<(), String> {
        self.worker.join().map_err(|cause| {
            let message = cause
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| cause.downcast_ref::<&str>().copied())
                .unwrap_or_default();
            message.to_owned()
        })
    }
}
