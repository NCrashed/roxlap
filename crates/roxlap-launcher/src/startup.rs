//! Diagnostics before the first frame and during background loading.
use roxlap_render::GpuInitStage;
use std::{
    fmt::Display,
    fs::File,
    io::{self, Write},
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Instant,
};

/// A shared startup clock and line sink. Clones keep the same time origin.
/// No global logger or panic hook is installed.
#[derive(Clone)]
pub struct StartupLog {
    start: Instant,
    write: Arc<dyn Fn(&str) + Send + Sync>,
}

impl StartupLog {
    /// Deliver a complete timestamped line per event. The sink may run on a worker.
    pub fn new(write: impl Fn(&str) + Send + Sync + 'static) -> Self {
        Self {
            start: Instant::now(),
            write: Arc::new(write),
        }
    }

    /// Write to stderr, including when a diagnostic script redirects it.
    #[must_use]
    pub fn stderr() -> Self {
        Self::new(|line| {
            let _ = writeln!(io::stderr(), "{line}");
        })
    }

    /// Also copy each complete line to a fresh, unbuffered file.
    /// After opening, diagnostic I/O is best effort so a full disk cannot abort startup.
    ///
    /// # Errors
    /// Returns the file creation error. The caller owns parent directory creation.
    pub fn with_file(&self, path: impl AsRef<Path>) -> io::Result<Self> {
        let file = Mutex::new(File::create(path)?);
        let write = self.write.clone();
        Ok(Self {
            start: self.start,
            write: Arc::new(move |line| {
                write(line);
                if let Ok(mut file) = file.lock() {
                    let _ = writeln!(file, "{line}");
                }
            }),
        })
    }

    /// Record a milestone with elapsed milliseconds. The stable prefix also lets
    /// diagnostic launchers recognize when the first interactive frame was shown.
    pub fn report(&self, message: impl Display) {
        (self.write)(&format!(
            "Startup: {message} [{} ms]",
            self.start.elapsed().as_millis()
        ));
    }
}

/// Short, localizable status messages displayed before a GPU can draw the HUD.
#[derive(Clone, Copy)]
pub struct GpuLabels {
    /// Loading graphics drivers.
    pub instance: &'static str,
    /// Connecting the window.
    pub surface: &'static str,
    /// Choosing an adapter.
    pub adapter: &'static str,
    /// Opening a device.
    pub device: &'static str,
    /// Configuring presentation.
    pub presentation: &'static str,
}

impl Default for GpuLabels {
    fn default() -> Self {
        Self {
            instance: "Loading graphics drivers",
            surface: "Connecting the window",
            adapter: "Choosing a graphics adapter",
            device: "Starting the graphics device",
            presentation: "Configuring presentation",
        }
    }
}

/// Reports startup progress to a log and optionally a native Windows dialog.
/// Drop it after submitting the splash. The log can outlive the dialog.
pub struct Startup {
    /// Shared with other workers and later loading phases.
    pub log: StartupLog,
    labels: GpuLabels,
    attempts: AtomicUsize,
    #[cfg(windows)]
    pub(crate) dialog: Option<crate::windows::Worker>,
}

impl Startup {
    /// Start with logging only.
    #[must_use]
    pub fn new(log: StartupLog, labels: GpuLabels) -> Self {
        Self {
            log,
            labels,
            attempts: AtomicUsize::new(0),
            #[cfg(windows)]
            dialog: None,
        }
    }

    /// Number of devices tried since the last instance was created. Hosts
    /// can distinguish a successful retry from a normal integrated GPU start
    /// without parsing localized status messages. Includes failed attempts.
    #[must_use]
    pub fn gpu_attempts(&self) -> usize {
        self.attempts.load(Ordering::Relaxed)
    }

    /// Forward the callback from `SceneRenderer::try_new_with_progress`.
    pub fn gpu(&self, stage: GpuInitStage) {
        self.report(match stage {
            GpuInitStage::Instance => {
                self.attempts.store(0, Ordering::Relaxed);
                self.labels.instance
            }
            GpuInitStage::Surface => self.labels.surface,
            GpuInitStage::Adapter => self.labels.adapter,
            GpuInitStage::Device(name) => {
                self.attempts.fetch_add(1, Ordering::Relaxed);
                self.log.report(format_args!("adapter {name}"));
                self.labels.device
            }
            GpuInitStage::Presentation => self.labels.presentation,
        });
    }

    /// Update the pre-render window and log with a host-defined milestone.
    pub fn report(&self, label: &'static str) {
        self.log.report(label);
        #[cfg(windows)]
        if let Some(dialog) = &self.dialog {
            dialog.report(label);
        }
    }
}
