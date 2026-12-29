//! Record the logical scene to H.264 MP4 without the HUD. A bounded
//! worker queue keeps encoding and GPU readback off the render thread.
//! FFmpeg with libx264 must be on PATH. The optional `audio` feature
//! muxes the stereo game mix from `roxlap_audio` as AAC.
//!
//! ```no_run
//! use roxlap_capture::{Recorder, RecordingOptions};
//! use roxlap_render::SceneRenderer;
//! # fn draw_and_present(_: &mut SceneRenderer) {}
//! # fn capture(renderer: &mut SceneRenderer) -> std::io::Result<()> {
//! let mut recorder = Recorder::default();
//! recorder.start(RecordingOptions::new("clips", (1280, 720)))?;
//! // Repeat these calls once per draw.
//! recorder.request_frame(renderer);
//! draw_and_present(renderer);
//! recorder.submit_frame(renderer);
//! // When stopping, poll on future draws or finish before exiting.
//! recorder.stop();
//! if let Some(result) = recorder.finish() {
//!     println!("{}", result?.display());
//! }
//! # Ok(()) }
//! ```
#![cfg(not(target_arch = "wasm32"))]
#![forbid(unsafe_code)]
mod encoder;
mod soundtrack;
#[cfg(test)]
mod tests;

use crossbeam_channel::{Sender, bounded};
use roxlap_render::{CapturedFrame, SceneRenderer};
use std::{
    io,
    path::PathBuf,
    sync::{Arc, OnceLock},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// Use a nonempty `--record-dir=PATH` override or the game's directory
/// under Videos (Movies on macOS). The encoder creates it on first use.
#[must_use]
pub fn video_directory(game: &str, mut args: impl Iterator<Item = String>) -> PathBuf {
    if let Some(path) = args.find_map(|s| {
        s.strip_prefix("--record-dir=")
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
    }) {
        return path;
    }
    let home = std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" });
    home.map_or_else(|| PathBuf::from("."), PathBuf::from)
        .join(if cfg!(target_os = "macos") {
            "Movies"
        } else {
            "Videos"
        })
        .join(game)
}

type Size = (u32, u32);
type Frame = (u64, CapturedFrame);
type Finish = Arc<OnceLock<u64>>;

/// Settings for one clip. Use [`Self::new`] to record video without audio.
pub struct RecordingOptions {
    /// Output directory, created if needed.
    pub directory: PathBuf,
    /// File name stem before the timestamp. Letters, digits, hyphens and underscores.
    pub prefix: String,
    /// Output dimensions. Rounded down to even pixels, with a minimum of two.
    /// Changes to the game resolution are letterboxed to fit.
    pub size: (u32, u32),
    /// Frames per second. The intermediate container uses millisecond timestamps.
    pub fps: u32,
    mix: soundtrack::Input,
}

impl RecordingOptions {
    /// A silent 30 fps recording with a unique file name.
    #[must_use]
    pub fn new(directory: impl Into<PathBuf>, size: (u32, u32)) -> Self {
        Self {
            directory: directory.into(),
            prefix: "roxlap".into(),
            size,
            fps: 30,
            mix: None,
        }
    }

    /// Include the game's stereo mix. Open the tap immediately before starting.
    #[cfg(feature = "audio")]
    #[must_use]
    pub fn with_audio(mut self, mix: roxlap_audio::MixCapture) -> Self {
        self.mix = Some(mix);
        self
    }

    fn validate(&self) -> io::Result<()> {
        let (w, h) = self.size;
        if w == 0
            || h == 0
            || !(1..=1000).contains(&self.fps)
            || self.prefix.is_empty()
            || !self
                .prefix
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '-' | '_'))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected positive dimensions, 1 to 1000 fps and a file name prefix",
            ));
        }
        Ok(())
    }
}

struct Clock {
    next: u64,
    fps: u32,
}
impl Clock {
    fn new(fps: u32) -> Self {
        Self { next: 0, fps }
    }
    fn claim(&mut self, elapsed: Duration) -> Option<u64> {
        let slot = (elapsed.as_nanos() * u128::from(self.fps) / 1_000_000_000) as u64;
        if slot < self.next {
            return None;
        }
        self.next = slot + 1;
        Some(slot)
    }
    fn end(&self, elapsed: Duration) -> u64 {
        let count = (elapsed.as_nanos() * u128::from(self.fps)).div_ceil(1_000_000_000);
        self.next.max(count as u64)
    }
}

struct Session {
    tx: Sender<Frame>,
    start: Instant,
    clock: Clock,
    finish: Finish,
    sound: bool,
    pending: Option<u64>,
}

/// Lifecycle visible to game controls and overlays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Ready to start.
    Idle,
    /// Sending frames to the worker.
    Recording {
        /// Whether a master mix was supplied.
        audio: bool,
    },
    /// Recording stopped. Collect the result via [`Recorder::poll`] or [`Recorder::finish`].
    Finishing,
}

/// One recording at a time. Dropping this value waits for any pending
/// encode. Call [`Self::finish`] explicitly to receive the path or error.
#[derive(Default)]
pub struct Recorder {
    live: Option<Session>,
    worker: Option<JoinHandle<io::Result<PathBuf>>>,
}
impl Recorder {
    /// Read the current state without waiting for the encoder.
    #[must_use]
    pub fn status(&self) -> Status {
        if let Some(s) = &self.live {
            Status::Recording { audio: s.sound }
        } else if self.worker.is_some() {
            Status::Finishing
        } else {
            Status::Idle
        }
    }

    /// Toggle against the last displayed state. Only an idle recorder
    /// opens a new audio tap. Ignore key presses while finalizing the MP4.
    ///
    /// # Errors
    /// Propagates setup and [start](Self::start) errors.
    pub fn toggle(
        &mut self,
        configure: impl FnOnce() -> io::Result<RecordingOptions>,
    ) -> io::Result<()> {
        match self.status() {
            Status::Idle => return self.start(configure()?),
            Status::Recording { .. } => self.stop(),
            Status::Finishing => {}
        }
        Ok(())
    }

    /// Start a worker. Queue at most three frame copies. On overload the
    /// encoder holds the previous frame until the next available one.
    ///
    /// # Errors
    /// Returns an error for invalid options, a busy recorder or a thread
    /// creation failure. File and FFmpeg errors arrive through [`Self::poll`].
    pub fn start(&mut self, options: RecordingOptions) -> io::Result<()> {
        if self.worker.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "collect the previous recording first",
            ));
        }
        options.validate()?;
        let start = Instant::now();
        let (tx, rx) = bounded(3);
        let finish = Finish::default();
        let end = finish.clone();
        let sound = options.mix.is_some();
        let clock = Clock::new(options.fps);
        self.worker = Some(
            thread::Builder::new()
                .name("roxlap-mp4".into())
                .spawn(move || encoder::record(options, &rx, &end))?,
        );
        self.live = Some(Session {
            tx,
            start,
            clock,
            finish,
            sound,
            pending: None,
        });
        Ok(())
    }

    fn reserve_frame(&mut self) -> Option<u64> {
        let s = self.live.as_mut()?;
        if s.tx.is_full() || s.pending.is_some() {
            return None;
        }
        s.pending = s.clock.claim(s.start.elapsed());
        s.pending
    }

    /// Call before drawing. Requests readback only when a frame is due
    /// and queue space is available. The recorder owns the renderer's
    /// capture slot until [`Self::submit_frame`].
    pub fn request_frame(&mut self, renderer: &mut SceneRenderer) {
        if self.reserve_frame().is_some() {
            renderer.request_capture();
        }
    }

    /// Call after presentation. No GPU wait or blocking channel send.
    pub fn submit_frame(&mut self, renderer: &mut SceneRenderer) {
        if let Some(s) = &mut self.live
            && let Some(slot) = s.pending.take()
            && let Some(frame) = renderer.defer_capture()
        {
            let _ = s.tx.try_send((slot, frame));
        }
    }

    /// Close the queue and let the worker finish asynchronously.
    pub fn stop(&mut self) {
        if let Some(s) = self.live.take() {
            let _ = s.finish.set(s.clock.end(s.start.elapsed()));
        }
    }

    /// Collect a finished file or a worker error once, without waiting.
    pub fn poll(&mut self) -> Option<io::Result<PathBuf>> {
        if self.worker.as_ref().is_some_and(JoinHandle::is_finished) {
            self.finish()
        } else {
            None
        }
    }

    /// Stop, join the worker and return its result. An idle recorder returns `None`.
    pub fn finish(&mut self) -> Option<io::Result<PathBuf>> {
        self.stop();
        self.worker.take().map(|worker| {
            worker
                .join()
                .unwrap_or_else(|_| Err(io::Error::other("recording worker failed")))
        })
    }
}
impl Drop for Recorder {
    fn drop(&mut self) {
        if let Some(Err(e)) = self.finish() {
            eprintln!("Recording failed · {e}");
        }
    }
}
