//! F10 captures the game clock, not the number of renders or physics steps.
//! The queue owns at most three outstanding frame copies. On overload the
//! encoder holds the previous picture and the game can keep drawing.
mod encoder;
mod soundtrack;
#[cfg(test)]
mod tests;

use crossbeam_channel::{Sender, bounded};
#[cfg(test)]
use encoder::resize;
use roxlap_render::{CapturedFrame, SceneRenderer};
use std::{
    io,
    path::PathBuf,
    sync::{Arc, OnceLock},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const FPS: u32 = 30;
type Size = (u32, u32);
type Frame = (u64, CapturedFrame);
type Finish = Arc<OnceLock<u64>>;

#[derive(Default)]
struct Clock(u64);

impl Clock {
    fn claim(&mut self, elapsed: Duration) -> Option<u64> {
        let slot = (elapsed.as_nanos() * u128::from(FPS) / 1_000_000_000) as u64;
        if slot < self.0 {
            return None;
        }
        self.0 = slot + 1;
        Some(slot)
    }

    fn end(&self, elapsed: Duration) -> u64 {
        let count = (elapsed.as_nanos() * u128::from(FPS)).div_ceil(1_000_000_000);
        self.0.max(count as u64)
    }
}

struct Session {
    tx: Sender<Frame>,
    start: Instant,
    clock: Clock,
    finish: Finish,
    sound: bool,
}

#[derive(Default)]
pub(super) struct Recorder {
    live: Option<Session>,
    worker: Option<JoinHandle<io::Result<PathBuf>>>,
    message: Option<(Instant, String)>,
}

fn directory(mut args: impl Iterator<Item = String>) -> PathBuf {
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
        .join("Roxlap")
}

impl Recorder {
    fn say(&mut self, text: String) {
        eprintln!("Foundry — {text}");
        self.message = Some((Instant::now(), text));
    }

    pub fn status(&self) -> Option<&str> {
        if let Some(s) = &self.live {
            return Some(if s.sound {
                "● REC   ·   F10 Stop"
            } else {
                "● REC   ·   No audio   ·   F10 Stop"
            });
        }
        if self.worker.is_some() {
            return Some("Finishing MP4…");
        }
        self.message
            .as_ref()
            .filter(|(at, _)| at.elapsed() < Duration::from_secs(6))
            .map(|(_, text)| text.as_str())
    }

    pub fn toggle(&mut self, size: Size, mix: impl FnOnce() -> io::Result<soundtrack::Input>) {
        self.poll();
        if self.live.is_some() {
            self.stop();
        } else if self.worker.is_none() {
            let at = Instant::now();
            let result =
                mix().and_then(|input| self.start(directory(std::env::args()), size, input, at));
            if let Err(e) = result {
                self.say(format!("Cannot record · {e}"));
            }
        }
    }

    fn start(
        &mut self,
        dir: PathBuf,
        size: Size,
        mix: soundtrack::Input,
        start: Instant,
    ) -> io::Result<()> {
        let (tx, rx) = bounded(3);
        let finish = Finish::default();
        let end = finish.clone();
        let sound = mix.is_some();
        let worker = thread::Builder::new()
            .name("foundry-mp4".into())
            .spawn(move || encoder::record(&dir, size, &rx, &end, mix))?;
        self.worker = Some(worker);
        self.live = Some(Session {
            tx,
            start,
            clock: Clock::default(),
            finish,
            sound,
        });
        eprintln!("Foundry — recording at {FPS} fps, audio={sound} · F10 to stop");
        Ok(())
    }

    pub fn next_slot(&mut self) -> Option<u64> {
        self.poll();
        let s = self.live.as_mut()?;
        if s.tx.is_full() {
            return None;
        }
        s.clock.claim(s.start.elapsed())
    }

    pub fn captured(&self, slot: u64, renderer: &mut SceneRenderer) {
        if let Some(s) = &self.live
            && let Some(frame) = renderer.defer_capture()
        {
            let _ = s.tx.try_send((slot, frame));
        }
    }

    fn stop(&mut self) {
        if let Some(s) = self.live.take() {
            // Publish the end time before closing the queue. Never wait for
            // queue space on the winit thread, even when stopping.
            let _ = s.finish.set(s.clock.end(s.start.elapsed()));
        }
    }

    fn poll(&mut self) {
        if self.worker.as_ref().is_some_and(JoinHandle::is_finished) {
            self.shutdown();
        }
    }

    pub fn shutdown(&mut self) {
        self.stop();
        if let Some(worker) = self.worker.take() {
            match worker.join() {
                Ok(Ok(path)) => {
                    eprintln!("Foundry — {}", path.display());
                    self.say(format!(
                        "Saved {}",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    ));
                }
                Ok(Err(e)) => self.say(format!("Recording failed · {e}")),
                Err(_) => self.say("Recording worker failed".into()),
            }
        }
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.shutdown();
    }
}
