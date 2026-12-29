//! F10, the clip directory and short HUD notifications belong to Foundry.
use roxlap_capture::{Recorder as Encoder, RecordingOptions, Status};
use roxlap_render::SceneRenderer;
use std::{
    io,
    path::PathBuf,
    time::{Duration, Instant},
};

#[derive(Default)]
pub(super) struct Recorder {
    encoder: Encoder,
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

impl super::Screen {
    pub(super) fn toggle_recording(&mut self) {
        let size = self.window.inner_size();
        self.recorder.toggle((size.width, size.height), |options| {
            #[cfg(feature = "foundry-audio")]
            if let Some(playback) = &mut self.playback {
                return playback
                    .capture_mix()
                    .map(|mix| options.with_audio(mix))
                    .ok_or_else(|| io::Error::other("Audio not ready · retry F10"));
            }
            Ok(options)
        });
    }
}

impl Recorder {
    fn say(&mut self, text: String) {
        eprintln!("Foundry — {text}");
        self.message = Some((Instant::now(), text));
    }

    pub fn status(&self) -> Option<&str> {
        match self.encoder.status() {
            Status::Recording { audio: true } => Some("● REC   ·   F10 Stop"),
            Status::Recording { audio: false } => Some("● REC   ·   No audio   ·   F10 Stop"),
            Status::Finishing => Some("Finishing MP4…"),
            Status::Idle => self
                .message
                .as_ref()
                .filter(|(at, _)| at.elapsed() < Duration::from_secs(6))
                .map(|(_, text)| text.as_str()),
        }
    }

    pub fn toggle(
        &mut self,
        size: (u32, u32),
        configure: impl FnOnce(RecordingOptions) -> io::Result<RecordingOptions>,
    ) {
        // Interpret F10 against the state shown in the last frame. A worker
        // error between draws must not turn a stop into a second start.
        match self.encoder.status() {
            Status::Recording { .. } => self.encoder.stop(),
            Status::Finishing => {}
            Status::Idle => {
                let mut options = RecordingOptions::new(directory(std::env::args()), size);
                options.prefix = "foundry".into();
                let fps = options.fps;
                if let Err(e) = configure(options).and_then(|o| self.encoder.start(o)) {
                    self.say(format!("Cannot record · {e}"));
                } else if let Status::Recording { audio } = self.encoder.status() {
                    eprintln!("Foundry — recording at {fps} fps, audio={audio} · F10 to stop");
                }
            }
        }
    }

    pub fn request_frame(&mut self, renderer: &mut SceneRenderer) {
        self.poll();
        self.encoder.request_frame(renderer);
    }

    pub fn submit_frame(&mut self, renderer: &mut SceneRenderer) {
        self.encoder.submit_frame(renderer);
    }

    fn poll(&mut self) {
        if let Some(result) = self.encoder.poll() {
            self.report(result);
        }
    }

    pub fn shutdown(&mut self) {
        if let Some(result) = self.encoder.finish() {
            self.report(result);
        }
    }

    fn report(&mut self, result: io::Result<PathBuf>) {
        match result {
            Ok(path) => {
                eprintln!("Foundry — {}", path.display());
                self.say(format!(
                    "Saved {}",
                    path.file_name().unwrap_or_default().to_string_lossy()
                ));
            }
            Err(e) => self.say(format!("Recording failed · {e}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unavailable_mix_reports_an_error_without_recording() {
        let mut rec = Recorder::default();
        rec.toggle((8, 8), |_| Err(io::Error::other("Audio not ready")));
        assert!(rec.status().unwrap().contains("Audio not ready"));
        assert_eq!(rec.encoder.status(), Status::Idle);
    }

    #[test]
    fn stopping_never_opens_a_second_audio_tap() {
        let dir = tempfile::NamedTempFile::new().unwrap();
        let mut rec = Recorder::default();
        rec.toggle((8, 8), |mut options| {
            assert_eq!(options.prefix, "foundry");
            options.directory = dir.path().to_owned();
            Ok(options)
        });
        assert!(rec.status().unwrap().contains("No audio"));
        rec.toggle((8, 8), |_| panic!("unexpected second tap"));
        assert_eq!(rec.status(), Some("Finishing MP4…"));
        rec.shutdown();
        assert!(rec.status().unwrap().contains("Recording failed"));
    }

    #[test]
    fn a_clip_directory_can_be_chosen_independently_of_the_scene() {
        assert_eq!(
            directory(["--city".into(), "--record-dir=demo clips".into()].into_iter()),
            PathBuf::from("demo clips")
        );
        assert!(directory(["--record-dir=".into()].into_iter()).ends_with("Roxlap"));
    }
}
