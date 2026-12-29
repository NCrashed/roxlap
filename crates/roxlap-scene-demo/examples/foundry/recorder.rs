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
        let result = self.encoder.toggle(|| {
            let path = roxlap_capture::video_directory("Roxlap", std::env::args());
            let mut options = RecordingOptions::new(path, size);
            options.prefix = "foundry".into();
            configure(options)
        });
        if let Err(e) = result {
            self.say(format!("Cannot record · {e}"));
        } else if let Status::Recording { audio } = self.encoder.status() {
            eprintln!("Foundry — recording, audio={audio} · F10 to stop");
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
}
