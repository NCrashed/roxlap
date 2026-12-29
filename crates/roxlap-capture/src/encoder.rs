//! One H.264 encode during play. The final pass copies the video packets
//! and converts only the stereo track to AAC. Keep incomplete files private.
use super::{Finish, Frame, RecordingOptions, Size, soundtrack::Track};
use crossbeam_channel::{Receiver, RecvTimeoutError};
use std::{
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime},
};

pub(super) fn resize<'a>(
    pixels: &'a [u32],
    (w, h): Size,
    (width, height): Size,
    dst: &'a mut Vec<u32>,
) -> &'a [u32] {
    if (w, h) == (width, height) {
        return pixels;
    }
    let scale = (f64::from(width) / f64::from(w)).min(f64::from(height) / f64::from(h));
    let cols = (f64::from(w) * scale).round().max(1.) as usize;
    let rows = (f64::from(h) * scale).round().max(1.) as usize;
    let (width, height) = (width as usize, height as usize);
    dst.resize(width * height, 0);
    dst.fill(0);
    let offset = (height - rows) / 2 * width + (width - cols) / 2;
    for y in 0..rows {
        let start = y * h as usize / rows * w as usize;
        let pos = offset + y * width;
        for (x, pixel) in dst[pos..pos + cols].iter_mut().enumerate() {
            *pixel = pixels[start + x * w as usize / cols];
        }
    }
    dst
}

struct Pictures {
    size: Size,
    scaled: Vec<u32>,
    bytes: Vec<u8>,
    written: u64,
}

impl Pictures {
    fn new((width, height): Size) -> Self {
        Self {
            size: (width.max(2) & !1, height.max(2) & !1),
            scaled: Vec::new(),
            bytes: Vec::new(),
            written: 0,
        }
    }

    fn hold(&mut self, stream: &mut impl Write, until: u64) -> io::Result<()> {
        if self.bytes.is_empty() {
            return Ok(());
        }
        while self.written < until {
            stream.write_all(&self.bytes)?;
            self.written += 1;
        }
        Ok(())
    }

    fn push(&mut self, stream: &mut impl Write, (slot, pending): Frame) -> io::Result<()> {
        let (pixels, w, h) = pending
            .read()
            .ok_or_else(|| io::Error::other("GPU frame readback failed"))?;
        self.hold(stream, slot)?;
        let picture = resize(&pixels, (w, h), self.size, &mut self.scaled);
        self.bytes.clear();
        // Both renderers return 0x00RRGGBB, independent of host byte order.
        self.bytes
            .extend(picture.iter().flat_map(|p| p.to_le_bytes()));
        self.hold(stream, slot + 1)
    }

    fn feed(
        &mut self,
        stream: &mut impl Write,
        rx: &Receiver<Frame>,
        end: &Finish,
        audio: &mut Track,
    ) -> io::Result<()> {
        loop {
            audio.drain()?;
            match rx.recv_timeout(Duration::from_millis(20)) {
                Ok(frame) => self.push(stream, frame)?,
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        if self.written == 0 {
            return Err(io::Error::other("No frames captured"));
        }
        self.hold(stream, *end.get().unwrap_or(&self.written))
    }
}

fn ffmpeg(dir: &Path) -> io::Result<Command> {
    let mut cmd = Command::new("ffmpeg");
    cmd.current_dir(dir)
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y"])
        .stderr(File::create(dir.join("ffmpeg.log"))?)
        .stdout(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    Ok(cmd)
}

fn check(mut child: Child, dir: &Path) -> io::Result<()> {
    drop(child.stdin.take());
    if child.wait()?.success() {
        return Ok(());
    }
    let log = fs::read_to_string(dir.join("ffmpeg.log")).unwrap_or_default();
    eprintln!("Roxlap FFmpeg — {log}");
    Err(io::Error::other(
        log.lines()
            .next()
            .unwrap_or("FFmpeg failed")
            .chars()
            .take(128)
            .collect::<String>(),
    ))
}

fn encode(
    dir: &Path,
    frames: &mut Pictures,
    rx: &Receiver<Frame>,
    end: &Finish,
    track: &mut Track,
    fps: u32,
) -> io::Result<()> {
    let (w, h) = frames.size;
    let mut child = ffmpeg(dir)?
        .args([
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr0",
            "-video_size",
            &format!("{w}x{h}"),
            "-framerate",
            &fps.to_string(),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "4",
            "video.mkv",
        ])
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| io::Error::new(e.kind(), format!("Cannot start ffmpeg · {e}")))?;
    let result = frames.feed(child.stdin.as_mut().expect("piped stdin"), rx, end, track);
    let status = check(child, dir);
    if result
        .as_ref()
        .is_err_and(|e| e.kind() == io::ErrorKind::BrokenPipe)
    {
        status?;
        return result;
    }
    result.and(status)
}

fn mux(dir: &Path, rate: Option<u32>, count: u64, fps: u32, output: &Path) -> io::Result<()> {
    let mut cmd = ffmpeg(dir)?;
    cmd.args(["-i", "video.mkv"]);
    if let Some(rate) = rate {
        cmd.args([
            "-f",
            "f32le",
            "-ar",
            &rate.to_string(),
            "-ac",
            "2",
            "-i",
            "mix.f32le",
            "-af",
            "apad",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
        ]);
    }
    let duration = count as f64 / f64::from(fps);
    let child = cmd
        .args([
            "-t",
            &duration.to_string(),
            "-c:v",
            "copy",
            // Matroska timestamps are rounded to milliseconds. Put every
            // packet back on the exact frame grid, even for short clips.
            "-video_track_timescale",
            &fps.to_string(),
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
        ])
        .arg(output)
        .stdin(Stdio::null())
        .spawn()?;
    check(child, dir)
}

pub(super) fn record(
    options: RecordingOptions,
    rx: &Receiver<Frame>,
    end: &Finish,
) -> io::Result<PathBuf> {
    let RecordingOptions {
        directory: dir,
        size,
        fps,
        prefix,
        mix,
    } = options;
    fs::create_dir_all(&dir)?;
    let dir = dir.canonicalize()?;
    let stamp = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let scratch = tempfile::Builder::new()
        .prefix(&format!("{prefix}-{stamp}-"))
        .tempdir_in(&dir)?;
    let work = scratch.path();
    let mut track = Track::new(&work.join("mix.f32le"), mix)?;
    let mut frames = Pictures::new(size);
    let result = encode(work, &mut frames, rx, end, &mut track, fps)
        .and_then(|()| track.finish())
        .and_then(|rate| publish(work, rate, frames.written, fps));
    if result.is_err() && frames.written > 0 && work.join("video.mkv").is_file() {
        eprintln!("Roxlap — keeping tracks in {}", scratch.keep().display());
    }
    result
}

fn publish(work: &Path, rate: Option<u32>, count: u64, fps: u32) -> io::Result<PathBuf> {
    let output = tempfile::NamedTempFile::new_in(work)?.into_temp_path();
    let path = work.with_extension("mp4");
    mux(work, rate, count, fps, &output)?;
    output.persist_noclobber(&path).map_err(|e| e.error)?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_render::CapturedFrame;

    #[test]
    fn frames_keep_their_time_and_colour_when_the_game_misses_a_deadline() {
        let mut pics = Pictures::new((3, 3));
        let mut bytes = vec![];
        pics.push(&mut bytes, (0, CapturedFrame::Cpu(vec![0x00ff_0000], 1, 1)))
            .unwrap();
        pics.push(&mut bytes, (3, CapturedFrame::Cpu(vec![0xff], 1, 1)))
            .unwrap();
        pics.hold(&mut bytes, 5).unwrap();
        assert_eq!(bytes[..48], [0, 0, 255, 0].repeat(12));
        assert_eq!(bytes[48..], [255, 0, 0, 0].repeat(8));
    }
}
