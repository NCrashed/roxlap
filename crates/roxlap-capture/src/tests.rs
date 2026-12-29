use super::*;

#[test]
fn invalid_options_cannot_start_a_worker_or_leave_the_output_directory() {
    let dir = tempfile::tempdir().unwrap();
    let mut rec = Recorder::default();
    for (size, fps, prefix) in [
        ((0, 4), 30, "clip"),
        ((4, 4), 0, "clip"),
        ((4, 4), 60, "../escape"),
        ((4, 4), 30, "a\\b"),
    ] {
        let mut options = RecordingOptions::new(dir.path(), size);
        options.fps = fps;
        options.prefix = prefix.into();
        assert_eq!(
            rec.start(options).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(rec.status(), Status::Idle);
    }
    assert!(rec.finish().is_none());
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}

#[test]
fn recording_cannot_be_replaced_before_the_result_is_collected() {
    let dir = tempfile::tempdir().unwrap();
    let mut rec = Recorder::default();
    let options = || RecordingOptions::new(dir.path(), (4, 4));
    rec.start(options()).unwrap();
    assert!(rec.start(options()).is_err());
    rec.stop();
    assert_eq!(rec.status(), Status::Finishing);
    assert!(rec.start(options()).is_err());
    assert!(rec.finish().unwrap().is_err());
    assert_eq!(rec.status(), Status::Idle);
}

use crate::encoder::resize;

#[test]
fn the_clock_skips_busy_slots_and_holds_the_last_picture() {
    let mut clock = Clock::new(30);
    assert_eq!(clock.claim(Duration::ZERO), Some(0));
    assert_eq!(clock.claim(Duration::from_millis(30)), None);
    assert_eq!(clock.claim(Duration::from_millis(35)), Some(1));
    assert_eq!(clock.claim(Duration::from_millis(250)), Some(7));
    assert_eq!(clock.end(Duration::from_millis(250)), 8);
    assert_eq!(clock.end(Duration::from_secs(3)), 90);
}

#[test]
fn odd_and_changing_sizes_keep_square_pixels_and_black_bars() {
    let mut scratch = vec![];
    let a = resize(&[1, 2], (2, 1), (4, 4), &mut scratch);
    assert_eq!(a, [0, 0, 0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 0, 0, 0, 0]);
    let b = resize(&[1, 2], (1, 2), (4, 4), &mut scratch);
    assert_eq!(b, [0, 1, 1, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 2, 2, 0]);
}

#[test]
fn start_failure_returns_control_and_allows_retry() {
    let bad_dir = tempfile::NamedTempFile::new().unwrap();
    let mut rec = Recorder::default();
    for _ in 0..2 {
        rec.start(RecordingOptions::new(bad_dir.path(), (4, 4)))
            .unwrap();
        assert_eq!(rec.status(), Status::Recording { audio: false });
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(result) = rec.poll() {
                assert!(result.is_err());
                break;
            }
            assert!(
                Instant::now() < until,
                "worker did not return the path error"
            );
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(rec.status(), Status::Idle);
        assert!(rec.poll().is_none());
    }
}

#[test]
#[ignore = "requires ffmpeg with libx264 and ffprobe on PATH"]
fn stop_publishes_exactly_one_complete_clip_per_session() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("two takes");
    let mut rec = Recorder::default();
    for fps in [30, 60] {
        let mut options = RecordingOptions::new(&dir, (9, 7));
        options.fps = fps;
        options.prefix = "game".into();
        rec.start(options).unwrap();
        let session = rec.live.as_mut().unwrap();
        session
            .tx
            .send((0, CapturedFrame::Cpu(vec![0x00ff_0000], 1, 1)))
            .unwrap();
        session
            .tx
            .send((4, CapturedFrame::Cpu(vec![0xff], 1, 1)))
            .unwrap();
        session.clock.next = 7;
        session.start = Instant::now();
        rec.stop();
        assert_eq!(rec.status(), Status::Finishing);
        let path = rec.finish().unwrap().unwrap();
        assert_eq!(path.extension().unwrap(), "mp4");
        assert!(
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("game-")
        );
        let probe = std::process::Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=codec_name,width,height,avg_frame_rate,nb_frames",
                "-of",
                "csv=p=0",
            ])
            .arg(path)
            .output()
            .unwrap();
        assert!(probe.status.success());
        assert_eq!(
            String::from_utf8(probe.stdout).unwrap().trim(),
            format!("h264,8,6,{fps}/1,7")
        );
    }
    assert_eq!(std::fs::read_dir(dir).unwrap().count(), 2);
}

#[test]
fn no_capture_requests_when_idle_or_when_the_queue_is_full() {
    let mut rec = Recorder::default();
    assert_eq!(rec.reserve_frame(), None);
    let (tx, rx) = bounded(1);
    tx.send((0, CapturedFrame::Cpu(vec![1], 1, 1))).unwrap();
    rec.live = Some(Session {
        tx,
        start: Instant::now(),
        clock: Clock::new(30),
        finish: Finish::default(),
        sound: true,
        pending: None,
    });
    assert_eq!(rec.status(), Status::Recording { audio: true });
    assert_eq!(rec.reserve_frame(), None);
    rx.recv().unwrap();
    assert!(rec.reserve_frame().is_some());
    assert!(rec.reserve_frame().is_none());
}

#[cfg(feature = "audio")]
#[test]
#[ignore = "requires ffmpeg with libx264 and AAC"]
fn a_live_mix_survives_encoding_and_decoding() {
    let tmp = tempfile::tempdir().unwrap();
    let (mut tap, mut control) = roxlap_audio::capture::MixTap::new();
    let mut rec = Recorder::default();
    let mix = control.capture().unwrap();
    rec.start(RecordingOptions::new(tmp.path(), (16, 16)).with_audio(mix))
        .unwrap();
    let session = rec.live.as_mut().unwrap();
    session
        .tx
        .send((0, CapturedFrame::Cpu(vec![0x00ff_ffff], 1, 1)))
        .unwrap();
    let mut buffer = tap.buffer(48_000);
    for i in 0..24_000 {
        let signal = (i as f32 * 0.1).sin() * 0.25;
        buffer.push([signal, -signal]);
    }
    drop(buffer);
    thread::sleep(Duration::from_millis(500));
    let path = rec.finish().unwrap().unwrap();
    let decoded = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-map", "0:a:0", "-f", "f32le", "-"])
        .output()
        .unwrap();
    assert!(decoded.status.success());
    assert!(decoded.stdout.len() >= 24_000 * 8);
    assert!(
        decoded
            .stdout
            .as_chunks::<4>()
            .0
            .iter()
            .any(|b| f32::from_le_bytes(*b).abs() > 0.001)
    );
}

#[test]
fn a_clip_directory_can_be_chosen_independently_of_the_scene() {
    assert_eq!(
        video_directory(
            "Roxlap",
            ["--city".into(), "--record-dir=demo clips".into()].into_iter()
        ),
        PathBuf::from("demo clips")
    );
    assert!(video_directory("Roxlap", ["--record-dir=".into()].into_iter()).ends_with("Roxlap"));
}

#[test]
fn toggle_never_reopens_a_mix_while_stopping_or_collecting_a_worker_error() {
    let dir = tempfile::NamedTempFile::new().unwrap();
    let mut rec = Recorder::default();
    assert!(rec.toggle(|| Err(io::Error::other("busy"))).is_err());
    rec.toggle(|| Ok(RecordingOptions::new(dir.path(), (8, 8))))
        .unwrap();
    assert_eq!(rec.status(), Status::Recording { audio: false });
    for _ in 0..2 {
        rec.toggle(|| panic!("unexpected second audio reader"))
            .unwrap();
        assert_eq!(rec.status(), Status::Finishing);
    }
    assert!(rec.finish().unwrap().is_err());
    assert_eq!(rec.status(), Status::Idle);
}
