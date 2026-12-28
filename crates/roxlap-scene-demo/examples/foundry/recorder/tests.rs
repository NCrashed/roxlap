use super::*;

#[test]
fn the_clock_skips_busy_slots_and_holds_the_last_picture() {
    let mut clock = Clock::default();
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
        rec.start(bad_dir.path().to_owned(), (4, 4), None, Instant::now())
            .unwrap();
        assert!(rec.status().unwrap().contains("No audio"));
        rec.shutdown();
        assert!(rec.status().unwrap().contains("Recording failed"));
    }
}

#[test]
#[ignore = "requires ffmpeg with libx264 and ffprobe on PATH"]
fn stop_publishes_exactly_one_complete_clip_per_session() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("two takes");
    let mut rec = Recorder::default();
    for _ in 0..2 {
        rec.start(dir.clone(), (9, 7), None, Instant::now())
            .unwrap();
        let session = rec.live.as_mut().unwrap();
        session
            .tx
            .send((0, CapturedFrame::Cpu(vec![0x00ff_0000], 1, 1)))
            .unwrap();
        session
            .tx
            .send((4, CapturedFrame::Cpu(vec![0xff], 1, 1)))
            .unwrap();
        session.clock = Clock(7);
        session.start = Instant::now();
        rec.toggle((9, 7), || panic!("stopping must not request another mix"));
        assert_eq!(rec.status(), Some("Finishing MP4…"));
        rec.shutdown();
        assert!(rec.status().unwrap().starts_with("Saved "));
    }
    let files = std::fs::read_dir(dir)
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(files.len(), 2);
    for clip in files {
        let path = clip.path();
        assert_eq!(path.extension().unwrap(), "mp4");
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
            "h264,8,6,30/1,7"
        );
    }
}

#[test]
fn no_capture_requests_when_idle_or_when_the_queue_is_full() {
    let mut rec = Recorder::default();
    assert_eq!(rec.next_slot(), None);
    rec.toggle((8, 8), || Err(io::Error::other("Audio not ready")));
    assert!(rec.status().unwrap().contains("Audio not ready"));
    assert_eq!(rec.next_slot(), None);
    let (tx, rx) = bounded(1);
    tx.send((0, CapturedFrame::Cpu(vec![1], 1, 1))).unwrap();
    rec.live = Some(Session {
        tx,
        start: Instant::now(),
        clock: Clock::default(),
        finish: Finish::default(),
        sound: true,
    });
    assert!(rec.status().unwrap().contains("REC"));
    assert_eq!(rec.next_slot(), None);
    rx.recv().unwrap();
    assert!(rec.next_slot().is_some());
}

#[test]
fn a_clip_directory_can_be_chosen_independently_of_the_scene() {
    assert_eq!(
        directory(["--city".into(), "--record-dir=demo clips".into()].into_iter()),
        PathBuf::from("demo clips")
    );
    assert!(directory(["--record-dir=".into()].into_iter()).ends_with("Roxlap"));
}

#[cfg(feature = "foundry-audio")]
#[test]
#[ignore = "requires a running audio device and ffmpeg with libx264 and AAC"]
fn a_live_mix_survives_encoding_and_decoding() {
    use roxlap_audio::{AudioOut, KiraAudio, synth};

    let tmp = tempfile::tempdir().unwrap();
    let mut audio = KiraAudio::new().unwrap();
    let bell = audio.register(&synth::bell(48_000));
    let mut rec = Recorder::default();
    let mix = audio.capture_mix().unwrap();
    rec.start(tmp.path().to_owned(), (16, 16), Some(mix), Instant::now())
        .unwrap();
    let session = rec.live.as_mut().unwrap();
    session
        .tx
        .send((0, CapturedFrame::Cpu(vec![0x00ff_ffff], 1, 1)))
        .unwrap();
    audio.play(bell, glam::DVec3::X, None).unwrap();
    thread::sleep(Duration::from_millis(500));
    rec.shutdown();
    assert!(rec.status().unwrap().starts_with("Saved "));
    let path = tmp
        .path()
        .read_dir()
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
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
