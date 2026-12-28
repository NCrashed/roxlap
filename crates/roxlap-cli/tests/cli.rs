//! Runs the real binary: arguments, exit codes, output and written files.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::Arc;

use glam::{DVec3, IVec3};
use roxlap_formats::character::{self, Character};
use roxlap_formats::kfa::{self, Kfa, Seq};
use roxlap_formats::kv6::{self, Kv6};
use roxlap_formats::voxel_clip::{LoopMode, VoxelClip};
use roxlap_formats::vxl::{self, Vxl};
use roxlap_scene::{ChunkGenerator, GridTransform, Scene, VoxColor};

const RED: VoxColor = VoxColor(0x80_ff_00_00);

/// An empty directory of its own for each test.
fn dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Run the tool in `dir` with space-separated arguments.
fn cli(dir: &Path, args: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_roxlap-cli"))
        .current_dir(dir)
        .args(args.split_whitespace())
        .output()
        .unwrap()
}

#[track_caller]
fn ok(output: &Output) -> String {
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    String::from_utf8(output.stdout.clone()).unwrap()
}

/// The first line of the error, after checking the exit code.
#[track_caller]
fn fails(output: &Output, code: i32) -> String {
    assert_eq!(output.status.code(), Some(code), "{output:?}");
    let stderr = String::from_utf8(output.stderr.clone()).unwrap();
    assert_eq!(stderr.contains("Usage:"), code == 2, "{stderr}");
    stderr.lines().next().unwrap().to_string()
}

fn write_png(path: &Path, rgba: [u8; 4]) {
    let file = std::fs::File::create(path).unwrap();
    let mut encoder = png::Encoder::new(file, 2, 2);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&rgba.repeat(4)).unwrap();
}

fn write_kv6(path: &Path, size: [u32; 3]) {
    let model = Kv6::from_fn(size[0], size[1], size[2], |_, _, _| Some(RED));
    std::fs::write(path, kv6::serialize(&model)).unwrap();
}

#[derive(Debug)]
struct Floor;

impl ChunkGenerator for Floor {
    fn generate(&self, _: IVec3) -> Vxl {
        Vxl::from_dense(128, |_, _, z| (z > 200).then_some(RED))
    }
}

/// Three generated chunks, one of them edited twice.
fn write_scene(path: &Path) {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::ZERO));
    let grid = scene.grid_mut(id).unwrap();
    grid.set_generator(Some(Arc::new(Floor)));
    for x in 0..3 {
        grid.ensure_chunk_generated(IVec3::new(x, 0, 0));
    }
    grid.set_voxel(IVec3::new(130, 4, 100), Some(RED));
    grid.set_voxel(IVec3::new(130, 5, 100), Some(RED));
    std::fs::write(path, scene.save_snapshot()).unwrap();
}

#[test]
fn chunks_lists_unedited_chunks_and_extract_reads_them() {
    let d = dir("chunks");
    write_scene(&d.join("s.rxss"));
    assert_eq!(
        ok(&cli(&d, "info s.rxss")),
        "scene snapshot: 1 grid(s)\n  \
         grid #0: name \"-\", 3 chunk(s) (1 edited), origin (0.0, 0.0, 0.0)\n"
    );
    assert_eq!(
        ok(&cli(&d, "chunks s.rxss 0")),
        "grid 0 (-): 3 chunk(s)\n  \
         (0, 0, 0) pristine\n  (1, 0, 0) edited v2\n  (2, 0, 0) pristine\n"
    );
    ok(&cli(&d, "extract s.rxss 0 1,0,0 c.vxl"));
    let chunk = vxl::parse(&std::fs::read(d.join("c.vxl")).unwrap()).unwrap();
    assert_eq!(chunk.voxel_color(2, 4, 100), Some(RED));

    assert_eq!(
        fails(&cli(&d, "chunks s.rxss 7"), 1),
        "roxlap-cli: no grid 7 in the snapshot (grids: 0)"
    );
    for args in [
        "chunks s.rxss x",
        "extract s.rxss 0 1,0 c.vxl",
        "extract s.rxss 0 1,0,0,0 c.vxl",
    ] {
        fails(&cli(&d, args), 2);
    }
}

#[test]
fn a_forgotten_output_name_keeps_the_last_frame() {
    let d = dir("overwrite");
    let names = ["f0.png", "f1.png", "f2.PNG"];
    for (name, green) in names.into_iter().zip([0, 60, 120]) {
        write_png(&d.join(name), [255, green, 0, 255]);
    }
    let before = names.map(|name| std::fs::read(d.join(name)).unwrap());
    for args in ["png2rvc f0.png f1.png f2.PNG", "png2rvc f0.png f1.png"] {
        let error = fails(&cli(&d, args), 2);
        assert!(error.contains("roxlap-cli: the output "), "{error}");
    }
    assert_eq!(
        names.map(|name| std::fs::read(d.join(name)).unwrap()),
        before
    );

    write_kv6(&d.join("a.kv6"), [2, 2, 2]);
    fails(&cli(&d, "kv62vox a.kv6 a.kv6"), 2);
    fails(&cli(&d, "vox2kv6 a.vox b.vox"), 2);
    fails(&cli(&d, "vox2rvc a.vox b.vox"), 2);
    fails(&cli(&d, "gif2rvc a.gif b.gif"), 2);
}

#[test]
fn an_input_is_never_the_output() {
    let d = dir("same-file");
    let names = ["a.png", "b.png", "c.apng", "frame", "d.aPNG"];
    for name in names {
        write_png(&d.join(name), [255, 0, 0, 255]);
    }
    write_scene(&d.join("s"));
    let read = || names.map(|name| std::fs::read(d.join(name)).unwrap());
    let (before, scene) = (read(), std::fs::read(d.join("s")).unwrap());
    std::fs::hard_link(d.join("a.png"), d.join("linked.rvc")).unwrap();
    for args in [
        "png2rvc a.png b.png c.apng",
        "png2rvc a.png c.apng",
        "png2rvc c.apng d.aPNG",
        "png2rvc frame frame",
        "png2rvc a.png linked.rvc",
        "png2rvc frame ./frame",
        "png2rvc a.png frame frame",
        "png2rvc frame frame 2",
        "extract s 0 1,0,0 s",
    ] {
        fails(&cli(&d, args), 2);
    }
    assert_eq!(read(), before);
    assert_eq!(std::fs::read(d.join("s")).unwrap(), scene);
    // Another file without an extension is fine.
    ok(&cli(&d, "png2rvc frame clip"));
}

#[test]
fn png2rvc_tells_thickness_from_frames() {
    let d = dir("png2rvc");
    write_png(&d.join("f0.png"), [255, 0, 0, 255]);
    write_png(&d.join("f1.png"), [0, 255, 0, 255]);
    ok(&cli(&d, "png2rvc f0.png thick.rvc 3"));
    assert_eq!(
        ok(&cli(&d, "info thick.rvc")),
        "rvc voxel clip: 2x3x2, 1 frame(s), 100 ms total, Loop\n"
    );
    // A number is a thickness whatever the output is called.
    ok(&cli(&d, "png2rvc f0.png clip 2"));
    assert!(ok(&cli(&d, "info clip")).contains("2x2x2"));
    ok(&cli(&d, "png2rvc f0.png f1.png seq.rvc"));
    assert_eq!(
        ok(&cli(&d, "info seq.rvc")),
        "rvc voxel clip: 2x1x2, 2 frame(s), 200 ms total, Loop\n"
    );
    for bad in ["0", "-1", "2x"] {
        assert_eq!(
            fails(&cli(&d, &format!("png2rvc f0.png thick.rvc {bad}")), 2),
            format!("roxlap-cli: thickness must be a positive integer, got {bad:?}")
        );
    }
}

#[test]
fn models_too_long_for_vox_are_refused() {
    let d = dir("vox-size");
    write_kv6(&d.join("fits.kv6"), [256, 1, 1]);
    ok(&cli(&d, "kv62vox fits.kv6 fits.vox"));
    assert_eq!(
        ok(&cli(&d, "info fits.vox")),
        "MagicaVoxel .vox: 1 model(s)\n  model 0: 256x1x1, 256 voxels\n"
    );
    write_kv6(&d.join("long.kv6"), [1, 257, 1]);
    let error = fails(&cli(&d, "kv62vox long.kv6 long.vox"), 1);
    assert!(error.contains("long.kv6: a 1x257x1 model"), "{error}");
    assert!(!d.join("long.vox").exists());
}

#[test]
fn info_totals_long_clips_and_knows_vxl_by_content() {
    let d = dir("info");
    let frame = Kv6::from_fn(1, 1, 1, |_, _, _| Some(RED));
    let frames = [frame.clone(), frame];
    for (name, durations, default_ms) in [
        ("same.rvc", &[][..], 3_000_000_000),
        ("each.rvc", &[2_000_000_000, 4_000_000_000], 1),
    ] {
        let clip =
            VoxelClip::from_kv6_frames_auto(&frames, 1.0, LoopMode::Loop, durations, default_ms, 0);
        std::fs::write(d.join(name), clip.unwrap().serialize()).unwrap();
        let info = ok(&cli(&d, &format!("info {name}")));
        assert!(info.contains("6000000000 ms total"), "{info}");
    }
    let world = vxl::serialize(&Floor.generate(IVec3::ZERO));
    std::fs::write(d.join("world.dat"), world).unwrap();
    assert!(ok(&cli(&d, "info world.dat")).starts_with("vxl world: 128x128 columns"));
}

#[test]
fn vox2rvc_frame_time() {
    let d = dir("vox2rvc");
    write_kv6(&d.join("a.kv6"), [2, 2, 2]);
    ok(&cli(&d, "kv62vox a.kv6 a.vox"));
    for (args, ms) in [("", 80), (" 120", 120)] {
        ok(&cli(&d, &format!("vox2rvc a.vox a.rvc{args}")));
        let info = ok(&cli(&d, "info a.rvc"));
        assert!(
            info.contains(&format!("1 frame(s), {ms} ms total")),
            "{info}"
        );
    }
}

#[test]
fn info_summarises_models_and_rigs() {
    let d = dir("summaries");
    write_kv6(&d.join("m.kv6"), [2, 4, 6]);
    let rig = Kfa {
        kv6_name: b"m.kv6".to_vec(),
        hinges: vec![],
        frmval: vec![],
        seq: vec![Seq { tim: 0, frm: 0 }; 3],
    };
    std::fs::write(d.join("rig.kfa"), kfa::serialize(&rig)).unwrap();
    let mesh = Kv6::from_fn(1, 1, 1, |_, _, _| Some(RED));
    let actor = Character {
        name: "imp".to_string(),
        root: [0.0; 3],
        meshes: vec![mesh.clone(), mesh],
        bones: vec![],
        clips: vec![],
        voxel_clips: vec![],
        extra_chunks: vec![],
    };
    std::fs::write(d.join("imp.rkc"), character::serialize(&actor)).unwrap();
    for (file, summary) in [
        (
            "m.kv6",
            "kv6 sprite model: 2x4x6, 48 voxels, pivot (1, 2, 3)",
        ),
        (
            "rig.kfa",
            "kfa animation rig: for \"m.kv6\", 0 hinge(s), 0 frame(s), 3 sequence step(s)",
        ),
        (
            "imp.rkc",
            "rkc character \"imp\": 2 mesh(es), 0 bone(s), 0 clip(s), 0 voxel clip(s)",
        ),
    ] {
        assert_eq!(
            ok(&cli(&d, &format!("info {file}"))),
            format!("{summary}\n")
        );
    }
}

#[test]
fn bad_arguments_name_the_problem() {
    let d = dir("arguments");
    assert_eq!(fails(&cli(&d, ""), 2), "roxlap-cli: expected a subcommand");
    assert_eq!(
        fails(&cli(&d, "frobnicate x"), 2),
        "roxlap-cli: unknown subcommand \"frobnicate\""
    );
    for args in [
        "info",
        "vox2kv6 a.vox",
        "vox2rvc a.vox b.rvc 1 2",
        "gif2rvc a.gif",
        "png2rvc a.png",
        "chunks s",
        "extract s 0 0,0,0",
    ] {
        let command = args.split_once(' ').map_or(args, |(command, _)| command);
        assert_eq!(
            fails(&cli(&d, args), 2),
            format!("roxlap-cli: wrong number of arguments for {command}")
        );
    }
    assert_eq!(
        fails(&cli(&d, "vox2rvc a.vox b.rvc 0"), 2),
        "roxlap-cli: frame_ms must be a positive integer, got \"0\""
    );
    std::fs::write(d.join("broken.kv6"), b"Kvxl").unwrap();
    let error = fails(&cli(&d, "kv62vox broken.kv6 out.vox"), 1);
    assert!(error.starts_with("roxlap-cli: broken.kv6: "), "{error}");
    assert!(ok(&cli(&d, "--help")).starts_with("Usage:"));
}

#[cfg(unix)]
#[test]
fn file_names_need_not_be_utf8() {
    use std::os::unix::ffi::OsStrExt;
    let d = dir("utf8");
    let output = Command::new(env!("CARGO_BIN_EXE_roxlap-cli"))
        .current_dir(&d)
        .arg("info")
        .arg(std::ffi::OsStr::from_bytes(b"missing\xff.kv6"))
        .output()
        .unwrap();
    assert!(fails(&output, 1).starts_with("roxlap-cli: reading missing"));
}

/// `roxlap-cli info x | head -0`.
#[test]
fn a_closed_pipe_is_not_an_error() {
    let d = dir("pipe");
    write_kv6(&d.join("a.kv6"), [1, 1, 1]);
    let (reader, writer) = std::io::pipe().unwrap();
    drop(reader);
    let output = Command::new(env!("CARGO_BIN_EXE_roxlap-cli"))
        .current_dir(&d)
        .args(["info", "a.kv6"])
        .stdout(Stdio::from(writer))
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
}
