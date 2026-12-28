//! Public crash and recovery checks for single-file incremental saves.
use glam::IVec3;
use roxlap_physics::checkpoint::{Journal, Reader, SaveStats, Writer};
use roxlap_scene::{GridTransform, Scene, VoxColor};
use std::{fs, io, path::Path, sync::mpsc};

fn save(j: &mut Journal, path: &Path, scene: &Scene, n: u32) -> io::Result<SaveStats> {
    let mut out = j.begin(path)?;
    out.write(&n)?;
    out.write_scene(scene, |_| true)?;
    out.write(&[7u8; 32])?;
    let (tx, rx) = mpsc::channel();
    j.submit(out, move |r| tx.send(r).unwrap())?;
    rx.recv().unwrap()
}

fn restore(path: &Path) -> io::Result<(u32, Scene)> {
    let mut r = Reader::open(path)?;
    let n = r.read::<u32>()?;
    let s = r.read_scene()?;
    assert_eq!(r.read::<[u8; 32]>()?, [7u8; 32]);
    r.finish()?;
    Ok((n, s))
}

fn world() -> Scene {
    let mut s = Scene::new();
    let id = s.add_grid(GridTransform::identity());
    let g = s.grid_mut(id).unwrap();
    for x in [-1, 0, 200] {
        g.set_voxel(IVec3::X * x, Some(VoxColor::rgb(40, 70, 100)));
    }
    s
}

#[test]
fn unchanged_chunks_skip_capture_and_new_sessions_compare_real_bytes() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("save");
    let mut s = world();
    let id = s.grids().next().unwrap().0;
    let mut j = Journal::default();
    let initial = save(&mut j, &path, &s, 1).unwrap();
    assert_eq!(initial.captured_chunks, 3);
    let unchanged = save(&mut j, &path, &s, 1).unwrap();
    assert_eq!(unchanged.captured_chunks, 0);
    assert_eq!(unchanged.written, 0);
    assert_eq!(unchanged.reused, initial.written);
    s.grid_mut(id)
        .unwrap()
        .set_voxel(IVec3::Y, Some(VoxColor::rgb(90, 10, 10)));
    let update = save(&mut j, &path, &s, 2).unwrap();
    assert_eq!(update.captured_chunks, 1);
    assert_eq!(update.written, 3); // host counter, version table, VXL
    let (n, saved) = restore(&path).unwrap();
    assert_eq!(n, 2);
    assert_eq!(saved.save_snapshot(), s.save_snapshot());
    let same = save(&mut Journal::default(), &path, &saved, 2).unwrap();
    assert_eq!(same.written, 0);
    let mut replacement = world();
    replacement
        .grid_mut(id)
        .unwrap()
        .set_voxel(IVec3::Z, Some(VoxColor::rgb(99, 55, 0)));
    save(&mut j, &path, &replacement, 3).unwrap();
    let (_, loaded) = restore(&path).unwrap();
    assert!(loaded.grid(id).unwrap().voxel_solid(IVec3::Z));
    assert!(!loaded.grid(id).unwrap().voxel_solid(IVec3::Y));
    assert_eq!(fs::read_dir(tmp.path()).unwrap().count(), 1);
}

#[test]
fn interrupted_append_restores_prior_generation_and_drop_waits_for_publication() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("save");
    let s = world();
    let mut j = Journal::default();
    save(&mut j, &path, &s, 1).unwrap();
    let len = path.metadata().unwrap().len();
    let mut out = j.begin(&path).unwrap();
    out.write(&2_u32).unwrap();
    out.write_scene(&s, |_| true).unwrap();
    out.write(&[7u8; 32]).unwrap();
    j.submit(out, |r| {
        r.unwrap();
    })
    .unwrap();
    drop(j);
    assert_eq!(restore(&path).unwrap().0, 2);
    let file = fs::OpenOptions::new().write(true).open(&path).unwrap();
    file.set_len(len + 1).unwrap();
    drop(file);
    assert_eq!(restore(&path).unwrap().0, 1);
    save(&mut Journal::default(), &path, &s, 3).unwrap();
    assert_eq!(restore(&path).unwrap().0, 3);
}

#[test]
fn aborted_upgrade_keeps_legacy_data_and_partial_reads_are_rejected() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("save");
    let mut out = Writer::create(&path).unwrap();
    out.write(&42u32).unwrap();
    out.commit().unwrap();
    let mut j = Journal::default();
    drop(j.begin(&path).unwrap());
    assert_eq!(Reader::open(&path).unwrap().read::<u32>().unwrap(), 42);
    save(&mut j, &path, &world(), 5).unwrap();
    let mut input = Reader::open(&path).unwrap();
    assert_eq!(input.read::<u32>().unwrap(), 5);
    assert!(input.finish().is_err());
    let mut bytes = fs::read(&path).unwrap();
    let marker = bytes.windows(32).position(|s| s == [7; 32]).unwrap();
    bytes[marker] ^= 1;
    fs::write(&path, bytes).unwrap();
    assert!(restore(&path).is_err());
}

#[test]
fn compaction_copies_live_pages_and_does_not_pin_archived_terrain() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("slot");
    let archive = tmp.path().join("terrain");
    let mut origin = world();
    let id = origin.grids().next().unwrap().0;
    origin.grid_mut(id).unwrap().compact_chunks();
    roxlap_scene::archive::write_archive(&archive, origin.grid(id).unwrap(), |_| vec![1]).unwrap();
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    scene
        .grid_mut(grid)
        .unwrap()
        .mount_archive(&archive, IVec3::ZERO)
        .unwrap();
    let mut j = Journal::default();
    let mut out = j.begin(&path).unwrap();
    out.write(&vec![4u8; 2 << 20]).unwrap();
    out.commit().unwrap();
    save(&mut j, &path, &scene, 1).unwrap();
    let before = path.metadata().unwrap().len();
    let compact = save(&mut j, &path, &scene, 2).unwrap();
    assert!(compact.compacted);
    assert_eq!(compact.captured_chunks, 0);
    assert!(path.metadata().unwrap().len() < before / 2);
    assert_eq!(scene.grid(grid).unwrap().archive_resident(), 0);
    let restored = restore(&path).unwrap().1;
    assert!(restored.grid(grid).unwrap().voxel_solid(IVec3::X * 200));
}

#[test]
fn a_replaced_slot_never_inherits_cached_offsets_from_another_generation() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("slot");
    let s = world();
    let mut j = Journal::default();
    save(&mut j, &path, &s, 1).unwrap();
    save(&mut Journal::default(), &path, &s, 2).unwrap();
    assert!(save(&mut j, &path, &s, 3).is_err());
    assert_eq!(restore(&path).unwrap().0, 2);
    save(&mut j, &path, &s, 4).unwrap();
    assert_eq!(restore(&path).unwrap().0, 4);
}

#[test]
fn both_formats_exclude_derived_grids_and_capture_pre_edit_geometry() {
    let tmp = tempfile::tempdir().unwrap();
    let mut s = world();
    let id = s.grids().next().unwrap().0;
    s.add_grid(GridTransform::identity());
    for name in ["legacy", "incremental"] {
        let path = tmp.path().join(name);
        let mut j = Journal::default();
        let mut out = if name == "legacy" {
            Writer::create(&path).unwrap()
        } else {
            j.begin(&path).unwrap()
        };
        s.grid_mut(id)
            .unwrap()
            .set_voxel(IVec3::Y, Some(VoxColor::rgb(40, 70, 100)));
        out.write_scene(&s, |grid| grid == id).unwrap();
        s.grid_mut(id).unwrap().set_voxel(IVec3::Y, None);
        out.commit().unwrap();
        let mut r = Reader::open(&path).unwrap();
        let restored = r.read_scene().unwrap();
        assert_eq!(restored.grids().count(), 1);
        assert!(restored.grid(id).unwrap().voxel_solid(IVec3::Y));
        r.finish().unwrap();
    }
}
