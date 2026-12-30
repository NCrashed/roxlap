use super::*;
use tempfile::tempdir;
const A: Pos = [-1, 0, 0];
const B: Pos = [0; 3];

#[test]
fn negative_page_round_trip_suspend_resume_and_replay() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("river.rxf");
    let mut w = FluidWorld::for_grid(23);
    for p in [A, B, [-1, 0, -1], [0, 0, -1]] {
        w.set_open(p, true);
    }
    w.add(A, Species::Water, FULL);
    w.add(B, Species::Steam, 500);
    w.add(B, Species::Smoke, 80);
    w.add([-1, 0, -1], Species::Water, 5000);
    assert!(w.add_pipe(&[A, B]));
    let total = w.inventory();
    w.tick();
    w.set_gate(A, B, false);
    w.park(A).unwrap();
    assert_eq!(w.parked_pages(), 1);
    assert_eq!(w.total_inventory(), total);
    assert_eq!(w.sample(A), None);
    assert!(!w.set_open(A, true));
    w.checkpoint(&path, 76, b"cut").unwrap();
    assert!(FluidWorld::load(&path, 23, 77).is_err());
    assert!(FluidWorld::load(&path, 24, 76).is_err());
    let (mut copy, terrain) = FluidWorld::load(&path, 23, 76).unwrap();
    assert_eq!(terrain, b"cut");
    assert_eq!(copy.tick_number(), 1);
    assert_eq!(copy.parked_pages(), 1);
    assert_eq!(copy.total_inventory(), total);
    for _ in 0..5 {
        assert_eq!(copy.tick(), w.tick());
    }
    for owner in [&mut copy, &mut w] {
        owner.unpark(A).unwrap();
        assert!(!owner.connected(A, B));
        assert!(owner.set_gate(A, B, true));
    }
    for _ in 0..60 {
        assert_eq!(w.tick(), copy.tick());
        assert_eq!(w.sample(A), copy.sample(A));
        assert_eq!(w.sample(B), copy.sample(B));
        assert_eq!(copy.inventory(), total);
    }
    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
    assert!(FluidWorld::load(&path, 23, 76).is_err());
}

#[test]
fn edits_are_revision_checked_and_never_erase_a_wet_cell() {
    let mut w = FluidWorld::for_grid(4);
    let mask = |grid, generation, version, open| {
        TerrainPage::capture(grid, [0; 3], generation, version, move |p| open && p == B).unwrap()
    };
    assert!(w.install(&mask(3, 2, 1, true)).is_err());
    assert!(w.install(&mask(4, 2, 1, true)).unwrap());
    assert!(!w.install(&mask(4, 2, 1, true)).unwrap());
    assert!(w.install(&mask(4, 1, 6, false)).is_err());
    assert!(w.install(&mask(4, 2, 0, false)).is_err());
    assert_eq!(w.add(B, Species::Steam, 76), 76);
    assert!(w.install(&mask(4, 2, 2, false)).is_err());
    assert_eq!(w.sample(B).unwrap().steam, 76);
    w.park(B).unwrap();
    assert!(w.install(&mask(4, 3, 0, false)).is_err());
    assert_eq!(w.total_inventory().steam, 76);
    assert!(w.install(&mask(4, 3, 0, true)).unwrap());
    assert_eq!(w.take(B, Species::Steam, 76), 76);
    assert!(w.install(&mask(4, 3, 1, false)).unwrap());
    assert!(w.sample(B).is_none());
}

#[cfg(feature = "scene")]
#[test]
fn edit_real_voxels_across_a_terrain_chunk_and_reload_downstream() {
    use roxlap_scene::{Grid, GridTransform, VoxColor};
    let mut grid = Grid::new(GridTransform::identity());
    let stone = Some(VoxColor(0x80aa_bbcc));
    grid.set_rect([-16, 0, 0].into(), [15, 15, 15].into(), stone);
    grid.set_rect([-4, 8, 7].into(), [-1, 8, 7].into(), None);
    grid.set_rect([1, 8, 7].into(), [4, 8, 7].into(), None);
    let mut w = FluidWorld::for_grid(8);
    let keys = BTreeSet::from([A, B]);
    w.follow_grid(&grid, 0, &keys).unwrap();
    assert_eq!(w.add([-1, 8, 7], Species::Water, FULL), FULL);
    for _ in 0..10 {
        w.tick();
    }
    assert!(w.sample([0, 8, 7]).is_none());
    assert_eq!(w.sample([1, 8, 7]).unwrap().water, 0);
    grid.set_voxel([0, 8, 7].into(), None);
    w.follow_grid(&grid, 0, &keys).unwrap();
    for _ in 0..3 {
        w.tick();
    }
    assert!(w.sample([1, 8, 7]).unwrap().water > 0);
    let absent = grid.chunks.remove(&B.into()).unwrap();
    w.follow_grid(&grid, 0, &keys).unwrap();
    assert_eq!(w.parked_pages(), 1);
    let left = w.inventory();
    for _ in 0..20 {
        w.tick();
    }
    assert_eq!(w.inventory(), left);
    grid.chunks.insert(B.into(), absent);
    w.follow_grid(&grid, 1, &keys).unwrap();
    assert_eq!(w.inventory().water, u64::from(FULL));
    w.follow_grid(&grid, 1, &BTreeSet::from([B])).unwrap();
    assert!(w.sample([-1, 8, 7]).is_none());
    assert_eq!(w.total_inventory().water, u64::from(FULL));
}

#[test]
fn failed_spill_and_corrupt_files_never_replace_the_last_save() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("river.rxf");
    let mut w = FluidWorld::default();
    w.set_open(B, true);
    w.add(B, Species::Water, FULL);
    w.checkpoint(&path, 9, b"first").unwrap();
    w.set_cache_dir(dir.path().join("missing"));
    assert!(w.park(B).is_err());
    assert_eq!(w.inventory().water, u64::from(FULL));
    w.set_cache_dir(dir.path());
    assert!(w.park(B).unwrap());
    assert!(!w.park(B).unwrap());
    let cold = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p != &path)
        .unwrap();
    std::fs::write(&cold, b"bad").unwrap();
    assert!(w.unpark(B).is_err());
    assert!(w.checkpoint(&path, 9, b"second").is_err());
    let (loaded, tag) = FluidWorld::load(&path, 0, 9).unwrap();
    assert_eq!(tag, b"first");
    assert_eq!(loaded.inventory().water, u64::from(FULL));
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[0] ^= 1;
    std::fs::write(&path, bytes).unwrap();
    assert!(FluidWorld::load(&path, 0, 9).is_err());
}

#[test]
fn page_coordinates_handles_signed_limits_and_unchanged_views() {
    let mut w = FluidWorld::default();
    let open = TerrainPage::capture(0, A, 0, 0, |p| p == A).unwrap();
    assert!(TerrainPage::capture(0, [i32::MAX; 3], 0, 0, |_| true).is_err());
    assert!(w.install(&open).unwrap());
    assert_eq!(w.add(A, Species::Water, FULL), FULL);
    let sealed = TerrainPage::capture(0, A, 0, 0, |_| false).unwrap();
    assert!(w.install(&sealed).is_err());
    assert!(!w.unpark(B).unwrap());
    assert!(w.park(A).unwrap());
    let mut clone = w.clone();
    assert!(clone.unpark(A).unwrap());
    assert_eq!(clone.take(A, Species::Water, FULL), FULL);
    assert_eq!(w.total_inventory().water, u64::from(FULL));
    assert!(w.unpark(A).unwrap());
    assert_eq!(w.sample(A).unwrap().water, FULL);
}

#[test]
fn sparse_edits_visit_every_word_and_reject_burial_in_any_order() {
    let mut w = FluidWorld::default();
    let mask = |v, selected| {
        TerrainPage::capture(0, B, 0, v, move |p| p[2] == 15 && (selected || p[0] > 7)).unwrap()
    };
    w.install(&mask(0, true)).unwrap();
    let p = [6, 14, 15];
    w.add(p, Species::Smoke, 12);
    assert!(w.install(&mask(1, false)).is_err());
    assert_eq!(w.sample(p).unwrap().smoke, 12);
    w.take(p, Species::Smoke, 12);
    assert!(w.install(&mask(1, false)).unwrap());
    assert!(w.sample(p).is_none());
    assert!(w.sample([8, 14, 15]).is_some());
}

#[cfg(feature = "scene")]
#[test]
fn polling_terrain_does_not_fault_archived_chunks() {
    use roxlap_scene::{Grid, GridTransform, VoxColor};
    let temp = tempdir().unwrap();
    let path = temp.path().join("archive");
    let mut grid = Grid::new(GridTransform::identity());
    grid.set_voxel([1, 1, 1].into(), Some(VoxColor(0x80aa_bbcc)));
    grid.compact_chunks();
    roxlap_scene::archive::write_archive(&path, &grid, |_| vec![1]).unwrap();
    let mut source = Grid::new(GridTransform::identity());
    source.mount_archive(&path, B.into()).unwrap();
    let mut world = FluidWorld::default();
    let keys = BTreeSet::from([B]);
    world.follow_grid(&source, 0, &keys).unwrap();
    assert!(world.sample(B).is_none());
    assert!(!source.archived_chunk(B.into()).unwrap().is_loaded());
    assert!(source.voxel_solid([1, 1, 1].into()));
    world.follow_grid(&source, 1, &keys).unwrap();
    world.follow_grid(&source, 1, &keys).unwrap();
    assert!(world.sample(B).is_some());
    assert!(world.sample([1, 1, 1]).is_none());
}
