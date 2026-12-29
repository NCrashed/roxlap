use super::*;

#[test]
fn temple_checkpoint_survives_restart_and_a_second_cut() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("temple");
    let visit = |p: &mut Playground, x| {
        p.world.remove(p.walker);
        p.walker = walker(&mut p.world, DVec3::new(x, 0., 146.)).unwrap();
    };
    let mut input = Controls::default();
    let mut p = Playground::open(Location::Temple).unwrap();
    p.experiment = Experiment::Colonnade;
    p.anchors[0].radius = 32.;
    visit(&mut p, -119.);
    p.works.drop_test_stone(&mut p.world, [-93, 0, 152].into());
    court_steps(&mut p, &mut input, 450, |_, w| w.rubble_count() == 1);
    let hit = p
        .scene
        .raycast([-93., 0., 152.].into(), DVec3::Z, 20.)
        .unwrap();
    assert!(p.works.is_rubble(hit.grid));
    let ground = p.scene.grids().find(|(id, _)| *id != hit.grid).unwrap().0;
    let hole = glam::IVec3::new(-104, 4, 160);
    assert!(p.scene.grid(ground).unwrap().voxel_solid(hole));
    p.scene.grid_mut(ground).unwrap().set_voxel(hole, None);
    visit(&mut p, 25.);
    run(&mut p, &mut input, 5);
    assert_eq!(p.works.cached_stones(), 1);
    p.cut(Cut::Column);
    p.save(&path).unwrap();
    drop(p);
    let mut loaded = Playground::load(Location::Temple, &path).unwrap();
    assert!(loaded.colonnade());
    assert!(loaded.arcade.as_ref().unwrap().pending());
    assert_eq!(loaded.works.cached_stones(), 1);
    assert!(!loaded.scene.grid(ground).unwrap().voxel_solid(hole));
    visit(&mut loaded, -119.);
    run(&mut loaded, &mut input, 2);
    assert!(loaded.scene.grid(hit.grid).unwrap().voxel_solid(hit.voxel));
    loaded.pitch = (23f64).atan2(26.);
    loaded.begin_drag().unwrap();
    assert!(loaded.drag_point().is_none());
    assert_eq!(loaded.works.rubble_count(), 1);
    loaded.save(&path).unwrap();
    drop(loaded);
    let p = Playground::load(Location::Temple, &path).unwrap();
    assert_eq!(p.works.fragments(), 0);
    assert_eq!(p.works.rubble_count() + p.works.cached_stones(), 1);
    assert!(p.drag_point().is_none());
    assert!(p.scene.grid(hit.grid).unwrap().voxel_solid(hit.voxel));
    assert!(Playground::load(Location::Foundry, &path).is_err());
}

#[test]
fn workshop_checkpoint_preserves_dropped_weight_and_bell_links() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("workshop");
    let mut p = Playground::open(Location::Foundry).unwrap();
    p.world.remove(p.walker);
    p.walker = walker(
        &mut p.world,
        DVec3::new(f64::from(architecture::HAMMER_X) - 25., 0., 146.),
    )
    .unwrap();
    assert!(p.can_release());
    let mut input = Controls {
        release: true,
        ..Controls::default()
    };
    run(&mut p, &mut input, 5);
    assert!(p.works.latch.is_none());
    let bell = p.works.bodies(Kind::BELL)[0];
    let before = p.world.body(bell).unwrap().position;
    p.save(&path).unwrap();
    drop(p);
    let mut restored = Playground::load(Location::Foundry, &path).unwrap();
    assert!(restored.works.latch.is_none());
    let bell = restored.works.bodies(Kind::BELL)[0];
    assert_eq!(restored.world.body(bell).unwrap().position, before);
    assert!(
        restored
            .world
            .joint_attachments(restored.works.bell.unwrap())
            .is_some()
    );
    run(&mut restored, &mut input, 4);
    std::fs::write(&path, b"broken").unwrap();
    assert!(Playground::load(Location::Foundry, &path).is_err());
    run(&mut restored, &mut input, 1);
}

#[test]
fn walking_away_and_back_keeps_merged_stones_in_terrain() {
    let mut p = Playground::open(Location::Temple).unwrap();
    let mut input = Controls::default();
    p.anchors[0].radius = 32.;
    let visit = |p: &mut Playground, x| {
        p.world.remove(p.walker);
        p.walker = walker(&mut p.world, DVec3::new(x, 0., 146.)).unwrap();
    };
    visit(&mut p, -119.);
    p.works.drop_test_stone(&mut p.world, [-93, 0, 152].into());
    court_steps(&mut p, &mut input, 450, |_, w| w.rubble_count() == 1);
    assert_eq!(p.works.rubble_count(), 1);
    let hit = p
        .scene
        .raycast([-93., 0., 152.].into(), DVec3::Z, 20.)
        .unwrap();
    assert!(p.works.is_rubble(hit.grid));
    visit(&mut p, 25.);
    run(&mut p, &mut input, 4);
    assert_eq!(p.works.rubble_count(), 0);
    assert!(p.debris_summary().contains("1 cached stone"));
    assert_eq!(p.scene.grid(hit.grid).unwrap().chunk_count(), 0);
    visit(&mut p, -119.);
    run(&mut p, &mut input, 1);
    assert_eq!(p.works.rubble_count(), 1);
    assert!(p.scene.grid(hit.grid).unwrap().voxel_solid(hit.voxel));
    p.pitch = (23f64).atan2(26.);
    p.begin_drag().unwrap();
    assert!(p.drag_point().is_none());
    assert_eq!(p.works.fragments(), 0);
    assert_eq!(p.works.rubble_count(), 1);
}

#[test]
fn merged_rubble_stays_terrain_on_repeated_grabs_and_pushes() {
    let mut p = Playground::open(Location::Temple).unwrap();
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, DVec3::new(-119., 0., 146.)).unwrap();
    p.works.drop_test_stone(&mut p.world, [-93, 0, 152].into());
    let mut input = Controls::default();
    p.pitch = (23f64).atan2(26.);
    court_steps(&mut p, &mut input, 450, |_, w| w.rubble_count() == 1);
    assert_eq!(p.works.rubble_count(), 1);
    let cam = p.camera();
    let hit = p
        .scene
        .raycast(cam.pos.into(), cam.forward.into(), REACH)
        .unwrap();
    assert!(p.works.is_rubble(hit.grid));
    for _ in 0..3 {
        p.begin_drag().unwrap();
        assert!(p.drag_point().is_none(), "grab reconstructed a merged body");
        p.end_drag();
        for force in [1., -1.] {
            input.push = force;
            run(&mut p, &mut input, 1);
            assert_eq!(p.works.rubble_count(), 1);
            assert_eq!(p.works.fragments(), 0);
            assert!(p.scene.grid(hit.grid).unwrap().voxel_solid(hit.voxel));
        }
    }
}

#[test]
fn explicitly_liftable_rubble_can_be_grabbed_dropped_and_pushed_again() {
    let mut p = Playground::open(Location::Temple).unwrap();
    p.works.configure_rubble(["--liftable-rubble"]).unwrap();
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, DVec3::new(-119., 0., 146.)).unwrap();
    p.works.drop_test_stone(&mut p.world, [-93, 0, 152].into());
    let mut input = Controls::default();
    p.pitch = (23f64).atan2(26.);
    court_steps(&mut p, &mut input, 450, |_, w| w.rubble_count() == 1);
    assert_eq!(p.works.rubble_count(), 1);
    let cam = p.camera();
    let hit = p
        .scene
        .raycast(cam.pos.into(), cam.forward.into(), REACH)
        .unwrap();
    assert!(p.works.is_rubble(hit.grid));
    p.begin_drag().unwrap();
    assert!(p.drag_point().unwrap().distance(hit.world) < 1e-6);
    assert_eq!(p.works.rubble_count(), 0);
    p.end_drag();
    court_steps(&mut p, &mut input, 450, |_, w| w.rubble_count() == 1);
    assert_eq!(p.works.rubble_count(), 1);
    input.push = 1.;
    run(&mut p, &mut input, 1);
    assert_eq!(p.works.rubble_count(), 0);
    assert_eq!(p.works.fragments(), 1);
}
