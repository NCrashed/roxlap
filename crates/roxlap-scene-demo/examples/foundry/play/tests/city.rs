use super::*;

#[test]
fn city_heavy_shot_severs_the_trunk_and_releases_the_crown() {
    let mut p = Playground::open(Location::City).unwrap();
    let mut c = Controls::default();
    let at = glam::IVec3::new(65, 448, crate::props::city::height(65, 448));
    let crown = at - glam::IVec3::Z * 21;
    let id = p.scene.grids().next().unwrap().0;
    let muzzle = at.as_dvec3() + DVec3::new(-12., 0.5, -3.2);
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, muzzle + DVec3::new(-12., 0., -12.)).unwrap();
    run(&mut p, &mut c, 10);
    assert!(p.scene.grid(id).unwrap().voxel_solid(crown));
    p.works.fire(&mut p.world, muzzle, DVec3::X, true).unwrap();
    run(&mut p, &mut c, 24);
    let g = p.scene.grid(id).unwrap();
    assert!(
        (1..=6).any(|i| !g.voxel_solid(at - glam::IVec3::Z * i)),
        "trunk intact"
    );
    assert!(!g.voxel_solid(crown), "crown stayed in terrain");
    assert!(p.eruption().is_none());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("felled.rxsave");
    p.save(&path).unwrap();
    let loaded = Playground::load(Location::City, &path).unwrap();
    assert!(!loaded.scene.grids().next().unwrap().1.voxel_solid(crown));
    assert!(loaded.works.bodies(Kind::DEBRIS).iter().any(|&id| {
        loaded
            .world
            .body(id)
            .is_some_and(|b| b.position.distance(crown.as_dvec3()) < 50.)
    }));
}

#[test]
fn city_shots_excite_the_surface_before_chipping_it() {
    use crate::sound::city::Effect;
    use roxlap_audio::synth::contact::Pair;
    let mut p = Playground::open(Location::City).unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 12);
    // First house facing the street. Aim at the flask, post and roof.
    for (at, dir, pair) in [
        (
            DVec3::new(-127.5, -35., 99.5),
            DVec3::NEG_Y,
            Pair::GlassStone,
        ),
        (DVec3::new(-157.5, -35., 96.), DVec3::NEG_Y, Pair::WoodStone),
        (DVec3::new(-141., -79., 42.), DVec3::Z, Pair::CeramicStone),
    ] {
        p.take_sounds();
        p.works.fire(&mut p.world, at, dir, false).unwrap();
        run(&mut p, &mut c, 24);
        let cues = p.take_sounds();
        assert!(
            cues.iter().any(|cue| cue.effect == Effect::Impact(roxlap_audio::impact::Effect::Strike(pair))),
            "{pair:?} {cues:?}"
        );
    }
}

#[test]
fn city_shots_chip_the_unmarked_hillside() {
    let mut p = Playground::open(Location::City).unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 12);
    let id = p.scene.grids().next().unwrap().0;
    for (y, heavy) in [(12, false), (-12, true)] {
        let at = glam::IVec3::new(-231, y, crate::props::city::height(-231, y));
        assert!(p.scene.grid(id).unwrap().voxel_solid(at));
        let muzzle = at.as_dvec3() + DVec3::new(0.5, 0.5, -24.);
        p.works.fire(&mut p.world, muzzle, DVec3::Z, heavy).unwrap();
        run(&mut p, &mut c, 24);
        let g = p.scene.grid(id).unwrap();
        assert!(!g.voxel_solid(at), "shot did not cut {at:?}");
        assert!(g.voxel_solid(at + glam::IVec3::Z * 9));
        assert!(p.take_sounds().iter().any(|cue| cue.effect
            == crate::sound::city::Effect::Impact(roxlap_audio::impact::Effect::Projectile)));
    }
    assert!(p.works.fragments() > 0);
}

#[test]
fn city_ball_hits_a_customer_above_intact_paving() {
    let mut p = Playground::open(Location::City).unwrap();
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, DVec3::new(-10., -39., 140.)).unwrap();
    p.yaw = -std::f64::consts::FRAC_PI_2;
    p.pitch = 0.12;
    let mut c = Controls::default();
    run(&mut p, &mut c, 10);
    p.take_sounds();
    p.fire(false).unwrap();
    run(&mut p, &mut c, 9);
    let ground = p.scene.grids().next().unwrap().1;
    assert!(ground.voxel_solid(glam::IVec3::new(-10, -68, 154)));
    assert!(
        p.take_sounds()
            .iter()
            .any(|cue| cue.effect == crate::sound::city::Effect::Cry)
    );
}

#[test]
fn city_mouse_picks_a_downed_customer_then_lifts_and_drops_them() {
    let mut p = Playground::open(Location::City).unwrap();
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, DVec3::new(-10., -39., 140.)).unwrap();
    p.yaw = -std::f64::consts::FRAC_PI_2;
    p.pitch = 0.12;
    let mut c = Controls::default();
    run(&mut p, &mut c, 10);
    p.begin_drag().unwrap();
    assert!(p.drag_point().is_none(), "walkers are not loose props");
    let cam = p.camera();
    let eye = DVec3::from_array(cam.pos);
    let dir = DVec3::from_array(cam.forward);
    let city = p.city.as_mut().unwrap();
    city.people
        .strike(&p.scene, eye + dir * 22., eye + dir * 27., &mut city.sounds);
    p.begin_drag().unwrap();
    let start = p.drag_point().expect("downed customer under the cursor");
    p.scroll(1.);
    p.pitch = -0.55;
    run(&mut p, &mut c, 1);
    assert!(p.drag_point().unwrap().distance(start) < 6.);
    run(&mut p, &mut c, 65);
    let lifted = p.drag_point().unwrap();
    assert!(lifted.z < start.z - 9., "{start} to {lifted}");
    assert!(lifted.distance(eye) < start.distance(eye));
    p.end_drag();
    assert!(p.drag_point().is_none());
    run(&mut p, &mut c, 300);
    p.begin_drag().unwrap();
    assert!(
        p.drag_point().is_none(),
        "fell out of the original sight line"
    );
}

#[test]
fn city_walker_descends_to_the_forum_without_falling_or_sliding() {
    let mut p = Playground::open(Location::City).unwrap();
    let mut c = Controls {
        forward: 1.,
        ..Default::default()
    };
    run(&mut p, &mut c, 215);
    let at = p.centre();
    assert!(
        (-55. ..-19.).contains(&at.x) && (139. ..141.).contains(&at.z),
        "{at:?}"
    );
    run(&mut p, &mut Controls::default(), 60);
    assert!(p.centre().distance(at) < 6.);
    assert_eq!(p.works.fragments(), 0);
}

#[test]
fn city_walker_can_reach_the_sand_and_climb_the_east_stands() {
    let mut p = Playground::open(Location::City).unwrap();
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, DVec3::new(88., 99., 140.)).unwrap();
    p.yaw = std::f64::consts::FRAC_PI_2;
    let mut move_on = Controls {
        forward: 1.,
        ..Default::default()
    };
    for _ in 0..340 {
        if p.centre().y >= 324. {
            break;
        }
        run(&mut p, &mut move_on, 1);
    }
    // Measure the floor with the capsule at rest between strides.
    run(&mut p, &mut Controls::default(), 20);
    let sand = p.centre();
    assert!(
        (324. ..330.).contains(&sand.y) && (107. ..109.).contains(&sand.z),
        "sand {sand:?}"
    );
    p.yaw = 0.;
    run(&mut p, &mut move_on, 161);
    let top = p.centre();
    assert!(top.x > 182. && top.z < 81., "stands {top:?}");
    assert_eq!(p.works.fragments(), 0);
}

#[test]
fn city_blast_from_the_lookout_keeps_the_far_temple_falling() {
    let mut p = Playground::open(Location::City).unwrap();
    run(&mut p, &mut Controls::default(), 2);
    assert_eq!(
        p.anchors.len(),
        1,
        "intact town must use only the player anchor"
    );
    let mut c = Controls {
        terrain: crate::play::TerrainActions {
            demolish: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let start = std::time::Instant::now();
    while p.works.fragments() == 0 {
        run(&mut p, &mut c, 1);
        assert!(start.elapsed().as_secs() < 8);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    run(&mut p, &mut c, 6);
    assert_eq!(
        p.anchors.len(),
        2,
        "only the distant temple should be active"
    );
    assert!(p.works.bodies(Kind::DEBRIS).iter().any(|&id| {
        p.world
            .body(id)
            .is_some_and(|b| b.position.x > 80. && !b.suspended)
    }));
    // A visible roof should remain drawn from the overlook when the
    // temporary anchor expires. Only Rapier may suspend the pieces.
    p.works
        .stream_debris(&mut p.debris, &mut p.world, &p.anchors[..1])
        .unwrap();
    assert_eq!(p.debris.archived(), 0);
}

#[test]
fn city_wave_survives_a_checkpoint_and_releases_editable_stone() {
    let mut p = Playground::open(Location::City).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("city.rxsave");
    p.cut(Cut::Collapse);
    let mut c = Controls::default();
    let intact = p.city.as_ref().unwrap().remaining(&p.scene);
    run(&mut p, &mut c, 95);
    assert_eq!(
        intact,
        p.city.as_ref().unwrap().remaining(&p.scene),
        "the vent is still firing"
    );
    p.save(&path).unwrap();
    let mut loaded = Playground::load(Location::City, &path).unwrap();
    let title = |p: &Playground| p.city.as_ref().unwrap().title();
    assert!(title(&loaded).contains("Eruption"));
    assert_eq!(loaded.eruption().unwrap().tick, 95);
    assert_eq!(loaded.eruption().unwrap().bombs.len(), 2);
    assert_eq!(
        loaded.city.as_ref().unwrap().people.poses(),
        p.city.as_ref().unwrap().people.poses()
    );
    assert!(
        loaded.take_sounds().is_empty(),
        "old one-shots must not replay"
    );
    loaded.cut(Cut::Collapse);
    assert_eq!(loaded.eruption().unwrap().tick, 95);
    run(&mut loaded, &mut c, 245);
    let left = loaded.city.as_ref().unwrap().remaining(&loaded.scene);
    assert!(title(&loaded).contains("0/23 swept"));
    assert!(
        intact > left + 100,
        "the first impacts should break roofs before the surge"
    );
    run(&mut loaded, &mut c, 165);
    assert!(title(&loaded).contains(" 2/23 swept"));
    let parts = loaded.works.bodies(Kind::DEBRIS);
    assert!(
        parts
            .iter()
            .any(|&id| loaded.works.count(id) > 100 && loaded.world.body(id).is_some())
    );
}

#[test]
fn a_port_resident_can_be_hit_and_grabbed_before_the_flood() {
    let mut p = Playground::open(Location::Flood).unwrap();
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, DVec3::new(-45., -18., 162.)).unwrap();
    p.yaw = -std::f64::consts::FRAC_PI_2;
    p.pitch = 0.18;
    let mut c = Controls::default();
    run(&mut p, &mut c, 10);
    p.fire(false).unwrap();
    run(&mut p, &mut c, 5);
    assert!(p.town().unwrap().people.fallen() > 0);
    p.begin_drag().unwrap();
    assert!(p.drag_point().is_some());
}

#[test]
fn the_dam_face_player_is_overtaken_by_the_wave() {
    let mut p = Playground::open(Location::Flood).unwrap();
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, DVec3::new(179., 0., 162.)).unwrap();
    let mut c = Controls::default();
    let underwater = |p: &Playground| {
        p.port
            .as_ref()
            .unwrap()
            .sheet()
            .immersion(p.camera().pos)
            .is_some()
    };
    run(&mut p, &mut c, 20);
    assert!(!underwater(&p));
    p.cut(crate::props::cascade::Cut::Collapse);
    run(&mut p, &mut c, 100);
    assert!(underwater(&p));
}

#[test]
fn a_swimmer_floats_dives_steers_and_resurfaces_in_the_lake() {
    let mut p = Playground::open(Location::Flood).unwrap();
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, DVec3::new(305., 0., 102.)).unwrap();
    p.yaw = 0.;
    let mut c = Controls::default();
    run(&mut p, &mut c, 240);
    let at_surface = p.camera().pos[2];
    assert!(
        p.swimming() && (48.0..55.).contains(&at_surface),
        "{at_surface}"
    );
    c.swim = -1.;
    c.forward = 1.;
    run(&mut p, &mut c, 90);
    assert!(
        p.centre().x > 340. && p.camera().pos[2] > 90.,
        "{:?}",
        p.centre()
    );
    c.forward = 0.;
    c.jump = true;
    c.swim = 1.;
    run(&mut p, &mut c, 130);
    assert!(p.swimming() && p.camera().pos[2] < 55.);
    assert!(p.centre().z > 55. && !c.jump);
    let y = p.centre().y;
    c.swim = 0.;
    c.right = 1.;
    for _ in 0..15 {
        while !p.tick_live(&mut c, 3).unwrap() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    assert!(
        p.centre().y > y + 24. && (p.camera().pos[2] - at_surface).abs() < 2.,
        "{:?}",
        p.centre()
    );
}

#[test]
fn the_swimmer_can_cross_the_breach_without_losing_water_at_the_wall() {
    let mut p = Playground::open(Location::Flood).unwrap();
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, DVec3::new(267., 0., 90.)).unwrap();
    p.yaw = std::f64::consts::PI;
    let mut input = Controls {
        forward: 1.,
        swim: -1.,
        ..Controls::default()
    };
    p.cut(crate::props::cascade::Cut::Collapse);
    let mut crossed = false;
    for _ in 0..110 {
        run(&mut p, &mut input, 1);
        let at = p.centre();
        if (224. ..236.).contains(&at.x) {
            assert!(p.swimming(), "dry gap in the flowing opening {at:?}");
            crossed = true;
        }
    }
    assert!(crossed && p.centre().x < 212., "{:?}", p.centre());
}

#[test]
fn the_retreating_pool_returns_the_player_to_walking() {
    let mut p = Playground::open(Location::Flood).unwrap();
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, DVec3::new(305., 0., 145.)).unwrap();
    p.port.as_mut().unwrap().lower_lake_for_test(36.);
    let mut c = Controls::default();
    run(&mut p, &mut c, 40);
    assert!(p.swimming());
    p.port.as_mut().unwrap().lower_lake_for_test(10.);
    run(&mut p, &mut c, 60);
    assert!(!p.swimming());
    let z = p.centre().z;
    assert!((z - 162.).abs() < 1.);
    c.jump = true;
    run(&mut p, &mut c, 6);
    assert!(p.centre().z < z - 3.);
}
