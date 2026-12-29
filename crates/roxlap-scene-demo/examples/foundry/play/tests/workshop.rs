use super::*;

#[test]
fn walk_across_loaded_planks_push_gate_and_find_balance_beam() {
    let mut p = Playground::new().unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 180);
    let ground = |p: &Playground| {
        p.world
            .ray(DVec3::new(4., 0., 110.), DVec3::Z, 70., Some(p.walker))
            .unwrap()
    };
    let rest = ground(&p);
    assert_eq!(p.works.kind(rest.body.unwrap()), Some(Kind::DECK));
    c.forward = 1.;
    run(&mut p, &mut c, 155);
    let loaded = ground(&p);
    assert!(p.centre().x.abs() < 9. && p.centre().z < 163.);
    assert!(loaded.point.z > rest.point.z + 0.12);
    run(&mut p, &mut c, 80);
    assert!(p.centre().x > 65., "{:?}", p.centre());
    assert_eq!(p.aimed(), Some(Kind::GATE));
    c.push = 1.;
    let door = p.target().unwrap().0;
    run(&mut p, &mut c, 54);
    assert!(p.world.body(door).unwrap().rotation.to_scaled_axis().z < -1.);
    assert!(p.centre().x > 107., "{:?}", p.centre());
    p.yaw = 0.0;
    p.pitch = 0.30;
    assert_eq!(p.aimed(), Some(Kind::BALANCE));
    let beam = p.target().unwrap().0;
    c.forward = 0.;
    assert!(p.can_release());
    let cargo = p
        .world
        .ray(
            DVec3::new(f64::from(architecture::HAMMER_X), -20., 95.),
            DVec3::Z,
            60.,
            None,
        )
        .unwrap()
        .body
        .unwrap();
    assert_eq!(p.works.kind(cargo), Some(Kind::CARGO));
    let initial = p.world.body(cargo).unwrap().position.z;
    let mut peak = initial;
    let mut angle = 0_f64;
    c.release = true;
    for _ in 0..100 {
        run(&mut p, &mut c, 1);
        peak = peak.min(p.world.body(cargo).unwrap().position.z);
        angle = angle.max(p.world.body(beam).unwrap().rotation.to_scaled_axis().x);
    }
    assert!(!p.can_release());
    assert!(angle > 0.15, "{angle}");
    assert!(initial - peak > 12., "launch {}", initial - peak);
}
#[test]
fn bell_and_cargo_are_reachable_and_movable_from_spawn() {
    let mut p = Playground::new().unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 90);
    for (yaw, kind) in [(-0.61, Kind::BELL), (0.51, Kind::CARGO)] {
        p.yaw = yaw;
        assert_eq!(p.aimed(), Some(kind));
        let (id, _) = p.target().unwrap();
        let start = p.world.body(id).unwrap().position;
        c.push = if kind == Kind::BELL { -1. } else { 1. };
        run(&mut p, &mut c, 18);
        let dx = p.world.body(id).unwrap().position.x - start.x;
        if kind == Kind::BELL {
            assert!(dx < -2.);
        } else {
            assert!(dx > 2.);
        }
    }
}

#[test]
fn jump_then_walk_off_the_ledge_and_respawn() {
    let mut p = Playground::new().unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 10);
    c.jump = true;
    run(&mut p, &mut c, 20);
    assert!(p.centre().z < START.z - 10.);
    run(&mut p, &mut c, 60);
    assert!((p.centre().z - START.z).abs() < 0.1);
    c.forward = -1.;
    let first = p.walker;
    for _ in 0..110 {
        run(&mut p, &mut c, 1);
        if p.walker != first {
            break;
        }
    }
    assert!(p.world.body(first).is_none());
    assert_eq!(p.centre(), START);
}
#[test]
fn bridge_settles_and_bends_gradually_under_a_walker() {
    let mut p = Playground::new().unwrap();
    let mut c = Controls::default();
    let deck = p.works.bodies(Kind::DECK);
    assert_eq!(deck.len(), 12);
    let settled = |p: &Playground| deck.iter().all(|&id| p.world.body(id).unwrap().sleeping);
    run(&mut p, &mut c, 240);
    assert!(settled(&p));
    for (ticks, forward) in [(155, 1.), (120, 0.), (75, 1.)] {
        c.forward = forward;
        for _ in 0..ticks {
            run(&mut p, &mut c, 1);
            for pair in deck.windows(2) {
                let rotation = |i| p.world.body(pair[i]).unwrap().rotation;
                let bend = rotation(0).angle_between(rotation(1)).abs().to_degrees();
                assert!(bend < 10., "bend {bend}°");
            }
        }
    }
    assert!(p.centre().x > 65.);
    c.forward = 0.;
    run(&mut p, &mut c, 240);
    assert!(settled(&p));
}

#[test]
fn pulling_a_plank_lifts_it_and_the_deck_settles_again() {
    let mut p = Playground::new().unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 180);
    c.forward = 1.;
    run(&mut p, &mut c, 90);
    c.forward = 0.;
    run(&mut p, &mut c, 40);
    p.pitch = 0.49;
    assert_eq!(p.aimed(), Some(Kind::DECK));
    p.begin_drag().unwrap();
    let rest = p.drag_point().unwrap();
    p.pitch = -0.5;
    run(&mut p, &mut c, 90);
    let rise = rest.z - p.drag_point().unwrap().z;
    assert!((0.2..8.).contains(&rise));
    p.end_drag();
    run(&mut p, &mut c, 240);
    assert!(
        p.works
            .bodies(Kind::DECK)
            .into_iter()
            .all(|id| p.world.body(id).unwrap().sleeping)
    );
}

#[test]
fn bell_has_a_smaller_hit_radius_and_loses_swing_after_a_pull() {
    let mut p = Playground::new().unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 120);
    p.yaw = -0.61;
    let (id, hit) = p.target().unwrap();
    let rest = p.world.body(id).unwrap().position;
    let radius = hit.point.distance(rest);
    c.push = -1.;
    let mut swing = |ticks| {
        let mut peak = 0_f64;
        for _ in 0..ticks {
            run(&mut p, &mut c, 1);
            peak = peak.max(p.world.body(id).unwrap().position.distance(rest));
        }
        peak
    };
    let early = swing(120);
    swing(360);
    let late = swing(120);
    assert!((6.5..8.5).contains(&radius));
    assert!(early > 8. && late < early * 0.08);
}

#[test]
fn drag_follows_the_picked_corner_with_lag_then_drops_the_crate() {
    let mut p = Playground::new().unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 180);
    p.begin_drag().unwrap();
    assert!(p.drag_point().is_none());
    p.yaw = 0.58;
    p.pitch = -0.13;
    let (id, hit) = p.target().unwrap();
    assert_eq!(p.works.kind(id), Some(Kind::CARGO));
    let start = p.world.body(id).unwrap().position;
    p.begin_drag().unwrap();
    assert!(p.drag_point().unwrap().distance(hit.point) < 1e-6);
    p.pitch -= 0.16;
    run(&mut p, &mut c, 1);
    let rise = start.z - p.world.body(id).unwrap().position.z;
    assert!((0.001..1.).contains(&rise), "first tick {rise}");
    for _ in 0..24 {
        p.yaw -= 0.01;
        p.pitch -= 0.011;
        run(&mut p, &mut c, 1);
    }
    p.scroll(4.);
    run(&mut p, &mut c, 100);
    let eye = DVec3::from_array(p.camera().pos);
    let depth = hit.point.distance(eye) - SCALE;
    let target = eye + DVec3::from_array(p.camera().forward) * depth;
    let point = p.drag_point().unwrap();
    let held = p.world.body(id).unwrap();
    assert!(point.distance(target) < 1., "anchor {point}, goal {target}");
    assert!(
        start.z - held.position.z > 8. && start.y - held.position.y > 10.,
        "{start} to {}",
        held.position
    );
    assert!(held.rotation.to_scaled_axis().length() > 0.3);
    p.end_drag();
    p.end_drag();
    assert!(p.drag_point().is_none());
    run(&mut p, &mut c, 22);
    assert!(p.world.body(id).unwrap().position.z > held.position.z + 6.);
}

#[test]
fn walking_away_from_a_pinned_bell_breaks_the_grip() {
    let mut p = Playground::new().unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 90);
    p.yaw = -0.61;
    p.begin_drag().unwrap();
    let grip = p.drag.unwrap();
    p.scroll(100.);
    assert!(p.drag.unwrap().depth >= SCALE);
    p.scroll(-100.);
    assert_eq!(p.drag.unwrap().depth, REACH);
    p.yaw = 1.57;
    c.forward = 1.;
    run(&mut p, &mut c, 70);
    assert!(p.drag_point().is_none());
    let Handle::Rigid(joint) = grip.handle else {
        panic!("expected bell")
    };
    assert!(!p.world.disconnect(joint));
}

#[test]
fn carving_the_ground_updates_the_ray_and_the_walker_collision() {
    let mut p = Playground::new().unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 60);
    let before = p.centre();
    p.pitch = 1.45;
    p.brush = 2;
    let cam = p.camera();
    let cast = |p: &Playground| {
        p.scene
            .raycast(cam.pos.into(), cam.forward.into(), REACH)
            .unwrap()
    };
    let ground = cast(&p);
    let Some(Selection::Ground(_, hit, _)) = p.selection() else {
        panic!("missed the floor")
    };
    assert_eq!(hit.normal, glam::IVec3::NEG_Z, "{ground:?}");
    assert!(!p.edit(true).unwrap());
    assert!(p.edit(false).unwrap());
    assert_eq!(cast(&p).voxel.z, ground.voxel.z + 1);
    run(&mut p, &mut c, 4);
    let at = p
        .world
        .ray(cam.pos.into(), cam.forward.into(), REACH, Some(p.walker))
        .unwrap();
    assert!((at.point.z - cast(&p).world.z).abs() < 0.01);
    assert!(p.centre().distance(before) < 1.);
}

#[test]
fn carving_and_building_change_only_the_picked_crate() {
    let mut p = Playground::new().unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 120);
    p.yaw = 0.58;
    p.pitch = -0.13;
    let prop = |p: &Playground| match p.selection().unwrap() {
        Selection::Prop(hit) => hit,
        Selection::Ground(..) => panic!("crate occluded"),
    };
    let hit = prop(&p);
    let other = p
        .works
        .bodies(Kind::CARGO)
        .into_iter()
        .find(|&id| id != hit.body)
        .unwrap();
    let original = p.works.count(hit.body);
    assert_eq!(original, 14 * 14 * 14);
    assert!(p.edit(true).unwrap());
    let next = prop(&p);
    assert_eq!(next.hit.cell, hit.hit.cell + hit.hit.normal);
    assert_eq!(p.works.count(hit.body), original + 1);
    assert!(p.edit(false).unwrap());
    assert_eq!(prop(&p).hit.cell, hit.hit.cell);
    p.brush = 1;
    assert!(p.edit(false).unwrap());
    assert_eq!(p.works.count(hit.body), original - 9);
    assert_eq!(p.works.count(other), original);
    assert!(prop(&p).hit.distance > hit.hit.distance);
    run(&mut p, &mut c, 2);
    let (id, face) = p.target().unwrap();
    assert_eq!(id, hit.body);
    assert!(face.point.distance(p.camera().pos.into()) > hit.hit.distance);
    p.yaw = 0.;
    assert!(!p.edit(true).unwrap());
}

#[test]
fn only_a_clapper_impact_rings_the_bell() {
    let mut p = Playground::new().unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 180);
    assert!(p.take_strike().is_none());
    p.yaw = -0.61;
    c.push = -1.;
    let mut hits = Vec::new();
    for tick in 0..600 {
        run(&mut p, &mut c, 1);
        if let Some(strike) = p.take_strike() {
            hits.push((tick, strike.gain));
        }
    }
    assert!(!hits.is_empty() && hits.len() < 16);
    assert!(hits[0].0 > 0 && hits[0].0 < 60 && hits[0].1 > 0.);
    assert!(hits.last().unwrap().0 < 480);
}
