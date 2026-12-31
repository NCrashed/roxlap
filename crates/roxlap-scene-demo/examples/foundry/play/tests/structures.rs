use super::*;

#[test]
fn colonnade_brush_can_sever_a_different_post_without_the_preset() {
    let mut p = Playground::open(Location::Temple).unwrap();
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, DVec3::new(-104., -73., 146.)).unwrap();
    p.pitch = 0.47;
    let mut c = Controls::default();
    for _ in 0..7 {
        assert!(p.edit(false).unwrap());
        run(&mut p, &mut c, 1);
    }
    court_steps(&mut p, &mut c, 60, |a, _| a.columns().count() < 20);
    let arcade = p.arcade.as_ref().unwrap();
    assert_eq!(arcade.columns().count(), 19);
    assert!(
        arcade
            .columns()
            .all(|(at, _)| (at.x + 82.).abs() > 0.1 || (at.y + 73.).abs() > 0.1)
    );
    assert_eq!(arcade.standing(), 3);
}

#[test]
fn colonnade_secondary_failure_follows_the_first_detachment() {
    let mut p = Playground::open(Location::Temple).unwrap();
    p.experiment = Experiment::Colonnade;
    let mut c = Controls::default();
    run(&mut p, &mut c, 60);
    p.trigger_demo(&mut c);
    let mut redistributed = false;
    court_steps(&mut p, &mut c, 300, |arcade, _| {
        let count = arcade.columns().count();
        if count == 19 {
            redistributed |= arcade
                .columns()
                .any(|(at, b)| at.y > 60. && b.utilization > 1.);
        }
        count < 19
    });
    let arcade = p.arcade.as_ref().unwrap();
    assert!(redistributed && p.works.fragments() > 0);
    assert!(arcade.columns().count() < 19);
    assert_eq!(arcade.columns().filter(|(at, _)| at.y < 0.).count(), 10);
    assert_eq!(arcade.standing(), 3);
}

fn at_gate() -> Playground {
    let mut p = Playground::open(Location::Temple).unwrap();
    p.experiment = Experiment::Gate;
    let (at, yaw, pitch) = p.experiment.spawn(p.location);
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, at).unwrap();
    p.yaw = yaw;
    p.pitch = pitch;
    p
}

#[test]
fn mass_collapse_keeps_distant_gate_debris_falling_from_the_entrance() {
    let mut p = Playground::open(Location::Temple).unwrap();
    let start = Experiment::Collapse.spawn(Location::Temple).0;
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, start).unwrap();
    let far = DVec3::new(52., 0., 102.);
    let stone = p.world.spawn(Body::ball(far, 1., 1.)).unwrap();
    let mut input = Controls::default();
    run(&mut p, &mut input, 2);
    assert!(p.world.body(stone).unwrap().suspended);
    p.cut(Cut::Collapse);
    run(&mut p, &mut input, 6);
    let dropped = p.world.body(stone).unwrap();
    assert!(!dropped.suspended && dropped.position.z > far.z);
    assert!(!p.world.body(p.walker).unwrap().suspended);
    p.cut(Cut::Gate);
    p.cut(Cut::Collapse);
    assert_eq!(p.anchors.len(), 2, "multiple cuts share one court anchor");
}

#[test]
fn temple_demolition_cuts_the_solar_disc_across_the_chunk_seam() {
    use roxlap_physics::{ChipLimits, FractureAction, TerrainDemolition};
    let mut p = Playground::open(Location::Temple).unwrap();
    let id = p.scene.grids().next().unwrap().0;
    let cells = [-2, -1, 0].map(|z| glam::IVec3::new(-54, 0, z));
    assert!(
        cells
            .iter()
            .all(|&at| p.scene.grid(id).unwrap().voxel_solid(at))
    );
    let mut cut = TerrainDemolition::new(
        &p.scene,
        id,
        cells.map(|at| (at, FractureAction::Crush)),
        ChipLimits {
            loose: 0,
            ..ChipLimits::default()
        },
    )
    .unwrap();
    cut.poll(&mut p.world, &mut p.scene, &p.chips.materials, 32)
        .unwrap()
        .unwrap();
    for at in cells {
        assert!(
            !p.scene.grid(id).unwrap().voxel_solid(at),
            "uncut disc cell at {at}"
        );
    }
}

#[test]
fn collapse_streams_the_paving_and_resumes_the_front_after_a_checkpoint() {
    let mut p = Playground::open(Location::Temple).unwrap();
    p.experiment = Experiment::Collapse;
    let mut c = Controls::default();
    p.trigger_demo(&mut c);
    let id = p.scene.grids().next().unwrap().0;
    let floor = glam::IVec3::new(52, 0, 160);
    let outside = glam::IVec3::new(-200, 0, 160);
    assert!(p.scene.grid(id).unwrap().voxel_solid(floor));
    for _ in 0..220 {
        run(&mut p, &mut c, 1);
        if !p.scene.grid(id).unwrap().voxel_solid(floor) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let g = p.scene.grid(id).unwrap();
    assert!(!g.voxel_solid(floor), "X left the far foundation intact");
    assert!(g.voxel_solid(outside));
    assert!(g.voxel_solid(floor.with_z(176)));
    let path = tempfile::tempdir().unwrap();
    let slot = path.path().join("collapse");
    p.save(&slot).unwrap();
    let progress = p.arcade.as_ref().unwrap().collapse_progress().unwrap();
    let mut loaded = Playground::load(Location::Temple, &slot).unwrap();
    assert_eq!(
        loaded.arcade.as_ref().unwrap().collapse_progress(),
        Some(progress)
    );
    loaded.cut(Cut::Collapse);
    assert_eq!(
        loaded.arcade.as_ref().unwrap().collapse_progress(),
        Some(progress)
    );
    for _ in 0..150 {
        run(&mut loaded, &mut c, 1);
        if loaded.arcade.as_ref().unwrap().collapse_progress().unwrap() > progress {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    panic!("loaded collapse did not advance");
}

#[test]
fn collapse_starts_at_both_wings_the_stairs_and_the_gate() {
    let mut p = Playground::open(Location::Temple).unwrap();
    p.experiment = Experiment::Collapse;
    let mut c = Controls::default();
    let id = p.scene.grids().next().unwrap().0;
    let targets = [
        [-82, 73, 146],
        [-82, -73, 146],
        [-101, 97, 68],
        [-101, -97, 68],
        [37, 43, 139],
        [-50, 20, 52],
    ]
    .map(glam::IVec3::from_array);
    let intact = |p: &Playground| {
        targets
            .iter()
            .filter(|&&q| p.scene.grid(id).unwrap().voxel_solid(q))
            .count()
    };
    assert_eq!(intact(&p), targets.len());
    p.trigger_demo(&mut c);
    let start = std::time::Instant::now();
    while intact(&p) == targets.len() {
        run(&mut p, &mut c, 1);
        assert!(start.elapsed().as_secs() < 10);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(intact(&p), 0);
    let grid = p.scene.grid(id).unwrap();
    assert!(grid.voxel_solid(glam::IVec3::new(44, 43, 139)));
    assert!(grid.voxel_solid(glam::IVec3::new(-40, 0, 48)));
    assert!(grid.voxel_solid(glam::IVec3::new(-180, 0, 142)));
}

#[test]
fn shots_chip_the_courtyard_and_a_brazier() {
    let mut p = Playground::open(Location::Temple).unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 10);
    let id = p.scene.grids().next().unwrap().0;
    for (start, dir, target) in [
        (DVec3::new(-93.5, 0.5, 132.), DVec3::Z, [-94, 0, 160]),
        (DVec3::new(-101.5, 20., 151.), DVec3::Y, [-102, 39, 151]),
    ] {
        let at = glam::IVec3::from_array(target);
        assert!(p.scene.grid(id).unwrap().voxel_solid(at));
        p.works.fire(&mut p.world, start, dir, true).unwrap();
        run(&mut p, &mut c, 35);
        assert!(
            !p.scene.grid(id).unwrap().voxel_solid(at),
            "no chip at {at}"
        );
    }
    court_steps(&mut p, &mut c, 180, |_, _| false);
    let g = p.scene.grid(id).unwrap();
    assert!(
        !g.voxel_solid(glam::IVec3::new(-101, 42, 143)),
        "the weakened pedestal still carries the bowl"
    );
    assert!(!g.voxel_solid(glam::IVec3::new(-101, 42, 140)));
    assert!(g.voxel_solid(glam::IVec3::new(-101, -42, 140)));
    assert!(p.works.fragments() > 0);
}

#[test]
fn observing_the_gate_does_not_break_the_gallery() {
    let mut p = at_gate();
    let mut c = Controls::default();
    court_steps(&mut p, &mut c, 600, |a, _| a.standing() < 3);
    assert_eq!(
        p.arcade.as_ref().unwrap().standing(),
        3,
        "observer {:?}",
        p.centre()
    );
    assert_eq!(p.works.fragments(), 0);
    assert!((p.centre().z - 146.).abs() < 0.5);
}

#[test]
fn gate_notch_releases_stone_through_the_live_demolition_pipeline() {
    let mut p = at_gate();
    let mut c = Controls::default();
    run(&mut p, &mut c, 5);
    assert_eq!(p.arcade.as_ref().unwrap().gate_piers().count(), 2);
    let id = p.scene.grids().next().unwrap().0;
    let pier = glam::IVec3::new(37, 43, 139);
    assert!(p.scene.grid(id).unwrap().voxel_solid(pier));
    p.trigger_demo(&mut c);
    court_steps(&mut p, &mut c, 180, |_, works| works.fragments() > 0);
    let gate = p.scene.grid(id).unwrap();
    assert!(!gate.voxel_solid(pier));
    assert!(gate.voxel_solid(pier.with_z(150)));
    assert!(gate.voxel_solid(pier.with_y(-43)));
    assert!(p.works.fragments() > 0);
    assert_eq!(p.arcade.as_ref().unwrap().standing(), 3);
}

#[test]
fn releasing_the_controls_on_temple_stairs_stops_the_walker() {
    let mut p = Playground::open(Location::Temple).unwrap();
    for (x, y, z, direction) in [(-142., 94., 160., 1.), (-52., 109., 126., -1.)] {
        p.world.remove(p.walker);
        p.walker = walker(&mut p.world, DVec3::new(x, y, z - HALF_HEIGHT)).unwrap();
        let mut c = Controls {
            forward: direction,
            ..Default::default()
        };
        run(&mut p, &mut c, 60);
        c.forward = 0.;
        run(&mut p, &mut c, 30);
        let stop = p.centre();
        assert!(
            stop.z + HALF_HEIGHT < z - 5. && stop.z + HALF_HEIGHT > z - 30.,
            "{stop:?}"
        );
        run(&mut p, &mut c, 240);
        assert!(
            stop.distance(p.centre()) < 0.05,
            "{stop:?} -> {:?}",
            p.centre()
        );
        // Coalesced ticks must not restart the downhill drift.
        let start = std::time::Instant::now();
        for _ in 0..15 {
            while !p.tick_live(&mut c, 5).unwrap() {
                assert!(start.elapsed().as_secs() < 15);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        assert!(
            stop.distance(p.centre()) < 0.05,
            "catch-up: {stop:?} -> {:?}",
            p.centre()
        );
        c.jump = true;
        run(&mut p, &mut c, 6);
        assert!(p.centre().z < stop.z - 2., "jump blocked at {stop:?}");
    }
}

#[test]
fn temple_stairs_reach_all_three_storeys() {
    let mut p = Playground::open(Location::Temple).unwrap();
    for (x, y, z, end) in [
        (-142., 94., 160., 126.),
        (-52., 109., 126., 87.),
        (-150., 94., 87., 48.),
    ] {
        p.world.remove(p.walker);
        p.walker = walker(&mut p.world, DVec3::new(x, y, z - HALF_HEIGHT)).unwrap();
        let mut c = Controls {
            forward: if y > 100. { -1. } else { 1. },
            ..Controls::default()
        };
        for _ in 0..210 {
            run(&mut p, &mut c, 1);
            if (p.centre().z + HALF_HEIGHT - end).abs() < 0.25 {
                break;
            }
        }
        assert!(
            (p.centre().z + HALF_HEIGHT - end).abs() < 0.25,
            "from {z} to {end} at {:?}",
            p.centre()
        );
    }
}

#[test]
fn falling_slab_loads_the_next_gallery_on_impact_even_after_chipping() {
    let mut p = Playground::open(Location::Temple).unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 120);
    c.terrain.demolish = true;
    let mut peak = 0_f64;
    court_steps(&mut p, &mut c, 160, |arcade, works| {
        if works.secondary_hits() > 0 {
            peak = peak.max(arcade.live_newtons());
        }
        arcade.standing() < 2
    });
    assert!(
        peak > 10_000.,
        "only resting weight reached the masonry: {peak} N"
    );
    assert!(
        p.arcade.as_ref().unwrap().standing() < 2,
        "delayed second failure"
    );
}

#[test]
fn temple_waits_for_a_real_landing_before_breaking_the_lower_gallery() {
    let mut p = Playground::open(Location::Temple).unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 180);
    assert_eq!(p.arcade.as_ref().unwrap().standing(), 3);
    assert_eq!(p.works.fragments(), 0);
    c.terrain.demolish = true;
    let mut detached = false;
    court_steps(&mut p, &mut c, 600, |arcade, works| {
        detached |= arcade.standing() == 2 && works.secondary_hits() == 0;
        arcade.standing() < 2
    });
    assert!(detached);
    assert!(p.works.secondary_hits() > 0);
    assert!(p.arcade.as_ref().unwrap().standing() < 2);
}

#[test]
fn temple_catching_the_deck_stops_the_cascade() {
    let mut p = Playground::open(Location::Temple).unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 120);
    // Catch the first slab on an independent platform halfway down.
    let id = p.scene.grids().next().unwrap().0;
    p.scene.grid_mut(id).unwrap().set_rect(
        [-53, -23, 70].into(),
        [-28, 23, 72].into(),
        Some(architecture::paint(architecture::IRON)),
    );
    // The key press coincides with the asynchronous platform edit.
    c.terrain.demolish = true;
    court_steps(&mut p, &mut c, 320, |_, _| false);
    let arcade = p.arcade.as_ref().unwrap();
    assert_eq!(arcade.standing(), 2);
    assert!(p.works.fragments() > 0);
    assert_eq!(p.works.secondary_hits(), 0);
    // The player is still standing on the independently founded approach.
    assert!((arcade.live_newtons() - MASS * 9.81).abs() < 0.01);
    assert!(arcade.piers().all(|(_, b)| b.damage() == 0.));
}

#[test]
fn temple_offering_overloads_a_sound_gallery_without_a_blast() {
    let mut p = Playground::open(Location::Temple).unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 120);
    assert!(p.can_release());
    let baseline = p.arcade.as_ref().unwrap().live_newtons();
    assert!((baseline - MASS * 9.81).abs() < 0.01);
    c.release = true;
    let mut loaded = false;
    let mut stress_ticks = 0;
    court_steps(&mut p, &mut c, 420, |arcade, _| {
        if arcade.live_newtons() - baseline > 1000. {
            stress_ticks += 1;
        }
        loaded |= arcade.live_newtons() - baseline > 1000.
            && arcade.piers().any(|(_, b)| b.utilization > 1.);
        arcade.standing() < 3
    });
    assert!(loaded && stress_ticks > 5);
    assert_eq!(p.works.secondary_hits(), 0);
    assert!(p.arcade.as_ref().unwrap().standing() < 3);
}

#[test]
fn cascade_notch_breaks_only_after_overload_then_drops_every_span() {
    let mut p = Playground::open(Location::Aqueduct).unwrap();
    let mut c = Controls::default();
    p.works.set_debris_budget(0);
    run(&mut p, &mut c, 120);
    let standing = |p: &Playground| p.arcade.as_ref().unwrap().standing();
    assert_eq!(standing(&p), 7);
    assert_eq!(p.works.fragments(), 0);
    c.terrain.demolish = true;
    run(&mut p, &mut c, 1);
    assert_eq!(standing(&p), 7);
    let mut stages = vec![7];
    let mut tipped = false;
    let mut fallen = false;
    let mut spans = std::collections::HashSet::new();
    let start = std::time::Instant::now();
    let mut active = 0;
    while active < 600 {
        run(&mut p, &mut c, 1);
        let count = standing(&p);
        if Some(&count) != stages.last() {
            stages.push(count);
        }
        // Watch actual deck bodies, excluding loose chips and shafts.
        for id in p.works.bodies(Kind::DEBRIS) {
            let body = p.world.body(id).unwrap();
            if p.works.count(id) > 2000 && body.position.z < 108. {
                spans.insert(id);
            }
            if spans.contains(&id) {
                tipped |= body.rotation.to_axis_angle().1.abs() > 0.3;
                fallen |= body.position.z > 120.;
            }
        }
        if count == 0 && spans.len() >= 6 && tipped && fallen {
            break;
        }
        if p.arcade.as_ref().unwrap().pending() {
            std::thread::sleep(std::time::Duration::from_millis(2));
        } else {
            active += 1;
        }
        assert!(start.elapsed().as_secs() < 30);
    }
    assert_eq!(stages.first(), Some(&7));
    assert_eq!(stages.get(1), Some(&6));
    assert_eq!(stages.last(), Some(&0));
    assert!(stages.len() >= 5, "distinct failures: {stages:?}");
    assert_eq!(spans.len(), 6, "all spans bypass the chip budget");
    assert!(tipped && fallen, "the masonry must visibly rotate and drop");
}

#[test]
fn cascade_can_start_with_the_edit_brush_without_a_charge() {
    let mut p = Playground::open(Location::Aqueduct).unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 60);
    p.editing = true;
    p.scroll(-1.);
    assert_eq!(p.brush, 2);
    p.scroll(1.);
    p.scroll(1.);
    assert_eq!(p.brush, 3);
    assert!(p.edit(false).unwrap());
    run(&mut p, &mut c, 10);
    assert_eq!(p.arcade.as_ref().unwrap().standing(), 7);
    assert!(p.edit(false).unwrap());
    expect_pier_failure(&mut p, &mut c);
}

#[test]
fn cascade_starts_when_a_heavy_shot_chips_the_shaft() {
    let mut p = Playground::open(Location::Aqueduct).unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 60);
    p.fire(true).unwrap();
    expect_pier_failure(&mut p, &mut c);
}

fn expect_pier_failure(p: &mut Playground, c: &mut Controls) {
    let start = std::time::Instant::now();
    let mut active = 0;
    while active < 600 {
        run(p, c, 1);
        let arcade = p.arcade.as_ref().unwrap();
        if arcade.standing() < 7 {
            return;
        }
        if arcade.pending() {
            // A poll of the background solver is not an overload step.
            assert!(start.elapsed().as_secs() < 30, "masonry worker stalled");
            std::thread::sleep(std::time::Duration::from_millis(2));
        } else {
            active += 1;
        }
    }
    panic!("damaged central pier never failed");
}

#[test]
fn breach_follows_a_real_collapse_and_preserves_every_drop_on_reload() {
    let mut p = Playground::open(Location::Breach).unwrap();
    let mut controls = Controls::default();
    let initial = p.water.as_ref().unwrap().state();
    assert_eq!(initial.total, 1248 * u64::from(roxlap_fluids::flow::FULL));
    run(&mut p, &mut controls, 60);
    assert_eq!(p.water.as_ref().unwrap().state().released, 0);
    assert_eq!(p.arcade.as_ref().unwrap().standing(), 7);
    p.trigger_demo(&mut controls);
    run(&mut p, &mut controls, 1);
    assert_eq!(
        p.water.as_ref().unwrap().state().released,
        0,
        "a notch alone is not a hole"
    );
    court_steps(&mut p, &mut controls, 360, |arcade, _| {
        arcade.standing() < 7
    });
    run(&mut p, &mut controls, 120);
    let flood = p.water.as_ref().unwrap().state();
    assert_eq!(flood.total, initial.total);
    assert!(flood.released > u64::from(roxlap_fluids::flow::FULL));
    assert!(flood.floor > 0);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("breach.rxsave");
    p.save(&path).unwrap();
    let loaded = Playground::load(Location::Breach, &path).unwrap();
    assert_eq!(
        loaded.water.as_ref().unwrap().state(),
        p.water.as_ref().unwrap().state()
    );
    assert_eq!(
        loaded.water.as_ref().unwrap().surface(),
        p.water.as_ref().unwrap().surface()
    );
}

#[test]
fn breach_through_a_panel_with_the_ordinary_terrain_brush() {
    let mut p = Playground::open(Location::Breach).unwrap();
    let mut c = Controls::default();
    let amount = p.water.as_ref().unwrap().state().total;
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, DVec3::new(-115., 10., 141.)).unwrap();
    p.pitch = 0.;
    p.yaw = 0.;
    assert_eq!(p.brush, 3);
    for _ in 0..4 {
        assert!(p.edit(false).unwrap());
    }
    run(&mut p, &mut c, 80);
    let flood = p.water.as_ref().unwrap().state();
    assert_eq!(flood.total, amount);
    assert!(flood.floor > 0);
    assert_eq!(p.arcade.as_ref().unwrap().standing(), 7);
}

#[test]
fn breach_with_the_smallest_brush_survives_saving_before_the_water_tick() {
    let mut p = Playground::open(Location::Breach).unwrap();
    let mut c = Controls::default();
    let amount = p.water.as_ref().unwrap().state().total;
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, DVec3::new(-115., 10., 141.)).unwrap();
    p.pitch = 0.;
    p.yaw = 0.;
    p.editing = true;
    for _ in 0..3 {
        p.scroll(-1.);
    }
    assert_eq!(p.brush, 0);
    for _ in 0..4 {
        assert!(p.edit(false).unwrap());
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("pin.rxsave");
    p.save(&path).unwrap();
    let mut copy = Playground::load(Location::Breach, &path).unwrap();
    for world in [&mut p, &mut copy] {
        run(world, &mut c, 80);
        let flood = world.water.as_ref().unwrap().state();
        assert_eq!(flood.total, amount);
        assert!(flood.floor > 0 && flood.airborne > 0, "{flood:?}");
        assert_eq!(world.arcade.as_ref().unwrap().standing(), 7);
    }
    assert_eq!(p.water.unwrap().state(), copy.water.unwrap().state());
}

#[test]
fn breach_needs_an_open_path_and_resumes_on_the_same_half_step() {
    let mut p = Playground::open(Location::Breach).unwrap();
    let mut c = Controls::default();
    let id = p.scene.grids().next().unwrap().0;
    let carve = |p: &mut Playground, lo, hi| {
        p.scene.grid_mut(id).unwrap().set_rect(
            glam::IVec3::new(lo, 6, 132),
            glam::IVec3::new(hi, 9, 135),
            None,
        );
    };
    carve(&mut p, -67, -65);
    run(&mut p, &mut c, 31);
    assert_eq!(p.water.as_ref().unwrap().state().released, 0);
    carve(&mut p, -64, -64);
    run(&mut p, &mut c, 20);
    assert!(p.water.as_ref().unwrap().state().released > 0);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("half-step.rxsave");
    p.save(&path).unwrap();
    let mut loaded = Playground::load(Location::Breach, &path).unwrap();
    for _ in 0..4 {
        run(&mut p, &mut c, 1);
        run(&mut loaded, &mut c, 1);
        assert_eq!(
            p.water.as_ref().unwrap().surface(),
            loaded.water.as_ref().unwrap().surface()
        );
    }
}

#[test]
#[ignore = "release timing of a complete water step, including terrain queries and projection"]
fn breach_water_step_budget_during_collapse() {
    let mut p = Playground::open(Location::Breach).unwrap();
    let mut c = Controls::default();
    let mut water = p.water.take().unwrap();
    let initial = water.state().total;
    p.trigger_demo(&mut c);
    let mut times = Vec::new();
    for _ in 0..300 {
        run(&mut p, &mut c, 2);
        let start = std::time::Instant::now();
        for _ in 0..2 {
            water
                .advance_world(&p.scene, false, &mut p.world, p.works.buoyant())
                .unwrap();
        }
        times.push(start.elapsed());
        assert_eq!(water.state().total, initial);
        if p.arcade.as_ref().unwrap().pending() {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }
    assert!(water.state().floor > 0);
    times.sort_unstable();
    eprintln!(
        "Breach 300 steps, p50 {:?}, p95 {:?}, p99 {:?}, peak {:?}, {:?}",
        times[149],
        times[284],
        times[296],
        times[299],
        water.state()
    );
}

#[test]
fn breach_brush_digs_a_wet_pit_after_the_collapse() {
    use roxlap_fluids::flow::FluidWorld;
    let mut p = Playground::open(Location::Breach).unwrap();
    let mut c = Controls::default();
    let initial = p.water.as_ref().unwrap().state().total;
    p.trigger_demo(&mut c);
    court_steps(&mut p, &mut c, 360, |arcade, _| arcade.standing() < 7);
    run(&mut p, &mut c, 180);
    assert!(p.water.as_ref().unwrap().state().floor > 0);
    p.world.remove(p.walker);
    p.walker = walker(&mut p.world, DVec3::new(-119.5, 11.5, 141.)).unwrap();
    p.pitch = 1.5;
    p.yaw = 0.;
    // Current can carry a fragment into the ray. Cut through it first,
    // then count eight actual strokes into the foundation.
    let foundation = p.scene.grids().next().unwrap().0;
    let mut strokes = 0;
    for _ in 0..48 {
        if matches!(p.selection(), Some(Selection::Ground(id, _, _)) if id == foundation) {
            strokes += 1;
        }
        assert!(p.edit(false).unwrap());
        if strokes == 8 {
            break;
        }
    }
    assert_eq!(strokes, 8);
    run(&mut p, &mut c, 30);
    let basin = p.water.as_mut().unwrap();
    assert_eq!(basin.state().total, initial);
    let (_, bytes) = basin.save_world(&mut p.world, &p.scene).unwrap();
    let (w, _) = FluidWorld::read_checkpoint(
        bytes.as_slice(),
        crate::breach::DOMAIN,
        1,
        std::env::temp_dir(),
    )
    .unwrap();
    assert!(w.sample([4, 17, 11]).is_some_and(|cell| cell.water > 0));
}

#[test]
fn breach_current_lifts_and_carries_wood_across_the_lower_court() {
    let mut p = Playground::open(Location::Breach).unwrap();
    let mut controls = Controls::default();
    let initial = p.water.as_ref().unwrap().state().total;
    run(&mut p, &mut controls, 90);
    let (id, start) = p
        .works
        .bodies(Kind::CARGO)
        .into_iter()
        .map(|id| (id, p.world.body(id).unwrap().position))
        .find(|(_, start)| start.z > 150. && start.y < 0.)
        .unwrap();
    // A fallen pier may shield the cargo or knock it aside. Use a
    // fixed opening here to measure just the push of the water.
    let foundation = p.scene.grids().next().unwrap().0;
    p.scene.grid_mut(foundation).unwrap().set_rect(
        glam::IVec3::new(-67, -34, 120),
        glam::IVec3::new(-64, -27, 143),
        None,
    );
    let mut carried = false;
    for _ in 0..15 {
        run(&mut p, &mut controls, 30);
        assert_eq!(p.water.as_ref().unwrap().state().total, initial);
        let d = p.world.body(id).unwrap().position - start;
        carried |= d.z < -0.75 && d.x < -6.;
    }
    assert_eq!(p.arcade.as_ref().unwrap().standing(), 7);
    assert!(carried, "crate must lift and travel downstream");
}

#[test]
fn breach_floating_crates_settle_even_when_another_one_splashes_down() {
    let mut p = Playground::open(Location::Breach).unwrap();
    let mut controls = Controls::default();
    let initial = p.water.as_ref().unwrap().state().total;
    // One crate starts in the upper pool. Float a second beside it,
    // let them settle, then drop a third from one crate height up.
    for (count, y, z) in [(2, -8., 114.), (3, 9., 100.)] {
        p.works
            .place_cargo(&mut p.world, 56., &[(-51., y, z)])
            .unwrap();
        let cargo: Vec<_> = p
            .works
            .bodies(Kind::CARGO)
            .into_iter()
            .filter(|&id| p.world.body(id).unwrap().position.z < 130.)
            .collect();
        assert_eq!(cargo.len(), count);
        run(&mut p, &mut controls, 360);
        for _ in 0..240 {
            run(&mut p, &mut controls, 1);
            for &id in &cargo {
                let b = p.world.body(id).unwrap();
                assert!(
                    (b.position.z - 114.).abs() < 0.5 && b.velocity.z.abs() < 0.25,
                    "{count} crates, {b:?}"
                );
            }
            assert_eq!(p.water.as_ref().unwrap().state().total, initial);
        }
    }
}

#[test]
fn breach_well_continues_filling_after_a_saved_game_is_loaded() {
    let mut p = Playground::open(Location::Breach).unwrap();
    let mut controls = Controls {
        terrain: crate::play::TerrainActions {
            gallery: Some(crate::breach::Gallery::Well),
            ..Default::default()
        },
        ..Controls::default()
    };
    run(&mut p, &mut controls, 120);
    assert!(controls.terrain.gallery.is_none());
    let rising = p.water.as_ref().unwrap().state();
    assert!(rising.released > 0 && rising.floor == 0);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("well.rxsave");
    p.save(&path).unwrap();
    let mut loaded = Playground::load(Location::Breach, &path).unwrap();
    assert_eq!(loaded.water.as_ref().unwrap().state(), rising);
    run(&mut loaded, &mut controls, 240);
    let flood = loaded.water.as_ref().unwrap().state();
    assert!(flood.floor > 0);
    assert_eq!(flood.total, rising.total);
    assert_eq!(loaded.arcade.unwrap().standing(), 7);
}
