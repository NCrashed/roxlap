use super::*;
use crate::architecture::block;
use bincode::Options;
use roxlap_scene::GridTransform;

#[test]
fn the_same_hole_is_reported_once_and_the_next_cut_still_works() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).unwrap();
    let cells = [[0, 0, 0], [24, 28, 9]];
    for pos in cells.map(layout::origin) {
        block(grid, pos, pos, 0xff_ff_ff);
    }
    let mut world = FluidWorld::default();
    let mut walls = Stone::sample(id, grid, &mut world, false).unwrap();
    assert!(walls.holes(&scene).is_empty());
    for cell in cells {
        let pos = layout::origin(cell).into();
        scene.grid_mut(id).unwrap().set_rect(pos, pos, None);
        let edits = walls.holes(&scene);
        assert_eq!(edits.open, vec![cell]);
        assert!(edits.mixed.is_none());
        assert!(walls.holes(&scene).is_empty());
    }
}

#[test]
fn a_restore_cannot_discard_water_or_open_a_parked_cell() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).unwrap();
    let p = layout::origin([0; 3]);
    block(grid, p, p, 0xff_ff_ff);
    let mut world = FluidWorld::default();
    world.set_open([0; 3], true);
    world.add([0; 3], Species::Water, FULL);
    assert!(Stone::sample(id, grid, &mut world, false).is_err());
    assert_eq!(world.inventory().water, u64::from(FULL));
    assert!(world.park([0; 3]).unwrap());
    let (advance, result) = Driver::default().apply(
        &mut world,
        Command::Step(
            Edits {
                open: vec![[0; 3]],
                ..Default::default()
            },
            vec![],
        ),
    );
    assert!(!advance && result.is_err());
}

#[test]
fn the_reservoir_saves_its_fall_rule_even_before_the_first_cut() {
    let mut scene = Scene::new();
    scene.add_grid(GridTransform::identity());
    let mut basin = Basin::new(&scene, None).unwrap();
    let (_, record) = basin.save().unwrap();
    let (mut w, _) =
        FluidWorld::read_checkpoint(record.as_slice(), DOMAIN, 1, std::env::temp_dir()).unwrap();
    w.set_free_fall(true);
    assert_eq!(
        pressure::save(&w, &[], &Flux::default(), &pressure::Pores::default()).unwrap(),
        record
    );
}

#[test]
fn the_low_breach_throws_water_across_the_court_and_resumes_mid_air() {
    let (mut scene, id) = platform();
    let mut basin = Basin::new(&scene, None).unwrap();
    let total = basin.state().total;
    scene
        .grid_mut(id)
        .unwrap()
        .set_rect([-75, 6, 140].into(), [-64, 9, 143].into(), None);
    for _ in 0..12 {
        basin.advance(&scene, false).unwrap();
        assert_eq!(basin.state().total, total);
    }
    assert!(basin.state().airborne > u64::from(FULL));
    assert!(!basin.flux.is_empty());
    let record = basin.save().unwrap();
    let mut copy = Basin::new(&scene, Some(&record)).unwrap();
    for _ in 0..40 {
        assert_eq!(basin.state().total, total);
        assert_eq!(copy.surface(), basin.surface());
        assert_eq!(copy.flux, basin.flux);
        basin.advance(&scene, false).unwrap();
        copy.advance(&scene, false).unwrap();
    }
    assert!(basin.state().floor > 0);
}

#[test]
fn jet_starts_at_the_face_of_the_broken_panel_or_pier() {
    for (y, face) in [(17, 17.), (14, 15.)] {
        let mut w = FluidWorld::default();
        for x in 14..=18 {
            w.set_open([x, y, 5], true);
        }
        w.add([18, y, 5], Species::Water, FULL);
        let mut jets = Vec::new();
        pressure::step(&mut w, &mut jets);
        assert_eq!(jets.len(), 1);
        let jet = &jets[0];
        let [a, b] = jet.segment();
        assert!((a[0] - face).abs() < 1e-8);
        let p = pressure::pose(jet).unwrap();
        assert!((p.right[0] - 4. * (b[0] - a[0]) as f32).abs() < 0.0001);
        assert!((p.right[2] - 4. * (b[2] - a[2]) as f32).abs() < 0.0001);
        assert!((p.right[0] * p.forward[0] + p.right[2] * p.forward[2]).abs() < 0.0001);
        assert!((p.pos[0] - (-135. + 2. * (a[0] + b[0]) as f32)).abs() < 0.0001);
        let volume = p.right[0].hypot(p.right[2]) * p.up[1] * p.forward[0].hypot(p.forward[2]);
        assert!((volume - jet.water() as f32 / FULL as f32 * 64.).abs() < 0.001);
        assert_eq!(w.tick().changed, 0, "no second debit through this face");
    }
}

fn open_panel(w: &mut FluidWorld, y: i32) {
    for x in 14..=18 {
        w.set_open([x, y, 0], true);
    }
    w.add([18, y, 0], Species::Water, FULL);
}

#[test]
fn edge_panels_retain_the_last_quantum_until_it_can_land() {
    let mut w = FluidWorld::default();
    let rows = [0, layout::DAM_ROWS - 1];
    for y in rows {
        open_panel(&mut w, y);
    }
    let mut jets = Vec::new();
    pressure::step(&mut w, &mut jets);
    assert_eq!(jets.len(), 2);
    for y in rows {
        w.take([18, y, 0], Species::Water, FULL);
        w.add([16, y, 0], Species::Water, FULL - jets[0].water() + 1);
    }
    pressure::step(&mut w, &mut jets);
    assert_eq!(jets.len(), 2);
    assert!(jets.iter().all(|jet| jet.water() == 1));
    for y in rows {
        w.take([16, y, 0], Species::Water, 1);
    }
    pressure::step(&mut w, &mut jets);
    assert!(jets.is_empty());
    assert_eq!(w.inventory().water, 2 * u64::from(FULL));
}

#[test]
fn a_full_flight_budget_round_trips_without_an_extra_withdrawal() {
    let mut w = FluidWorld::default();
    open_panel(&mut w, 0);
    let mut jets = Vec::new();
    pressure::step(&mut w, &mut jets);
    jets.resize(2048, jets[0].clone());
    let remaining = w.inventory();
    pressure::step(&mut w, &mut jets);
    assert_eq!(w.inventory(), remaining);
    let record = pressure::save(&w, &jets, &Flux::default(), &pressure::Pores::default()).unwrap();
    let (_, bytes) =
        FluidWorld::read_checkpoint(record.as_slice(), 0, 1, std::env::temp_dir()).unwrap();
    assert_eq!(
        pressure::load(&bytes).unwrap(),
        (jets.clone(), Flux::default(), pressure::Pores::default())
    );
    jets.push(jets[0].clone());
    assert!(pressure::load(&bincode::options().serialize(&jets).unwrap()).is_err());
}

#[test]
fn an_oversized_flight_record_is_rejected_before_decoding() {
    let bad = vec![0; (1 << 20) + 1];
    let error = pressure::load(&bad).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert_ne!(
        pressure::load(&bad[1..]).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
}

#[test]
fn the_side_wall_and_paving_are_editable_water_boundaries() {
    let (mut scene, id) = platform();
    let grid = scene.grid_mut(id).unwrap();
    let mut world = FluidWorld::default();
    let mut walls = Stone::sample(id, grid, &mut world, true).unwrap();
    let cuts = [[13, 29, 9], [9, 15, 10]];
    for p in cuts {
        let start = glam::IVec3::from(layout::origin(p));
        assert!(grid.voxel_solid(start));
        grid.set_rect(start, start + glam::IVec3::splat(3), None);
    }
    let holes = walls.holes(&scene).open;
    assert_eq!(holes.len(), 2, "{holes:?}");
    assert!(cuts.iter().all(|p| holes.contains(p)));
}

fn platform() -> (Scene, GridId) {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).unwrap();
    layout::build(grid);
    block(grid, [-160, -80, 160], [-35, 79, 183], 0xff_ff_ff);
    block(grid, [-75, -58, 120], [-68, 57, 159], 0xff_ff_ff);
    (scene, id)
}

#[test]
fn the_lower_pool_floods_excavated_rooms_on_both_sides_and_below_the_floor() {
    let (mut scene, id) = platform();
    let mut w = FluidWorld::for_grid(DOMAIN);
    w.set_free_fall(true);
    let mut walls = Stone::sample(id, scene.grid(id).unwrap(), &mut w, true).unwrap();
    let source = 1248 * u64::from(FULL);
    assert_eq!(w.inventory().water, source);
    // Stand in for a flooded court, with both stairways still intact.
    for y in 0..29 {
        w.add([9, y, 9], Species::Water, FULL);
    }
    let initial = w.inventory();
    let grid = scene.grid_mut(id).unwrap();
    // Dig under each stair, leaving one voxel of the wall intact.
    for (lo, hi) in [(-70, -60), (59, 69)] {
        grid.set_rect([-99, lo, 156].into(), [-96, hi, 159].into(), None);
    }
    let rooms = [[9, -3, 9], [9, 31, 9], [9, 15, 11]];
    let mut driver = Driver::default();
    let mut step = |scene: &Scene, w: &mut FluidWorld| {
        let (_, reply) = driver.apply(w, Command::Step(walls.holes(scene), vec![]));
        reply.unwrap();
        for _ in 0..12 {
            w.tick();
        }
    };
    step(&scene, &mut w);
    for p in rooms {
        assert_eq!(w.sample(p).unwrap_or_default().water, 0);
    }
    let grid = scene.grid_mut(id).unwrap();
    for y in [-59, 58] {
        grid.set_rect([-99, y, 156].into(), [-96, y, 159].into(), None);
    }
    grid.set_rect([-99, 2, 160].into(), [-96, 5, 167].into(), None);
    step(&scene, &mut w);
    for p in rooms {
        assert!(w.sample(p).is_some_and(|f| f.water > 0), "dry at {p:?}");
    }
    assert_eq!(w.inventory(), initial);
}

#[test]
fn the_water_rises_in_a_side_room_behind_a_submerged_cut() {
    let (mut scene, id) = platform();
    let mut w = FluidWorld::for_grid(DOMAIN);
    w.set_free_fall(true);
    let mut walls = Stone::sample(id, scene.grid(id).unwrap(), &mut w, false).unwrap();
    // An air gap at the top of the room and a low opening under the stair.
    for x in 0..15 {
        for y in 0..29 {
            for z in 7..=9 {
                w.add([x, y, z], Species::Water, FULL);
            }
        }
    }
    let initial = w.inventory();
    let grid = scene.grid_mut(id).unwrap();
    grid.set_rect([-99, -70, 140].into(), [-96, -67, 159].into(), None);
    grid.set_rect([-99, -66, 156].into(), [-96, -59, 159].into(), None);
    let mut driver = Driver::default();
    for _ in 0..120 {
        let (_, reply) = driver.apply(&mut w, Command::Step(walls.holes(&scene), vec![]));
        reply.unwrap();
        w.tick();
    }
    assert!(w.sample([9, -3, 9]).unwrap().water > 0);
    assert!(w.sample([9, -3, 8]).unwrap().water > 0);
    let level = w.depth([9, -3, 9]).unwrap();
    assert!(level > 2.9);
    assert!((level - w.depth([9, 0, 9]).unwrap()).abs() < 0.001);
    assert_eq!(w.inventory(), initial);
}

#[test]
fn legacy_checkpoint_fills_a_previously_untracked_excavation_without_refilling_the_dam() {
    let (mut scene, id) = platform();
    let grid = scene.grid_mut(id).unwrap();
    grid.set_rect([-139, 2, 156].into(), [-136, 5, 159].into(), None);
    let mut old = FluidWorld::for_grid(DOMAIN);
    old.set_free_fall(true);
    for p in
        layout::cells().filter(|&[x, y, z]| (0..25).contains(&x) && (0..29).contains(&y) && z < 10)
    {
        old.set_open(p, !layout::blocked(grid, p));
    }
    old.add([0, 15, 9], Species::Water, FULL);
    assert!(old.sample([-1, 15, 9]).is_none());
    let record = (
        true,
        pressure::save(&old, &[], &Flux::default(), &pressure::Pores::default()).unwrap(),
    );
    let mut basin = Basin::new(&scene, Some(&record)).unwrap();
    basin.advance(&scene, false).unwrap();
    assert_eq!(basin.state().total, u64::from(FULL));
    let checkpoint = basin.save().unwrap();
    let (w, _) =
        FluidWorld::read_checkpoint(checkpoint.1.as_slice(), DOMAIN, 1, std::env::temp_dir())
            .unwrap();
    assert!(w.sample([-1, 15, 9]).unwrap().water > 0);
    let mut copy = Basin::new(&scene, Some(&checkpoint)).unwrap();
    for _ in 0..10 {
        assert_eq!(basin.surface(), copy.surface());
        basin.advance(&scene, false).unwrap();
        copy.advance(&scene, false).unwrap();
    }
}

#[test]
fn the_survey_includes_the_terrace_outer_steps_and_only_the_island() {
    let cells = layout::cells().collect::<std::collections::BTreeSet<_>>();
    assert_eq!(cells.len(), 32 * 39 * 16);
    assert!(cells.contains(&[-6, -5, 0]));
    assert!(cells.contains(&[25, 33, 15]));
}

#[test]
fn a_new_riser_just_above_the_sill_can_start_pressure() {
    let mut w = FluidWorld::default();
    for x in 3..=6 {
        let p = [x, 7, 6];
        w.set_open(p, true);
        w.add(p, Species::Water, FULL);
    }
    let from = [3, 7, 5];
    let to = [6, 7, 5];
    w.set_open(from, true);
    w.add(from, Species::Water, FULL);
    survey(&mut w);
    assert_eq!(w.tick().pressure, 0);
    let (_, reply) = Driver::default().apply(
        &mut w,
        Command::Step(
            Edits {
                open: vec![to],
                ..Default::default()
            },
            vec![],
        ),
    );
    reply.unwrap();
    assert_eq!(w.tick().pressure, u64::from(FULL / 2));
    assert_eq!(w.sample(to).unwrap().water, FULL / 2);
}

#[test]
fn signed_face_current_stays_in_its_pool_and_dies_on_a_quiet_tick() {
    use glam::DVec3;
    let low = [-2, 1, 10];
    let at = DVec3::from_array(layout::origin(low).map(f64::from)) + 2.;
    let mut field = current::Field::default();
    let mut flow = current::Flux::default();
    flow.record([-1, 1, 10], low, FULL / 2);
    flow.record(low, [-3, 1, 10], FULL / 2);
    flow.record(low, [-2, 2, 10], FULL / 4);
    flow.record([-2, 1, 9], low, FULL);
    let runs = [(low, 2.), ([-2, 1, 3], 1.), ([-3, 1, 10], 0.5)];
    field.refresh(&runs, &[], &flow);
    let w = field.sample(at).unwrap();
    assert_eq!((w.surface_z, w.bed_z), (156., 164.));
    assert_eq!(w.velocity, DVec3::new(-30., 7.5, 0.));
    assert_eq!(
        field.sample(at - DVec3::Z * 28.).unwrap().velocity,
        DVec3::ZERO
    );
    assert_eq!(
        field.sample(at - DVec3::X * 4.).unwrap().velocity,
        DVec3::NEG_X * 60.
    );
    assert!(field.sample(at - DVec3::X * 2.01 - DVec3::Y * 4.).is_none());
    field.refresh(&runs, &[], &current::Flux::default());
    assert_eq!(field.sample(at).unwrap().velocity, DVec3::ZERO);
    field.refresh(&[], &[], &flow);
    assert!(field.sample(at).is_none());
}

#[test]
fn discharge_pushes_in_the_direction_of_the_flying_water() {
    use glam::DVec3;
    let mut w = FluidWorld::default();
    open_panel(&mut w, 7);
    let mut jets = Vec::new();
    pressure::step(&mut w, &mut jets);
    let mut field = current::Field::default();
    field.refresh(&[], &jets, &current::Flux::default());
    let [a, b] = jets[0].segment().map(DVec3::from_array);
    let at = DVec3::from_array(layout::origin([0; 3]).map(f64::from)) + (a + b) * 2.;
    let span = field.sample(at).unwrap();
    assert_eq!(span.density, 0.);
    assert!(
        ((span.bed_z - span.surface_z) * 0.25 - f64::from(jets[0].water()) / f64::from(FULL)).abs()
            < 1e-10
    );
    assert!(span.surface_z < at.z && span.bed_z > at.z);
    assert!(span.velocity.x < 0. && span.velocity.z > 0.);
    assert!(span.velocity.distance((b - a) * 4. / FluidWorld::STEP) < 1e-8);
}

#[test]
fn edge_columns_and_upper_layer_current_use_the_entire_domain() {
    use glam::DVec3;
    let centre = |p| DVec3::from_array(layout::origin(p).map(f64::from)) + 2.;
    let mut field = Field::default();
    let mut flux = Flux::default();
    flux.record([25, 32, 2], [25, 33, 2], FULL / 2);
    let far = [25, 33, 3];
    let near = [-6, -5, 3];
    field.refresh(
        &[(near, 1.), (far, 2.), ([-6, -4, 3], 1.), ([25, -5, 3], 1.)],
        &[],
        &flux,
    );
    assert_eq!(field.sample(centre(far)).unwrap().velocity, DVec3::Y * 15.);
    assert_eq!(field.sample(centre(near)).unwrap().velocity, DVec3::ZERO);
    for p in [
        [26, -5, 3],
        [26, 33, 3],
        [25, 34, 3],
        [-7, -5, 3],
        [-6, -6, 3],
    ] {
        assert!(field.sample(centre(p)).is_none());
    }
}

#[test]
fn checkpoint_validates_both_the_domain_and_the_face_budget() {
    let mut flux = Flux::default();
    flux.record([0, 0, 3], [1, 0, 3], FULL);
    flux.record([1, 0, 3], [2, 0, 3], FULL);
    assert!(flux.valid());
    flux.record([0, 0, 3], [1, 0, 3], 1);
    let record = pressure::save(
        &FluidWorld::default(),
        &[],
        &flux,
        &pressure::Pores::default(),
    )
    .unwrap();
    let (_, bytes) =
        FluidWorld::read_checkpoint(record.as_slice(), 0, 1, std::env::temp_dir()).unwrap();
    assert!(pressure::load(&bytes).is_err());
    let mut outside = Flux::default();
    outside.record([25, 1, 1], [26, 1, 1], 1);
    assert!(!outside.valid());
}

#[test]
fn velocity_only_updates_do_not_rebuild_the_surface_or_reuse_stale_push() {
    let (scene, _) = platform();
    let mut basin = Basin::new(&scene, None).unwrap();
    let surface = basin.surface();
    let at = glam::DVec3::from_array(layout::origin([20, 1, 5]).map(f64::from)) + 2.;
    let mut flux = Flux::default();
    flux.record([20, 1, 5], [21, 1, 5], FULL);
    basin.publish(false, Vec::new(), flux, 1, &Cells::new(), vec![]);
    assert!(basin.sample(at).unwrap().velocity.x > 0.);
    basin.publish(false, Vec::new(), Flux::default(), 2, &Cells::new(), vec![]);
    assert_eq!(basin.sample(at).unwrap().velocity, glam::DVec3::ZERO);
    assert!(Arc::ptr_eq(&surface, &basin.surface()));
    let mut world = FluidWorld::default();
    open_panel(&mut world, 0);
    let mut jets = Vec::new();
    pressure::step(&mut world, &mut jets);
    basin.publish(false, jets, Flux::default(), 3, &Cells::new(), vec![]);
    assert!(basin.state().airborne > 0);
    basin.publish(false, Vec::new(), Flux::default(), 4, &Cells::new(), vec![]);
    assert_eq!(basin.state().airborne, 0);
}

#[test]
fn a_full_cistern_has_room_to_displace_water_under_the_rim() {
    let (scene, id) = platform();
    let mut w = FluidWorld::for_grid(DOMAIN);
    Stone::sample(id, scene.grid(id).unwrap(), &mut w, true).unwrap();
    let initial = w.inventory();
    let p = [20, 10, 0];
    w.move_solid(&Cells::new(), &[p].into(), 64).unwrap();
    assert_eq!(w.inventory(), initial);
    assert_eq!(w.sample([20, 10, -1]).unwrap().water, FULL);
    assert!(w.sample([20, -1, -1]).is_none());
    assert!(w.sample([10, 10, -1]).is_none());
    w.move_solid(&[p].into(), &Cells::new(), 0).unwrap();
    w.tick();
    let record = (
        true,
        pressure::save(&w, &[], &Flux::default(), &pressure::Pores::default()).unwrap(),
    );
    let mut resumed = Basin::new(&scene, Some(&record)).unwrap();
    for _ in 0..10 {
        resumed.advance(&scene, false).unwrap();
        assert_eq!(resumed.state().total, initial.water);
    }
}

#[test]
fn the_wetted_perimeter_supports_a_displacing_body_without_filling_a_dry_storey() {
    use glam::DVec3;
    let mut field = Field::default();
    let mut mask = Cells::new();
    for x in 3..=5 {
        for y in 3..=5 {
            for z in [4, 8, 9] {
                mask.insert([x, y, z]);
            }
        }
    }
    let runs = [
        ([2, 4, 9], 1.5),
        ([6, 4, 9], 1.5),
        ([4, 2, 9], 1.5),
        ([4, 6, 9], 1.5),
    ];
    field.refresh(&runs, &[], &Flux::default());
    field.support(&mask);
    let at = DVec3::from_array(layout::origin([4, 4, 9]).map(f64::from)) + 2.;
    let water = field.sample(at).unwrap();
    assert_eq!((water.surface_z, water.bed_z), (154., 160.));
    assert!(field.sample(at - DVec3::Z * 20.).unwrap().surface_z >= 154.);
    assert!(field.sample(at - DVec3::X * 12.).is_none());
}

#[test]
fn a_moving_plug_raises_the_cistern_and_releases_the_same_cells_after_reload() {
    use glam::{DQuat, DVec3, IVec3};
    use roxlap_physics::{BodyState, VoxelVolume};
    let (scene, _) = platform();
    let mut basin = Basin::new(&scene, None).unwrap();
    let total = basin.state().total;
    let mut v = VoxelVolume::default();
    v.set_voxel(IVec3::ZERO, Some(roxlap_scene::VoxColor(0x80ff_ffff)));
    let shape = v.bake(DVec3::splat(0.5), 4.).unwrap().unwrap();
    let cell = [20, 10, 2];
    let position = DVec3::from_array(layout::origin(cell).map(f64::from)) + 2.;
    let state = BodyState {
        position,
        rotation: DQuat::IDENTITY,
        velocity: DVec3::ZERO,
        sleeping: true,
        suspended: false,
    };
    for _ in 0..3 {
        basin
            .advance_with_solids(&scene, false, [(dummy_body(), state, &shape)].into_iter())
            .unwrap();
    }
    assert_eq!(basin.state().total, total);
    let record = basin.save().unwrap();
    let (world, _) =
        FluidWorld::read_checkpoint(record.1.as_slice(), DOMAIN, 1, std::env::temp_dir()).unwrap();
    assert!(world.is_solid(cell));
    assert!(
        layout::domain()
            .filter(|p| p[2] < 0)
            .any(|p| world.sample(p).is_some_and(|f| f.water > 0))
    );
    let mut copy = Basin::new(&scene, Some(&record)).unwrap();
    assert_eq!(copy.surface(), basin.surface());
    assert_eq!(copy.sample(position).unwrap().bed_z, 144.);
    for _ in 0..6 {
        basin.advance(&scene, false).unwrap();
        copy.advance(&scene, false).unwrap();
        assert_eq!(copy.surface(), basin.surface());
        assert_eq!(copy.state().total, total);
    }
    let bytes = copy.save().unwrap().1;
    let (world, _) =
        FluidWorld::read_checkpoint(bytes.as_slice(), DOMAIN, 1, std::env::temp_dir()).unwrap();
    assert!(!world.is_solid(cell));
    assert!(world.sample(cell).unwrap().water > 0);
}

pub(super) fn dummy_body() -> BodyId {
    PhysicsWorld::new(roxlap_physics::Config::default())
        .unwrap()
        .spawn(roxlap_physics::Body::ball(glam::DVec3::ZERO, 1., 1.))
        .unwrap()
}

#[test]
fn saving_a_completed_live_impact_applies_it_once_before_the_body_snapshot() {
    use glam::DVec3;
    use roxlap_physics::{Body, BuoyantVoxels, VoxelVolume};
    let (scene, id) = platform();
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let mut volume = VoxelVolume::default();
    volume.set_voxel(glam::IVec3::ZERO, Some(roxlap_scene::VoxColor(0x80ff_ffff)));
    let shape = volume.bake(DVec3::splat(0.5), 4.).unwrap().unwrap();
    let position = DVec3::from_array(layout::origin([10, 10, 5]).map(f64::from)) + 2.;
    let body = world
        .spawn(Body::cuboid(position, DVec3::splat(2.), 50.))
        .unwrap();
    let mut w = FluidWorld::for_grid(DOMAIN);
    Stone::sample(id, scene.grid(id).unwrap(), &mut w, true).unwrap();
    let bore = [[8, 10, 5], [9, 10, 5], [10, 10, 5]];
    w.add(bore[0], Species::Water, FULL);
    let jet = w.launch_jet(&bore, 39.24).unwrap();
    let record = pressure::save(&w, &[jet], &Flux::default(), &pressure::Pores::default()).unwrap();
    let mut basin = Basin::new(&scene, Some(&(true, record))).unwrap();
    let solid = BuoyantVoxels {
        body,
        shape: &shape,
        density: 420.,
    };
    basin
        .advance_world(&scene, true, &mut world, [solid].into_iter())
        .unwrap();
    assert_eq!(world.body(body).unwrap().velocity, DVec3::ZERO);
    let record = basin.save_world(&mut world, &scene).unwrap();
    let velocity = world.body(body).unwrap().velocity;
    assert!(velocity.x > 0.);
    basin.save_world(&mut world, &scene).unwrap();
    let mut loaded = Basin::new(&scene, Some(&record)).unwrap();
    loaded.save_world(&mut world, &scene).unwrap();
    assert_eq!(world.body(body).unwrap().velocity, velocity);
}

#[test]
fn the_winding_gallery_fills_the_well_then_overflows_behind_an_intact_dam() {
    let (mut scene, id) = platform();
    let mut basin = Basin::new(&scene, None).unwrap();
    let initial = basin.state().total;
    basin.cut_gallery(&mut scene, Gallery::Well);
    // Plug one elbow with a full cell. The well must stay completely dry.
    let bend = layout::origin([14, 8, 13]);
    let grid = scene.grid_mut(id).unwrap();
    block(grid, bend, bend.map(|v| v + layout::SIZE - 1), 0xff_ff_ff);
    // Keep the rim flush with the edge of the last excavated cell.
    let rim = glam::IVec3::from(layout::origin([13, 15, 10]));
    assert!(grid.voxel_solid(rim));
    assert!(!grid.voxel_solid(rim - glam::IVec3::X));
    let well = glam::DVec3::from_array(layout::origin([10, 16, 11]).map(f64::from)) + 2.;
    for _ in 0..180 {
        basin.advance(&scene, false).unwrap();
    }
    assert!(basin.sample(well).is_none());
    assert_eq!(basin.state().total, initial);
    basin.cut_gallery(&mut scene, Gallery::Well);
    for _ in 0..100 {
        basin.advance(&scene, false).unwrap();
    }
    let level = basin.sample(well).unwrap().surface_z;
    assert!((160.0..168.0).contains(&level), "{level}");
    assert_eq!(basin.state().floor, 0);
    let checkpoint = basin.save().unwrap();
    let mut restored = Basin::new(&scene, Some(&checkpoint)).unwrap();
    for _ in 0..320 {
        basin.advance(&scene, false).unwrap();
        restored.advance(&scene, false).unwrap();
        assert_eq!(restored.state(), basin.state());
        assert_eq!(basin.state().total, initial);
    }
    assert!(basin.state().floor > 0);
    assert_eq!(basin.state().airborne, 0);
    assert_eq!(restored.save().unwrap(), basin.save().unwrap());
}

#[test]
fn the_fork_fills_both_wells_before_surface_flow_and_survives_reload() {
    let (mut scene, _) = platform();
    let mut basin = Basin::new(&scene, None).unwrap();
    let total = basin.state().total;
    basin.cut_gallery(&mut scene, Gallery::Fork);
    for _ in 0..340 {
        basin.advance(&scene, false).unwrap();
    }
    let record = basin.save().unwrap();
    let wells = [[10, 16, 11], [5, 4, 11]]
        .map(|p| glam::DVec3::from_array(layout::origin(p).map(f64::from)) + 2.);
    for well in wells {
        let level = basin.sample(well).unwrap().surface_z;
        assert!((160.0..168.0).contains(&level), "{level}");
    }
    assert_eq!(basin.state().floor, 0);
    let mut loaded = Basin::new(&scene, Some(&record)).unwrap();
    for _ in 0..320 {
        basin.advance(&scene, false).unwrap();
        loaded.advance(&scene, false).unwrap();
        assert_eq!(loaded.state(), basin.state());
        assert_eq!(basin.state().total, total);
    }
    assert!(basin.state().floor > 0);
    assert_eq!(loaded.save().unwrap(), basin.save().unwrap());
}

#[test]
fn the_fork_cuts_two_octagonal_wells_without_breaking_their_rims() {
    let (mut scene, id) = platform();
    let grid = scene.grid_mut(id).unwrap();
    layout::cut_gallery(grid, Gallery::Fork);
    for [x, y] in [[10, 16], [5, 4]] {
        for dx in -3_i32..=3 {
            for dy in -3_i32..=3 {
                let inside = dx.abs().max(dy.abs()) <= 2 && dx.abs() + dy.abs() <= 3;
                for z in [10, 11] {
                    let p = [x + dx, y + dy, z];
                    assert_eq!(layout::blocked(grid, p), !inside, "{p:?}");
                }
            }
        }
    }
}

#[test]
fn the_fork_survey_includes_the_sill_and_leaves_higher_outlets_to_the_jets() {
    for z in [layout::SILL - 1, layout::SILL] {
        let mut w = FluidWorld::default();
        for [x, y] in [[7, 6], [8, 6], [9, 6], [8, 7]] {
            let p = [x, y, z];
            w.set_open(p, true);
            w.add(p, Species::Water, FULL);
            if [x, y] != [8, 6] {
                let top = [x, y, z - 1];
                w.set_open(top, true);
                if x == 7 {
                    w.add(top, Species::Water, FULL);
                }
            }
        }
        survey(&mut w);
        assert_eq!(w.tick().pressure > 0, z == layout::SILL);
    }
}

#[test]
fn the_water_skin_spans_submerged_debris_but_stops_at_dry_shores_and_air_gaps() {
    let center = [4, 4, 9];
    let mask = Cells::from([center, [4, 4, 8], [4, 4, 4], [6, 4, 9]]);
    let mut w = FluidWorld::default();
    for x in 3..=5 {
        for z in [4, 7, 8, 9] {
            w.set_open([x, 4, z], true);
            if x != 4 && z >= 7 {
                w.add(
                    [x, 4, z],
                    Species::Water,
                    if z == 7 { FULL / 2 } else { FULL },
                );
            }
        }
    }
    w.add([4, 4, 7], Species::Water, FULL / 2);
    for p in &mask {
        w.set_open(*p, true);
    }
    w.move_solid(&Cells::new(), &mask, 0).unwrap();
    let initial = w.inventory();
    let page = surface::project(&w.evict(center).unwrap());
    let pages = BTreeMap::from([([0; 3], page)]);
    let mut surface = Surface::collect(&pages, vec![], 1);
    let mut field = Field::default();
    surface.prepare(&mut field, &Flux::default(), &mask);
    assert_eq!(surface.state.total, initial.water);
    assert_eq!(surface.sheet().len(), 3);
    for x in 3..=5 {
        assert!(
            surface.sheet().contains(&([x, 4, 9], 2.5)),
            "{:?}",
            surface.sheet()
        );
    }
}

#[test]
fn a_pin_hole_starts_at_the_actual_voxel_and_widens_without_losing_water() {
    let (mut scene, id) = platform();
    let mut basin = Basin::new(&scene, None).unwrap();
    let total = basin.state().total;
    let cut = |s: &mut Scene, x, y| {
        s.grid_mut(id)
            .unwrap()
            .set_rect([-75, 7, 141].into(), [x, y, 141].into(), None);
    };
    cut(&mut scene, -65, 7);
    for _ in 0..50 {
        basin.advance(&scene, false).unwrap();
    }
    assert_eq!(basin.state().released, 0);
    cut(&mut scene, -64, 7);
    for _ in 0..32 {
        basin.advance(&scene, false).unwrap();
    }
    let narrow = basin.state();
    assert!(narrow.airborne > 0, "{narrow:?}");
    assert_eq!(narrow.total, total);
    let save = basin.save().unwrap();
    let mut copy = Basin::new(&scene, Some(&save)).unwrap();
    for _ in 0..64 {
        basin.advance(&scene, false).unwrap();
        copy.advance(&scene, false).unwrap();
        assert_eq!(copy.state(), basin.state());
    }
    assert!(basin.state().floor > 0);
    assert_eq!(basin.save().unwrap(), copy.save().unwrap());
    cut(&mut scene, -64, 9);
    for _ in 0..60 {
        basin.advance(&scene, false).unwrap();
    }
    assert!(basin.state().airborne > narrow.airborne);
    scene
        .grid_mut(id)
        .unwrap()
        .set_rect([-75, 6, 140].into(), [-64, 9, 143].into(), None);
    for _ in 0..90 {
        basin.advance(&scene, false).unwrap();
        assert_eq!(basin.state().total, total);
    }
}

#[test]
fn a_sideways_pin_jet_keeps_a_right_handed_basis_and_its_water_volume() {
    use glam::Vec3;
    let mut w = FluidWorld::default();
    let bore = [[1, 0, 3], [1, 1, 3]];
    for p in bore {
        w.set_open(p, true);
    }
    w.add(bore[0], Species::Water, FULL);
    let mut jet = w.launch_jet(&bore, 39.24).unwrap();
    assert!(pressure::pose(&jet).is_none());
    jet.advance(&mut w);
    let pose = pressure::pose(&jet).unwrap();
    let volume = Vec3::from_array(pose.right)
        .cross(pose.up.into())
        .dot(pose.forward.into());
    let expected = (jet.water() as f32 / FULL as f32) * 64.;
    assert!(
        (volume - expected).abs() < 0.00001,
        "{volume} vs {expected}"
    );
}

#[test]
fn exact_cut_masks_for_signed_chunks_preserve_the_face_and_bit_order() {
    let (mut scene, id) = platform();
    let grid = scene.grid_mut(id).unwrap();
    for p in [[17, 16, 5], [1, 14, 10], [-3, -2, 11], [18, 30, 11]] {
        let start = layout::origin(p);
        block(grid, start, start.map(|v| v + 3), 0xff_ff_ff);
        assert_eq!(layout::voids(grid, p), 0);
        for i in [0, 3, 7, 24, 46, 63] {
            let at = glam::IVec3::from(start) + glam::IVec3::new(i % 4, i / 4 % 4, i / 16);
            grid.set_rect(at, at, None);
            assert_eq!(layout::voids(grid, p), 1u64 << i);
            block(grid, at.into(), at.into(), 0xff_ff_ff);
        }
    }
}

#[test]
fn refined_records_reject_impossible_positions_and_preserve_dry_entrances() {
    let key = [17, 16, 5];
    let (mut scene, id) = platform();
    let at = glam::IVec3::from(layout::origin(key));
    let g = scene.grid_mut(id).unwrap();
    g.set_rect(at, at, None);
    let mut world = FluidWorld::for_grid(DOMAIN);
    let mut stone = Stone::sample(id, g, &mut world, true).unwrap();
    assert!(
        stone
            .restore(
                &mut world,
                pressure::Pores {
                    active: vec![[0, 0, 0]],
                    wet: vec![]
                }
            )
            .is_err()
    );
    assert!(
        stone
            .restore(
                &mut world,
                pressure::Pores {
                    active: vec![[17, 16, 4]],
                    wet: vec![]
                }
            )
            .is_err()
    );
    let mut record = pressure::Pores {
        active: vec![key],
        wet: vec![],
    };
    let encode = |pores: &pressure::Pores| {
        let save = pressure::save(&world, &[], &Flux::default(), pores).unwrap();
        FluidWorld::read_checkpoint(save.as_slice(), DOMAIN, 1, std::env::temp_dir())
            .unwrap()
            .1
    };
    assert_eq!(pressure::load(&encode(&record)).unwrap().2, record);
    record.wet.push(CutWater {
        voxel: [104, 0, 0],
        water: 1,
        heat: 0,
    });
    record.active.clear(); // Enlarged to an open cell just before saving.
    assert!(pressure::load(&encode(&record)).is_err());
    record.wet[0].voxel = [70, 65, 21];
    assert_eq!(pressure::load(&encode(&record)).unwrap().2, record);
    let mut legacy = pressure::Pores::default();
    assert!(encode(&legacy).is_empty());
    legacy.active.push(key);
    assert_eq!(pressure::load(&encode(&legacy)).unwrap().2, legacy);
    let mut s = Surface::default();
    s.add_cuts(vec![
        CutWater {
            voxel: [59, 0, 0],
            water: 103,
            heat: 0,
        },
        CutWater {
            voxel: [60, 0, 0],
            water: 5,
            heat: 0,
        },
    ]);
    assert_eq!(s.state.total, 108);
    assert_eq!(s.state.released, 103);
}

#[test]
fn the_bulk_survey_matches_each_voxel_in_the_dam_and_the_stairs() {
    let (mut scene, id) = platform();
    let g = scene.grid_mut(id).unwrap();
    layout::cut_gallery(g, Gallery::Fork);
    let mut domain = layout::domain().collect::<std::collections::BTreeSet<_>>();
    for (p, mask) in layout::masks(g) {
        assert!(domain.remove(&p));
        let base = glam::IVec3::from(layout::origin(p));
        assert_eq!(
            mask,
            CutCells::mask(|q| !g.voxel_solid(base + glam::IVec3::from(q))),
            "{p:?}"
        );
    }
    assert!(domain.is_empty());
}

#[test]
fn the_survey_handles_a_maximally_fragmented_vertical_column() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).unwrap();
    let [x, y, _] = layout::origin([1, 1, 0]);
    for z in (0..256).step_by(2) {
        grid.set_voxel([x, y, z].into(), Some(roxlap_scene::VoxColor(0x80ff_ffff)));
    }
    // A neighbouring run extending to the chunk bottom has no trailing
    // sentinel. Never read old spans left in the scratch buffer.
    block(grid, [x + 1, y, 169], [x + 1, y, 255], 0xff_ff_ff);
    for z in 0..12 {
        assert_eq!(layout::voids(grid, [1, 1, z]), !(1 | (1 << 32)));
    }
}
