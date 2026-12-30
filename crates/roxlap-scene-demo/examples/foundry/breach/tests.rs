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
        assert_eq!(walls.holes(&scene), vec![cell]);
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
    let (advance, result) = apply(&mut world, Command::Step(vec![[0; 3]]), &mut Vec::new());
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
    assert_eq!(pressure::save(&w, &[]).unwrap(), record);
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
    let record = basin.save().unwrap();
    let mut copy = Basin::new(&scene, Some(&record)).unwrap();
    for _ in 0..40 {
        assert_eq!(basin.state().total, total);
        assert_eq!(copy.surface(), basin.surface());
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
    let record = pressure::save(&w, &jets).unwrap();
    let (_, bytes) =
        FluidWorld::read_checkpoint(record.as_slice(), 0, 1, std::env::temp_dir()).unwrap();
    assert_eq!(pressure::load(&bytes).unwrap(), jets);
    jets.push(jets[0].clone());
    assert!(pressure::load(&bincode::options().serialize(&jets).unwrap()).is_err());
}

#[test]
fn an_oversized_flight_record_is_rejected_before_decoding() {
    let bad = vec![0; (1 << 20) + 1];
    let error = pressure::load(&bad).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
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
    let holes = walls.holes(&scene);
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
    let mut jets = vec![];
    let mut step = |scene: &Scene, w: &mut FluidWorld| {
        let (_, reply) = apply(w, Command::Step(walls.holes(scene)), &mut jets);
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
    let mut jets = vec![];
    for _ in 0..120 {
        let (_, reply) = apply(&mut w, Command::Step(walls.holes(&scene)), &mut jets);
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
    let record = (true, pressure::save(&old, &[]).unwrap());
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
    let (_, reply) = apply(&mut w, Command::Step(vec![to]), &mut vec![]);
    reply.unwrap();
    assert_eq!(w.tick().pressure, u64::from(FULL / 2));
    assert_eq!(w.sample(to).unwrap().water, FULL / 2);
}
