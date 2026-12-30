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
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    layout::build(g);
    block(g, [-75, -58, 120], [-68, 57, 159], 0xff_ff_ff);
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
    let rows = [0, layout::DIMS[1] - 1];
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
