use super::*;
use glam::{DQuat, DVec3, IVec3};
use roxlap_fluids::flow::{FULL, Species};
use roxlap_physics::VoxelVolume;
use roxlap_scene::VoxColor;

fn block(at: Pos, cells: &[IVec3], scale: f64) -> Solid {
    let mut v = VoxelVolume::default();
    for &p in cells {
        v.set_voxel(p, Some(VoxColor(0x80ff_ffff)));
    }
    Solid {
        id: super::super::tests::dummy_body(),
        position: DVec3::from_array(layout::origin(at).map(f64::from)) + 2.,
        rotation: DQuat::IDENTITY,
        shape: v.bake(DVec3::splat(0.5), scale).unwrap().unwrap(),
    }
}

fn line() -> FluidWorld {
    let mut w = FluidWorld::default();
    for x in -2..=2 {
        w.set_open([x, 0, 9], true);
    }
    w
}

#[test]
fn the_union_of_rotated_solids_keeps_holes_and_vacates_the_previous_pose() {
    let mut w = line();
    let mut state = Obstacles::default();
    let mut item = block([-1, 0, 9], &[IVec3::ZERO, 2 * IVec3::Y], 4.);
    item.rotation = DQuat::from_rotation_z(-std::f64::consts::FRAC_PI_2);
    w.add([-1, 0, 9], Species::Water, FULL);
    let initial = w.inventory();
    let mut jets = vec![];
    state
        .update(&mut w, &[item.clone(), item.clone()], &mut jets)
        .unwrap();
    assert_eq!(*state.mask, Cells::from([[-1, 0, 9], [1, 0, 9]]));
    assert!(w.is_solid([-1, 0, 9]) && w.is_solid([1, 0, 9]));
    assert_eq!(w.sample([-2, 0, 9]).unwrap().water, FULL);
    assert_eq!(w.inventory(), initial);
    item.position.x += 4.;
    state.update(&mut w, &[item], &mut jets).unwrap();
    assert_eq!(*state.mask, Cells::from([[0, 0, 9], [2, 0, 9]]));
    assert!(!w.is_solid([-1, 0, 9]));
    state.update(&mut w, &[], &mut jets).unwrap();
    assert!(state.mask.is_empty());
    assert!(w.connected([0, 0, 9], [1, 0, 9]));
    assert_eq!(w.inventory(), initial);
}

#[test]
fn rejecting_an_impossible_move_cannot_strand_a_phantom_wall() {
    let mut w = line();
    let mut state = Obstacles::default();
    let mut rock = block([-2, 0, 9], &[IVec3::ZERO], 4.);
    state
        .update(&mut w, std::slice::from_ref(&rock), &mut vec![])
        .unwrap();
    w.add([2, 0, 9], Species::Water, FULL);
    w.set_gate([1, 0, 9], [2, 0, 9], false);
    rock.position.x += 16.;
    state
        .update(&mut w, std::slice::from_ref(&rock), &mut vec![])
        .unwrap();
    assert!(state.mask.is_empty());
    assert!(w.connected([-2, 0, 9], [-1, 0, 9]));
    assert_eq!(w.sample([2, 0, 9]).unwrap().water, FULL);
    w.set_gate([1, 0, 9], [2, 0, 9], true);
    state.update(&mut w, &[rock], &mut vec![]).unwrap();
    assert!(w.is_solid([2, 0, 9]));
    assert_eq!(w.sample([1, 0, 9]).unwrap().water, FULL);
}

#[test]
fn a_plug_in_the_neck_redirects_the_current_and_removal_restores_both_paths() {
    let mut w = line();
    for y in 1..=3 {
        w.set_open([0, y, 9], true);
    }
    let mut state = Obstacles::default();
    let rock = block([1, 0, 9], &[IVec3::ZERO], 4.);
    state.update(&mut w, &[rock], &mut vec![]).unwrap();
    w.add([-2, 0, 9], Species::Water, FULL);
    for _ in 0..15 {
        w.tick();
    }
    assert!(w.sample([0, 3, 9]).unwrap().water > 0);
    assert_eq!(w.sample([2, 0, 9]).unwrap().water, 0);
    state.update(&mut w, &[], &mut vec![]).unwrap();
    for _ in 0..15 {
        w.tick();
    }
    assert!(w.sample([2, 0, 9]).unwrap().water > 0);
    assert_eq!(w.inventory().water, u64::from(FULL));
}

#[test]
fn an_intercepted_jet_cannot_end_up_inside_a_moving_wall() {
    let mut w = line();
    let inlet = [-2, 0, 9];
    let hit = [0, 0, 9];
    w.add(inlet, Species::Water, FULL);
    let initial = w.inventory();
    let energy = w.total_energy();
    let mut jet = w.launch_jet(&[inlet, [-1, 0, 9], hit], 39.24).unwrap();
    jet.advance(&mut w);
    let mut jets = vec![jet];
    let mut state = Obstacles::default();
    let plug = block(hit, &[IVec3::ZERO], 4.);
    state.update(&mut w, &[plug], &mut jets).unwrap();
    assert!(jets.is_empty());
    assert!(w.is_solid(hit));
    assert_eq!(w.inventory(), initial);
    assert_eq!(w.total_energy(), energy);
}

#[test]
fn a_shallow_draft_occupies_one_quarter_of_a_patch_and_overlap_counts_once() {
    let mut w = line();
    for x in 0..=1 {
        w.set_open([x, 1, 9], true);
    }
    let mut raster = raster::Raster::default();
    let sheet: Vec<_> = (0..8)
        .flat_map(|x| (0..8).map(move |y| IVec3::new(x, y, 0)))
        .collect();
    let mut raft = block([0, 0, 9], &sheet, 1.);
    raft.position -= DVec3::splat(1.5);
    let one = raster.capture(&w, &[raft.clone(), raft.clone()], &Cells::new());
    assert_eq!(one, Cells::from([[0, 0, 9]]));
    let mut second = raft.clone();
    second.position.z += 1.;
    let two = raster.capture(&w, &[raft, second], &one);
    assert_eq!(two, Cells::from([[0, 0, 9], [1, 1, 9]]));
}

#[test]
fn the_previous_mask_holds_partial_cells_and_never_opens_terrain() {
    let mut w = line();
    let mut raster = raster::Raster::default();
    let at = [0, 0, 9];
    let mut chip = block(at, &[IVec3::ZERO], 2.);
    let held = Cells::from([at]);
    assert!(
        raster
            .capture(&w, std::slice::from_ref(&chip), &Cells::new())
            .is_empty()
    );
    assert_eq!(raster.capture(&w, std::slice::from_ref(&chip), &held), held);
    chip.position.x -= 1000.;
    assert!(raster.capture(&w, &[chip], &held).is_empty());
    w.set_open(at, false);
    let rock = block(at, &[IVec3::ZERO], 4.);
    assert!(raster.capture(&w, &[rock], &Cells::new()).is_empty());
}

#[test]
fn a_failed_survey_restores_the_mask_and_the_stored_water() {
    let mut w = line();
    let mut state = Obstacles::default();
    let at = [0, 0, 9];
    let rock = block(at, &[IVec3::ZERO], 4.);
    w.add(at, Species::Water, FULL);
    state.update(&mut w, &[rock], &mut vec![]).unwrap();
    let result: io::Result<()> = state.without_mask(&mut w, |w| {
        assert!(w.sample(at).is_some());
        Err(io::Error::other("aborted survey"))
    });
    assert!(result.is_err());
    assert!(w.is_solid(at));
    assert_eq!(w.inventory().water, u64::from(FULL));
}

#[test]
fn a_parked_jet_gets_room_to_drain_without_a_second_push() {
    let mut w = line();
    let inlet = [-2, 0, 9];
    let at = [0, 0, 9];
    w.add(inlet, Species::Water, FULL);
    let jet = w.launch_jet(&[inlet, [-1, 0, 9], at], 39.24).unwrap();
    let dose = jet.water();
    let mut jets = vec![jet];
    w.add(at, Species::Water, FULL);
    let mut state = Obstacles::default();
    let plug = block(at, &[IVec3::ZERO], 4.);
    let first = state
        .update(&mut w, std::slice::from_ref(&plug), &mut jets)
        .unwrap();
    assert_eq!(first.len(), 1);
    assert_eq!(state.pushes(first).len(), 1);
    assert_eq!(jets[0].water(), dose);
    assert!(!w.is_solid(at));
    w.take(at, Species::Water, dose);
    assert!(state.update(&mut w, &[plug], &mut jets).unwrap().is_empty());
    assert!(jets.is_empty());
    assert!(w.is_solid(at));
}

#[test]
fn a_cell_of_water_hits_an_equal_mass_at_the_world_space_centre() {
    let point = [10.5, 7.5, 3.5];
    let centre = DVec3::from_array(layout::origin([10, 7, 3]).map(f64::from)) + 2.;
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let body = world
        .spawn(roxlap_physics::Body::ball(centre, 2., 15.625))
        .unwrap();
    let impact = JetImpact {
        point,
        solid: [10, 7, 3],
        velocity: [-10., 0., 0.],
        water: FULL,
    };
    Push(body, impact).apply(&mut world).unwrap();
    let delta = world.body(body).unwrap().velocity;
    assert!(delta.distance(-DVec3::X * 20.) < 1e-8);
}

#[test]
fn a_fast_parcel_is_intercepted_at_its_current_cell_after_crossing_a_face() {
    let mut w = line();
    let at = [1, 0, 9];
    for z in 0..=9 {
        w.set_open([-2, 0, z], true);
        w.add([-2, 0, z], Species::Water, FULL);
    }
    let mut jet = w
        .launch_jet(&[[-2, 0, 9], [-1, 0, 9], [0, 0, 9]], 39.24)
        .unwrap();
    jet.advance(&mut w);
    jet.advance(&mut w);
    assert_eq!(jet.segment()[1][0].floor(), 1.);
    let mut jets = vec![jet];
    let mut state = Obstacles::default();
    let plug = block(at, &[IVec3::ZERO], 4.);
    let hits = state.update(&mut w, &[plug], &mut jets).unwrap();
    assert_eq!(hits.len(), 1);
    assert!(w.is_solid(at));
}

#[test]
fn an_oblique_beam_leaves_the_corners_of_its_bounding_box_open() {
    let mut w = line();
    for x in -1..=3 {
        for y in -1..=3 {
            w.set_open([x, y, 9], true);
        }
    }
    let mut beam = block([0, 0, 9], &[IVec3::ZERO, IVec3::X, 2 * IVec3::X], 4.);
    beam.rotation = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_4);
    let mut state = Obstacles::default();
    state.update(&mut w, &[beam], &mut vec![]).unwrap();
    // The tip covers exactly 12 of 64 samples, the entry threshold here.
    assert_eq!(*state.mask, Cells::from([[0, 0, 9], [1, 1, 9], [2, 2, 9]]));
    assert!(w.connected([0, 2, 9], [1, 2, 9]));
    assert!(w.connected([2, 0, 9], [2, 1, 9]));
}
