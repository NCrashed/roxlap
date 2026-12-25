use super::*;
use crate::architecture::paint;
use roxlap_physics::Config;

#[test]
fn notch_fails_at_the_damaged_course_and_keeps_the_base() {
    let (mut scene, chips, mut arcade) = Arcade::build().unwrap();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let mut works = Works::default();
    let start = std::time::Instant::now();
    for tick in 0..400 {
        arcade
            .step(&mut world, &mut scene, &mut works, &chips, tick == 0)
            .unwrap();
        if arcade.standing() == 6 {
            break;
        }
        assert!(start.elapsed().as_secs() < 8);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let g = scene.grid(arcade.grid).unwrap();
    assert_eq!(arcade.standing(), 6);
    assert!(!g.voxel_solid(IVec3::new(X, 0, 135)));
    assert!(g.voxel_solid(IVec3::new(X, 0, 141)));
    assert!(g.voxel_solid(IVec3::new(X, 20, 135)));
    assert!(works.fragments() > 0);
}

#[test]
fn unloading_an_arch_cancels_the_pending_failure_without_touching_its_pier() {
    let (mut scene, chips, mut arcade) = Arcade::build().unwrap();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let mut works = Works::default();
    for tick in 0..120 {
        arcade
            .step(&mut world, &mut scene, &mut works, &chips, tick == 0)
            .unwrap();
        if arcade.pending() {
            break;
        }
    }
    assert!(arcade.pending());
    // Remove the weight on both sides while the cut is being prepared.
    let g = scene.grid_mut(arcade.grid).unwrap();
    g.set_rect(
        IVec3::new(X - 7, -19, 87),
        IVec3::new(X + 6, 19, CAP - 1),
        None,
    );
    for _ in 0..120 {
        arcade
            .step(&mut world, &mut scene, &mut works, &chips, false)
            .unwrap();
    }
    assert!(!arcade.pending());
    assert_eq!(arcade.standing(), 7);
    assert_eq!(works.fragments(), 0);
    assert!(matches!(
        arcade.graph.states()[3],
        MemberState::Carrying { damage: 0., .. }
    ));
}

#[test]
fn a_shallow_cut_survives_and_an_off_centre_cut_starts_on_its_own_pier() {
    let (mut scene, chips, mut arcade) = Arcade::build().unwrap();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let mut works = Works::default();
    let y = center(1);
    let at = IVec3::new(X - 3, y - 3, 124);
    for (extent, fails) in [(IVec3::new(0, 2, 0), false), (IVec3::new(1, 6, 0), true)] {
        scene
            .grid_mut(arcade.grid)
            .unwrap()
            .set_rect(at, at + extent, None);
        for _ in 0..120 {
            arcade
                .step(&mut world, &mut scene, &mut works, &chips, false)
                .unwrap();
            if arcade.pending() {
                break;
            }
        }
        assert_eq!(arcade.pending(), fails);
    }
    assert!(arcade.graph.states()[1].failed());
    assert!(!arcade.graph.states()[3].failed());
    scene.grid_mut(arcade.grid).unwrap().set_rect(
        at,
        at + IVec3::new(1, 6, 0),
        Some(paint(0xaabbcc)),
    );
    arcade
        .step(&mut world, &mut scene, &mut works, &chips, false)
        .unwrap();
    assert!(!arcade.pending());
}

#[test]
fn severing_the_plinth_disables_the_load_path() {
    let (mut scene, _, arcade) = Arcade::build().unwrap();
    let g = scene.grid_mut(arcade.grid).unwrap();
    let intact = pier_load(g, 2).0.unwrap();
    let y = center(2);
    g.set_rect(
        IVec3::new(X - 6, y - 5, 156),
        IVec3::new(X + 5, y + 5, 156),
        None,
    );
    let (load, crack) = pier_load(g, 2);
    assert!(load.is_none());
    assert_eq!(crack, Some(156));
    assert_eq!(pier_load(g, 4).0.unwrap().capacity_n, intact.capacity_n);
}

#[test]
fn the_notch_removes_two_layers_and_weakens_only_the_cut_section() {
    let (mut scene, _, arcade) = Arcade::build().unwrap();
    let load = arcade.loads[3].unwrap();
    assert_eq!(load.capacity_n, 42. * 27.);
    assert_eq!(load.mass_kg, 2298. * DEBRIS_KG_PER_CELL);
    arcade.notch(&mut scene);
    let g = scene.grid(arcade.grid).unwrap();
    let (load, crack) = pier_load(g, 3);
    let load = load.unwrap();
    assert_eq!(crack, Some(133));
    assert_eq!(load.capacity_n, 28. * 27.);
    assert_eq!(load.mass_kg, 2228. * DEBRIS_KG_PER_CELL);
    let revision = g.mutation_counter();
    arcade.notch(&mut scene);
    assert_eq!(
        scene.grid(arcade.grid).unwrap().mutation_counter(),
        revision
    );
}

#[test]
fn the_crushed_joint_separates_two_halves_above_the_cut() {
    let action = |dx, z| split(IVec3::new(X + dx, 0, z), 135);
    assert_eq!(action(-1, 133), FractureAction::Detach(0));
    assert_eq!(action(0, 133), FractureAction::Detach(1));
    for z in [CAP, 112, 126, 134, 135] {
        assert_eq!(action(0, z), FractureAction::Crush);
    }
}

#[test]
fn the_last_cell_distinguishes_a_destroyed_member_from_an_overloaded_one() {
    let (mut scene, _, arcade) = Arcade::build().unwrap();
    let g = scene.grid_mut(arcade.grid).unwrap();
    g.set_rect(IVec3::new(X - 7, -5, 87), IVec3::new(X + 6, 19, CAP), None);
    assert!(matches!(pier_load(g, 3), (None, None)));
    assert!(span_load(g, 3).is_none());
    let p = IVec3::new(X, 0, CAP);
    let q = IVec3::new(X, 1, CAP - 1);
    g.set_rect(p, p, Some(paint(0xaabbcc)));
    g.set_rect(q, q, Some(paint(0xaabbcc)));
    let (load, crack) = pier_load(g, 3);
    assert_eq!(crack, Some(CAP));
    assert_eq!(load.unwrap().capacity_n, 27.);
    assert_eq!(span_load(g, 3).unwrap().mass_kg, DEBRIS_KG_PER_CELL);
}
