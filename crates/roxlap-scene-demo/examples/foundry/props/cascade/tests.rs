use super::*;
use roxlap_physics::Config;

#[test]
fn the_first_structural_pieces_start_at_rest() {
    let (mut scene, chips, mut arcade) = Arcade::build().unwrap();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let mut works = Works::default();
    let start = std::time::Instant::now();
    for tick in 0.. {
        assert!(start.elapsed().as_secs() < 30, "no falling structure");
        arcade
            .step(&mut world, &mut scene, &mut works, &chips, tick == 0)
            .unwrap();
        let ids = works.bodies(crate::props::Kind::DEBRIS);
        if !ids.is_empty() {
            for id in ids {
                assert_eq!(world.body(id).unwrap().velocity, DVec3::ZERO);
            }
            return;
        }
        if arcade.pending() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

#[test]
fn the_notch_grows_from_the_stressed_edge_and_keeps_the_stump() {
    let (mut scene, _, arcade) = Arcade::build().unwrap();
    let g = scene.grid_mut(arcade.grid).unwrap();
    assert!(arcade.model.loose().is_empty());
    assert!(arcade.model.bearings().iter().all(|b| b.utilization < 1.));
    g.set_rect(IVec3::new(X - 3, -3, 133), IVec3::new(X - 3, 3, 137), None);
    let shallow = Masonry::solve(snapshot(g), foundation).unwrap();
    assert!(shallow.bearings().iter().all(|b| b.utilization < 1.));
    notch(g);
    let revision = g.mutation_counter();
    notch(g);
    assert_eq!(revision, g.mutation_counter());
    let cut = Masonry::solve(snapshot(g), foundation).unwrap();
    let worst = cut
        .bearings()
        .iter()
        .max_by(|a, b| a.utilization.total_cmp(&b.utilization))
        .unwrap();
    assert!(worst.utilization > 1.);
    assert_eq!(worst.peak.x, X - 1);
    assert!((133..=137).contains(&worst.peak.z));
    assert_eq!(worst.contacts().len(), 28);
    assert!(worst.crack().count() < 28);
    assert!(spall(worst, g).all(|(p, _)| p.z <= 137 && p.y.abs() <= 3));
}

#[test]
fn an_off_centre_cut_loads_its_neighbours_and_a_cut_base_interrupts_the_path() {
    let (mut scene, _, mut arcade) = Arcade::build().unwrap();
    let g = scene.grid_mut(arcade.grid).unwrap();
    let y = center(1);
    g.set_rect(
        IVec3::new(X - 6, y - 5, 156),
        IVec3::new(X + 5, y + 5, 156),
        None,
    );
    arcade.model = Masonry::solve(snapshot(g), foundation).unwrap();
    assert!(arcade.gauge(1).is_none());
    assert!(arcade.gauge(0).unwrap().utilization > 1.);
    assert!(arcade.gauge(2).unwrap().utilization > 1.);
    assert!(arcade.gauge(3).unwrap().utilization < 1.);
    assert!(
        arcade
            .model
            .loose()
            .iter()
            .all(|p| p.z < 156 && (p.y - y).abs() <= 5)
    );
    assert!(!arcade.model.loose().is_empty());
}

#[test]
fn a_repair_cancels_both_stale_measurements_and_uncommitted_cuts() {
    let (mut scene, chips, mut arcade) = Arcade::build().unwrap();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let mut works = Works::default();
    let mut tick = |arcade: &mut Arcade, scene: &mut Scene, trigger| {
        arcade
            .step(&mut world, scene, &mut works, &chips, trigger)
            .unwrap();
        if arcade.pending() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };
    for cancel_during_analysis in [true, false] {
        tick(&mut arcade, &mut scene, true);
        assert!(arcade.analysis.is_some());
        if !cancel_during_analysis {
            let start = std::time::Instant::now();
            while arcade.job.is_none() {
                assert!(start.elapsed().as_secs() < 30);
                tick(&mut arcade, &mut scene, false);
            }
        }
        scene.grid_mut(arcade.grid).unwrap().set_rect(
            IVec3::new(X - 3, -3, 133),
            IVec3::new(X - 2, 3, 137),
            Some(crate::architecture::paint(0xaabbcc)),
        );
        let start = std::time::Instant::now();
        while arcade.pending() {
            assert!(start.elapsed().as_secs() < 30);
            tick(&mut arcade, &mut scene, false);
        }
        for _ in 0..120 {
            tick(&mut arcade, &mut scene, false);
        }
        assert!(!arcade.pending());
        assert_eq!(arcade.standing(), 7);
        assert_eq!(arcade.gauge(3).unwrap().damage(), 0.);
    }
    assert_eq!(works.fragments(), 0);
}
