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
            .step(&mut world, &mut scene, &mut works, &chips, &[], tick == 0)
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
    let (mut scene, chips, arcade) = Arcade::build().unwrap();
    let Site::Aqueduct(stone) = arcade.patches[0].site else {
        unreachable!()
    };
    let g = scene.grid_mut(arcade.grid).unwrap();
    assert!(arcade.patches[0].model.loose().is_empty());
    assert!(
        arcade.patches[0]
            .model
            .bearings()
            .iter()
            .all(|b| b.utilization < 1.)
    );
    g.set_rect(IVec3::new(X - 3, -3, 133), IVec3::new(X - 3, 3, 137), None);
    let shallow = Masonry::solve(snapshot(g, stone), foundation).unwrap();
    assert!(shallow.bearings().iter().all(|b| b.utilization < 1.));
    notch(g, arcade.grid, &chips);
    let revision = g.mutation_counter();
    notch(g, arcade.grid, &chips);
    assert_eq!(revision, g.mutation_counter());
    let cut = Masonry::solve(snapshot(g, stone), foundation).unwrap();
    let worst = cut
        .bearings()
        .iter()
        .max_by(|a, b| a.utilization.total_cmp(&b.utilization))
        .unwrap();
    assert!(worst.utilization > 1.);
    assert_eq!(worst.peak.x, X - 1);
    // Contacts use the upper voxel. The top lip at 132 bears on row 133.
    assert!((132..=137).contains(&worst.peak.z));
    assert_eq!(worst.contacts().len(), 28);
    assert!(worst.crack().count() < 28);
    assert!(spall(worst, g, stone).all(|(p, _)| p.z <= 137 && p.y.abs() <= 3));
    // A chip must stop at a void, even when the same stone continues beyond it.
    let gap = worst.peak - IVec3::Z;
    g.set_rect(gap, gap, None);
    assert!(g.voxel_solid(gap - IVec3::Z));
    let mut edge = spall(worst, g, stone)
        .map(|(p, _)| p)
        .filter(|p| p.truncate() == gap.truncate());
    assert_eq!(edge.next(), Some(worst.peak));
    assert_eq!(edge.next(), None);
}

#[test]
fn an_off_centre_cut_loads_its_neighbours_and_a_cut_base_interrupts_the_path() {
    let (mut scene, _, mut arcade) = Arcade::build().unwrap();
    let Site::Aqueduct(stone) = arcade.patches[0].site else {
        unreachable!()
    };
    let g = scene.grid_mut(arcade.grid).unwrap();
    let y = center(1);
    g.set_rect(
        IVec3::new(X - 6, y - 5, 156),
        IVec3::new(X + 5, y + 5, 156),
        None,
    );
    arcade.patches[0].model = Masonry::solve(snapshot(g, stone), foundation).unwrap();
    assert!(arcade.gauge(1).is_none());
    assert!(arcade.gauge(0).unwrap().utilization > 1.);
    assert!(arcade.gauge(2).unwrap().utilization > 1.);
    assert!(arcade.gauge(3).unwrap().utilization < 1.);
    assert!(
        arcade.patches[0]
            .model
            .loose()
            .iter()
            .all(|p| p.z < 156 && (p.y - y).abs() <= 5)
    );
    assert!(!arcade.patches[0].model.loose().is_empty());
}

#[test]
fn a_repair_cancels_both_stale_measurements_and_uncommitted_cuts() {
    let (mut scene, chips, mut arcade) = Arcade::build().unwrap();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let mut works = Works::default();
    let mut tick = |arcade: &mut Arcade, scene: &mut Scene, trigger| {
        arcade
            .step(&mut world, scene, &mut works, &chips, &[], trigger)
            .unwrap();
        if arcade.pending() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };
    for cancel_during_analysis in [true, false] {
        tick(&mut arcade, &mut scene, true);
        assert!(arcade.patches[0].analysis.is_some());
        if !cancel_during_analysis {
            let start = std::time::Instant::now();
            while arcade.jobs.is_empty() {
                assert!(start.elapsed().as_secs() < 30);
                tick(&mut arcade, &mut scene, false);
            }
        }
        scene.grid_mut(arcade.grid).unwrap().set_rect(
            IVec3::new(X - 3, -3, 133),
            IVec3::new(X - 2, 3, 137),
            Some(crate::architecture::paint(0x00aa_bbcc)),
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

#[test]
fn the_same_cut_can_release_different_courses_of_the_same_piers() {
    // Removing the centre shaft leaves a pair of equally loaded cantilevers.
    let mut scene = masonry::build();
    let grid = scene.grids().next().unwrap().0;
    let g = scene.grid_mut(grid).unwrap();
    g.set_rect(IVec3::new(X - 6, -5, CAP), IVec3::new(X + 5, 5, FOOT), None);
    let mut heights = std::collections::BTreeSet::new();
    let mut profiles = std::collections::BTreeSet::new();
    for seed in 0..4 {
        let stone = Sandstone(seed);
        let model = Masonry::solve(snapshot(g, stone), foundation).unwrap();
        for y in [-20, 20] {
            let b = model
                .bearings()
                .iter()
                .filter(|b| (b.peak.y - y).abs() <= 5 && (CAP..FOOT).contains(&b.peak.z))
                .max_by(|a, b| a.utilization.total_cmp(&b.utilization))
                .unwrap();
            assert!(b.utilization > 1.);
            assert_eq!(b.peak.y, y - 3 * y.signum());
            heights.insert(b.peak.z);
            let mut shape: Vec<_> = spall(b, g, stone)
                .map(|(p, _)| (p.x - X, (p.y - y) * y.signum(), p.z - b.peak.z))
                .collect();
            shape.sort_unstable();
            profiles.insert(shape);
        }
    }
    assert!(heights.len() >= 3, "fracture heights {heights:?}");
    assert!(
        profiles.len() >= 5,
        "distinct fracture shapes {}",
        profiles.len()
    );
}

#[test]
fn reset_can_pin_the_stone_for_replays() {
    assert_eq!(Sandstone::new().unwrap(), Sandstone(0));
    assert_eq!(
        Sandstone::choose(["--cascade"], || 42).unwrap(),
        Sandstone(42)
    );
    assert_eq!(
        Sandstone::choose(["--tour", "out"], || 42).unwrap(),
        Sandstone(0)
    );
    assert_eq!(
        Sandstone::choose(["--bench-demolition", "--masonry-seed=7"], || 42).unwrap(),
        Sandstone(7)
    );
    for mode in [
        "--capture",
        "--bench",
        "--bench-demolition",
        "--bench-fragments",
    ] {
        assert_eq!(Sandstone::choose([mode], || 42).unwrap(), Sandstone(0));
    }
    assert!(Sandstone::choose(["--masonry-seed=abc"], || 42).is_err());
}

#[test]
fn a_rebuilt_patch_keeps_its_strength_and_grain_until_reset() {
    let patch = |stone: Sandstone| {
        (113..152)
            .map(|z| {
                let at = IVec3::new(X, -20, z);
                let block = stone.at(at);
                assert_eq!(block.mass_kg, STONE.mass_kg);
                assert!(
                    (STONE.compression_n..=STONE.compression_n * 1.35)
                        .contains(&block.compression_n)
                );
                assert!((STONE.tension_n..=STONE.tension_n * 1.35).contains(&block.tension_n));
                (
                    block.compression_n,
                    block.tension_n,
                    stone.depth(at, at, false),
                )
            })
            .collect::<Vec<_>>()
    };
    let original = patch(Sandstone(11));
    let other = patch(Sandstone(12));
    assert!(
        original
            .iter()
            .zip(other)
            .any(|(a, b)| a.0 != b.0 && a.1 != b.1 && a.2 != b.2)
    );
    assert_eq!(original, patch(Sandstone(11)));
    assert!(original.windows(2).any(|p| p[0].0 != p[1].0));
}

#[test]
fn chips_taper_away_from_the_peak_with_local_variation() {
    let stone = Sandstone(0);
    let at = IVec3::new(X, 20, 125);
    let mut depths = std::collections::BTreeSet::new();
    for x in 0..64 {
        let p = at + IVec3::Y * x;
        let depth = stone.depth(p, p, false);
        assert_eq!(stone.depth(p, p, true), depth / 2);
        depths.insert(depth);
        assert_eq!(stone.depth(p + IVec3::X * 4, p, false), depth - 2);
        assert_eq!(stone.depth(p + IVec3::Y * 10, p, false), 4);
    }
    assert_eq!(depths, [7, 8, 9].into());
}

#[test]
fn a_released_block_crushes_a_narrow_foot_but_spares_a_wide_one() {
    use crate::{
        edit::{PIVOT, Volume},
        props::Kind,
    };
    use roxlap_physics::{Anchor, Impacts, VoxelVolume};
    use roxlap_scene::{GridTransform, VoxColor};
    let mut scene = Scene::new();
    let t = GridTransform::identity();
    let ground = scene.add_grid(t);
    let stone = VoxColor::rgb(192, 154, 91);
    scene.grid_mut(ground).unwrap().set_rect(
        IVec3::new(-30, -30, 0),
        IVec3::new(30, 30, 1),
        Some(stone),
    );
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let mut works = Works::default();
    // The last block is only 4% over capacity. Its contact must stay active
    // longer than Rapier's normal sleep timer to finish crushing the foot.
    for (x, height) in [(0, 7), (16, 7), (-16, 3)] {
        let mut v = VoxelVolume::default();
        for dx in -4..=4 {
            for dy in -4..=4 {
                let base = i32::from(x != 16 && (dx != 0 || dy != 0));
                for z in -height..=-base {
                    v.set_voxel(PIVOT + IVec3::new(dx, dy, z), Some(stone));
                }
            }
        }
        v.fill_material(SANDSTONE);
        works
            .detach(
                &mut world,
                t,
                IVec3::new(x, 0, -1),
                Volume::debris(v, 1.).unwrap(),
                DVec3::ZERO,
            )
            .unwrap();
    }
    let ids = works.bodies(Kind::DEBRIS);
    let mut crushing = Crushing::default();
    let mut hits = Impacts::default();
    let here = [Anchor {
        center: DVec3::ZERO,
        radius: 100.,
    }];
    let mut presses = 0;
    for tick in 0..800 {
        works.fracture_budget.bodies = usize::from(tick >= 36);
        while !world
            .step_with_impacts(&scene, &here, &mut hits)
            .unwrap()
            .advanced
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        crushing
            .contacts(&mut world, &mut works, hits.as_slice())
            .unwrap();
        presses += works.fracture_load().0;
        if tick < 36 {
            assert_eq!(works.count(ids[0]), 568);
        }
    }
    assert!(presses >= 2);
    assert!(
        works.count(ids[2]) < 244,
        "weak overload {:?}",
        world.body(ids[2])
    );
    assert!(works.count(ids[0]) < 568);
    assert!(world.body(ids[0]).unwrap().position.z > -0.5);
    assert_eq!(works.count(ids[1]), 648);
    assert!((world.body(ids[1]).unwrap().position.z + 1.).abs() < 0.03);
}
