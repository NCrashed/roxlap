//! Public multi-chunk structure and streaming tests.
use glam::{DVec3, IVec3};
use roxlap_physics::{
    Anchor, Config, Destruction, DestructionBudget, MasonryMaterial, PhysicsWorld, StructureConfig,
    TerrainMaterials,
};
use roxlap_scene::{GridId, GridTransform, Scene, VoxColor};
use std::time::Duration;

const STONE: MasonryMaterial = MasonryMaterial {
    mass_kg: 1.,
    compression_n: 1e6,
    tension_n: 1e6,
};

fn site(scene: &mut Scene, grid: GridId, x: i32) -> [IVec3; 2] {
    let g = scene.grid_mut(grid).unwrap();
    let paint = Some(VoxColor::rgb(110, 75, 58));
    let a = IVec3::new(x, 0, 0);
    g.set_rect(a, a + IVec3::X * 5, paint);
    g.set_rect(a, a + IVec3::Z * 4, paint);
    [a, a + IVec3::new(5, 0, 4)]
}

fn anchor(x: i32) -> Anchor {
    Anchor {
        center: DVec3::X * f64::from(x),
        radius: 1.,
    }
}

#[test]
fn distant_support_across_a_seam_holds_until_cut_then_the_cascade_outlives_the_player() {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let pivot = IVec3::splat(32);
    let mut city = Destruction::new_with_pivot(
        DestructionBudget {
            max_cut_cells: 3,
            ..Default::default()
        },
        pivot,
    )
    .unwrap();
    let config = StructureConfig::new(STONE, 4);
    let a = site(&mut scene, grid, 125);
    let b = site(&mut scene, grid, 400);
    let home = city
        .register_structure(&scene, grid, a, config.clone())
        .unwrap();
    let away = city.register_structure(&scene, grid, b, config).unwrap();
    let paint = TerrainMaterials::default();
    let mut count = 0;
    for _ in 0..500 {
        let step = city
            .step(&mut world, &mut scene, &paint, &[anchor(130)], &[])
            .unwrap();
        assert!(step.releases.is_empty());
        if let Some(model) = city.model(home) {
            assert_eq!(model.loose().len(), 0);
            assert!(model.bearings().iter().any(|b| b.force_n > 85.));
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(city.model(home).is_some());
    assert!(city.model(away).is_none());
    scene
        .grid_mut(grid)
        .unwrap()
        .set_voxel(IVec3::new(125, 0, 3), None);
    for _ in 0..1000 {
        let step = city
            .step(&mut world, &mut scene, &paint, &[anchor(400)], &[])
            .unwrap();
        for release in step.releases {
            assert_eq!(release.structure, home);
            assert!(release.cells <= 3);
            for part in release.bodies {
                let pose = world.body(part.body).unwrap();
                assert!(part.volume.voxel_solid(pivot));
                assert!(pose.position.x >= 125. && pose.position.x <= 130.);
                assert_eq!(pose.position.y, 0.);
                assert!(pose.position.z < 3.);
                count += part.shape.count();
            }
        }
        if count == 8 && city.model(home).is_none() && city.model(away).is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(count, 8);
    assert!(!scene.grid(grid).unwrap().voxel_solid(IVec3::new(130, 0, 0)));
    assert!(city.model(home).is_none());
    assert!(city.model(away).is_some());
}

#[test]
fn one_domain_streams_across_empty_chunks_and_never_treats_an_unread_page_as_air() {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let a = site(&mut scene, grid, 125);
    let b = site(&mut scene, grid, 400);
    let mut city = Destruction::new(DestructionBudget {
        max_resident_cells: 10,
        ..Default::default()
    })
    .unwrap();
    let id = city
        .register_structure(&scene, grid, [a[0], b[1]], StructureConfig::new(STONE, 4))
        .unwrap();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let paint = TerrainMaterials::default();
    for x in [130, 400, 130] {
        let start = std::time::Instant::now();
        loop {
            let frame = city
                .step(&mut world, &mut scene, &paint, &[anchor(x)], &[])
                .unwrap();
            assert!(frame.releases.is_empty());
            assert!(frame.resident_cells <= 10);
            if let Some(model) = city.model(id) {
                let base = if x == 130 { 125 } else { 400 };
                assert!(model.bearings().iter().all(|b| b.peak.x == base));
                assert_eq!(frame.resident_cells, 10);
                break;
            }
            assert_eq!(frame.blocked, 0);
            assert!(start.elapsed().as_secs() < 5);
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

#[test]
fn full_budget_defers_an_entire_structure_and_retries_after_capacity_returns() {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let bounds = site(&mut scene, grid, 125);
    let mut city = Destruction::new(DestructionBudget {
        max_resident_cells: 3,
        ..Default::default()
    })
    .unwrap();
    let id = city
        .register_structure(&scene, grid, bounds, StructureConfig::new(STONE, 4))
        .unwrap();
    assert!(
        city.register_structure(&scene, grid, bounds, StructureConfig::new(STONE, 4))
            .is_err()
    );
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let paint = TerrainMaterials::default();
    let mut blocked = false;
    for _ in 0..200 {
        let f = city
            .step(&mut world, &mut scene, &paint, &[anchor(130)], &[])
            .unwrap();
        assert!(f.releases.is_empty());
        if f.blocked > 0 {
            blocked = true;
            city.set_capacity(10);
        }
        if city.model(id).is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(blocked && city.model(id).is_some());
}

#[test]
fn repairing_the_remote_pier_cancels_an_unpublished_cut() {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let bounds = site(&mut scene, grid, 125);
    let foot = IVec3::new(125, 0, 3);
    scene.grid_mut(grid).unwrap().set_voxel(foot, None);
    let mut city = Destruction::new(DestructionBudget::default()).unwrap();
    let id = city
        .register_structure(&scene, grid, bounds, StructureConfig::new(STONE, 4))
        .unwrap();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    world.set_destruction_commit_limit(0);
    let paint = TerrainMaterials::default();
    for repair in [false, true] {
        for _ in 0..500 {
            let f = city
                .step(&mut world, &mut scene, &paint, &[anchor(130)], &[])
                .unwrap();
            assert!(f.releases.is_empty());
            if city.model(id).is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(city.model(id).unwrap().loose().is_empty(), repair);
        scene
            .grid_mut(grid)
            .unwrap()
            .set_voxel(foot, Some(VoxColor::rgb(10, 11, 12)));
        world.set_destruction_commit_limit(1);
    }
}

#[test]
fn archived_bay_faults_in_both_banks_but_not_the_far_building() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("columns.rxp");
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let a = site(&mut scene, id, -3);
    let b = site(&mut scene, id, 400);
    scene.grid_mut(id).unwrap().compact_chunks();
    roxlap_scene::archive::write_archive(&file, scene.grid(id).unwrap(), |_| vec![1]).unwrap();
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at_scale(DVec3::X * 100., 2.));
    scene
        .grid_mut(id)
        .unwrap()
        .mount_archive(&file, IVec3::ZERO)
        .unwrap();
    let mut city = Destruction::new(DestructionBudget::default()).unwrap();
    let handle = city
        .register_structure(&scene, id, [a[0], b[1]], StructureConfig::new(STONE, 4))
        .unwrap();
    let paint = TerrainMaterials::default();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    assert_eq!(scene.grid(id).unwrap().archive_resident(), 0);
    for _ in 0..500 {
        let f = city
            .step(&mut world, &mut scene, &paint, &[anchor(104)], &[])
            .unwrap();
        assert!(f.releases.is_empty());
        if city.model(handle).is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(city.model(handle).unwrap().loose().is_empty());
    assert_eq!(scene.grid(id).unwrap().archive_resident(), 2);
}

#[test]
fn material_strength_custom_failure_and_step_budgets_are_observable() {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let bounds = site(&mut scene, grid, 125);
    let mut paint = TerrainMaterials::default();
    paint.set_default(grid, 7);
    let mut config = StructureConfig::new(STONE, 4);
    config.materials.insert(
        7,
        MasonryMaterial {
            compression_n: 1.,
            tension_n: 1.,
            ..STONE
        },
    );
    config.crack = |b| vec![b.peak, IVec3::ZERO];
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let mut paused = Destruction::new(DestructionBudget {
        time: Duration::ZERO,
        ..Default::default()
    })
    .unwrap();
    paused
        .register_structure(&scene, grid, bounds, config.clone())
        .unwrap();
    let step = paused
        .step(&mut world, &mut scene, &paint, &[anchor(130)], &[])
        .unwrap();
    assert_eq!(step.deferred, 1);
    assert_eq!(step.resident_cells, 0);
    let mut city = Destruction::new(DestructionBudget::default()).unwrap();
    let id = city
        .register_structure(&scene, grid, bounds, config)
        .unwrap();
    city.wake(id);
    for _ in 0..500 {
        let result = city.step(&mut world, &mut scene, &paint, &[], &[]).unwrap();
        if let Some(first) = result.releases.first() {
            assert_eq!(first.dust.len(), 1);
            assert_eq!(first.dust[0].material, 7);
            assert_eq!(first.cells, 1);
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("distant overloaded pier stayed intact");
}

#[test]
fn queued_side_blow_wakes_a_cold_structure_and_is_consumed_once() {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let bounds = site(&mut scene, grid, 125);
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let mut city = Destruction::new(DestructionBudget::default()).unwrap();
    let id = city
        .register_structure(&scene, grid, bounds, StructureConfig::new(STONE, 4))
        .unwrap();
    let hit = IVec3::new(130, 0, 0);
    assert!(city.apply_force(id, hit, DVec3::NEG_Z).is_err());
    city.apply_force(id, hit, DVec3::Y * 12.).unwrap();
    assert_eq!(city.pending_forces(id), &[(hit, DVec3::Y * 12.)]);
    let paint = TerrainMaterials::default();
    for _ in 0..500 {
        city.step(&mut world, &mut scene, &paint, &[], &[]).unwrap();
        if city.model(id).is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(city.pending_forces(id).is_empty());
    let b = &city.model(id).unwrap().bearings()[0];
    assert_eq!(b.shear_n.y, 12.);
    assert_eq!(b.torque_n_voxels, 60.);
    city.step(&mut world, &mut scene, &paint, &[anchor(130)], &[])
        .unwrap();
    let model = city.model(id).unwrap();
    assert!(model.bearings().iter().all(|b| b.shear_n.y == 0.));
}

#[test]
fn pending_collapse_and_queued_wake_resume_without_an_anchor() {
    use roxlap_physics::checkpoint::{Reader, Writer};
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("slot");
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let a = site(&mut scene, grid, 125);
    let b = site(&mut scene, grid, 400);
    scene
        .grid_mut(grid)
        .unwrap()
        .set_voxel(IVec3::new(400, 0, 3), None);
    let register = |scene: &Scene| {
        let mut d = Destruction::new(DestructionBudget::default()).unwrap();
        let config = StructureConfig::new(
            MasonryMaterial {
                compression_n: 800.,
                tension_n: 800.,
                ..STONE
            },
            4,
        );
        let id = d
            .register_structure(scene, grid, a, config.clone())
            .unwrap();
        let away = d.register_structure(scene, grid, b, config).unwrap();
        (d, id, away)
    };
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let paint = TerrainMaterials::default();
    let (mut city, home, away) = register(&scene);
    let mut damage = 0.;
    let peak = |m: &roxlap_physics::Masonry| {
        m.bearings()
            .iter()
            .map(roxlap_physics::Bearing::damage)
            .fold(0., f64::max)
    };
    for _ in 0..500 {
        city.step(&mut world, &mut scene, &paint, &[anchor(130)], &[])
            .unwrap();
        if let Some(model) = city.model(home) {
            damage = peak(model);
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(damage > 0. && damage < 0.5);
    // Let the joint finish accumulating up to a queued cut.
    world.set_destruction_commit_limit(0);
    for _ in 0..500 {
        city.step(&mut world, &mut scene, &paint, &[], &[]).unwrap();
    }
    assert_eq!(peak(city.model(home).unwrap()), 1.);
    city.wake(away);
    let mut out = Writer::create(&path).unwrap();
    city.save_damage(&mut out).unwrap();
    out.commit().unwrap();
    let (mut after, _, _) = register(&scene);
    let mut reader = Reader::open(&path).unwrap();
    after.load_damage(&mut reader).unwrap();
    reader.finish().unwrap();
    world.set_destruction_commit_limit(2);
    let mut seen = [false; 2];
    for _ in 0..1000 {
        let update = after
            .step(&mut world, &mut scene, &paint, &[], &[])
            .unwrap();
        for r in update.releases {
            seen[usize::from(r.structure == away)] = true;
        }
        if seen == [true, true] {
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("pending sites failed to resume {seen:?}");
}

#[test]
fn impact_in_an_unallocated_chunk_is_harmless() {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let mut city = Destruction::new(DestructionBudget::default()).unwrap();
    let id = city
        .register_structure(
            &scene,
            grid,
            [IVec3::ZERO, IVec3::splat(10)],
            StructureConfig::new(STONE, 9),
        )
        .unwrap();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    city.apply_force(id, IVec3::X, DVec3::Y).unwrap();
    for _ in 0..200 {
        let f = city
            .step(
                &mut world,
                &mut scene,
                &TerrainMaterials::default(),
                &[],
                &[],
            )
            .unwrap();
        if f.pending == 0 {
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("an empty hit never finished");
}

#[test]
fn explicit_wake_refreshes_a_previously_empty_distant_registration() {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let bounds = [IVec3::new(400, 0, 0), IVec3::new(405, 0, 4)];
    let mut city = Destruction::new(DestructionBudget::default()).unwrap();
    let id = city
        .register_structure(&scene, grid, bounds, StructureConfig::new(STONE, 4))
        .unwrap();
    site(&mut scene, grid, 400);
    scene
        .grid_mut(grid)
        .unwrap()
        .set_voxel(IVec3::new(400, 0, 3), None);
    city.wake(id);
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let paint = TerrainMaterials::default();
    for _ in 0..300 {
        let f = city.step(&mut world, &mut scene, &paint, &[], &[]).unwrap();
        if let Some(r) = f.releases.first() {
            assert_eq!(r.cells, 8);
            return;
        }
        if f.pending == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("wake missed a newly created page");
}

#[test]
fn structural_pivot_leaves_room_for_the_entire_connected_cut() {
    let budget = DestructionBudget {
        max_cut_cells: 4,
        ..Default::default()
    };
    assert!(Destruction::new_with_pivot(budget, IVec3::splat(i32::MAX - 3)).is_ok());
    assert!(Destruction::new_with_pivot(budget, IVec3::splat(i32::MAX - 2)).is_err());
    assert!(Destruction::new_with_pivot(budget, IVec3::MIN).is_err());
    assert!(
        Destruction::new(DestructionBudget {
            max_cut_cells: usize::MAX,
            ..budget
        })
        .is_ok()
    );
}

#[test]
fn seams_split_loose_stone_without_losing_any_voxels() {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let bounds = site(&mut scene, grid, 0);
    scene.grid_mut(grid).unwrap().set_voxel(IVec3::Z, None);
    let mut district = Destruction::new(DestructionBudget::default())
        .unwrap()
        .with_fragment_groups(|p| u16::from(p.x >= 3));
    district
        .register_structure(&scene, grid, bounds, StructureConfig::new(STONE, 4))
        .unwrap();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let paint = TerrainMaterials::default();
    for _ in 0..500 {
        let step = district
            .step(&mut world, &mut scene, &paint, &[anchor(0)], &[])
            .unwrap();
        if let Some(release) = step.releases.first() {
            assert_eq!(release.cells, 6);
            assert_eq!(release.bodies.len(), 2);
            assert!(release.bodies.iter().all(|b| b.shape.count() == 3));
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("no release");
}

#[test]
fn one_pulse_releases_two_separate_piers_in_a_single_bounded_cut() {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let mut city = Destruction::new(DestructionBudget {
        max_cut_cells: 2,
        ..Default::default()
    })
    .unwrap()
    .with_simultaneous_failures();
    for x in [0, 5, 10] {
        let p = IVec3::X * x;
        scene.grid_mut(grid).unwrap().set_rect(
            p,
            p + IVec3::Z * 4,
            Some(VoxColor::rgb(110, 75, 58)),
        );
    }
    let id = city
        .register_structure(
            &scene,
            grid,
            [IVec3::ZERO, IVec3::new(10, 0, 4)],
            StructureConfig::new(STONE, 4),
        )
        .unwrap();
    for x in [0, 5] {
        city.apply_force(id, IVec3::X * x, DVec3::Y * 1e9).unwrap();
    }
    let paint = TerrainMaterials::default();
    for _ in 0..500 {
        let result = city.step(&mut world, &mut scene, &paint, &[], &[]).unwrap();
        if let Some(first) = result.releases.first() {
            assert_eq!(first.dust.len(), 2);
            let g = scene.grid(grid).unwrap();
            for x in [0, 5, 10] {
                assert_eq!(g.voxel_solid(IVec3::new(x, 0, 3)), x == 10);
                assert!(g.voxel_solid(IVec3::new(x, 0, 2)));
            }
            return;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    panic!("no simultaneous release");
}
