//! Support reactions are available without changing the speed floor for impacts.
use glam::{DQuat, DVec3, IVec3};
use roxlap_physics::{Anchor, Body, Config, Impacts, PhysicsWorld, VoxelVolume};
use roxlap_scene::{GridTransform, Scene, VoxColor};

const STONE: VoxColor = VoxColor::rgb(174, 143, 111);

#[test]
fn same_weight_on_a_point_and_a_full_face_under_two_world_scales() {
    for units in [1., 16.] {
        for (width, height) in [(1, 1), (5, 5), (5, 3)] {
            let mut world = PhysicsWorld::new(Config {
                units_per_meter: units,
                ..Config::default()
            })
            .unwrap();
            let mut scene = Scene::new();
            let ground = scene.add_grid(GridTransform {
                voxel_world_size: units,
                ..GridTransform::identity()
            });
            scene.grid_mut(ground).unwrap().set_rect(
                IVec3::new(-8, -8, 0),
                IVec3::new(8, 8, 1),
                Some(STONE),
            );
            let mut grid = VoxelVolume::default();
            for x in 0..width {
                for y in 0..height {
                    grid.set_voxel(IVec3::new(x, y, 0), Some(STONE));
                }
            }
            let area = f64::from(width * height);
            let shape = grid
                .bake(DVec3::new(0.25, 0.75, 0.), units)
                .unwrap()
                .unwrap();
            let id = world
                .spawn_voxels(
                    DVec3::new(1., 1., -1.) * units,
                    DQuat::IDENTITY,
                    DVec3::ZERO,
                    &shape,
                    10. / area,
                )
                .unwrap();
            let sample = |w: &PhysicsWorld| w.voxel_pressures(id, &grid, &shape).next();
            assert!(sample(&world).is_none());
            let mut impacts = Impacts::default();
            let here = [Anchor {
                center: DVec3::ZERO,
                radius: 300.,
            }];
            for _ in 0..25 {
                while !world
                    .step_with_impacts(&scene, &here, &mut impacts)
                    .unwrap()
                    .advanced
                {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            assert!(impacts.as_slice().is_empty());
            let patch = sample(&world).unwrap();
            assert_eq!(patch.normal, IVec3::Z);
            assert_eq!(patch.cell, IVec3::new(width / 2, height / 2, 0));
            assert!((patch.force_n - 98.1).abs() < 0.5, "{patch:?}");
            assert!((patch.faces - area).abs() < 0.01, "{patch:?}");
            assert!((patch.newtons_per_face() - 98.1 / area).abs() < 0.5);
            world.remove(id);
            assert!(sample(&world).is_none());
        }
    }
}

#[test]
fn stacked_bodies_receive_opposite_faces_and_the_floor_takes_both_weights() {
    let mut scene = Scene::new();
    let ground = scene.add_grid(GridTransform::identity());
    scene.grid_mut(ground).unwrap().set_rect(
        IVec3::new(-4, -4, 0),
        IVec3::new(4, 4, 0),
        Some(STONE),
    );
    let mut grid = VoxelVolume::default();
    grid.set_voxel(IVec3::ZERO, Some(STONE));
    let shape = grid.bake(DVec3::splat(0.5), 1.).unwrap().unwrap();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let top = world
        .spawn(Body::cuboid(-DVec3::Z * 1.5, DVec3::splat(0.5), 3.))
        .unwrap();
    let id = world
        .spawn_voxels(
            -DVec3::Z * 0.5,
            DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2),
            DVec3::ZERO,
            &shape,
            2.,
        )
        .unwrap();
    let here = [Anchor {
        center: DVec3::ZERO,
        radius: 8.,
    }];
    for _ in 0..30 {
        while !world.step(&scene, &here).unwrap().advanced {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    // The floor straddles four chunks. Add the reactions on the same face.
    let pressure = |face| {
        world
            .voxel_pressures(id, &grid, &shape)
            .filter(|c| c.normal == face)
            .map(|c| c.force_n)
            .sum::<f64>()
    };
    assert!((pressure(IVec3::NEG_Y) - 3. * 9.81).abs() < 0.5);
    assert!((pressure(IVec3::Y) - 5. * 9.81).abs() < 0.5);
    world.remove(top);
    world.keep_awake(top);
    for _ in 0..240 {
        world.keep_awake(id);
        assert!(world.step(&scene, &here).unwrap().advanced);
    }
    assert!(!world.body(id).unwrap().sleeping);
    assert!(world.body(id).unwrap().velocity.length() < 0.01);
    for _ in 0..240 {
        assert!(world.step(&scene, &here).unwrap().advanced);
    }
    assert!(world.body(id).unwrap().sleeping);
    assert!(world.voxel_pressures(id, &grid, &shape).next().is_none());
}

#[test]
fn terrain_reactions_include_sleeping_stacks_but_exclude_the_landing_blow() {
    let mut world = PhysicsWorld::with_paged_terrain(Config {
        units_per_meter: 16.,
        ..Config::default()
    })
    .unwrap();
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    scene.grid_mut(grid).unwrap().set_rect(
        IVec3::new(-16, -16, 0),
        IVec3::new(15, 15, 2),
        Some(STONE),
    );
    let mut events = Impacts::default().with_terrain_loads();
    let mut spawn = |height, mass| {
        world
            .spawn(Body::cuboid(-DVec3::Z * height, DVec3::splat(4.), mass))
            .unwrap()
    };
    let foot = spawn(18., 5.);
    let top = spawn(26., 3.);
    let mut landed = false;
    for _ in 0..300 {
        while !world
            .step_with_impacts(
                &scene,
                &[Anchor {
                    center: DVec3::ZERO,
                    radius: 100.,
                }],
                &mut events,
            )
            .unwrap()
            .advanced
        {
            assert!(events.terrain_loads().is_empty());
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        if !landed && !events.terrain().is_empty() {
            assert!(events.terrain_loads().is_empty());
            landed = true;
        }
    }
    assert!(landed && world.body(foot).unwrap().sleeping);
    let load = |events: &Impacts| {
        events
            .terrain_loads()
            .iter()
            .map(|l| {
                assert_eq!((l.grid, l.body, l.cell.z), (grid, foot, 0));
                l.force_n
            })
            .sum::<f64>()
    };
    assert!((load(&events) - 8. * 9.81).abs() < 1., "{}", load(&events));
    world.remove(top);
    world.remove(foot);
    world.step_with_impacts(&scene, &[], &mut events).unwrap();
    assert!(events.terrain_loads().is_empty());
}
