//! Public API regressions. Real workers and scene data, no renderer.
use glam::{DQuat, DVec3, IVec3};
use roxlap_physics::{Anchor, Body, Config, PhysicsWorld, TerrainStatus};
use roxlap_scene::{GridId, GridTransform, Scene, VoxColor};
use std::time::{Duration, Instant};

const ROCK: VoxColor = VoxColor(0x8077_6655);
const HERE: Anchor = Anchor {
    center: DVec3::new(8., 8., 8.),
    radius: 16.,
};

fn platform() -> (Scene, GridId) {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    scene
        .grid_mut(id)
        .unwrap()
        .set_rect(IVec3::new(2, 2, 10), IVec3::new(14, 14, 11), Some(ROCK));
    (scene, id)
}

fn ready(world: &mut PhysicsWorld, scene: &Scene, anchors: &[Anchor]) -> TerrainStatus {
    let start = Instant::now();
    loop {
        let status = world.pump(scene, anchors).unwrap();
        if status.is_ready() {
            return status;
        }
        assert!(start.elapsed() < Duration::from_secs(10), "{status:?}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn tick(world: &mut PhysicsWorld, scene: &Scene, anchors: &[Anchor], n: usize) {
    for _ in 0..n {
        assert!(world.step(scene, anchors).unwrap().advanced);
    }
}

#[test]
fn cold_floor_blocks_a_tick_then_catches_a_box_and_wakes_it_on_carve() {
    let (mut scene, id) = platform();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let body = world
        .spawn(Body::cuboid(HERE.center, DVec3::splat(0.5), 2.))
        .unwrap();
    let cold = world.step(&scene, &[HERE]).unwrap();
    assert!(!cold.advanced);
    assert_eq!(cold.terrain.pending, 1);
    assert_eq!(world.body(body).unwrap().position, HERE.center);
    assert_eq!(ready(&mut world, &scene, &[HERE]).colliders, 1);
    tick(&mut world, &scene, &[HERE], 240);
    let at_rest = world.body(body).unwrap();
    assert!((at_rest.position.z - 9.5).abs() < 0.01, "{at_rest:?}");
    assert!(at_rest.sleeping);
    let grid = scene.grid_mut(id).unwrap();
    grid.set_rect(IVec3::new(2, 2, 10), IVec3::new(14, 14, 11), None);
    assert!(!world.step(&scene, &[HERE]).unwrap().advanced);
    assert_eq!(ready(&mut world, &scene, &[HERE]).colliders, 0);
    assert!(
        scene
            .grid_mut(id)
            .unwrap()
            .take_chunk_dirty(IVec3::ZERO)
            .is_some()
    );
    tick(&mut world, &scene, &[HERE], 30);
    assert!(world.body(body).unwrap().position.z > 10.5);
}

#[test]
fn anchors_share_chunks_suspend_distant_bodies_and_release_terrain() {
    let (mut scene, id) = platform();
    let other = Anchor {
        center: HERE.center + DVec3::X * 1280.,
        ..HERE
    };
    scene
        .grid_mut(id)
        .unwrap()
        .set_voxel(IVec3::new(1288, 8, 11), Some(ROCK));
    let mut world = PhysicsWorld::new(Config {
        max_in_flight: 1,
        ..Config::default()
    })
    .unwrap();
    let body = world.spawn(Body::ball(other.center, 0.25, 1.)).unwrap();
    let a = ready(&mut world, &scene, &[HERE, HERE]);
    assert_eq!((a.chunks, a.colliders), (1, 1));
    tick(&mut world, &scene, &[HERE], 30);
    assert_eq!(world.body(body).unwrap().position, other.center);
    assert!(world.body(body).unwrap().suspended);
    let both = [other, HERE];
    assert_eq!(ready(&mut world, &scene, &both).colliders, 2);
    tick(&mut world, &scene, &both, 15);
    let pos = world.body(body).unwrap().position;
    assert!(!world.body(body).unwrap().suspended);
    assert!(pos.z > other.center.z);
    assert_eq!(ready(&mut world, &scene, &[]).chunks, 0);
    tick(&mut world, &scene, &[], 10);
    assert_eq!(world.body(body).unwrap().position, pos);
    assert!(world.remove(body));
    assert!(world.body(body).is_none());
    assert!(!world.remove(body));
}

#[test]
fn archived_terrain_only_reads_nearby_pages_and_reports_corrupt_data() {
    use roxlap_scene::archive::write_archive;
    use std::fs;
    let path = std::env::temp_dir().join(format!("rxp-physics-{}.rxp", std::process::id()));
    let (mut original, id) = platform();
    let g = original.grid_mut(id).unwrap();
    g.set_voxel(IVec3::new(-512, 0, 9), Some(ROCK));
    g.compact_chunks();
    write_archive(&path, g, |_| vec![1]).unwrap();
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    scene
        .grid_mut(id)
        .unwrap()
        .mount_archive(&path, IVec3::ZERO)
        .unwrap();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    assert_eq!(ready(&mut world, &scene, &[]).chunks, 0);
    assert_eq!(scene.grid(id).unwrap().archive_resident(), 0);
    let status = ready(&mut world, &scene, &[HERE]);
    assert_eq!((status.chunks, status.colliders), (1, 1));
    assert_eq!(scene.grid(id).unwrap().archive_resident(), 1);
    let remote = Anchor {
        center: DVec3::new(-512., 0., 9.),
        radius: 0.,
    };
    let status = ready(&mut world, &scene, &[remote]);
    assert_eq!(status.chunks, 1);
    assert_eq!(scene.grid(id).unwrap().archive_resident(), 2);
    drop(scene);

    let mut bytes = fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&path, bytes).unwrap();
    let mut bad = Scene::new();
    let id = bad.add_grid(GridTransform::identity());
    bad.grid_mut(id)
        .unwrap()
        .mount_archive(&path, IVec3::ZERO)
        .unwrap();
    let start = Instant::now();
    loop {
        let result = world.pump(&bad, &[HERE, remote]);
        if let Err(e) = result {
            assert!(e.to_string().contains("terrain"));
            break;
        }
        assert!(!result.unwrap().is_ready());
        assert!(start.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(1));
    }
    drop(world);
    drop(bad);
    fs::remove_file(path).unwrap();
}

#[test]
fn negative_chunks_grid_pose_and_world_units() {
    let mut scene = Scene::new();
    let rot = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
    let origin = DVec3::new(30., 400., -10.);
    let grid = scene.add_grid(GridTransform {
        origin,
        rotation: rot,
        voxel_world_size: 2.,
    });
    let g = scene.grid_mut(grid).unwrap();
    g.render_excluded = true;
    g.set_rect(IVec3::new(-12, 3, 10), IVec3::new(-6, 11, 11), Some(ROCK));
    let center = origin + rot * DVec3::new(-18., 14., 14.);
    let anchor = Anchor { center, radius: 5. };
    let mut world = PhysicsWorld::new(Config {
        units_per_meter: 10.,
        ..Config::default()
    })
    .unwrap();
    let ball = world.spawn(Body::ball(center, 1., 1.)).unwrap();
    assert_eq!(ready(&mut world, &scene, &[anchor]).chunks, 1);
    tick(&mut world, &scene, &[anchor], 6);
    assert!((world.body(ball).unwrap().velocity.z - 9.81).abs() < 0.01);
    tick(&mut world, &scene, &[anchor], 180);
    let at_rest = world.body(ball).unwrap();
    assert!((at_rest.position.z - 9.).abs() < 0.03, "{at_rest:?}");
    scene.grid_mut(grid).unwrap().transform.origin.z += 1.;
    let anchors = [Anchor {
        radius: 12.,
        ..anchor
    }];
    assert!(world.pump(&scene, &anchors).unwrap().is_ready());
    tick(&mut world, &scene, &anchors, 120);
    assert!((world.body(ball).unwrap().position.z - 10.).abs() < 0.03);
    scene.grid_mut(grid).unwrap().transform.voxel_world_size = 1.;
    assert!(!world.pump(&scene, &anchors).unwrap().is_ready());
    scene.grid_mut(grid).unwrap().presentation_only = true;
    assert_eq!(ready(&mut world, &scene, &anchors).chunks, 0);
}

#[test]
fn stale_jobs_and_matching_grid_ids_from_a_different_scene_are_ignored() {
    let (mut first, id) = platform();
    let (mut second, other) = platform();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    assert_eq!(id, other);
    let body = world.spawn(Body::ball(HERE.center, 0.5, 1.)).unwrap();
    assert_eq!(world.pump(&first, &[HERE]).unwrap().pending, 1);
    first
        .grid_mut(id)
        .unwrap()
        .set_rect(IVec3::new(2, 2, 10), IVec3::new(14, 14, 11), None);
    assert_eq!(ready(&mut world, &first, &[HERE]).colliders, 0);
    second
        .grid_mut(other)
        .unwrap()
        .set_voxel(IVec3::new(2, 2, 10), Some(ROCK));
    assert_eq!(
        first.grid(id).unwrap().chunk_version(IVec3::ZERO),
        second.grid(other).unwrap().chunk_version(IVec3::ZERO)
    );
    assert!(!world.step(&second, &[HERE]).unwrap().advanced);
    assert_eq!(ready(&mut world, &second, &[HERE]).colliders, 1);
    tick(&mut world, &second, &[HERE], 180);
    assert!((world.body(body).unwrap().position.z - 9.5).abs() < 0.02);
    second.remove_grid(other);
    assert_eq!(ready(&mut world, &second, &[HERE]).chunks, 0);
    tick(&mut world, &second, &[HERE], 30);
    assert!(world.body(body).unwrap().position.z > 10.5);
}

#[test]
fn predicted_motion_pins_the_next_chunk_even_past_the_anchor() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    scene.grid_mut(id).unwrap().set_rect(
        IVec3::new(128, 4, 4),
        IVec3::new(128, 12, 12),
        Some(ROCK),
    );
    let region = Anchor {
        center: DVec3::new(126., 8., 8.),
        radius: 0.,
    };
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    assert_eq!(ready(&mut world, &scene, &[region]).chunks, 0);
    let mut ball = Body::ball(region.center, 0.25, 1.);
    ball.velocity = DVec3::X * 240.;
    let id = world.spawn(ball).unwrap();
    assert_eq!(world.step(&scene, &[region]).unwrap().terrain.blocking, 1);
    assert_eq!(ready(&mut world, &scene, &[region]).colliders, 1);
    tick(&mut world, &scene, &[region], 1);
    let x = world.body(id).unwrap().position.x;
    assert!((127.5..128.).contains(&x), "{x}");
}

#[test]
fn exposed_water_filter_preserves_hidden_core_and_bedrock_is_opt_in() {
    let (mut scene, id) = platform();
    let grid = scene.grid_mut(id).unwrap();
    grid.set_rect(IVec3::new(2, 2, 10), IVec3::new(14, 14, 11), None);
    grid.set_rect(IVec3::new(2, 2, 6), IVec3::new(14, 14, 6), Some(ROCK));
    let mut config = Config::default();
    config.solidity.passable = Some(|c| c == ROCK);
    let mut world = PhysicsWorld::new(config).unwrap();
    assert_eq!(ready(&mut world, &scene, &[HERE]).colliders, 0);
    config.solidity.bedrock_blocks = true;
    let mut with_floor = PhysicsWorld::new(config).unwrap();
    assert_eq!(ready(&mut with_floor, &scene, &[HERE]).colliders, 0);
    scene
        .grid_mut(id)
        .unwrap()
        .set_voxel(IVec3::new(8, 8, 255), Some(VoxColor(0x8012_3456)));
    assert_eq!(ready(&mut world, &scene, &[HERE]).colliders, 0);
    assert_eq!(ready(&mut with_floor, &scene, &[HERE]).colliders, 1);
    scene
        .grid_mut(id)
        .unwrap()
        .set_rect(IVec3::new(2, 2, 10), IVec3::new(14, 14, 14), Some(ROCK));
    assert_eq!(ready(&mut world, &scene, &[HERE]).colliders, 1);
    let id = world.spawn(Body::ball(HERE.center, 0.5, 1.)).unwrap();
    tick(&mut world, &scene, &[HERE], 180);
    let z = world.body(id).unwrap().position.z;
    assert!((z - 10.5).abs() < 0.01, "{z}");
}

#[test]
fn invalid_inputs_are_rejected_without_advancing() {
    for units_per_meter in [f64::NAN, -1., 0., f64::INFINITY] {
        assert!(
            PhysicsWorld::new(Config {
                units_per_meter,
                ..Config::default()
            })
            .is_err()
        );
    }
    assert!(
        PhysicsWorld::new(Config {
            max_in_flight: 0,
            ..Config::default()
        })
        .is_err()
    );
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    for b in [
        Body::ball(HERE.center, 0., 1.),
        Body::ball(HERE.center, 1., 0.),
        Body::cuboid(HERE.center, DVec3::ZERO, 1.),
        Body::ball(DVec3::NAN, 1., 1.),
    ] {
        assert!(world.spawn(b).is_err());
    }
    let body = world.spawn(Body::ball(HERE.center, 1., 1.)).unwrap();
    for anchor in [
        Anchor {
            radius: -1.,
            ..HERE
        },
        Anchor {
            center: DVec3::NAN,
            ..HERE
        },
        Anchor {
            radius: f64::INFINITY,
            ..HERE
        },
    ] {
        assert!(world.step(&Scene::new(), &[anchor]).is_err());
    }
    assert_eq!(world.body(body).unwrap().velocity, DVec3::ZERO);
}

#[test]
fn scaled_query_and_sparse_index_include_the_exact_radius() {
    let (mut scene, id) = platform();
    let g = scene.grid_mut(id).unwrap();
    g.transform.voxel_world_size = 2.;
    for x in [128, 256, 1024] {
        g.set_voxel(IVec3::new(x, 0, 0), Some(ROCK));
    }
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    for (radius, count) in [(255., 1), (256., 2), (511., 2), (512., 3)] {
        let a = Anchor {
            center: DVec3::ZERO,
            radius,
        };
        assert_eq!(ready(&mut world, &scene, &[a]).chunks, count);
    }
    let g = scene.grid_mut(id).unwrap();
    g.transform.rotation = DQuat::from_xyzw(0., 0., 0., 2.);
    assert!(world.pump(&scene, &[HERE]).is_err());
    let g = scene.grid_mut(id).unwrap();
    g.transform = GridTransform::at(DVec3::NAN);
    assert!(world.pump(&scene, &[HERE]).is_err());
    scene.grid_mut(id).unwrap().transform = GridTransform {
        voxel_world_size: -1.,
        ..GridTransform::identity()
    };
    assert!(world.pump(&scene, &[HERE]).is_err());
}

#[test]
fn distant_preparation_does_not_stop_local_motion_or_exceed_the_queue_budget() {
    let (mut scene, id) = platform();
    let mut world = PhysicsWorld::new(Config {
        max_in_flight: 1,
        ..Config::default()
    })
    .unwrap();
    ready(&mut world, &scene, &[HERE]);
    let body = world.spawn(Body::ball(HERE.center, 0.5, 1.)).unwrap();
    for x in 1..=4 {
        scene
            .grid_mut(id)
            .unwrap()
            .set_voxel(IVec3::X * x * 128, Some(ROCK));
    }
    let anchors = [
        HERE,
        Anchor {
            center: DVec3::X * 300.,
            radius: 360.,
        },
    ];
    let status = world.step(&scene, &anchors).unwrap();
    assert!(status.advanced);
    assert_eq!((status.terrain.pending, status.terrain.blocking), (4, 0));
    assert!(world.body(body).unwrap().velocity.z > 0.);
    assert_eq!(ready(&mut world, &scene, &anchors).colliders, 5);
}

#[test]
fn a_skin_and_gravity_are_included_in_the_guard_but_distant_chunks_are_not() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    g.set_voxel(IVec3::X * 128, Some(ROCK));
    g.set_voxel(IVec3::X * 256, Some(ROCK));
    for (gap, count) in [(0.011, 1), (0.015, 0)] {
        let anchor = Anchor {
            center: DVec3::new(127.5 - gap, 5., 5.),
            radius: 0.,
        };
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        world.spawn(Body::ball(anchor.center, 0.5, 1.)).unwrap();
        let status = world.pump(&scene, &[anchor]).unwrap();
        assert_eq!(status.blocking, count);
    }
}

#[test]
fn invalid_rotation_and_velocity_do_not_enter_the_solver() {
    let b = Body::ball(HERE.center, 0.5, 1.);
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    assert!(
        world
            .spawn(Body {
                rotation: DQuat::NAN,
                ..b
            })
            .is_err()
    );
    assert!(
        world
            .spawn(Body {
                velocity: DVec3::NAN,
                ..b
            })
            .is_err()
    );
}

#[test]
fn impulse_wakes_only_the_target_and_changes_its_velocity_by_mass() {
    let (scene, _) = platform();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let id = world
        .spawn(Body::cuboid(HERE.center, DVec3::splat(0.5), 4.))
        .unwrap();
    ready(&mut world, &scene, &[HERE]);
    tick(&mut world, &scene, &[HERE], 180);
    assert!(world.body(id).unwrap().sleeping);
    assert!(world.apply_impulse(id, DVec3::X * 8.).unwrap());
    assert!(!world.body(id).unwrap().sleeping);
    assert!((world.body(id).unwrap().velocity.x - 2.).abs() < 1e-8);
    assert!(world.apply_impulse(id, DVec3::NAN).is_err());
    world.remove(id);
    assert!(!world.apply_impulse(id, DVec3::X).unwrap());
}

#[test]
fn impulse_before_the_first_tick_is_not_lost() {
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let id = world.spawn(Body::ball(HERE.center, 0.25, 2.)).unwrap();
    world.apply_impulse(id, DVec3::X * 4.).unwrap();
    assert_eq!(world.body(id).unwrap().velocity, DVec3::X * 2.);
}
