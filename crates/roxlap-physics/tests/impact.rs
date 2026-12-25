//! Contact-driven fracture through the public host API.
use glam::{DQuat, DVec3, IVec3};
use roxlap_physics::{
    Anchor, Body, Config, FractureMaterial, Impact, Impacts, PhysicsWorld, VoxelVolume, patterns,
};
use roxlap_scene::{GridTransform, Scene, VoxColor};

const HERE: Anchor = Anchor {
    center: DVec3::ZERO,
    radius: 300.,
};
const COLOR: VoxColor = VoxColor::rgb(120, 130, 140);
const GLASS: u8 = 3;
const STONE: u8 = 5;

fn slab(size: i32, material: u8) -> VoxelVolume {
    let mut grid = VoxelVolume::default();
    for x in -size..=size {
        for y in -size..=size {
            for z in 0..3 {
                let p = IVec3::new(x, y, z);
                grid.set_voxel(p, Some(COLOR));
                grid.set_material(p, material);
            }
        }
    }
    grid
}

fn table(id: u8) -> Option<FractureMaterial<'static>> {
    match id {
        GLASS => Some(FractureMaterial {
            threshold: 1.,
            radius: 24,
            pattern: &patterns::glass,
        }),
        STONE => Some(FractureMaterial {
            threshold: 8.,
            radius: 24,
            pattern: &patterns::stone,
        }),
        _ => None,
    }
}

#[test]
fn same_colour_different_material_custom_cut_preserves_the_reinforcement() {
    let mut grid = slab(5, GLASS);
    let pivot = DVec3::new(0.5, 0.5, 1.5);
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let body = world.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
    let shape = grid.bake(pivot, 0.5).unwrap().unwrap();
    world.set_voxel_shape(body, &shape, 0.1).unwrap();
    let mut hit = Impact {
        body,
        other: None,
        point: -DVec3::Z * 0.75,
        normal: -DVec3::Z,
        impulse: 3.,
        speed: 2.,
    };
    let center = IVec3::ZERO;
    grid.set_material(center, STONE);
    grid.set_voxel(center, Some(COLOR.with_brightness(110)));
    assert_eq!(grid.material(center), Some(STONE));
    let before = grid.cells().len();
    assert!(
        world
            .fracture_volume(body, &mut grid, &shape, 0.1, &[hit], table)
            .unwrap()
            .is_none()
    );
    assert_eq!(grid.cells().len(), before);
    let stronger = hit;
    hit.point.x = 0.5;
    hit.impulse = 1.;
    let axis = 0;
    let mask = |crack: &roxlap_physics::Crack, d: IVec3| {
        assert_eq!(crack.cell, IVec3::X);
        assert_eq!(crack.material, GLASS);
        d[axis] == 0
    };
    let rule = |id| {
        if id == GLASS {
            Some(FractureMaterial {
                threshold: 1.,
                radius: 12,
                pattern: &mask,
            })
        } else {
            table(id)
        }
    };
    let broken = world
        .fracture_volume(body, &mut grid, &shape, 0.1, &[stronger, hit], rule)
        .unwrap()
        .unwrap();
    assert_eq!(broken.crack.hit.impulse, 1.);
    assert_eq!(broken.removed.len(), 33);
    assert_eq!(broken.pieces.len(), 2);
    assert_eq!(broken.pieces[0].body, body);
    assert_eq!(grid.cells().len() + broken.removed.len(), before);
    let retained = broken.pieces[0].to_volume(&grid);
    assert_eq!(retained.material(center), Some(STONE));
    assert_eq!(retained.material(IVec3::NEG_X), Some(GLASS));
    assert_eq!(retained.material(IVec3::X), None);
    assert_eq!(
        retained.voxel_color(center),
        Some(COLOR.with_brightness(110))
    );
}

#[test]
fn falling_body_strikes_terrain_once_and_never_fractures_under_static_load() {
    for units in [1., 16.] {
        let mut world = PhysicsWorld::new(Config {
            units_per_meter: units,
            ..Config::default()
        })
        .unwrap();
        let mut scene = Scene::new();
        let g = scene.add_grid(GridTransform {
            voxel_world_size: units,
            ..GridTransform::identity()
        });
        scene.grid_mut(g).unwrap().set_rect(
            IVec3::new(-4, -4, 0),
            IVec3::new(3, 3, 1),
            Some(COLOR),
        );
        let b = world
            .spawn(Body::ball(-DVec3::Z * units * 1.5, units * 0.5, 2.))
            .unwrap();
        let mut events = Impacts::default();
        let mut hits = vec![];
        for _ in 0..180 {
            while !world
                .step_with_impacts(&scene, &[HERE], &mut events)
                .unwrap()
                .advanced
            {
                assert!(events.as_slice().is_empty());
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            hits.extend_from_slice(events.as_slice());
        }
        let [hit] = hits.as_slice() else {
            panic!("expected one impact: {hits:?}")
        };
        assert_eq!((hit.body, hit.other), (b, None));
        assert!(hit.point.distance(DVec3::Z * units * 0.5) < 1e-6);
        assert!(hit.normal.distance(DVec3::Z) < 1e-6);
        assert!((4.1..4.8).contains(&hit.speed));
        assert!((8.0..10.).contains(&hit.impulse));
    }
}

#[test]
fn rotated_multipage_target_breaks_where_the_ball_hit_in_both_spawn_orders() {
    for reverse in [false, true] {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut grid = slab(12, GLASS);
        let pivot = DVec3::new(2., -3., 1.);
        let rot = DQuat::from_rotation_y(0.92);
        let at = DVec3::new(1.2, 0.8, -1.);
        let mut target = Body::ball(at, 1., 1.);
        target.rotation = rot;
        let local = (DVec3::new(-4.5, 6.5, 0.) - pivot) * 0.1;
        let mut bullet = Body::ball(at + rot * (local - DVec3::Z * 0.36), 0.18, 1.);
        bullet.velocity = rot * (DVec3::Z * 7.);
        let (body, ball) = if reverse {
            let b = world.spawn(bullet).unwrap();
            (world.spawn(target).unwrap(), b)
        } else {
            (world.spawn(target).unwrap(), world.spawn(bullet).unwrap())
        };
        let shape = grid.bake(pivot, 0.1).unwrap().unwrap();
        world.set_voxel_shape(body, &shape, 0.01).unwrap();
        let mut events = Impacts::default();
        let scene = Scene::new();
        for _ in 0..9 {
            world
                .step_with_impacts(&scene, &[HERE], &mut events)
                .unwrap();
            if !events.as_slice().is_empty() {
                break;
            }
        }
        let hits = events.as_slice();
        assert_eq!(hits.len(), 2, "{hits:?}");
        let a = hits.iter().find(|e| e.body == body).unwrap();
        let b = hits.iter().find(|e| e.body == ball).unwrap();
        assert_eq!((a.other, b.other), (Some(ball), Some(body)));
        assert!(a.normal.distance(-DVec3::Z) < 1e-6);
        assert!(a.point.distance(local) < 1e-5, "{a:?}");
        assert!((a.speed - 7.).abs() < 1e-4);
        assert_eq!(a.impulse, b.impulse);
        let fracture = world
            .fracture_volume(body, &mut grid, &shape, 0.01, hits, table)
            .unwrap()
            .unwrap();
        assert_eq!(fracture.crack.cell, IVec3::new(-5, 6, 0));
        assert!(fracture.pieces.len() >= 4);
    }
}

#[test]
fn material_selects_the_stencil_and_impulse_floor_on_the_same_slab() {
    for (id, impulse, expected) in [
        (GLASS, 0.99, 0),
        (GLASS, 1., 8),
        (STONE, 7.99, 0),
        (STONE, 8., 3),
    ] {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let body = world.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
        let mut grid = slab(12, id);
        let shape = grid.bake(DVec3::new(0.5, 0.5, 0.), 1.).unwrap().unwrap();
        world.set_voxel_shape(body, &shape, 0.1).unwrap();
        let hit = Impact {
            body,
            point: DVec3::ZERO,
            normal: -DVec3::Z,
            impulse,
            speed: 5.,
            other: None,
        };
        let result = world
            .fracture_volume(body, &mut grid, &shape, 0.1, &[hit], table)
            .unwrap();
        let sizes: Vec<_> = result
            .iter()
            .flat_map(|f| f.pieces.iter().map(|p| p.shape.count()))
            .collect();
        assert_eq!(sizes.len(), expected, "material {id}, {sizes:?}");
        assert!(sizes.iter().all(|n| *n > 20));
        if let Some(fracture) = result {
            assert_eq!(
                sizes.iter().sum::<u32>() + fracture.removed.len() as u32,
                shape.count()
            );
            assert!(fracture.removed.contains(&IVec3::ZERO));
        }
    }
}

#[test]
fn mixed_material_patch_ignores_air_metal_other_bodies_and_bad_input() {
    let mut grid = slab(4, GLASS);
    let pivot = DVec3::splat(0.5);
    let shape = grid.bake(pivot, 1.).unwrap().unwrap();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let body = world.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
    let other = world.spawn(Body::ball(DVec3::X * 100., 1., 1.)).unwrap();
    let hit = Impact {
        body,
        point: -DVec3::Z * 0.5,
        normal: -DVec3::Z,
        impulse: 9.,
        speed: 2.,
        other: None,
    };
    let all = |_: u8| {
        Some(FractureMaterial {
            threshold: 1.,
            radius: 50,
            pattern: &|_, _| true,
        })
    };
    for h in [
        Impact { body: other, ..hit },
        Impact {
            normal: DVec3::ZERO,
            ..hit
        },
        Impact {
            point: DVec3::NAN,
            ..hit
        },
        Impact {
            impulse: f64::INFINITY,
            ..hit
        },
        Impact {
            point: DVec3::splat(99.),
            ..hit
        },
    ] {
        assert!(
            world
                .fracture_volume(body, &mut grid, &shape, 1., &[h], table)
                .unwrap()
                .is_none()
        );
    }
    assert!(
        world
            .fracture_volume(body, &mut grid, &shape, 1., &[hit], all)
            .unwrap()
            .is_none()
    );
    assert!(
        world
            .fracture_volume(body, &mut grid, &shape, 0., &[hit], table)
            .is_err()
    );
    assert!(grid.set_material(IVec3::ZERO, 0));
    assert!(!grid.set_material(IVec3::ZERO, 0));
    assert!(!grid.set_material(IVec3::splat(10), STONE));
    assert!(
        world
            .fracture_volume(body, &mut grid, &shape, 1., &[hit], table)
            .unwrap()
            .is_none()
    );
    assert_eq!(grid.cells().len(), 243);
    grid.set_material(IVec3::ZERO, GLASS);
    grid.set_material(IVec3::X, STONE);
    let range = |id| {
        Some(FractureMaterial {
            radius: 1,
            ..all(id).unwrap()
        })
    };
    let cut = world
        .fracture_volume(body, &mut grid, &shape, 1., &[hit], range)
        .unwrap()
        .unwrap();
    assert_eq!(cut.removed.len(), 17);
    assert_eq!(grid.material(IVec3::X), Some(STONE));
    assert!(grid.voxel_solid(IVec3::Z * 2));
    assert!(grid.voxel_solid(IVec3::X * 2));
    assert!(Impacts::new(-1.).is_err());
    assert!(Impacts::new(f64::NAN).is_err());
    assert!(Impacts::new(0.).is_ok());
}

#[test]
fn approach_speed_floor_is_inclusive_and_clears_previous_events() {
    for (floor, count) in [(0., 2), (1., 2), (1.01, 0)] {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let mut a = Body::ball(-DVec3::X, 1., 1.);
        a.velocity = DVec3::X;
        world.spawn(a).unwrap();
        world.spawn(Body::ball(DVec3::X, 1., 1.)).unwrap();
        let mut events = Impacts::new(floor).unwrap();
        let scene = Scene::new();
        world
            .step_with_impacts(&scene, &[HERE], &mut events)
            .unwrap();
        assert_eq!(events.as_slice().len(), count);
        world
            .step_with_impacts(&scene, &[HERE], &mut events)
            .unwrap();
        assert!(events.as_slice().is_empty());
    }
}
