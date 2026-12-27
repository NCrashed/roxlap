//! A body in flight keeps its original collider until all pieces are ready.
use glam::{DVec3, IVec3};
use roxlap_physics::{
    Anchor, AsyncFracture, Attachment, Body, Config, Fracture, FractureMaterial, Impact, Joint,
    PhysicsWorld, VoxelShape, VoxelVolume,
};
use roxlap_scene::{Scene, VoxColor};
use std::{
    io,
    sync::mpsc,
    task::Poll,
    thread,
    time::{Duration, Instant},
};

const LIMIT: Duration = Duration::from_secs(8);
const COLOR: VoxColor = VoxColor::rgb(110, 120, 130);

fn bar() -> (PhysicsWorld, VoxelVolume, VoxelShape, Impact) {
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let mut grid = VoxelVolume::default();
    for x in -18..=19 {
        grid.set_voxel(IVec3::X * x, Some(COLOR));
    }
    grid.fill_material(7);
    let shape = grid.bake(DVec3::splat(0.5), 1.).unwrap().unwrap();
    let body = world.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
    world.set_voxel_shape(body, &shape, 1.).unwrap();
    let hit = Impact {
        body,
        other: None,
        point: -DVec3::Z * 0.5,
        normal: -DVec3::Z,
        impulse: 2.,
        speed: 5.,
    };
    (world, grid, shape, hit)
}

fn rule(id: u8) -> Option<FractureMaterial<'static>> {
    (id == 7).then_some(FractureMaterial {
        threshold: 2.,
        radius: 32,
        pattern: &|_, d| d.x == 0,
    })
}

fn finish<T: Send + 'static>(
    job: &mut AsyncFracture<T>,
    world: &mut PhysicsWorld,
    grid: &VoxelVolume,
    shape: &VoxelShape,
) -> io::Result<Option<Fracture<(roxlap_physics::BodyId, T)>>> {
    let start = Instant::now();
    loop {
        if let Poll::Ready(cut) = job.poll(world, grid, shape)? {
            return Ok(cut);
        }
        assert!(start.elapsed() < LIMIT);
        thread::yield_now();
    }
}

#[test]
fn split_prepares_off_thread_and_commits_at_the_latest_pose_with_live_links() {
    let (mut world, grid, shape, hit) = bar();
    let (signal, waiting) = mpsc::channel();
    let (release, gate) = mpsc::channel();
    let main = thread::current().id();
    let mut job = world
        .fracture_async(
            hit,
            &grid,
            &shape,
            1.,
            move |m| {
                assert_ne!(thread::current().id(), main);
                rule(m)
            },
            move |volume, piece| {
                assert_ne!(thread::current().id(), main);
                if piece.count() == 18 {
                    signal.send(()).unwrap();
                    gate.recv_timeout(LIMIT).unwrap();
                }
                Ok((volume, piece))
            },
        )
        .unwrap();
    assert_eq!(job.body(), hit.body);
    waiting.recv_timeout(LIMIT).unwrap();
    assert!(job.poll(&mut world, &grid, &shape).unwrap().is_pending());
    assert_eq!(grid.cells().len(), 38);
    world.apply_impulse(hit.body, DVec3::Y * 38.).unwrap();
    let scene = Scene::new();
    let here = Anchor {
        center: DVec3::ZERO,
        radius: 80.,
    };
    assert!(world.step(&scene, &[here]).unwrap().advanced);
    let now = world.body(hit.body).unwrap();
    assert!(now.position.y > 0.);
    let at = DVec3::X * -12.;
    let joint = world
        .connect(
            Attachment::Local(hit.body, at),
            Attachment::World(now.position + at),
            Joint::Ball,
        )
        .unwrap();
    release.send(()).unwrap();
    let done = finish(&mut job, &mut world, &grid.clone(), &shape.clone())
        .unwrap()
        .unwrap();
    assert_eq!(done.pieces.len(), 2);
    assert_eq!(done.crack.hit.body, hit.body);
    assert_eq!(done.removed, [IVec3::ZERO]);
    assert_eq!(done.pieces[0].0, hit.body);
    for ((id, (part, baked)), n) in done.pieces.iter().zip([19, 18]) {
        assert_eq!(part.cells().len(), n);
        assert_eq!(baked.count() as usize, n);
        assert!(part.cells().all(|(p, c)| c == COLOR
            && part.material(p) == Some(7)
            && (p.x > 0) == (*id == hit.body)));
        let body = world.body(*id).unwrap();
        assert_eq!(body.position, now.position);
        assert!(body.velocity.distance(now.velocity) < 1e-8);
    }
    assert!(
        matches!(world.joint_attachments(joint).unwrap()[0], Attachment::Local(id, _) if id == done.pieces[1].0)
    );
    assert!(job.poll(&mut world, &grid, &shape).is_err());
}

#[test]
fn stale_snapshots_cannot_overwrite_edits_or_a_reused_handle() {
    for case in 0..8 {
        let (mut world, mut grid, mut shape, hit) = bar();
        let launch = |w: &mut PhysicsWorld| {
            w.fracture_async(hit, &grid, &shape, 1., rule, |_, _| Ok(()))
                .unwrap()
        };
        let mut job = launch(&mut world);
        match case {
            0 => {
                grid.set_material(IVec3::X, 9);
            }
            1 => {
                grid.set_voxel(IVec3::X, Some(COLOR.with_brightness(10)));
            }
            2 => {
                grid.set_voxel(IVec3::X, None);
            }
            3 => shape = grid.bake(DVec3::splat(0.5), 1.).unwrap().unwrap(),
            4 => {
                world.remove(hit.body);
                world.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
            }
            5 => {
                world.set_voxel_shape(hit.body, &shape, 0.5).unwrap();
            }
            6 => grid.fill_material(9),
            _ => drop(launch(&mut world)),
        }
        assert!(
            matches!(
                job.poll(&mut world, &grid, &shape).unwrap(),
                Poll::Ready(None)
            ),
            "case {case}"
        );
        assert!(grid.voxel_solid(IVec3::ZERO));
    }
}

#[test]
fn failure_no_cut_and_cancel_leave_the_original_available_for_retry() {
    let (mut world, grid, shape, hit) = bar();
    for density in [0., f64::MAX] {
        assert!(
            world
                .fracture_async(hit, &grid, &shape, density, rule, |_, _| Ok(()))
                .is_err()
        );
    }
    let mut failed = world
        .fracture_async(hit, &grid, &shape, 1., rule, |_, s| {
            if s.count() == 18 {
                Err(io::Error::other("no model"))
            } else {
                Ok(())
            }
        })
        .unwrap();
    assert_eq!(
        finish(&mut failed, &mut world, &grid, &shape)
            .err()
            .unwrap()
            .to_string(),
        "no model"
    );
    let miss = Impact { impulse: 1., ..hit };
    let mut noop: AsyncFracture<()> = world
        .fracture_async(miss, &grid, &shape, 1., rule, |_, _| panic!())
        .unwrap();
    assert!(
        finish(&mut noop, &mut world, &grid, &shape)
            .unwrap()
            .is_none()
    );
    drop(
        world
            .fracture_async(hit, &grid, &shape, 1., rule, |_, _| Ok(()))
            .unwrap(),
    );
    assert_eq!(grid.cells().len(), 38);
    let mut retry = world
        .fracture_async(hit, &grid, &shape, 1., rule, |_, _| Ok(()))
        .unwrap();
    assert_eq!(
        finish(&mut retry, &mut world, &grid, &shape)
            .unwrap()
            .unwrap()
            .pieces
            .len(),
        2
    );
    world.remove(hit.body);
    assert!(
        world
            .fracture_async(hit, &grid, &shape, 1., rule, |_, _| Ok(()))
            .is_err()
    );
}

#[test]
fn unchanged_writes_keep_the_snapshot_and_a_small_chip_retains_its_body() {
    let (mut world, mut grid, shape, mut hit) = bar();
    hit.point.x = -18.;
    let mut job = world
        .fracture_async(hit, &grid, &shape, 1., rule, |g, s| Ok((g, s)))
        .unwrap();
    assert!(!grid.set_material(IVec3::X, 7));
    assert!(!grid.set_material(IVec3::Y, 8));
    assert!(!grid.set_voxel(IVec3::X, Some(COLOR)));
    assert!(!grid.set_voxel(IVec3::Y, None));
    grid.fill_material(7);
    let cut = finish(&mut job, &mut world, &grid, &shape)
        .unwrap()
        .unwrap();
    assert_eq!(cut.removed, [IVec3::X * -18]);
    assert_eq!(cut.pieces.len(), 1);
    let (id, (part, shape)) = &cut.pieces[0];
    assert_eq!(*id, hit.body);
    assert_eq!(shape.count(), 37);
    assert_eq!(part.cells().len(), 37);
    assert!(!part.voxel_solid(IVec3::X * -18));
}

#[test]
fn invalid_impulses_and_empty_masks_never_replace_the_collider() {
    let (mut world, grid, shape, hit) = bar();
    for impulse in [f64::INFINITY, f64::NAN, 0., 2.] {
        let mut job = world
            .fracture_async(
                Impact { impulse, ..hit },
                &grid,
                &shape,
                1.,
                move |_| {
                    assert_eq!(impulse, 2.);
                    Some(FractureMaterial {
                        threshold: 1.,
                        radius: 32,
                        pattern: &|_, _| false,
                    })
                },
                |_, _| Ok(()),
            )
            .unwrap();
        assert!(
            finish(&mut job, &mut world, &grid, &shape)
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn body_and_terrain_share_only_successful_commits() {
    use roxlap_physics::{ChipLimits, FractureAction, TerrainDemolition, TerrainMaterials};
    let (mut world, grid, shape, hit) = bar();
    world.set_destruction_workers(2).unwrap();
    world.set_destruction_commit_limit(1);
    let mut scene = Scene::new();
    let ground = scene.add_grid(roxlap_scene::GridTransform::identity());
    let tip = IVec3::new(1, 2, 15);
    scene.grid_mut(ground).unwrap().set_voxel(tip, Some(COLOR));
    let materials = TerrainMaterials::default();
    let mut cut = TerrainDemolition::new(
        &scene,
        ground,
        [(tip, FractureAction::Crush)],
        ChipLimits::default(),
    )
    .unwrap()
    .prepare_async(|_, _| Ok(()));
    cut.poll(&mut world, &mut scene, &materials, 50).unwrap();
    let mut job = world
        .fracture_async(hit, &grid, &shape, 1., rule, |_, _| Ok(()))
        .unwrap();
    assert!(
        finish(&mut job, &mut world, &grid, &shape)
            .unwrap()
            .is_some()
    );
    let start = Instant::now();
    while world.destruction_stats().completed != 2 {
        assert!(start.elapsed() < LIMIT);
        thread::yield_now();
    }
    assert!(
        cut.poll(&mut world, &mut scene, &materials, 50)
            .unwrap()
            .is_none()
    );
    assert!(scene.grid(ground).unwrap().voxel_solid(tip));
    let mut impacts = roxlap_physics::Impacts::default();
    assert!(
        world
            .step_with_impacts(&scene, &[], &mut impacts)
            .unwrap()
            .advanced
    );
    assert!(
        cut.poll(&mut world, &mut scene, &materials, 50)
            .unwrap()
            .is_some()
    );
    assert!(!scene.grid(ground).unwrap().voxel_solid(tip));
}
