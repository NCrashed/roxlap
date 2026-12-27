//! A scripted cut is a single transaction, even when its supports share a chunk.
use glam::{DVec3, IVec3};
use roxlap_physics::{
    Anchor, ChipLimits, Config,
    FractureAction::{Crush, Detach, Keep},
    PhysicsWorld, TerrainDemolition, TerrainMaterials,
};
use roxlap_scene::{GridId, GridTransform, Scene, VoxColor};
use std::time::{Duration, Instant};

const ROCK: VoxColor = VoxColor(0x80cc_8844);
fn frame() -> (Scene, GridId, [IVec3; 2]) {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    g.set_rect(IVec3::new(-8, 0, 17), IVec3::new(14, 8, 19), Some(ROCK));
    let legs = [IVec3::new(2, 4, 14), IVec3::new(9, 4, 14)];
    for leg in legs {
        g.set_rect(leg - IVec3::Z, leg + IVec3::Z * 2, Some(ROCK));
    }
    g.set_rect(legs[0] - IVec3::Z * 2, legs[1] - IVec3::Z * 2, Some(ROCK));
    (scene, id, legs)
}

fn limits() -> ChipLimits {
    ChipLimits {
        cells: 4,
        loose: 12,
        search: 80,
        ..ChipLimits::default()
    }
}

#[test]
fn two_cuts_share_one_commit_and_drop_the_lintel_only_after_the_last_visit() {
    let (mut scene, id, [a, b]) = frame();
    let mut world = PhysicsWorld::with_paged_terrain(Config::default()).unwrap();
    let anchor = Anchor {
        center: a.as_dvec3(),
        radius: 32.,
    };
    let start = Instant::now();
    while !world.pump(&scene, &[anchor]).unwrap().is_ready() {
        assert!(start.elapsed() < Duration::from_secs(8));
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut materials = TerrainMaterials::default();
    materials.paint(id, a, a, 7);
    let version = scene.grid(id).unwrap().chunk_version(IVec3::ZERO);
    let mut job = TerrainDemolition::new(
        &scene,
        id,
        [
            (a, Crush),
            (b, Crush),
            (a, Detach(0)),
            (b + IVec3::X, Crush),
        ],
        limits(),
    )
    .unwrap();
    let mut waits = 0;
    let cut = loop {
        if let Some(result) = job.poll(&mut world, &mut scene, &materials, 1).unwrap() {
            break result;
        }
        waits += 1;
        assert!(waits < 100);
        assert!(scene.grid(id).unwrap().voxel_solid(a));
        assert!(scene.grid(id).unwrap().voxel_solid(b));
    };
    assert!(waits >= 9);
    assert_eq!(cut.rebuilt_pages, 1);
    assert_eq!(cut.dust.len(), 1);
    assert_eq!(cut.dust[0].at, b);
    assert_eq!(cut.pieces.len(), 2);
    assert_eq!(cut.pieces[0].cells[0].material, 7);
    assert_eq!(cut.pieces[0].cells[0].color, ROCK);
    assert!(!cut.pieces[0].loose);
    assert!(cut.pieces[1].loose);
    assert_eq!(cut.pieces[1].cells.len(), 10);
    let g = scene.grid(id).unwrap();
    assert_eq!(g.chunk_version(IVec3::ZERO), version + 1);
    assert!(g.voxel_solid(a + IVec3::Z));
    assert!(!g.voxel_solid(a - IVec3::Z));
    assert!(!g.voxel_solid(b));
    assert!(job.poll(&mut world, &mut scene, &materials, 1).is_err());
    assert!(world.step(&scene, &[anchor]).unwrap().advanced);
    let hit = world
        .ray(DVec3::new(2.5, 4.5, 9.), DVec3::Z, 16., None)
        .unwrap();
    assert!((hit.point.z - 15.).abs() < 1e-6);
}

#[test]
fn duplicate_keep_budget_and_insufficient_search_never_leave_a_partial_island() {
    let (mut scene, id, [a, b]) = frame();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let materials = TerrainMaterials::default();
    let over = [(a, Crush); 5];
    assert!(TerrainDemolition::new(&scene, id, over, limits()).is_err());
    let mut keep = TerrainDemolition::new(&scene, id, [(a, Crush), (a, Keep)], limits()).unwrap();
    assert!(keep.poll(&mut world, &mut scene, &materials, 0).is_err());
    let cut = keep
        .poll(&mut world, &mut scene, &materials, 1)
        .unwrap()
        .unwrap();
    assert!(cut.dust.is_empty());
    assert!(scene.grid(id).unwrap().voxel_solid(a));
    let mut job = TerrainDemolition::new(
        &scene,
        id,
        [(a, Crush), (b, Crush)],
        ChipLimits {
            search: 3,
            ..limits()
        },
    )
    .unwrap();
    let cut = job
        .poll(&mut world, &mut scene, &materials, 100)
        .unwrap()
        .unwrap();
    assert!(cut.pieces.is_empty());
    assert_eq!(cut.dust.len(), 2);
    assert!(scene.grid(id).unwrap().voxel_solid(b - IVec3::Z));
}

#[test]
fn overlapping_labels_across_a_cold_seam_wait_for_disk_and_reject_stale_work() {
    let (mut src, id, _) = frame();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("frame.rxp");
    let g = src.grid_mut(id).unwrap();
    g.compact_chunks();
    roxlap_scene::archive::write_archive(&path, g, |_| vec![1]).unwrap();
    for stale in [false, true] {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        scene
            .grid_mut(id)
            .unwrap()
            .mount_archive(&path, IVec3::ZERO)
            .unwrap();
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let a = IVec3::new(-1, 4, 17);
        let b = a + IVec3::X;
        let mut job = TerrainDemolition::new(
            &scene,
            id,
            [(a, Detach(1)), (b, Detach(1)), (b + IVec3::X, Detach(2))],
            ChipLimits {
                loose: 0,
                ..limits()
            },
        )
        .unwrap();
        let materials = TerrainMaterials::default();
        assert!(
            job.poll(&mut world, &mut scene, &materials, 50)
                .unwrap()
                .is_none()
        );
        if stale {
            scene.grid_mut(id).unwrap().set_voxel(b + IVec3::Y, None);
        }
        let start = Instant::now();
        loop {
            assert!(start.elapsed() < Duration::from_secs(8));
            scene.grid_mut(id).unwrap().retain_archive(|_| false);
            match job.poll(&mut world, &mut scene, &materials, 50) {
                Ok(None) => std::thread::sleep(Duration::from_millis(1)),
                Ok(Some(cut)) => {
                    assert!(!stale);
                    assert_eq!(cut.pieces.len(), 2);
                    assert_eq!(cut.pieces[0].cells.len(), 2);
                    assert_eq!(cut.pieces[1].cells.len(), 1);
                    break;
                }
                Err(e) => {
                    assert!(stale, "{e}");
                    break;
                }
            }
        }
        for p in [a, b] {
            assert_eq!(scene.grid(id).unwrap().voxel_solid(p), stale);
        }
    }
}

#[test]
fn separate_notches_do_not_uproot_unrelated_intact_walls() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let a = IVec3::new(0, 0, 9);
    let b = a + IVec3::X * 8;
    for at in [a, b] {
        scene
            .grid_mut(id)
            .unwrap()
            .set_rect(at, at + IVec3::new(2, 2, 0), Some(ROCK));
    }
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let mut job = TerrainDemolition::new(&scene, id, [(a, Crush), (b, Crush)], limits()).unwrap();
    let cut = job
        .poll(&mut world, &mut scene, &TerrainMaterials::default(), 100)
        .unwrap()
        .unwrap();
    assert!(cut.pieces.is_empty());
    assert_eq!(cut.dust.len(), 2);
}

#[test]
fn foundation_stops_a_short_search_and_an_edited_plan_can_be_cancelled() {
    let (mut scene, id, [a, b]) = frame();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let materials = TerrainMaterials::default();
    let mask = [(a, Crush), (b, Crush)];
    let mut first = TerrainDemolition::new(&scene, id, mask, limits()).unwrap();
    assert!(
        first
            .poll(&mut world, &mut scene, &materials, 1)
            .unwrap()
            .is_none()
    );
    assert!(first.is_current(&scene));
    let g = scene.grid_mut(id).unwrap();
    g.set_voxel(a + IVec3::X, Some(ROCK));
    assert!(!first.is_current(&scene));
    assert!(first.poll(&mut world, &mut scene, &materials, 32).is_err());
    assert!(scene.grid(id).unwrap().voxel_solid(b));
    drop(first);
    // Mark the lintel itself as a permanent bearing. Both bases are also fixed.
    let mut job = TerrainDemolition::new(&scene, id, mask, limits())
        .unwrap()
        .with_support(|p| p.z == 12 || p.z >= 15);
    let cut = job
        .poll(&mut world, &mut scene, &materials, 80)
        .unwrap()
        .unwrap();
    assert!(
        cut.pieces
            .iter()
            .all(|p| !p.cells.iter().any(|c| c.at.z == 12))
    );
    assert!(scene.grid(id).unwrap().voxel_solid(a - IVec3::Z));
    assert!(!job.is_current(&scene));
}

#[test]
fn a_batch_belongs_to_one_scene_and_transform() {
    let (mut scene, id, [a, _]) = frame();
    let (other, _, _) = frame();
    let job = TerrainDemolition::new(&scene, id, [(a, Crush)], limits()).unwrap();
    assert!(!job.is_current(&other));
    scene.grid_mut(id).unwrap().transform.origin += DVec3::Y;
    assert!(!job.is_current(&scene));
}

#[test]
fn a_cold_page_inside_the_flood_resumes_without_losing_the_far_end() {
    // The mask and its entire rim are warm. Only the far end of the beam
    // needs a read, after several successful one-voxel slices.
    let mut source = Scene::new();
    let grid = source.add_grid(GridTransform::identity());
    let g = source.grid_mut(grid).unwrap();
    let at = IVec3::new(4, 8, 10);
    g.set_rect(at - IVec3::X * 8, at + IVec3::X * 2, Some(ROCK));
    g.compact_chunks();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("beam.rxp");
    roxlap_scene::archive::write_archive(&path, g, |_| vec![1]).unwrap();
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    g.mount_archive(&path, IVec3::ZERO).unwrap();
    g.archived_chunk(IVec3::ZERO).unwrap().load().unwrap();
    let mut job = TerrainDemolition::new(&scene, id, [(at, Crush)], limits())
        .unwrap()
        .with_support(|p| p.x >= 5);
    let materials = TerrainMaterials::default();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    for _ in 0..3 {
        assert!(
            job.poll(&mut world, &mut scene, &materials, 1)
                .unwrap()
                .is_none()
        );
    }
    assert!(
        !scene
            .grid(id)
            .unwrap()
            .archived_chunk(IVec3::NEG_X)
            .unwrap()
            .is_loaded()
    );
    assert!(
        job.poll(&mut world, &mut scene, &materials, 100)
            .unwrap()
            .is_none()
    );
    assert!(scene.grid(id).unwrap().voxel_solid(at));
    let start = Instant::now();
    let cut = loop {
        if let Some(cut) = job.poll(&mut world, &mut scene, &materials, 1).unwrap() {
            break cut;
        }
        assert!(start.elapsed() < Duration::from_secs(8));
        scene.grid_mut(id).unwrap().retain_archive(|_| false);
        std::thread::sleep(Duration::from_millis(1));
    };
    assert_eq!(cut.pieces.len(), 1);
    let beam = &cut.pieces[0];
    assert!(beam.loose);
    assert_eq!(beam.cells.len(), 8);
    assert_eq!(beam.cells.last().unwrap().at, at - IVec3::X * 8);
    assert!(scene.grid(id).unwrap().voxel_solid(at + IVec3::X));
}

fn wait_for<T: Send + 'static>(
    job: &mut roxlap_physics::AsyncDemolition<T>,
    world: &mut PhysicsWorld,
    scene: &mut Scene,
) -> std::io::Result<(roxlap_physics::TerrainFragments, T)> {
    let start = Instant::now();
    loop {
        if let Some(done) = job.poll(world, scene, &TerrainMaterials::default(), 100)? {
            return Ok(done);
        }
        assert!(start.elapsed() < Duration::from_secs(8));
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn preparation_keeps_the_structure_intact_and_publishes_once() {
    let (mut scene, id, [a, b]) = frame();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let materials = TerrainMaterials::default();
    let (started, ready) = std::sync::mpsc::channel();
    let (release, gate) = std::sync::mpsc::channel();
    let mut job = TerrainDemolition::new(&scene, id, [(a, Crush), (b, Crush)], limits())
        .unwrap()
        .prepare_async(move |cut, transform| {
            started.send(std::thread::current().id()).unwrap();
            gate.recv_timeout(Duration::from_secs(8)).unwrap();
            Ok((cut.pieces[0].cells.len(), transform))
        });
    assert!(job.poll(&mut world, &mut scene, &materials, 0).is_err());
    assert!(
        job.poll(&mut world, &mut scene, &materials, 100)
            .unwrap()
            .is_none()
    );
    assert_ne!(
        ready.recv_timeout(Duration::from_secs(8)).unwrap(),
        std::thread::current().id()
    );
    assert!(
        job.poll(&mut world, &mut scene, &materials, 1)
            .unwrap()
            .is_none()
    );
    assert!(job.is_current(&scene));
    assert!(scene.grid(id).unwrap().voxel_solid(a));
    release.send(()).unwrap();
    let (cut, prepared) = wait_for(&mut job, &mut world, &mut scene).unwrap();
    assert_eq!(prepared, (10, GridTransform::identity()));
    assert_eq!(cut.dust.len(), 2);
    assert!(!scene.grid(id).unwrap().voxel_solid(b));
    assert!(!job.is_current(&scene));
    assert!(job.poll(&mut world, &mut scene, &materials, 100).is_err());
}

#[test]
fn a_concurrent_edit_or_failed_preparation_cannot_carve_terrain() {
    let (mut scene, id, [a, b]) = frame();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let (finished, ready) = std::sync::mpsc::channel();
    let mut job = TerrainDemolition::new(&scene, id, [(a, Crush)], limits())
        .unwrap()
        .prepare_async(move |_, _| {
            finished.send(()).unwrap();
            Ok(())
        });
    assert!(
        job.poll(&mut world, &mut scene, &TerrainMaterials::default(), 100)
            .unwrap()
            .is_none()
    );
    ready.recv_timeout(Duration::from_secs(8)).unwrap();
    scene.grid_mut(id).unwrap().set_voxel(b, None);
    assert!(!job.is_current(&scene));
    assert!(wait_for(&mut job, &mut world, &mut scene).is_err());
    let mut failed = TerrainDemolition::new(&scene, id, [(a, Crush)], limits())
        .unwrap()
        .prepare_async(|_, _| Err::<(), _>(std::io::Error::other("bad shape")));
    assert_eq!(
        wait_for(&mut failed, &mut world, &mut scene)
            .err()
            .unwrap()
            .to_string(),
        "bad shape"
    );
    assert!(!failed.is_current(&scene));
    assert!(scene.grid(id).unwrap().voxel_solid(a));
}

#[test]
fn dropping_queued_work_skips_it_and_full_queue_retries_without_blocking() {
    let (mut scene, id, [a, b]) = frame();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let materials = TerrainMaterials::default();
    let plan = || TerrainDemolition::new(&scene, id, [(a, Crush)], limits()).unwrap();
    let (release, gate) = std::sync::mpsc::channel();
    let (started, ready) = std::sync::mpsc::channel();
    let mut first = plan().prepare_async(move |_, _| {
        started.send(()).unwrap();
        gate.recv_timeout(Duration::from_secs(8)).unwrap();
        Ok(())
    });
    let (ran, check) = std::sync::mpsc::channel();
    let mut second = plan().prepare_async(move |_, _| {
        ran.send(()).unwrap();
        Ok(())
    });
    let mut third = TerrainDemolition::new(&scene, id, [(b, Crush)], limits())
        .unwrap()
        .prepare_async(|_, _| Ok(()));
    assert!(
        first
            .poll(&mut world, &mut scene, &materials, 100)
            .unwrap()
            .is_none()
    );
    ready.recv_timeout(Duration::from_secs(8)).unwrap();
    for job in [&mut second, &mut third] {
        assert!(
            job.poll(&mut world, &mut scene, &materials, 100)
                .unwrap()
                .is_none()
        );
    }
    drop(first);
    drop(second);
    release.send(()).unwrap();
    wait_for(&mut third, &mut world, &mut scene).unwrap();
    assert!(check.try_recv().is_err());
    assert!(scene.grid(id).unwrap().voxel_solid(a));
    assert!(!scene.grid(id).unwrap().voxel_solid(b));
}

#[test]
fn a_panicking_preparation_does_not_disable_future_demolitions() {
    let (mut scene, id, [a, b]) = frame();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let mut failed = TerrainDemolition::new(&scene, id, [(a, Crush)], limits())
        .unwrap()
        .prepare_async(|_, _| -> std::io::Result<()> { panic!("failed callback") });
    let mut next = TerrainDemolition::new(&scene, id, [(b, Crush)], limits())
        .unwrap()
        .prepare_async(|_, _| Ok(()));
    assert!(wait_for(&mut failed, &mut world, &mut scene).is_err());
    assert!(!failed.is_current(&scene));
    wait_for(&mut next, &mut world, &mut scene).unwrap();
    assert!(scene.grid(id).unwrap().voxel_solid(a));
    assert!(!scene.grid(id).unwrap().voxel_solid(b));
}

#[test]
fn an_uncollected_reply_does_not_hold_up_the_next_cut() {
    let (mut scene, id, [a, b]) = frame();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let job = |at| {
        TerrainDemolition::new(&scene, id, [(at, Crush)], limits())
            .unwrap()
            .prepare_async(|_, _| Ok(()))
    };
    let mut first = job(a);
    let mut second = job(b);
    assert!(
        first
            .poll(&mut world, &mut scene, &TerrainMaterials::default(), 100)
            .unwrap()
            .is_none()
    );
    wait_for(&mut second, &mut world, &mut scene).unwrap();
    // The second commit has changed a shared chunk. Even a fully prepared
    // earlier job must now reject its old result.
    assert!(wait_for(&mut first, &mut world, &mut scene).is_err());
    assert!(scene.grid(id).unwrap().voxel_solid(a));
    assert!(!scene.grid(id).unwrap().voxel_solid(b));
}

#[test]
fn parallel_cuts_overlap_but_publish_only_within_the_tick_budget() {
    let (mut scene, id, [a, _]) = frame();
    let b = a + IVec3::X * 512;
    scene.grid_mut(id).unwrap().set_voxel(b, Some(ROCK));
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    assert!(world.set_destruction_workers(0).is_err());
    world.set_destruction_workers(2).unwrap();
    world.set_destruction_commit_limit(1);
    let (started, rx) = std::sync::mpsc::channel();
    let (release, gate) = std::sync::mpsc::channel();
    let first = started.clone();
    let mut left = TerrainDemolition::new(&scene, id, [(a, Crush)], limits())
        .unwrap()
        .prepare_async(move |_, _| {
            first.send(std::thread::current().id()).unwrap();
            gate.recv_timeout(Duration::from_secs(8)).unwrap();
            Ok(())
        });
    let mut right = TerrainDemolition::new(&scene, id, [(b, Crush)], limits())
        .unwrap()
        .prepare_async(move |_, _| {
            started.send(std::thread::current().id()).unwrap();
            Ok(())
        });
    let materials = TerrainMaterials::default();
    assert!(
        left.poll(&mut world, &mut scene, &materials, 100)
            .unwrap()
            .is_none()
    );
    let slow = rx.recv_timeout(Duration::from_secs(4)).unwrap();
    assert!(world.set_destruction_workers(1).is_err());
    assert!(
        right
            .poll(&mut world, &mut scene, &materials, 100)
            .unwrap()
            .is_none()
    );
    assert_ne!(slow, rx.recv_timeout(Duration::from_secs(4)).unwrap());
    wait_for(&mut right, &mut world, &mut scene).unwrap();
    release.send(()).unwrap();
    let until = Instant::now() + Duration::from_secs(4);
    while world.destruction_stats().completed != 2 {
        assert!(Instant::now() < until);
        std::thread::yield_now();
    }
    assert!(
        left.poll(&mut world, &mut scene, &materials, 100)
            .unwrap()
            .is_none()
    );
    assert!(scene.grid(id).unwrap().voxel_solid(a));
    assert!(!scene.grid(id).unwrap().voxel_solid(b));
    let stats = world.destruction_stats();
    assert_eq!((stats.peak_running, stats.commits), (2, 1));
    assert!(world.step(&scene, &[]).unwrap().advanced);
    assert!(
        left.poll(&mut world, &mut scene, &materials, 100)
            .unwrap()
            .is_some()
    );
    assert!(!scene.grid(id).unwrap().voxel_solid(a));
}

#[test]
fn player_cut_passes_a_waiting_background_cut() {
    let (mut scene, id, [a, b]) = frame();
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let (release, gate) = std::sync::mpsc::channel();
    let plan = |p| TerrainDemolition::new(&scene, id, [(p, Crush)], limits()).unwrap();
    let active = tx.clone();
    let mut running = plan(a).prepare_async(move |_, _| {
        active.send(0).unwrap();
        gate.recv_timeout(Duration::from_secs(8)).unwrap();
        Ok(())
    });
    let ordinary = tx.clone();
    let mut background = plan(a).prepare_async(move |_, _| {
        ordinary.send(1).unwrap();
        Ok(())
    });
    let mut player = plan(b)
        .prepare_async(move |_, _| {
            tx.send(2).unwrap();
            Ok(())
        })
        .prioritized();
    let materials = TerrainMaterials::default();
    running
        .poll(&mut world, &mut scene, &materials, 100)
        .unwrap();
    assert_eq!(rx.recv_timeout(Duration::from_secs(4)).unwrap(), 0);
    for job in [&mut background, &mut player] {
        assert!(
            job.poll(&mut world, &mut scene, &materials, 100)
                .unwrap()
                .is_none()
        );
    }
    release.send(()).unwrap();
    assert_eq!(rx.recv_timeout(Duration::from_secs(4)).unwrap(), 2);
    assert_eq!(rx.recv_timeout(Duration::from_secs(4)).unwrap(), 1);
    wait_for(&mut player, &mut world, &mut scene).unwrap();
    assert!(wait_for(&mut background, &mut world, &mut scene).is_err());
    assert!(scene.grid(id).unwrap().voxel_solid(a));
}
