//! Drive stream residency exactly as a host would, including stalled ticks.
use glam::{DQuat, DVec3, IVec3};
use roxlap_physics::{
    Anchor, Attachment, Body, BodyId, Config, Debris, DebrisConfig, DebrisState, DebrisStream,
    Joint, PhysicsWorld, RestoredDebris, VoxelShape, VoxelVolume,
};
use roxlap_scene::{Scene, VoxColor};
use std::time::{Duration, Instant};

const NEAR: Anchor = Anchor {
    center: DVec3::ZERO,
    radius: 5.,
};
const AWAY: Anchor = Anchor {
    center: DVec3::splat(500.),
    radius: 3.,
};
const CONFIG: DebrisConfig = DebrisConfig {
    prefetch: 2.,
    retain: 5.,
    max_in_flight: 2,
};
type Stream = DebrisStream<u32>;
struct Fragment {
    id: BodyId,
    volume: VoxelVolume,
    shape: VoxelShape,
}
impl Fragment {
    fn new(world: &mut PhysicsWorld, at: DVec3) -> Self {
        let mut volume = VoxelVolume::default();
        for x in -2..=2 {
            let p = IVec3::X * x;
            volume.set_voxel(p, Some(VoxColor(0x8055_0080 + (x + 2) as u32)));
            volume.set_material(p, (x + 8) as u8);
        }
        let shape = volume.bake(DVec3::splat(0.5), 0.5).unwrap().unwrap();
        let mut body = Body::ball(at, 1., 1.);
        body.rotation = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
        body.velocity = DVec3::new(1., -2., 3.);
        let id = world.spawn(body).unwrap();
        world.set_voxel_shape(id, &shape, 0.25).unwrap();
        Self { id, volume, shape }
    }

    fn park(&mut self, s: &mut Stream, w: &mut PhysicsWorld) -> DebrisState {
        s.park(
            w,
            Debris {
                body: self.id,
                volume: &mut self.volume,
                shape: &self.shape,
                kg_per_cell: 0.25,
                tag: 42,
            },
        )
        .unwrap()
    }
}

#[test]
fn particle_handoff_requires_a_free_body_and_returns_its_last_motion_once() {
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let at = DVec3::new(1., 2., 3.);
    let id = Fragment::new(&mut world, at).id;
    let grip = world
        .connect(
            Attachment::Local(id, DVec3::ZERO),
            Attachment::World(at),
            Joint::Ball,
        )
        .unwrap();
    assert!(world.remove_if_unattached(id).is_none());
    assert!(world.disconnect(grip));
    let state = world.remove_if_unattached(id).unwrap();
    assert_eq!(state.position, at);
    assert_eq!(state.velocity, DVec3::new(1., -2., 3.));
    assert!(world.body(id).is_none());
    assert!(world.remove_if_unattached(id).is_none());
}

fn drain(
    stream: &mut Stream,
    w: &mut PhysicsWorld,
    anchors: &[Anchor],
) -> Vec<RestoredDebris<u32>> {
    let mut result = Vec::new();
    let start = Instant::now();
    loop {
        let status = stream.pump(w, anchors, |r| result.push(r)).unwrap();
        assert!(status.in_flight <= CONFIG.max_in_flight);
        if status.in_flight == 0 && status.is_ready() {
            return result;
        }
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn returning_during_a_write_waits_and_restores_exact_motion_and_materials_once() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let mut s = Stream::new(CONFIG).unwrap();
    let mut f = Fragment::new(&mut w, DVec3::ZERO);
    let reference = Fragment::new(&mut w, DVec3::X * 4.);
    for body in [f.id, reference.id] {
        w.set_damping(body, 0.7, 1.8).unwrap();
        let point = w.body(body).unwrap().position + DVec3::Y;
        w.apply_impulse_at(body, DVec3::X * 0.5, point).unwrap();
    }
    let before = w.body(f.id).unwrap();
    drain(&mut s, &mut w, &[AWAY]);
    assert_eq!(f.park(&mut s, &mut w), DebrisState::Unloaded);
    assert!(f.volume.cells().len() == 0 && w.body(f.id).is_none());
    let first = s.pump(&mut w, &[AWAY, NEAR], |_| panic!()).unwrap();
    assert_eq!(first.blocking, 1);
    let [mut r]: [_; 1] = drain(&mut s, &mut w, &[AWAY, NEAR, NEAR])
        .try_into()
        .ok()
        .unwrap();
    assert_eq!((r.previous, r.tag), (f.id, 42));
    assert_ne!(r.body, r.previous);
    assert_eq!(r.kg_per_cell, 0.25);
    assert_eq!(r.scale, 0.5);
    assert_eq!(r.pivot, DVec3::splat(0.5));
    let after = w.body(r.body).unwrap();
    assert_eq!(before.position, after.position);
    assert_eq!(before.rotation, after.rotation);
    assert_eq!(before.velocity, after.velocity);
    assert!(r.volume.cells().eq(reference.volume.cells()));
    for (p, _) in r.volume.cells() {
        assert_eq!(r.volume.material(p), reference.volume.material(p));
    }
    assert!(drain(&mut s, &mut w, &[NEAR]).is_empty());
    assert_eq!(s.archived(), 0);
    assert!(w.step(&Scene::new(), &[NEAR]).unwrap().advanced);
    let a = w.body(r.body).unwrap();
    let b = w.body(reference.id).unwrap();
    assert_ne!(a.rotation, after.rotation);
    assert!(a.rotation.abs_diff_eq(b.rotation, 1e-10));
    assert!(a.velocity.abs_diff_eq(b.velocity, 1e-10));
    assert!(
        r.shape
            .pick(a, a.position - DVec3::Z, DVec3::Z, 5.)
            .is_some()
    );
    r.volume.set_voxel(IVec3::ZERO, None);
    assert_eq!(
        w.rebuild_volume(r.body, &r.volume, r.pivot, r.scale, r.kg_per_cell)
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn distant_attachments_and_rotated_tips_stay_resident_and_prefetch_can_be_cancelled() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let mut s = Stream::new(CONFIG).unwrap();
    let mut f = Fragment::new(&mut w, DVec3::ZERO);
    let link = w
        .connect(
            Attachment::World(DVec3::ZERO),
            Attachment::Local(f.id, DVec3::ZERO),
            Joint::Ball,
        )
        .unwrap();
    drain(&mut s, &mut w, &[AWAY]);
    assert_eq!(f.park(&mut s, &mut w), DebrisState::Pinned);
    assert!(w.disconnect(link));
    let at = |y| Anchor {
        center: DVec3::Y * y,
        radius: 0.,
    };
    drain(&mut s, &mut w, &[at(6.2)]);
    assert_eq!(f.park(&mut s, &mut w), DebrisState::Resident);
    drain(&mut s, &mut w, &[at(6.3)]);
    assert_eq!(f.park(&mut s, &mut w), DebrisState::Unloaded);
    assert!(drain(&mut s, &mut w, &[at(3.3)]).is_empty());
    let status = s.pump(&mut w, &[at(3.2)], |_| panic!()).unwrap();
    assert_eq!((status.pending, status.blocking), (1, 0));
    assert!(drain(&mut s, &mut w, &[AWAY]).is_empty());
    assert_eq!(s.archived(), 1);
    assert_eq!(drain(&mut s, &mut w, &[at(3.2)]).len(), 1);
}

#[test]
fn resting_debris_becomes_solid_scenery_then_responds_to_an_impulse() {
    use roxlap_scene::GridTransform;
    let mut scene = Scene::new();
    let floor = scene.add_grid(GridTransform::identity());
    let center = DVec3::new(10., 10., 10.);
    let here = Anchor { center, radius: 5. };
    let fringe = Anchor {
        center: center + DVec3::X * 8.,
        radius: 5.,
    };
    scene.grid_mut(floor).unwrap().set_rect(
        IVec3::new(1, 1, 11),
        IVec3::new(20, 20, 12),
        Some(VoxColor::rgb(20, 30, 50)),
    );
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let mut s = Stream::new(CONFIG).unwrap();
    let mut f = Fragment::new(&mut w, center);
    w.apply_impulse(f.id, -w.body(f.id).unwrap().velocity * 1.25)
        .unwrap();
    for _ in 0..270 {
        while !w.step(&scene, &[here]).unwrap().advanced {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    assert!(w.body(f.id).unwrap().sleeping);
    drain(&mut s, &mut w, &[fringe]);
    assert_eq!(f.park(&mut s, &mut w), DebrisState::Static);
    assert!(w.step(&scene, &[fringe]).unwrap().advanced);
    assert_eq!(f.park(&mut s, &mut w), DebrisState::Static);
    let at = w.body(f.id).unwrap().position;
    assert_eq!(
        w.ray(at - DVec3::Z, DVec3::Z, 5., None).unwrap().body,
        Some(f.id)
    );
    // When the player returns the old support may have disappeared.
    // Thaw with the same ID even before any explicit interaction.
    drain(&mut s, &mut w, &[here]);
    assert_eq!(f.park(&mut s, &mut w), DebrisState::Resident);
    assert!(!w.body(f.id).unwrap().sleeping);
    for _ in 0..180 {
        assert!(w.step(&scene, &[here]).unwrap().advanced);
    }
    drain(&mut s, &mut w, &[fringe]);
    assert_eq!(f.park(&mut s, &mut w), DebrisState::Static);
    let at = w.body(f.id).unwrap().position;
    w.apply_impulse_at(f.id, -DVec3::Z * 5., at).unwrap();
    assert!(w.body(f.id).unwrap().velocity.z < -3.9);
    drain(&mut s, &mut w, &[here]);
    assert_eq!(f.park(&mut s, &mut w), DebrisState::Resident);
    assert!(w.step(&scene, &[here]).unwrap().advanced);
    assert!(w.body(f.id).unwrap().position.z < at.z);
}

#[test]
fn streaming_many_fragments_bounds_work_and_reuses_space_across_multiple_visits() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let mut s = Stream::new(CONFIG).unwrap();
    let mut bodies: Vec<_> = (0..48)
        .map(|i| Fragment::new(&mut w, DVec3::X * i as f64))
        .collect();
    let all = Anchor {
        center: DVec3::ZERO,
        radius: 100.,
    };
    for _ in 0..3 {
        for batch in bodies.chunks_mut(2) {
            assert!(drain(&mut s, &mut w, &[AWAY]).is_empty());
            for f in batch {
                assert_eq!(f.park(&mut s, &mut w), DebrisState::Unloaded);
            }
        }
        let mut extra = Fragment::new(&mut w, DVec3::X * 99.);
        assert_eq!(extra.park(&mut s, &mut w), DebrisState::Resident);
        assert!(w.remove(extra.id));
        assert_eq!(s.archived(), 48);
        assert!(drain(&mut s, &mut w, &[AWAY]).is_empty());
        bodies = drain(&mut s, &mut w, &[all])
            .into_iter()
            .map(|r| Fragment {
                id: r.body,
                volume: r.volume,
                shape: r.shape,
            })
            .collect();
        assert_eq!(bodies.len(), 48);
        for (i, f) in bodies.iter().enumerate() {
            assert_eq!(w.body(f.id).unwrap().position.x, i as f64);
        }
        assert_eq!(s.archived(), 0);
    }
}

#[test]
fn config_and_bad_volume_errors_do_not_remove_live_geometry() {
    for cfg in [
        DebrisConfig {
            prefetch: -0.5,
            ..CONFIG
        },
        DebrisConfig {
            prefetch: CONFIG.retain,
            ..CONFIG
        },
        DebrisConfig {
            retain: f64::INFINITY,
            ..CONFIG
        },
        DebrisConfig {
            max_in_flight: 0,
            ..CONFIG
        },
    ] {
        assert!(Stream::new(cfg).is_err());
    }
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let mut s = Stream::new(DebrisConfig {
        prefetch: 0.,
        ..CONFIG
    })
    .unwrap();
    let mut f = Fragment::new(&mut w, DVec3::ZERO);
    for a in [
        Anchor {
            radius: -1.,
            ..NEAR
        },
        Anchor {
            center: DVec3::NAN,
            ..NEAR
        },
        Anchor {
            radius: f64::INFINITY,
            ..NEAR
        },
    ] {
        assert!(s.pump(&mut w, &[a], |_| panic!()).is_err());
    }
    let origin = Anchor {
        center: DVec3::ZERO,
        radius: 0.,
    };
    drain(&mut s, &mut w, &[origin]);
    assert_eq!(f.park(&mut s, &mut w), DebrisState::Resident);
    for (density, del) in [(0., false), (f64::MAX, false), (1., true)] {
        if del {
            f.volume.set_voxel(IVec3::ZERO, None);
        }
        assert!(
            s.park(
                &mut w,
                Debris {
                    body: f.id,
                    volume: &mut f.volume,
                    shape: &f.shape,
                    kg_per_cell: density,
                    tag: 1
                }
            )
            .is_err()
        );
        assert!(w.body(f.id).is_some());
        assert_eq!(s.archived(), 0);
    }
}

#[test]
fn exact_margin_boundaries_and_active_reads_take_priority() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let mut s = Stream::new(DebrisConfig {
        max_in_flight: 1,
        ..CONFIG
    })
    .unwrap();
    let origin = Anchor {
        center: DVec3::ZERO,
        radius: 0.,
    };
    let mut far = Fragment::new(&mut w, DVec3::Y * 3.25);
    let mut near = Fragment::new(&mut w, DVec3::Y * 1.25);
    drain(
        &mut s,
        &mut w,
        &[Anchor {
            center: DVec3::Y * 9.5,
            radius: 0.,
        }],
    );
    assert_eq!(far.park(&mut s, &mut w), DebrisState::Resident);
    for f in [&mut far, &mut near] {
        drain(&mut s, &mut w, &[AWAY]);
        assert_eq!(f.park(&mut s, &mut w), DebrisState::Unloaded);
    }
    drain(&mut s, &mut w, &[AWAY]);
    let status = s.pump(&mut w, &[origin], |_| panic!()).unwrap();
    assert_eq!(
        (status.blocking, status.pending, status.in_flight),
        (1, 2, 1)
    );
    let restored = drain(&mut s, &mut w, &[origin]);
    assert_eq!(
        restored.iter().map(|f| f.previous).collect::<Vec<_>>(),
        [near.id, far.id]
    );
}

#[test]
fn disk_cache_releases_files_and_a_failed_read_can_be_retried() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let mut s = Stream::in_directory(CONFIG, dir.path()).unwrap();
    let mut f = Fragment::new(&mut w, DVec3::ZERO);
    drain(&mut s, &mut w, &[AWAY]);
    assert_eq!(f.park(&mut s, &mut w), DebrisState::Unloaded);
    drain(&mut s, &mut w, &[AWAY]);
    let path = dir
        .path()
        .read_dir()
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let saved = std::fs::read(&path).unwrap();
    assert_eq!(saved.len(), 5 * 17);
    std::fs::write(&path, &saved[..16]).unwrap();
    let start = Instant::now();
    loop {
        if let Err(e) = s.pump(&mut w, &[NEAR], |_| panic!("installed partial debris")) {
            assert_eq!(e.kind(), std::io::ErrorKind::UnexpectedEof);
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(s.archived(), 1);
    std::fs::write(&path, &saved).unwrap();
    assert_eq!(drain(&mut s, &mut w, &[NEAR]).len(), 1);
    drop(s);
    assert!(!path.exists());
}

#[test]
fn unavailable_cache_keeps_the_only_copy_and_applies_backpressure() {
    let dir = tempfile::tempdir().unwrap();
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let mut s = Stream::in_directory(CONFIG, dir.path().join("missing")).unwrap();
    let mut f = Fragment::new(&mut w, DVec3::ZERO);
    drain(&mut s, &mut w, &[AWAY]);
    assert_eq!(f.park(&mut s, &mut w), DebrisState::Unloaded);
    drain(&mut s, &mut w, &[AWAY]);
    assert_eq!(
        s.pump(&mut w, &[AWAY], |_| panic!())
            .unwrap()
            .memory_fallbacks,
        1
    );
    let mut next = Fragment::new(&mut w, DVec3::X * 4.);
    assert_eq!(next.park(&mut s, &mut w), DebrisState::Resident);
    let pieces = drain(&mut s, &mut w, &[NEAR]);
    assert_eq!(pieces.len(), 1);
    assert_eq!(pieces[0].volume.material(IVec3::ZERO), Some(8));
    assert_eq!(
        s.pump(&mut w, &[AWAY], |_| panic!())
            .unwrap()
            .memory_fallbacks,
        0
    );
    assert_eq!(next.park(&mut s, &mut w), DebrisState::Unloaded);
}

#[test]
fn checkpoint_restores_editable_bodies_joint_endpoints_and_archived_motion() {
    use roxlap_physics::checkpoint::{Reader, Writer};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("slot");
    {
        let mut w = PhysicsWorld::new(Config::default()).unwrap();
        let mut s = Stream::new(CONFIG).unwrap();
        let mut far = Fragment::new(&mut w, AWAY.center);
        drain(&mut s, &mut w, &[NEAR]);
        assert_eq!(far.park(&mut s, &mut w), DebrisState::Unloaded);
        let f = Fragment::new(&mut w, DVec3::ZERO);
        let link = w
            .connect(
                Attachment::World(DVec3::Z),
                Attachment::Local(f.id, DVec3::ZERO),
                Joint::Rope { length: 1. },
            )
            .unwrap();
        let mut out = Writer::create(&path).unwrap();
        w.save_voxels(f.id, &f.volume, &f.shape, 0.25, &mut out)
            .unwrap();
        assert_eq!(w.save_joints(&[f.id], &mut out).unwrap(), [link]);
        s.save(&mut out, |tag| *tag).unwrap();
        out.commit().unwrap();
    }
    let mut r = Reader::open(&path).unwrap();
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let _ = w.spawn(Body::ball(DVec3::splat(22.), 1., 1.)).unwrap();
    let local = w.load_voxels(&mut r).unwrap();
    let links = w.load_joints(&[local.body], &mut r).unwrap();
    assert!(
        matches!(w.joint_attachments(links[0]),Some([Attachment::World(_),Attachment::Local(id,_)]) if id==local.body)
    );
    assert_eq!(local.volume.material(IVec3::X), Some(9));
    let mut s = Stream::new(CONFIG).unwrap();
    s.load(&mut r, Ok).unwrap();
    r.finish().unwrap();
    assert!(drain(&mut s, &mut w, &[NEAR]).is_empty());
    assert_eq!(s.archived(), 1);
    let far = drain(&mut s, &mut w, &[AWAY]).pop().unwrap();
    assert_eq!(far.tag, 42);
    assert_eq!(w.body(far.body).unwrap().velocity, DVec3::new(1., -2., 3.));
    assert_eq!(far.volume.material(-IVec3::X), Some(7));
    assert_eq!(far.scale, 0.5);
}

#[test]
fn checkpoint_keeps_a_primitive_collider_with_its_editable_geometry() {
    use roxlap_physics::checkpoint::{Reader, Writer};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ball");
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let f = Fragment::new(&mut w, DVec3::ZERO);
    let ball = w.spawn(Body::ball(AWAY.center, 2., 1.25)).unwrap();
    let mut out = Writer::create(&path).unwrap();
    w.save_voxels(ball, &f.volume, &f.shape, 0.25, &mut out)
        .unwrap();
    out.commit().unwrap();
    let mut input = Reader::open(&path).unwrap();
    let mut restored = PhysicsWorld::new(Config::default()).unwrap();
    let local = restored.load_voxels(&mut input).unwrap();
    input.finish().unwrap();
    assert_eq!(restored.body(local.body).unwrap().position, AWAY.center);
    assert_eq!(local.volume.material(IVec3::X), Some(9));
    assert!(restored.step(&Scene::new(), &[AWAY]).unwrap().advanced);
    let center = restored.body(local.body).unwrap().position;
    let hit = restored
        .ray(center - DVec3::Y * 5., DVec3::Y, 8., None)
        .unwrap();
    assert_eq!(hit.body, Some(local.body));
    assert!((hit.point.distance(center) - 2.).abs() < 1e-8);
}
