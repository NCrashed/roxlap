//! Public joint, streaming and first-person interaction regressions.
use glam::{DQuat, DVec3, IVec3};
use roxlap_physics::{
    Anchor,
    Attachment::{Local, World},
    Body, Config, Joint, PhysicsWorld, Shape,
};
use roxlap_scene::{GridTransform, Scene, VoxColor};

const HERE: Anchor = Anchor {
    center: DVec3::ZERO,
    radius: 5.,
};
fn world() -> PhysicsWorld {
    PhysicsWorld::new(Config::default()).unwrap()
}

#[test]
fn off_centre_push_opens_a_limited_hinge_and_unpinning_releases_it() {
    let mut w = world();
    let scene = Scene::new();
    let arm = DVec3::X;
    let id = w
        .spawn(Body::cuboid(arm, DVec3::new(1., 0.07, 1.), 4.))
        .unwrap();
    let joint = w
        .connect(
            World(DVec3::ZERO),
            Local(id, -arm),
            Joint::Hinge {
                axis: DVec3::Z,
                limits: [-0.1, 1.3],
            },
        )
        .unwrap();
    w.apply_impulse_at(id, DVec3::Y * 8., arm * 2.).unwrap();
    let mut peak = 0.0_f64;
    for _ in 0..120 {
        assert!(w.step(&scene, &[HERE]).unwrap().advanced);
        let b = w.body(id).unwrap();
        assert!(b.position.distance(b.rotation * arm) < 0.02);
        peak = peak.max(b.position.y.atan2(b.position.x));
    }
    assert!((1.25..1.35).contains(&peak), "{peak}");
    assert!(w.disconnect(joint));
    assert!(!w.disconnect(joint));
    for _ in 0..30 {
        w.step(&scene, &[HERE]).unwrap();
    }
    assert!(w.body(id).unwrap().position.z > 1.);
}

#[test]
fn linked_bodies_stream_together_but_do_not_bridge_through_world_pins() {
    let mut w = world();
    let mut scene = Scene::new();
    let terrain = scene.add_grid(GridTransform::identity());
    scene
        .grid_mut(terrain)
        .unwrap()
        .set_voxel(IVec3::new(130, 0, 1), Some(VoxColor(0x8077_6655)));
    let mut ball = |x| w.spawn(Body::ball(DVec3::X * x, 0.2, 1.)).unwrap();
    let (a, b, c, d) = (ball(0.), ball(65.), ball(130.), ball(260.));
    let zero = DVec3::ZERO;
    for (id, x) in [(a, 0.), (d, 260.)] {
        w.connect(
            World(DVec3::X * x - DVec3::Z),
            Local(id, zero),
            Joint::Rope { length: 1. },
        )
        .unwrap();
    }
    w.connect(Local(b, zero), Local(a, zero), Joint::Rope { length: 65. })
        .unwrap();
    let last = w
        .connect(
            Local(b, DVec3::X * 32.5),
            Local(c, -DVec3::X * 32.5),
            Joint::Ball,
        )
        .unwrap();
    let cold = w.step(&scene, &[HERE]).unwrap();
    assert_eq!(cold.terrain.blocking, 1);
    assert!(!cold.advanced);
    let start = std::time::Instant::now();
    while !w.step(&scene, &[HERE]).unwrap().advanced {
        assert!(start.elapsed().as_secs() < 5);
        std::thread::yield_now();
    }
    assert!(!w.body(c).unwrap().suspended);
    assert!(w.body(d).unwrap().suspended);
    w.step(&scene, &[]).unwrap();
    assert!(w.body(b).unwrap().suspended);
    assert!(!w.step(&scene, &[HERE]).unwrap().advanced);
    while !w.step(&scene, &[HERE]).unwrap().advanced {
        assert!(start.elapsed().as_secs() < 5);
        std::thread::yield_now();
    }
    assert!(!w.body(b).unwrap().suspended);
    assert!(w.remove(b));
    assert!(!w.disconnect(last));
    assert_eq!(w.step(&scene, &[HERE]).unwrap().terrain.chunks, 0);
    assert!(w.body(c).unwrap().suspended);
}

#[test]
fn rope_can_go_slack_and_stops_a_fall() {
    let mut w = world();
    let scene = Scene::new();
    let b = w.spawn(Body::ball(DVec3::Z * 0.3, 0.1, 1.)).unwrap();
    w.connect(
        World(DVec3::ZERO),
        Local(b, DVec3::ZERO),
        Joint::Rope { length: 2. },
    )
    .unwrap();
    w.step(&scene, &[HERE]).unwrap();
    assert!((0.3..0.31).contains(&w.body(b).unwrap().position.z));
    for _ in 0..100 {
        w.step(&scene, &[HERE]).unwrap();
    }
    assert!((w.body(b).unwrap().position.z - 2.).abs() < 0.01);
}

#[test]
fn ray_respects_near_wall_and_excludes_upright_walker() {
    let mut w = world();
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    scene
        .grid_mut(grid)
        .unwrap()
        .set_voxel(IVec3::new(2, 0, 0), Some(VoxColor(0x8077_6655)));
    let eye = DVec3::splat(0.5);
    let mut b = Body::ball(eye, 0.3, 1.);
    b.shape = Shape::UprightCapsule {
        half_segment: 0.6,
        radius: 0.3,
    };
    let me = w.spawn(b).unwrap();
    let other = w.spawn(Body::ball(eye + DVec3::X * 3., 0.3, 1.)).unwrap();
    let start = std::time::Instant::now();
    while !w.pump(&scene, &[HERE]).unwrap().is_ready() {
        assert!(start.elapsed().as_secs() < 5);
    }
    w.apply_impulse_at(me, DVec3::Y, eye + DVec3::X).unwrap();
    w.step(&scene, &[HERE]).unwrap();
    assert_eq!(w.body(me).unwrap().rotation, DQuat::IDENTITY);
    let ray = |w: &PhysicsWorld, range| w.ray(eye, DVec3::X * 2., range, Some(me));
    assert!(ray(&w, 1.).is_none());
    assert!(ray(&w, f64::INFINITY).is_none());
    assert_eq!(w.ray(eye, DVec3::X, 4., None).unwrap().point, eye);
    let wall = ray(&w, 5.).unwrap();
    assert_eq!(wall.body, None);
    assert_eq!(wall.normal, -DVec3::X);
    assert_eq!(wall.point, eye + DVec3::X * 1.5);
    assert_eq!(w.ray(eye, DVec3::X, 4., None).unwrap().body, Some(me));
    scene
        .grid_mut(grid)
        .unwrap()
        .set_voxel(IVec3::new(2, 0, 0), None);
    while !w.step(&scene, &[HERE]).unwrap().advanced {
        assert!(start.elapsed().as_secs() < 5);
    }
    assert_eq!(ray(&w, 5.).unwrap().body, Some(other));
}

#[test]
fn rejects_stale_and_nonphysical_inputs_before_changing_the_solver() {
    let mut w = world();
    let z = DVec3::ZERO;
    let bad = DVec3::NAN;
    let id = w.spawn(Body::ball(z, 1., 2.)).unwrap();
    let (a, b) = (World(z), Local(id, z));
    for (p, q) in [(a, a), (b, b), (a, Local(id, bad)), (World(bad), b)] {
        assert!(w.connect(p, q, Joint::Ball).is_err());
    }
    for (axis, limits) in [
        (z, [0., 1.]),
        (DVec3::Z, [0., 0.]),
        (DVec3::Z, [f64::NEG_INFINITY, 1.]),
        (DVec3::Z, [0., f64::INFINITY]),
    ] {
        assert!(w.connect(a, b, Joint::Hinge { axis, limits }).is_err());
    }
    assert!(w.connect(a, b, Joint::Rope { length: 0. }).is_err());
    for (p, q) in [(z, bad), (bad, z)] {
        assert!(w.apply_impulse_at(id, p, q).is_err());
    }
    assert!(w.ray(bad, DVec3::X, 10., None).is_none());
    assert!(w.ray(z, z, 10., None).is_none());
    assert!(w.ray(z, DVec3::X, -1., None).is_none());
    assert!(w.remove(id));
    assert!(w.connect(a, b, Joint::Ball).is_err());
    assert!(!w.apply_impulse_at(id, z, z).unwrap());
    for (half_segment, radius, rotation) in [
        (1., 0., DQuat::IDENTITY),
        (0., 1., DQuat::IDENTITY),
        (1., 1., DQuat::from_rotation_x(1.)),
    ] {
        let mut body = Body::ball(z, 1., 1.);
        body.rotation = rotation;
        body.shape = Shape::UprightCapsule {
            half_segment,
            radius,
        };
        assert!(w.spawn(body).is_err());
    }
}

#[test]
fn slack_rope_allows_its_ends_to_overlap_until_cut() {
    let mut w = world();
    let scene = Scene::new();
    let a = w.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
    let b = w.spawn(Body::ball(DVec3::X, 1., 1.)).unwrap();
    let j = w
        .connect(
            Local(a, DVec3::ZERO),
            Local(b, DVec3::ZERO),
            Joint::Rope { length: 4. },
        )
        .unwrap();
    let separation = |w: &PhysicsWorld| {
        w.body(a)
            .unwrap()
            .position
            .distance(w.body(b).unwrap().position)
    };
    for _ in 0..8 {
        w.step(&scene, &[HERE]).unwrap();
    }
    assert!((separation(&w) - 1.).abs() < 1e-6);
    w.disconnect(j);
    for _ in 0..60 {
        w.step(&scene, &[HERE]).unwrap();
    }
    assert!((separation(&w) - 2.).abs() < 0.02);
}

#[test]
fn off_centre_impulse_wakes_a_sleeping_pendulum() {
    let mut w = world();
    let scene = Scene::new();
    let b = w.spawn(Body::ball(DVec3::Z, 0.2, 1.)).unwrap();
    w.connect(World(DVec3::ZERO), Local(b, -DVec3::Z), Joint::Ball)
        .unwrap();
    for _ in 0..240 {
        w.step(&scene, &[HERE]).unwrap();
    }
    assert!(w.body(b).unwrap().sleeping);
    assert!(w.apply_impulse_at(b, DVec3::X, DVec3::Z * 1.1).unwrap());
    assert!(!w.body(b).unwrap().sleeping);
    for _ in 0..15 {
        w.step(&scene, &[HERE]).unwrap();
    }
    assert!(w.body(b).unwrap().position.x > 0.15);
}

#[test]
fn damping_slows_rotation_and_translation_and_rejects_bad_rates() {
    let mut w = world();
    let scene = Scene::new();
    let b = w.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
    for (linear, angular) in [(-0.1, 0.), (0., -0.1), (f64::NAN, 1.), (1., f64::INFINITY)] {
        assert!(w.set_damping(b, linear, angular).is_err());
    }
    assert!(w.set_damping(b, 0., 0.).unwrap());
    assert!(w.set_damping(b, 2., 5.).unwrap());
    w.apply_impulse_at(b, DVec3::X, DVec3::Y).unwrap();
    for _ in 0..30 {
        w.step(&scene, &[HERE]).unwrap();
    }
    let state = w.body(b).unwrap();
    assert!((0.34..0.40).contains(&state.velocity.x));
    assert!((0.4..0.54).contains(&state.rotation.to_scaled_axis().length()));
    assert!(w.remove(b));
    assert!(!w.set_damping(b, 2., 5.).unwrap());
}

#[test]
fn movable_spring_tracks_a_world_target_with_limited_force_and_releases() {
    let mut w = world();
    let scene = Scene::new();
    let id = w.spawn(Body::ball(DVec3::ZERO, 0.2, 1.)).unwrap();
    let local = Local(id, DVec3::ZERO);
    let spring = Joint::PointSpring {
        stiffness: 300.,
        damping: 30.,
        max_force: 60.,
    };
    let tether = w.connect(World(DVec3::ZERO), local, spring).unwrap();
    assert!(w.move_pin(tether, DVec3::NAN).is_err());
    let goal = DVec3::new(1.2, -0.6, 0.45);
    assert!(w.move_pin(tether, goal).unwrap());
    w.step(&scene, &[HERE]).unwrap();
    let b = w.body(id).unwrap();
    assert!((0.9..=1.001).contains(&b.velocity.x));
    for _ in 0..100 {
        w.step(&scene, &[HERE]).unwrap();
    }
    let b = w.body(id).unwrap();
    assert!(b.position.distance(goal) < 0.05, "{b:?}");
    assert!(b.velocity.length() < 0.01);
    for _ in 0..180 {
        w.step(&scene, &[HERE]).unwrap();
    }
    assert!(w.body(id).unwrap().sleeping);
    assert!(w.move_pin(tether, goal + DVec3::X).unwrap());
    w.step(&scene, &[HERE]).unwrap();
    assert!(w.body(id).unwrap().velocity.x > 0.9);
    assert!(w.disconnect(tether));
    assert!(!w.move_pin(tether, goal).unwrap());
    for _ in 0..20 {
        w.step(&scene, &[HERE]).unwrap();
    }
    assert!(w.body(id).unwrap().position.z > 0.9);
    for (stiffness, damping, max_force) in [(0., 1., 1.), (1., 0., 1.), (1., 1., 0.)] {
        assert!(
            w.connect(
                World(goal),
                local,
                Joint::PointSpring {
                    stiffness,
                    damping,
                    max_force
                }
            )
            .is_err()
        );
    }
    let reversed = w.connect(local, World(goal), spring).unwrap();
    assert!(w.move_pin(reversed, goal).is_err());
}

#[test]
fn either_world_pin_can_follow_a_rotated_fragment_without_twisting_a_hinge() {
    for reverse in [false, true] {
        let mut w = world();
        let mut frame = Body::ball(DVec3::new(-1., 1., 0.), 0.3, 5.);
        frame.rotation = DQuat::from_rotation_y(0.7);
        let id = w.spawn(frame).unwrap();
        let end = w.spawn(Body::ball(DVec3::X, 0.3, 1.)).unwrap();
        let pin = DVec3::new(0.1, 0.2, 0.3);
        let mut ends = [World(pin), Local(end, pin - DVec3::X)];
        if reverse {
            ends.reverse();
        }
        let j = w
            .connect(
                ends[0],
                ends[1],
                Joint::Hinge {
                    axis: DVec3::Z,
                    limits: [-0.1, 0.1],
                },
            )
            .unwrap();
        assert!(w.transfer_pin(j, end).is_err());
        let stale = w.spawn(frame).unwrap();
        assert!(w.remove(stale));
        assert!(w.transfer_pin(j, stale).is_err());
        assert!(w.transfer_pin(j, id).unwrap());
        assert!(w.transfer_pin(j, id).is_err());
        let mut anchors = w.joint_attachments(j).unwrap();
        if reverse {
            anchors.reverse();
        }
        let [Local(a, offset), Local(b, arm)] = anchors else {
            panic!("pin still fixed")
        };
        assert_eq!((a, b), (id, end));
        assert!(pin.distance(frame.position + frame.rotation * offset) < 1e-9);
        assert_eq!(arm, pin - DVec3::X);
        let scene = Scene::new();
        for _ in 0..20 {
            w.step(&scene, &[HERE]).unwrap();
        }
        let state = w.body(id).unwrap();
        assert!(state.position.z > 0.3);
        assert!(state.rotation.angle_between(frame.rotation).abs() < 1e-6);
        assert!(
            w.body(end)
                .unwrap()
                .rotation
                .angle_between(DQuat::IDENTITY)
                .abs()
                < 1e-6
        );
        assert!(w.remove(id));
        assert!(!w.transfer_pin(j, end).unwrap());
    }
}

#[test]
fn transfer_pin_wakes_sleeping_endpoints() {
    let mut w = world();
    let scene = Scene::new();
    let mut hanging = |x| {
        let at = DVec3::new(x, 0., 0.);
        let id = w.spawn(Body::ball(at, 0.1, 1.)).unwrap();
        let link = w
            .connect(World(at), Local(id, DVec3::ZERO), Joint::Ball)
            .unwrap();
        (id, link)
    };
    let (a, link) = hanging(-1.);
    let (b, _) = hanging(1.);
    for _ in 0..200 {
        w.step(&scene, &[HERE]).unwrap();
    }
    assert!(w.body(a).unwrap().sleeping && w.body(b).unwrap().sleeping);
    assert!(w.transfer_pin(link, b).unwrap());
    w.step(&scene, &[HERE]).unwrap();
    assert!(!w.body(a).unwrap().sleeping);
    assert!(!w.body(b).unwrap().sleeping);
}
