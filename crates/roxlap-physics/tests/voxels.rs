//! Rebuild a live prop and keep its pivot and joints.
use glam::{DQuat, DVec3, IVec3};
use roxlap_physics::{Anchor, Attachment, Body, Config, Joint, PhysicsWorld, VoxelShape};
use roxlap_scene::{Grid, GridTransform, Scene, VoxColor};

const HERE: Anchor = Anchor {
    center: DVec3::ZERO,
    radius: 5.,
};
const PAINT: Option<VoxColor> = Some(VoxColor(0x80cc_8855));

#[test]
fn edit_a_rotated_body_without_moving_the_pivot_or_detaching_it() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let scene = Scene::new();
    let mut b = Body::ball(DVec3::X, 0.2, 1.);
    b.rotation = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
    let id = w.spawn(b).unwrap();
    let pin = w
        .connect(
            Attachment::World(b.position),
            Attachment::Local(id, DVec3::ZERO),
            Joint::Ball,
        )
        .unwrap();
    let mut g = Grid::new(GridTransform::identity());
    let p = IVec3::splat(8);
    g.set_rect(p - IVec3::ONE, p, PAINT);
    let bake = |g: &Grid| {
        VoxelShape::from_chunk(g.chunk(IVec3::ZERO).unwrap(), p.as_dvec3(), 0.5)
            .unwrap()
            .unwrap()
    };
    let old = bake(&g);
    assert_eq!(old.count(), 8);
    let origin = DVec3::new(0.75, 3., 0.25);
    let pick = |shape: &VoxelShape| {
        shape
            .pick(w.body(id).unwrap(), origin, -DVec3::Y, 5.)
            .unwrap()
    };
    let face = pick(&old);
    assert_eq!(face.cell, p);
    assert_eq!(face.normal, IVec3::X);
    assert!((face.distance - 2.5).abs() < 1e-6);
    g.set_voxel(face.cell + face.normal, PAINT);
    let larger = bake(&g);
    assert_eq!(pick(&larger).cell, p + IVec3::X);
    assert_eq!(larger.count(), 9);
    assert!(w.set_voxel_shape(id, &larger, 0.5).unwrap());
    assert_eq!(w.body(id).unwrap().position, b.position);
    w.step(&scene, &[HERE]).unwrap();
    assert!((w.ray(origin, -DVec3::Y, 5., None).unwrap().point.y - 1.).abs() < 0.01);
    g.set_voxel(p + IVec3::X, None);
    g.set_voxel(p, None);
    let cut = bake(&g);
    assert_eq!(cut.count(), 7);
    assert!(w.set_voxel_shape(id, &cut, 0.5).unwrap());
    w.step(&scene, &[HERE]).unwrap();
    assert!(w.ray(origin, -DVec3::Y, 5., None).unwrap().point.y.abs() < 0.01);
    assert!(w.disconnect(pin));
    assert!(w.set_voxel_shape(id, &cut, 0.).is_err());
    assert!(w.remove(id));
    assert!(!w.set_voxel_shape(id, &cut, 0.5).unwrap());
}

#[test]
fn linked_solids_can_strike_each_other_when_requested() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let scene = Scene::new();
    let a = w.spawn(Body::ball(DVec3::ZERO, 0.5, 1.)).unwrap();
    let b = w.spawn(Body::ball(DVec3::X * 1.01, 0.5, 1.)).unwrap();
    assert_eq!(w.contact_impulse(a, b), 0.);
    let j = w
        .connect(
            Attachment::Local(a, DVec3::ZERO),
            Attachment::Local(b, DVec3::ZERO),
            Joint::Rope { length: 2. },
        )
        .unwrap();
    assert!(w.set_joint_contacts(j, true));
    w.apply_impulse(a, DVec3::X * 3.).unwrap();
    w.step(&scene, &[HERE]).unwrap();
    let peak = w.contact_impulse(a, b);
    w.step(&scene, &[HERE]).unwrap();
    assert!(peak.max(w.contact_impulse(b, a)) > 0.5);
    w.remove(b);
    assert!(!w.set_joint_contacts(j, false));
    assert_eq!(w.contact_impulse(a, b), 0.);
    assert_eq!(w.contact_impulse(b, a), 0.);
}

#[test]
fn empty_invalid_and_inside_picks_have_no_face() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let id = w.spawn(Body::ball(DVec3::ZERO, 0.2, 1.)).unwrap();
    let b = w.body(id).unwrap();
    let mut g = Grid::new(GridTransform::identity());
    let p = IVec3::splat(1);
    g.set_voxel(p, PAINT);
    let v = g.chunk(IVec3::ZERO).unwrap();
    assert!(VoxelShape::from_chunk(v, DVec3::NAN, 1.).is_err());
    assert!(VoxelShape::from_chunk(v, DVec3::ZERO, 0.).is_err());
    let solid = VoxelShape::from_chunk(v, DVec3::splat(1.5), 1.)
        .unwrap()
        .unwrap();
    for (from, dir, range) in [
        (DVec3::ZERO, DVec3::X, 5.),
        (DVec3::NAN, DVec3::X, 5.),
        (DVec3::X, -DVec3::X, -1.),
        (DVec3::X, -DVec3::X, f64::INFINITY),
        (DVec3::X, DVec3::ZERO, 1.),
        (DVec3::X, DVec3::X, 1.),
    ] {
        assert!(solid.pick(b, from, dir, range).is_none());
    }
    g.set_voxel(p, None);
    assert!(
        VoxelShape::from_chunk(g.chunk(IVec3::ZERO).unwrap(), DVec3::ZERO, 1.)
            .unwrap()
            .is_none()
    );
}

#[test]
fn a_new_voxel_contributes_mass_to_the_existing_body() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let id = w.spawn(Body::ball(DVec3::ZERO, 0.2, 1.)).unwrap();
    let mut g = Grid::new(GridTransform::identity());
    g.set_rect(IVec3::ZERO, IVec3::X * 2, PAINT);
    let shape = VoxelShape::from_chunk(g.chunk(IVec3::ZERO).unwrap(), DVec3::ZERO, 1.)
        .unwrap()
        .unwrap();
    assert!(w.set_voxel_shape(id, &shape, 2.).unwrap());
    w.apply_impulse(id, DVec3::X * 6.).unwrap();
    assert!((w.body(id).unwrap().velocity.x - 1.).abs() < 1e-8);
}

#[test]
fn enabling_joint_contacts_wakes_a_sleeping_pair() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let scene = Scene::new();
    let a = w.spawn(Body::ball(DVec3::ZERO, 0.5, 1.)).unwrap();
    let b = w.spawn(Body::ball(DVec3::Z * 0.9, 0.5, 1.)).unwrap();
    w.connect(
        Attachment::World(DVec3::ZERO),
        Attachment::Local(a, DVec3::ZERO),
        Joint::Ball,
    )
    .unwrap();
    let link = w
        .connect(
            Attachment::Local(a, DVec3::ZERO),
            Attachment::Local(b, -DVec3::Z * 0.9),
            Joint::Ball,
        )
        .unwrap();
    for _ in 0..240 {
        w.step(&scene, &[HERE]).unwrap();
    }
    assert!(w.body(b).unwrap().sleeping);
    assert_eq!(w.contact_impulse(a, b), 0.);
    assert!(w.set_joint_contacts(link, true));
    w.step(&scene, &[HERE]).unwrap();
    assert!(!w.body(b).unwrap().sleeping);
}
