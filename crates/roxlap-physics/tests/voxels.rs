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

#[test]
fn separate_face_connected_solids_retain_colours_and_rebind_each_joint_end() {
    use Attachment::{Local, World};
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let id = w.spawn(Body::ball(DVec3::Y * 4., 1., 1.)).unwrap();
    let attach = |x| Local(id, DVec3::new(x, 0.25, 0.25));
    let pin = |x| World(DVec3::new(x, 4.25, 0.25));
    let left = w.connect(pin(-0.75), attach(-0.75), Joint::Ball).unwrap();
    let right = w.connect(attach(0.75), pin(0.75), Joint::Ball).unwrap();
    let gone = w.connect(pin(0.25), attach(0.25), Joint::Ball).unwrap();
    let mut g = Grid::new(GridTransform::identity());
    let p = IVec3::splat(8);
    g.set_rect(p - IVec3::new(3, 0, 0), p - IVec3::X, PAINT);
    let gold = Some(VoxColor(0x80ee_bb11));
    g.set_rect(p + IVec3::X, p + IVec3::new(1, 0, 1), gold);
    // Edge and corner touches are not load-bearing.
    g.set_voxel(p + IVec3::new(1, 1, 2), PAINT);
    g.set_voxel(p + IVec3::new(2, 2, 3), gold);
    let v = g.chunk(IVec3::ZERO).unwrap();
    let parts = w.rebuild_voxels(id, v, p.as_dvec3(), 0.5, 2.).unwrap();
    assert_eq!(
        parts.iter().map(|f| f.shape.count()).collect::<Vec<_>>(),
        [3, 2, 1, 1]
    );
    assert_eq!(parts[0].body, id);
    let child = parts[1].body;
    assert_ne!(child, id);
    let isolated = parts[1].to_chunk(v);
    assert_eq!(isolated.voxel_color(9, 8, 8), gold);
    assert_eq!(isolated.voxel_color(9, 8, 9), gold);
    assert_eq!(isolated.voxel_color(7, 8, 8), None);
    assert_eq!(
        VoxelShape::from_chunk(&isolated, p.as_dvec3(), 0.5)
            .unwrap()
            .unwrap()
            .count(),
        2
    );
    assert!(matches!(w.joint_attachments(left),Some([World(_), Local(b,_)]) if b==id));
    assert!(
        matches!(w.joint_attachments(right),Some([Local(b,pt), World(_)]) if b==child && pt.x==0.75)
    );
    assert!(w.joint_attachments(gone).is_none());
    assert!(w.disconnect(right));
    w.apply_impulse(child, DVec3::X * 8.).unwrap();
    assert_eq!(w.body(child).unwrap().velocity, DVec3::X * 2.);
    assert_eq!(w.body(id).unwrap().velocity, DVec3::ZERO);
    let scene = Scene::new();
    for _ in 0..15 {
        w.step(&scene, &[HERE]).unwrap();
    }
    assert!(w.body(child).unwrap().position.z > 0.2);
}

#[test]
fn spinning_pieces_inherit_the_velocity_at_their_own_centre() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let mut body = Body::cuboid(DVec3::X, DVec3::ONE, 6.);
    body.rotation = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
    body.velocity = DVec3::Z;
    let id = w.spawn(body).unwrap();
    w.apply_impulse_at(id, 4. * DVec3::X, DVec3::X + DVec3::Y)
        .unwrap();
    let mut g = Grid::new(GridTransform::identity());
    let p = IVec3::splat(8);
    for s in [-1, 1] {
        g.set_voxel(p + s * IVec3::X, PAINT);
    }
    let v = g.chunk(IVec3::ZERO).unwrap();
    let parts = w
        .rebuild_voxels(id, v, p.as_dvec3() + DVec3::splat(0.5), 1., 1.)
        .unwrap();
    for (i, piece) in parts.iter().enumerate() {
        let state = w.body(piece.body).unwrap();
        assert_eq!(state.position, body.position);
        assert!(state.rotation.abs_diff_eq(body.rotation, 1e-8));
        let vx = 2. / 3. + if i == 0 { -1. } else { 1. };
        assert!(
            state.velocity.distance(DVec3::new(vx, 0., 1.)) < 1e-6,
            "{state:?}"
        );
    }
    w.step(&Scene::new(), &[HERE]).unwrap();
    for piece in parts {
        let r = w.body(piece.body).unwrap().rotation;
        assert!(
            ((r * body.rotation.conjugate()).to_scaled_axis().z + roxlap_physics::DT).abs()
                < 0.0001
        );
    }
}

#[test]
fn invalid_rebuild_keeps_the_old_body_and_pins() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let id = w.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
    let link = w
        .connect(
            Attachment::World(DVec3::ZERO),
            Attachment::Local(id, DVec3::ZERO),
            Joint::Ball,
        )
        .unwrap();
    let mut grid = Grid::new(GridTransform::identity());
    let v = grid.ensure_chunk(IVec3::ZERO);
    assert!(w.rebuild_voxels(id, v, DVec3::ZERO, 1., 1.).is_err());
    grid.set_voxel(IVec3::ZERO, PAINT);
    let v = grid.chunk(IVec3::ZERO).unwrap();
    for (pivot, scale, mass) in [
        (DVec3::NAN, 1., 1.),
        (DVec3::ZERO, 0., 1.),
        (DVec3::ZERO, 1., -1.),
    ] {
        assert!(w.rebuild_voxels(id, v, pivot, scale, mass).is_err());
    }
    assert!(w.joint_attachments(link).is_some());
    assert!(w.remove(id));
    assert!(w.rebuild_voxels(id, v, DVec3::ZERO, 1., 1.).is_err());
}

#[test]
fn a_pin_stays_with_a_sloped_edge_but_releases_when_carved_away() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let id = w.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
    let pin = |y| DVec3::new(0.5, y, 0.5);
    let mut attach = |y| {
        w.connect(
            Attachment::World(pin(y)),
            Attachment::Local(id, pin(y)),
            Joint::Ball,
        )
        .unwrap()
    };
    let edge = attach(-0.25);
    let miss = attach(-0.251);
    let mut grid = Grid::new(GridTransform::identity());
    grid.set_rect(IVec3::ZERO, IVec3::Y, PAINT);
    let rebuild = |w: &mut PhysicsWorld, grid: &Grid| {
        w.rebuild_voxels(id, grid.chunk(IVec3::ZERO).unwrap(), DVec3::ZERO, 1., 1.)
            .unwrap()
    };
    assert_eq!(rebuild(&mut w, &grid).len(), 1);
    assert!(w.joint_attachments(edge).is_some());
    assert!(w.joint_attachments(miss).is_none());
    grid.set_voxel(IVec3::ZERO, None);
    assert_eq!(rebuild(&mut w, &grid).len(), 1);
    assert!(w.joint_attachments(edge).is_none());
}

#[test]
fn narrow_overlaps_connect_runs_but_reversed_diagonals_do_not() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let id = w.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
    let mut grid = Grid::new(GridTransform::identity());
    let p = IVec3::splat(4);
    grid.set_rect(p + IVec3::Z, p + IVec3::Z * 2, PAINT);
    grid.set_rect(p + IVec3::X, p + IVec3::X + IVec3::Z, PAINT);
    grid.set_voxel(p + IVec3::Y, PAINT);
    let link = w
        .connect(
            Attachment::World(DVec3::new(0.5, 0.5, 1.5)),
            Attachment::Local(id, DVec3::new(0.5, 0.5, 1.5)),
            Joint::Ball,
        )
        .unwrap();
    let parts = w
        .rebuild_voxels(id, grid.chunk(IVec3::ZERO).unwrap(), p.as_dvec3(), 1., 1.)
        .unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].shape.count(), 4);
    assert_eq!(parts[1].shape.count(), 1);
    assert!(matches!(w.joint_attachments(link),Some([_, Attachment::Local(b,_)]) if b==id));
}

#[test]
fn a_sleeping_load_wakes_when_its_support_is_cut() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let scene = Scene::new();
    let support = w.spawn(Body::cuboid(DVec3::ZERO, DVec3::ONE, 4.)).unwrap();
    w.connect(
        Attachment::World(DVec3::ZERO),
        Attachment::Local(support, DVec3::ZERO),
        Joint::Ball,
    )
    .unwrap();
    let load = w.spawn(Body::ball(3. * DVec3::Z, 0.2, 0.5)).unwrap();
    let hanger = w
        .connect(
            Attachment::Local(support, DVec3::Z),
            Attachment::Local(load, -2. * DVec3::Z),
            Joint::Ball,
        )
        .unwrap();
    for _ in 0..240 {
        w.step(&scene, &[HERE]).unwrap();
    }
    assert!(w.body(load).unwrap().sleeping);
    let mut grid = Grid::new(GridTransform::identity());
    let p = IVec3::splat(2);
    grid.set_rect(p - IVec3::ONE, p - IVec3::Z, PAINT);
    w.rebuild_voxels(
        support,
        grid.chunk(IVec3::ZERO).unwrap(),
        p.as_dvec3(),
        1.,
        1.,
    )
    .unwrap();
    assert!(w.joint_attachments(hanger).is_none());
    w.step(&scene, &[HERE]).unwrap();
    assert!(w.body(load).unwrap().velocity.z > 0.1);
}

#[test]
fn spawn_voxels_preserves_pose_and_all_page_masses() {
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let mut grid = roxlap_physics::VoxelVolume::default();
    for x in [-1, 0, 32] {
        grid.set_voxel(IVec3::X * x, PAINT);
    }
    let shape = grid.bake(DVec3::ZERO, 0.1).unwrap().unwrap();
    let rot = DQuat::from_rotation_z(1.2);
    let pos = DVec3::X;
    let vel = DVec3::Y;
    for kg in [0., -1., f64::MAX, f64::NAN] {
        assert!(world.spawn_voxels(pos, rot, vel, &shape, kg).is_err());
    }
    assert!(
        world
            .spawn_voxels(DVec3::NAN, rot, vel, &shape, 1.)
            .is_err()
    );
    assert!(
        world
            .spawn_voxels(pos, DQuat::NAN, vel, &shape, 1.)
            .is_err()
    );
    assert!(
        world
            .spawn_voxels(pos, rot, DVec3::NAN, &shape, 1.)
            .is_err()
    );
    let id = world.spawn_voxels(pos, rot, vel, &shape, 2.).unwrap();
    world.apply_impulse(id, DVec3::Z * 6.).unwrap();
    let body = world.body(id).unwrap();
    assert_eq!(body.position, pos);
    assert!(body.rotation.abs_diff_eq(rot, 1e-10));
    assert!(body.velocity.abs_diff_eq(vel + DVec3::Z, 1e-10));
}

#[test]
fn cells_in_box_selects_only_the_requested_voxels_in_storage_order() {
    let mut grid = roxlap_physics::VoxelVolume::default();
    for x in -2..=2 {
        for y in -2..=2 {
            for z in -2..=2 {
                grid.set_voxel(
                    IVec3::new(x, y, z),
                    Some(VoxColor((x + 5 * y + 25 * z + 64) as u32)),
                );
            }
        }
    }
    let inside: Vec<_> = grid
        .cells()
        .filter(|(p, _)| p.abs().max_element() <= 1)
        .collect();
    assert_eq!(
        grid.cells_in_box(-IVec3::ONE, IVec3::ONE)
            .collect::<Vec<_>>(),
        inside
    );
    for axis in [IVec3::X, IVec3::Y, IVec3::Z] {
        assert_eq!(grid.cells_in_box(axis, IVec3::ZERO).count(), 0);
        assert_eq!(grid.cells_in_box(axis, axis).count(), 1);
    }
}
