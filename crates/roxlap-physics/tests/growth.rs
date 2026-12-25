//! An editable solid has a permanent local coordinate frame and can cross chunk seams.
use glam::{DQuat, DVec3, IVec3};
use roxlap_physics::{Anchor, Attachment, Body, Config, Joint, PhysicsWorld, VoxelVolume};
use roxlap_scene::{Grid, GridTransform, Scene, VoxColor};

const PAINT: VoxColor = VoxColor(0x80f0_aa21);

#[test]
fn signed_grid_import_joins_vertical_runs_and_preserves_buried_solids() {
    let mut grid = Grid::new(GridTransform::identity());
    grid.set_rect(IVec3::new(-1, 4, -3), IVec3::new(1, 6, 2), Some(PAINT));
    let volume = VoxelVolume::from_grid(&grid);
    assert_eq!(volume.cells().count(), 54);
    for z in -3..=2 {
        assert!(volume.voxel_solid(IVec3::new(0, 5, z)));
    }
    assert_eq!(volume.voxel_color(IVec3::new(-1, 5, -1)), Some(PAINT));
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let id = w.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
    let parts = w
        .rebuild_volume(id, &volume, DVec3::ZERO, 0.5, 0.25)
        .unwrap();
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].shape.count(), 54);
}

#[test]
fn grow_and_break_across_multiple_chunks_without_moving_the_pivot() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let mut b = Body::ball(DVec3::new(1., 2., 3.), 0.5, 1.);
    b.rotation = DQuat::from_rotation_y(0.61);
    let id = w.spawn(b).unwrap();
    let mut v = VoxelVolume::default();
    assert!(v.bake(DVec3::ZERO, 1.).unwrap().is_none());
    for z in -300..=300 {
        v.set_voxel(IVec3::Z * z, Some(PAINT));
    }
    let pivot = DVec3::splat(0.5);
    let anchor = DVec3::Z * 140.;
    let joint = w
        .connect(
            Attachment::World(b.position + b.rotation * anchor),
            Attachment::Local(id, anchor),
            Joint::Ball,
        )
        .unwrap();
    let parts = w.rebuild_volume(id, &v, pivot, 0.5, 2.).unwrap();
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].shape.count(), 601);
    let state = w.body(id).unwrap();
    for sign in [-1, 1] {
        let outward = b.rotation * DVec3::Z * f64::from(sign);
        let hit = parts[0]
            .shape
            .pick(state, b.position + outward * 155., -outward, 10.)
            .unwrap();
        assert_eq!(hit.cell, IVec3::Z * (sign * 300));
        assert_eq!(hit.normal, IVec3::Z * sign);
        assert!((hit.distance - 4.75).abs() < 1e-6);
    }
    v.set_voxel(IVec3::Z * 256, None);
    let parts = w.rebuild_volume(id, &v, pivot, 0.5, 2.).unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].body, id);
    assert_eq!(parts[0].shape.count(), 556);
    assert_eq!(parts[1].shape.count(), 44);
    assert_eq!(w.body(id).unwrap().position, b.position);
    let tip = parts[1].body;
    assert!(matches!(w.joint_attachments(joint),Some([_,Attachment::Local(to,_)]) if to==tip));
    let mut piece = parts[1].to_volume(&v);
    assert_eq!(piece.cells().count(), 44);
    assert_eq!(piece.voxel_color(IVec3::Z * 300), Some(PAINT));
    assert!(!piece.voxel_solid(-IVec3::Z));
    piece.set_voxel(IVec3::Z * 301, Some(PAINT));
    assert_eq!(
        w.rebuild_volume(tip, &piece, pivot, 0.5, 2.).unwrap()[0]
            .shape
            .count(),
        45
    );
    let nearby = Anchor {
        center: b.position + b.rotation * anchor,
        radius: 2.,
    };
    w.step(&Scene::new(), &[nearby]).unwrap();
    assert!(!w.body(tip).unwrap().suspended);
}

#[test]
fn sparse_edits_preserve_colour_and_stable_order_without_filling_gaps() {
    let mut v = VoxelVolume::default();
    let far = IVec3::new(1_500_000_000, -14, 256);
    let other = IVec3::new(-1_500_000_000, 10, -400);
    assert!(v.set_voxel(other, Some(PAINT)));
    assert!(v.set_voxel(far, Some(PAINT)));
    assert!(!v.set_voxel(far, Some(PAINT)));
    let gold = VoxColor(0x80ff_c000);
    assert!(v.set_voxel(far, Some(gold)));
    assert_eq!(v.cells().collect::<Vec<_>>(), [(far, gold), (other, PAINT)]);
    assert!(!v.voxel_solid(IVec3::ZERO));
    assert_eq!(v.bake(DVec3::ZERO, 1.).unwrap().unwrap().count(), 2);
    assert!(v.set_voxel(far, None));
    assert!(!v.set_voxel(far, None));
    assert!(v.bake(DVec3::NAN, 1.).is_err());
    assert!(v.bake(DVec3::ZERO, 0.).is_err());
    for end in [i32::MIN, i32::MAX] {
        assert!(!v.set_voxel(IVec3::new(1, end, 3), Some(PAINT)));
        let allowed = IVec3::new(1, 0, end - end.signum());
        assert!(v.set_voxel(allowed, Some(PAINT)));
        assert!(v.set_voxel(allowed, None));
    }
    assert_eq!(v.cells().len(), 1);
}

#[test]
fn a_distant_piece_requests_terrain_around_its_solid_instead_of_the_old_pivot() {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    scene
        .grid_mut(grid)
        .unwrap()
        .set_voxel(IVec3::ZERO, Some(PAINT));
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let id = w.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
    let mut v = VoxelVolume::default();
    let p = IVec3::new(512, 5, 5);
    v.set_voxel(p, Some(PAINT));
    w.rebuild_volume(id, &v, DVec3::ZERO, 1., 1.).unwrap();
    let at = Anchor {
        center: p.as_dvec3() + DVec3::splat(0.5),
        radius: 1.,
    };
    let step = w.step(&scene, &[at]).unwrap();
    assert!(step.advanced);
    assert_eq!(step.terrain.chunks, 0);
    assert!(!w.body(id).unwrap().suspended);
    scene
        .grid_mut(grid)
        .unwrap()
        .set_voxel(p + IVec3::Z, Some(PAINT));
    let cold = w.step(&scene, &[at]).unwrap();
    assert!(!cold.advanced);
    assert_eq!(cold.terrain.blocking, 1);
}

#[test]
#[should_panic(expected = "piece outside the source chunk")]
fn chunk_export_rejects_a_piece_across_the_edge_instead_of_wrapping_it() {
    let mut grid = Grid::new(GridTransform::identity());
    grid.set_voxel(IVec3::ZERO, Some(PAINT));
    let chunk = grid.chunk(IVec3::ZERO).unwrap();
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let id = w.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
    let mut v = VoxelVolume::default();
    v.set_voxel(IVec3::Y * chunk.vsid as i32, Some(PAINT));
    let parts = w.rebuild_volume(id, &v, DVec3::ZERO, 1., 1.).unwrap();
    let _ = parts[0].to_chunk(chunk);
}
