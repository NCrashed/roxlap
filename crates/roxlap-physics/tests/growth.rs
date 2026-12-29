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
    let picked = b.position + b.rotation * anchor;
    let joint = w.pin_at(id, picked, Joint::Ball).unwrap();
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
    assert!(
        w.joint_points(joint)
            .unwrap()
            .iter()
            .all(|p| p.distance(picked) < 1e-9)
    );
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

/// Run with cargo test --release -p roxlap-physics --test growth -- --ignored --nocapture
#[test]
#[ignore = "timing probe, no platform-specific pass threshold"]
fn alternating_single_cell_edits() {
    for size in [16, 48, 80] {
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let body = world.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
        let mut v = VoxelVolume::default();
        for y in 0..size {
            for x in 0..size {
                for z in 0..size {
                    v.set_voxel(IVec3::new(x, y, z), Some(PAINT));
                }
            }
        }
        let pivot = DVec3::splat(f64::from(size) / 2.);
        let rebuild = |w: &mut PhysicsWorld, v: &VoxelVolume| {
            assert_eq!(w.rebuild_volume(body, v, pivot, 1., 0.02).unwrap().len(), 1);
        };
        rebuild(&mut world, &v);
        let mut samples = Vec::new();
        for i in 0..41 {
            let start = std::time::Instant::now();
            v.set_voxel(IVec3::new(1, 1, 0), (i % 2 != 0).then_some(PAINT));
            rebuild(&mut world, &v);
            samples.push(start.elapsed());
        }
        samples.sort_unstable();
        println!("{size}^3 median {:?}, p95 {:?}", samples[20], samples[38]);
    }
}

#[test]
fn separate_islands_can_connect_only_through_a_neighbouring_page() {
    // A U crosses each of the three seams. Its two arms share a page
    // but their connecting strut is entirely outside it.
    for (forward, side) in [
        (IVec3::X, IVec3::Y),
        (IVec3::Y, IVec3::Z),
        (IVec3::Z, IVec3::X),
    ] {
        for edge in [-16, 0, 16] {
            let mut w = PhysicsWorld::new(Config::default()).unwrap();
            let id = w.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
            let mut v = VoxelVolume::default();
            let center = forward * edge + side * 7;
            for k in -2..=2 {
                v.set_voxel(center + side * k, Some(PAINT));
            }
            for k in 1..=4 {
                for s in [-2, 2] {
                    v.set_voxel(center + side * s - forward * k, Some(PAINT));
                }
            }
            let rebuild = |w: &mut PhysicsWorld, v: &VoxelVolume| {
                w.rebuild_volume(id, v, DVec3::ZERO, 1., 1.).unwrap()
            };
            let whole = rebuild(&mut w, &v);
            assert_eq!(whole.len(), 1);
            assert_eq!(whole[0].shape.count(), 13);
            let mut copy = v.clone();
            copy.set_voxel(center, None);
            let arms = rebuild(&mut w, &copy);
            assert_eq!(arms.len(), 2);
            for (arm, s) in arms.iter().zip([-2, 2]) {
                let piece = arm.to_volume(&copy);
                assert_eq!(piece.cells().len(), 6);
                assert_eq!(piece.bake(DVec3::ZERO, 1.).unwrap().unwrap().count(), 6);
                assert!(piece.voxel_solid(center + side * s - forward * 4));
                assert!(!piece.voxel_solid(center - side * s));
            }
            assert!(v.voxel_solid(center));
            assert_eq!(rebuild(&mut w, &v).len(), 1);
        }
    }
}

#[test]
fn removing_a_whole_page_keeps_picking_and_world_queries_consistent() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let id = w.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
    let mut v = VoxelVolume::default();
    for x in -18..=17 {
        v.set_voxel(IVec3::X * x, Some(PAINT));
    }
    let scene = Scene::new();
    let anchor = Anchor {
        center: DVec3::ZERO,
        radius: 40.,
    };
    for last in [17, 15, 0, -1] {
        for x in last + 1..=17 {
            v.set_voxel(IVec3::X * x, None);
        }
        let parts = w.rebuild_volume(id, &v, DVec3::splat(0.5), 1., 1.).unwrap();
        assert_eq!(parts.len(), 1);
        assert!(w.step(&scene, &[anchor]).unwrap().advanced);
        let pose = w.body(id).unwrap();
        let eye = pose.position + DVec3::X * 25.;
        let ray = w.ray(eye, -DVec3::X, 50., None).unwrap();
        assert_eq!(ray.body, Some(id));
        let hit = parts[0].shape.pick(pose, eye, -DVec3::X, 50.).unwrap();
        assert_eq!(hit.cell, IVec3::X * last);
        assert!((ray.point.x - f64::from(last) - 0.5).abs() < 1e-6);
    }
}

fn reference_pieces(v: &VoxelVolume) -> Vec<Vec<[i32; 3]>> {
    use std::collections::BTreeSet;
    let mut remaining: BTreeSet<_> = v.cells().map(|(p, _)| p.to_array()).collect();
    let mut groups = Vec::new();
    while let Some(seed) = remaining.pop_first() {
        let mut stack = vec![IVec3::from_array(seed)];
        let mut group = Vec::new();
        while let Some(p) = stack.pop() {
            group.push(p.to_array());
            for axis in IVec3::AXES {
                for q in [p - axis, p + axis] {
                    if remaining.remove(&q.to_array()) {
                        stack.push(q);
                    }
                }
            }
        }
        group.sort_unstable();
        groups.push(group);
    }
    groups.sort_unstable();
    groups
}

#[test]
fn patch_connectivity_matches_a_cell_flood_at_eight_page_corners() {
    // Cross signed seams with walls, slots, cycles and singleton components.
    let mut v = VoxelVolume::default();
    let mut seed = 87_u32;
    for z in -4..4 {
        for y in -4..4 {
            for x in -4..4 {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if seed >> 28 < 7 {
                    v.set_voxel(IVec3::new(x, y, z), Some(PAINT));
                }
            }
        }
    }
    for i in -4..4 {
        for z in -4..4 {
            v.set_voxel(IVec3::new(i, -1, z), ((i + z) % 3 != 0).then_some(PAINT));
        }
        let mut w = PhysicsWorld::new(Config::default()).unwrap();
        let id = w.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
        let pieces = w.rebuild_volume(id, &v, DVec3::ZERO, 1., 1.).unwrap();
        let mut actual: Vec<_> = pieces
            .iter()
            .map(|piece| {
                let copy = piece.to_volume(&v);
                assert_eq!(copy.cells().len(), piece.shape.count() as usize);
                let mut cells: Vec<_> = copy.cells().map(|(p, _)| p.to_array()).collect();
                cells.sort_unstable();
                cells
            })
            .collect();
        actual.sort_unstable();
        assert_eq!(actual, reference_pieces(&v));
    }
}
