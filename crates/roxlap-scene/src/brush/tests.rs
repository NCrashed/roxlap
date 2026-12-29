use crate::VoxelHit;
use glam::IVec3;

#[test]
fn every_face_has_a_consistent_winding_and_the_same_footprint_for_both_sides() {
    for normal in IVec3::AXES.into_iter().flat_map(|n| [n, -n]) {
        let hit = VoxelHit {
            cell: IVec3::new(-7, 1, 6),
            normal,
            distance: 0.,
        };
        let [a, b, c, d] = hit.outline(1);
        assert_eq!((b - a).cross(d - a), normal.as_dvec3() * 9.);
        assert_eq!(
            (a + c) * 0.5,
            hit.cell.as_dvec3() + 0.5 + normal.as_dvec3() * 0.5
        );
        let cut = hit.face_cells(1).collect::<std::collections::HashSet<_>>();
        assert_eq!(cut.len(), 9);
        assert!(hit.adjacent_cells(1).all(|p| cut.contains(&(p - normal))));
    }
}

#[test]
fn brush_never_wraps_at_the_edge_of_the_lattice() {
    let hit = VoxelHit {
        cell: IVec3::splat(i32::MAX),
        normal: IVec3::X,
        distance: 0.,
    };
    assert_eq!(hit.adjacent_cells(1).count(), 0);
    assert_eq!(hit.face_cells(1).count(), 4);
    assert_eq!(hit.face_cells(-1).next(), Some(hit.cell));
    assert_eq!(hit.outline(-1), hit.outline(0));
}

#[test]
fn ray_grazing_a_parallel_face_uses_the_entry_plane_at_any_scale() {
    use crate::{GridTransform, RayHit, Scene};
    use glam::{DQuat, DVec3};
    let t = GridTransform {
        origin: DVec3::Y,
        rotation: DQuat::from_rotation_z(0.6),
        voxel_world_size: 4.,
    };
    let ray = RayHit {
        grid: Scene::new().add_grid(t),
        voxel: IVec3::ZERO,
        world: t.origin + t.rotation * DVec3::new(0., 4., 2.),
        t: 5.,
        color: None,
    };
    for k in [1e-10, 1., 1e12] {
        let hit = VoxelHit::from_ray(ray, t.rotation * DVec3::NEG_Y * k, t);
        assert_eq!(hit.cell, IVec3::ZERO);
        assert_eq!(hit.normal, IVec3::Y);
        assert_eq!(hit.distance, 5.);
    }
}
