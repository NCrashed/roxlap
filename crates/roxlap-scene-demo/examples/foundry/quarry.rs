//! Select a prop or a terrain face for the workshop brush.
use crate::edit::Target;
use glam::DVec3;
use roxlap_scene::{GridId, GridTransform, RayHit, VoxelHit};

#[derive(Clone, Copy)]
pub enum Selection {
    Prop(Target),
    Ground(GridId, VoxelHit, [DVec3; 4]),
}

impl Selection {
    pub fn ground(ray: RayHit, dir: DVec3, transform: GridTransform, radius: i32) -> Self {
        let hit = VoxelHit::from_ray(ray, dir, transform);
        let corners = hit
            .outline(radius)
            .map(|p| transform.origin + transform.rotation * (p * transform.voxel_world_size));
        Self::Ground(ray.grid, hit, corners)
    }
    pub fn corners(self) -> [DVec3; 4] {
        match self {
            Self::Prop(t) => t.corners,
            Self::Ground(_, _, c) => c,
        }
    }
}

// Enough for both pillars and the loaded lintel even when cut at the base.
pub const MAX_LOOSE: usize = 12 * 1024;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architecture::{JADE, paint};
    use crate::edit::PIVOT;
    use glam::IVec3;
    use roxlap_physics::{TerrainBrush, TerrainMaterials};
    use roxlap_scene::Grid;

    #[test]
    fn side_hit_on_a_rotated_scaled_grid_outlines_the_actual_face() {
        let t = GridTransform {
            origin: DVec3::new(1., 2., 3.),
            rotation: glam::DQuat::from_rotation_x(0.5),
            voxel_world_size: 2.,
        };
        let mut scene = roxlap_scene::Scene::new();
        let id = scene.add_grid(t);
        let cell = IVec3::new(2, 1, 0);
        scene
            .grid_mut(id)
            .unwrap()
            .set_voxel(cell, Some(paint(JADE)));
        let center = t.origin + t.rotation * DVec3::new(4., 3., 1.);
        let dir = t.rotation * DVec3::new(1., 2., 0.).normalize();
        let ray = scene.raycast(center - dir, dir, 4.).unwrap();
        let selection = Selection::ground(ray, dir, t, 1);
        let Selection::Ground(_, hit, _) = selection else {
            unreachable!()
        };
        assert_eq!(hit.normal, IVec3::NEG_X);
        let corners = selection.corners();
        assert!((corners.iter().sum::<DVec3>() / 4.).distance(center) < 1e-8);
        assert!((corners[1].distance(corners[0]) - 6.).abs() < 1e-8);
    }

    #[test]
    fn search_limit_includes_the_last_voxel_and_leaves_larger_islands_in_place() {
        let mut scene = roxlap_scene::Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let grid = scene.grid_mut(id).unwrap();
        let materials = TerrainMaterials::default();
        let brush = TerrainBrush::new(id, &materials);
        let last = IVec3::new(31, 31, 11);
        grid.set_rect(IVec3::ZERO, last, Some(paint(JADE)));
        grid.set_voxel(last + IVec3::Z, Some(paint(JADE)));
        assert!(
            brush
                .detach(grid, IVec3::ZERO, MAX_LOOSE, |_| false)
                .is_none()
        );
        grid.set_voxel(last + IVec3::Z, None);
        let island = brush
            .detach(grid, IVec3::ZERO, MAX_LOOSE, |_| false)
            .unwrap();
        assert_eq!(island.cells.len(), MAX_LOOSE);
    }

    #[test]
    fn cutting_splits_at_chunk_seams_without_joining_corners_or_losing_colour() {
        let mut g = Grid::new(GridTransform::identity());
        let id = roxlap_scene::Scene::new().add_grid(g.transform);
        let materials = TerrainMaterials::default();
        let brush = TerrainBrush::new(id, &materials);
        let p = IVec3::new(0, -1, 255);
        let hit = VoxelHit {
            cell: p,
            normal: IVec3::Y,
            distance: 0.,
        };
        g.set_rect(p - IVec3::X, p + IVec3::X, Some(paint(JADE)));
        g.set_rect(p + IVec3::Z, p + 2 * IVec3::Z, Some(paint(JADE)));
        let cut = brush.cut(&mut g, hit, 0);
        let mut parts: Vec<_> = brush
            .detach_neighbors(&mut g, &cut, MAX_LOOSE, |_| false)
            .into_iter()
            .map(|piece| piece.to_volume(PIVOT))
            .collect();
        parts.sort_by_key(|(_, v)| v.cells().len());
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[2].1.cells().len(), 2);
        assert_eq!(parts[2].1.voxel_color(PIVOT + IVec3::Z), Some(paint(JADE)));
        for (root, v) in parts {
            for (p, _) in v.cells() {
                assert!(!g.voxel_solid(root + p - PIVOT));
            }
        }
        assert!(brush.cut(&mut g, hit, 0).is_empty());
    }
}
