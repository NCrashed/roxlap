//! A cut can isolate small solid islands even across a terrain chunk boundary.
use crate::edit::{PIVOT, Target, brush, outline};
use glam::{DVec3, IVec3};
use roxlap_physics::{VoxelHit, VoxelVolume};
use roxlap_scene::{Grid, GridId, GridTransform, RayHit, VoxColor};
use std::collections::HashSet;

#[derive(Clone, Copy)]
pub enum Selection {
    Prop(Target),
    Ground(GridId, VoxelHit, [DVec3; 4]),
}

impl Selection {
    pub fn ground(ray: RayHit, dir: DVec3, transform: GridTransform, radius: i32) -> Self {
        let local = transform.world_to_local(ray.world);
        let offset = local - ray.voxel.as_dvec3() - DVec3::splat(0.5);
        // Step back along the ray so grazing a parallel grid plane cannot win a tie.
        let axis = (offset - transform.world_dir_to_local(dir) * 1e-7)
            .abs()
            .max_position();
        let normal = IVec3::AXES[axis] * offset[axis].signum() as i32;
        let hit = VoxelHit {
            cell: ray.voxel,
            normal,
            distance: ray.t,
        };
        let corners = outline(hit, radius)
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

// Bound the search per adjacent component. A large bank stays in the scene.
// A cell visited by an earlier unfinished search also leads to that bank.
// Enough for both pillars and the loaded lintel even when cut at the base.
pub const MAX_LOOSE: usize = 12 * 1024;
const FACES: [IVec3; 6] = [
    IVec3::X,
    IVec3::NEG_X,
    IVec3::Y,
    IVec3::NEG_Y,
    IVec3::Z,
    IVec3::NEG_Z,
];

fn island(g: &Grid, seed: IVec3, fixed: impl Fn(IVec3) -> bool) -> (Vec<IVec3>, bool) {
    let mut cells = vec![seed];
    let mut seen = HashSet::from([seed]);
    let mut cursor = 0;
    while cursor < cells.len() {
        let p = cells[cursor];
        cursor += 1;
        for q in FACES.map(|d| p + d) {
            if !seen.insert(q) || !g.voxel_solid(q) {
                continue;
            }
            if fixed(q) || cells.len() == MAX_LOOSE {
                return (cells, false);
            }
            cells.push(q);
        }
    }
    (cells, true)
}

/// Material lookup for the source grid, before recentering a loose island.
#[derive(Clone, Copy)]
pub struct Quarry<'a> {
    id: GridId,
    materials: &'a roxlap_physics::TerrainMaterials,
}

impl<'a> Quarry<'a> {
    pub fn new(id: GridId, materials: &'a roxlap_physics::TerrainMaterials) -> Self {
        Self { id, materials }
    }

    fn extract(self, g: &mut Grid, cells: &[IVec3]) -> (IVec3, VoxelVolume) {
        let origin = cells[0];
        let mut v = VoxelVolume::default();
        for &p in cells {
            let color = g.voxel_color(p).unwrap_or_else(|| {
                self.materials
                    .interior_at(self.id, p, VoxColor::BEDROCK_FALLBACK)
            });
            let local = PIVOT + p - origin;
            v.set_voxel(local, Some(color));
            v.set_material(local, self.materials.at(self.id, p));
        }
        g.carve_cells_with_colfunc(cells, |p| {
            self.materials
                .interior_at(self.id, p, VoxColor::BEDROCK_FALLBACK)
        });
        (origin, v)
    }

    /// Recheck one surviving component after an external terrain edit.
    pub fn release(
        self,
        g: &mut Grid,
        seed: IVec3,
        anchor: impl Fn(IVec3) -> bool,
    ) -> Option<(IVec3, VoxelVolume)> {
        if !g.voxel_solid(seed) || anchor(seed) {
            return None;
        }
        let (cells, loose) = island(g, seed, anchor);
        loose.then(|| self.extract(g, &cells))
    }

    pub fn cut(self, g: &mut Grid, hit: VoxelHit, radius: i32) -> Vec<IVec3> {
        let removed: Vec<_> = brush(hit, false, radius)
            .filter(|&p| g.voxel_solid(p))
            .collect();
        let face = g
            .voxel_color(hit.cell)
            .unwrap_or(VoxColor::BEDROCK_FALLBACK);
        g.carve_cells_with_colfunc(&removed, |p| self.materials.interior_at(self.id, p, face));
        removed
    }

    pub fn carve(self, g: &mut Grid, hit: VoxelHit, radius: i32) -> Vec<(IVec3, VoxelVolume)> {
        let removed = self.cut(g, hit, radius);
        let mut fixed = HashSet::new();
        let mut debris = Vec::new();
        for seed in removed.into_iter().flat_map(|p| FACES.map(|d| p + d)) {
            if !fixed.contains(&seed) && g.voxel_solid(seed) {
                let (cells, loose) = island(g, seed, |p| fixed.contains(&p));
                if loose {
                    debris.push(self.extract(g, &cells));
                } else {
                    fixed.extend(cells);
                }
            }
        }
        debris
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architecture::{JADE, paint};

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
    fn only_a_surviving_unanchored_seed_can_fall() {
        let mut g = Grid::new(GridTransform::identity());
        let id = roxlap_scene::Scene::new().add_grid(g.transform);
        let materials = roxlap_physics::TerrainMaterials::default();
        let quarry = Quarry::new(id, &materials);
        let seed = IVec3::new(1, 0, 10);
        assert!(quarry.release(&mut g, seed, |_| false).is_none());
        g.set_voxel(seed, Some(paint(JADE)));
        assert!(quarry.release(&mut g, seed, |p| p == seed).is_none());
        assert!(g.voxel_solid(seed));
        assert!(quarry.release(&mut g, seed, |_| false).is_some());
        assert!(!g.voxel_solid(seed));
    }

    #[test]
    fn search_limit_includes_the_last_voxel_and_leaves_larger_islands_in_place() {
        let mut grid = Grid::new(GridTransform::identity());
        let last = IVec3::new(31, 31, 11);
        grid.set_rect(IVec3::ZERO, last, Some(paint(JADE)));
        let (cells, loose) = island(&grid, IVec3::ZERO, |_| false);
        assert!(loose);
        assert_eq!(cells.len(), MAX_LOOSE);
        grid.set_voxel(last + IVec3::Z, Some(paint(JADE)));
        let (cells, loose) = island(&grid, IVec3::ZERO, |_| false);
        assert!(!loose);
        assert_eq!(cells.len(), MAX_LOOSE);
    }

    #[test]
    fn brush_and_rebased_island_use_the_same_source_coordinates() {
        let mut scene = roxlap_scene::Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let g = scene.grid_mut(id).unwrap();
        let mut materials = roxlap_physics::TerrainMaterials::default();
        materials.set_default(id, 4);
        let shade = |p: IVec3| VoxColor::rgb(120, p.x as u8, p.z as u8);
        materials.set_interior(4, roxlap_scene::Texture3D::from_fn(shade));
        let q = Quarry::new(id, &materials);
        let at = IVec3::new(9, 8, 7);
        g.set_rect(
            at - IVec3::new(2, 2, 0),
            at + IVec3::new(2, 2, 5),
            Some(paint(JADE)),
        );
        q.cut(
            g,
            VoxelHit {
                cell: at,
                normal: IVec3::NEG_Z,
                distance: 0.,
            },
            0,
        );
        let fresh = at + IVec3::Z;
        assert_eq!(g.voxel_color(fresh), Some(shade(fresh)));
        let (origin, mut v) = q.release(g, fresh, |_| false).unwrap();
        for p in [fresh, fresh + IVec3::Z] {
            let local = PIVOT + p - origin;
            assert_eq!(v.voxel_color(local), Some(shade(p)));
            assert_eq!(v.material(local), Some(4));
            assert!(v.set_voxel(local, None));
        }
    }

    #[test]
    fn extraction_batches_columns_without_erasing_the_gap() {
        let mut g = Grid::new(GridTransform::identity());
        let id = roxlap_scene::Scene::new().add_grid(g.transform);
        let materials = roxlap_physics::TerrainMaterials::default();
        let quarry = Quarry::new(id, &materials);
        g.set_rect(IVec3::ZERO, IVec3::splat(3), Some(paint(JADE)));
        let version = g.chunk_version(IVec3::ZERO);
        quarry.extract(&mut g, &[IVec3::ZERO, IVec3::Z, IVec3::Z * 3]);
        assert_eq!(g.chunk_version(IVec3::ZERO) - version, 1);
        assert!(g.voxel_solid(IVec3::Z * 2));
        assert!(!g.voxel_solid(IVec3::Z));
    }

    #[test]
    fn cutting_splits_at_chunk_seams_without_joining_corners_or_losing_colour() {
        let mut g = Grid::new(GridTransform::identity());
        let id = roxlap_scene::Scene::new().add_grid(g.transform);
        let materials = roxlap_physics::TerrainMaterials::default();
        let quarry = Quarry::new(id, &materials);
        let p = IVec3::new(0, -1, 255);
        let hit = VoxelHit {
            cell: p,
            normal: IVec3::Y,
            distance: 0.,
        };
        g.set_rect(p - IVec3::X, p + IVec3::X, Some(paint(JADE)));
        g.set_rect(p + IVec3::Z, p + 2 * IVec3::Z, Some(paint(JADE)));
        let mut parts = quarry.carve(&mut g, hit, 0);
        parts.sort_by_key(|(_, v)| v.cells().len());
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[2].1.cells().len(), 2);
        assert_eq!(parts[2].1.voxel_color(PIVOT + IVec3::Z), Some(paint(JADE)));
        for (root, v) in parts {
            for (p, _) in v.cells() {
                assert!(!g.voxel_solid(root + p - PIVOT));
            }
        }
        assert!(quarry.carve(&mut g, hit, 0).is_empty());
    }
}
