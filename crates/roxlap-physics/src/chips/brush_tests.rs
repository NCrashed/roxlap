use crate::{TerrainBrush, TerrainMaterials, VoxelHit};
use glam::IVec3;
use roxlap_scene::{GridTransform, Scene, Texture3D, VoxColor};

const PAINT: VoxColor = VoxColor(0x80f0_aa21);

#[test]
fn only_complete_unanchored_islands_within_the_inclusive_limit_fall() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).unwrap();
    let materials = TerrainMaterials::default();
    let brush = TerrainBrush::new(id, &materials);
    let at = IVec3::new(-1, 0, 10);
    assert!(brush.detach(grid, at, 1, |_| false).is_none());
    grid.set_voxel(at, Some(PAINT));
    assert!(brush.detach(grid, at, 0, |_| false).is_none());
    assert!(brush.detach(grid, at, 1, |p| p == at).is_none());
    let end = at + IVec3::X * 2;
    grid.set_rect(at, end, Some(PAINT));
    let version = grid.chunk_version(IVec3::ZERO);
    assert!(brush.detach(grid, at, 2, |_| false).is_none());
    assert!(brush.detach(grid, at, 3, |p| p == end).is_none());
    assert_eq!(grid.chunk_version(IVec3::ZERO), version);
    let piece = brush.detach(grid, at, 3, |_| false).unwrap();
    assert!(piece.loose);
    assert_eq!(piece.cells.len(), 3);
    assert!(piece.cells.iter().all(|c| !grid.voxel_solid(c.at)));
    assert!(brush.detach(grid, at, 3, |_| false).is_none());
}

#[test]
fn neighbors_respect_anchors_repeated_seeds_and_the_per_island_budget() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    let materials = TerrainMaterials::default();
    let brush = TerrainBrush::new(id, &materials);
    let p = IVec3::new(3, 5, 7);
    let rim = [p, p + IVec3::Y, p];
    let left = p - IVec3::X;
    let right = p + IVec3::X;
    g.set_rect(left, left + IVec3::Y, Some(PAINT));
    g.set_rect(right, right + 2 * IVec3::Y, Some(PAINT));
    g.set_voxel(p + IVec3::Z, Some(PAINT));
    g.set_voxel(p - IVec3::Z, Some(PAINT));
    let parts = brush.detach_neighbors(g, &rim, 2, |v| v.z > p.z);
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].cells.len(), 2);
    assert_eq!(parts[1].cells[0].at, p - IVec3::Z);
    assert!(g.voxel_solid(p + IVec3::Z));
    assert!(g.voxel_solid(right + IVec3::Y));
    assert!(!g.voxel_solid(left));
    assert!(brush.detach_neighbors(g, &rim, 0, |_| false).is_empty());
    assert!(g.voxel_solid(p + IVec3::Z));
}

#[test]
fn brush_and_rebased_island_use_the_same_source_coordinates() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    let mut materials = TerrainMaterials::default();
    materials.set_default(id, 4);
    let shade = |p: IVec3| VoxColor::rgb(120, p.x as u8, p.z as u8);
    materials.set_interior(4, Texture3D::from_fn(shade));
    let brush = TerrainBrush::new(id, &materials);
    let at = IVec3::new(9, 8, 7);
    g.set_rect(
        at - IVec3::new(2, 2, 0),
        at + IVec3::new(2, 2, 5),
        Some(PAINT),
    );
    let hit = VoxelHit {
        cell: at,
        normal: IVec3::NEG_Z,
        distance: 0.,
    };
    assert_eq!(brush.cut(g, hit, 0), [at]);
    assert!(brush.cut(g, hit, 0).is_empty());
    let fresh = at + IVec3::Z;
    assert_eq!(g.voxel_color(fresh), Some(shade(fresh)));
    let pivot = IVec3::new(4, -9, 2);
    let (origin, v) = brush
        .detach(g, fresh, 149, |_| false)
        .unwrap()
        .to_volume(pivot);
    assert_eq!(origin, fresh);
    for p in [fresh, fresh + IVec3::Z] {
        let local = pivot + p - origin;
        assert_eq!(v.voxel_color(local), Some(shade(p)));
        assert_eq!(v.material(local), Some(4));
    }
    assert_eq!(v.voxel_color(pivot + IVec3::X - IVec3::Z), Some(PAINT));
}

#[test]
fn extraction_batches_columns_without_erasing_the_gap() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    let materials = TerrainMaterials::default();
    let brush = TerrainBrush::new(id, &materials);
    let p = IVec3::new(4, 3, 2);
    g.set_rect(p, p + IVec3::Z * 4, Some(PAINT));
    g.set_voxel(p + IVec3::Z, None);
    g.set_voxel(p + IVec3::Z * 3, None);
    g.set_rect(p + IVec3::X, p + IVec3::X + IVec3::Z * 4, Some(PAINT));
    g.set_voxel(p + IVec3::X + IVec3::Z * 2, None);
    let version = g.chunk_version(IVec3::ZERO);
    let parts = brush.detach_neighbors(g, &[p + IVec3::Z, p + IVec3::Z * 3], 3, |q| {
        q == p + IVec3::Z * 2
    });
    assert_eq!(parts.len(), 2);
    assert!(g.voxel_solid(p + IVec3::Z * 2));
    assert_eq!(g.chunk_version(IVec3::ZERO) - version, 1);
    assert!(!g.voxel_solid(p));
    assert!(!g.voxel_solid(p + IVec3::Z * 4));
}
