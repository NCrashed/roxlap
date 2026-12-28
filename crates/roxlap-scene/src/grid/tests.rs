use super::*;
use crate::{Scene, VoxColor};

#[test]
fn new_grid_defaults_to_always_near_lod() {
    // Byte-identity contract for the staged S6 rollout: a
    // grid built through `new` must never trigger the Mid/Far
    // branches by accident, even when bounding_radius would
    // imply otherwise.
    let g = Grid::new(GridTransform::identity());
    assert_eq!(g.lod_thresholds.r_near, f64::INFINITY);
    assert_eq!(g.lod_thresholds.r_mid, f64::INFINITY);
    assert_eq!(g.select_lod(DVec3::new(1e9, 0.0, 0.0)), Lod::Near);
}

#[test]
fn draining_changes_includes_removals_and_preserves_partial_extents() {
    let mut grid = Grid::new(GridTransform::identity());
    let gone = -IVec3::X;
    let edited = IVec3::Y;
    grid.bump_chunk_version(gone);
    grid.bump_chunk_version_bbox(edited, IVec3::ZERO, IVec3::ONE);
    let changes = grid.take_dirty_chunks();
    assert_eq!(changes[&gone], DirtyExtent::Full);
    assert_eq!(changes[&edited], DirtyExtent::Bbox(IVec3::ZERO, IVec3::ONE));
    assert!(grid.take_chunk_dirty(edited).is_none());
    assert!(grid.take_dirty_chunks().is_empty());
    assert_eq!(grid.chunk_version(gone), 1);
}

#[test]
fn nearby_chunks_accepts_any_radius_on_a_large_grid() {
    let mut grid = Grid::new(GridTransform::identity());
    for x in 0..1024 {
        grid.chunks.insert(IVec3::new(x, 0, 0), Vxl::empty(1));
    }
    for (radius, want) in [(f64::INFINITY, 1024), (1e12, 1024), (300.0, 3)] {
        let mut seen = 0;
        grid.nearby_chunks(DVec3::ZERO, radius, |_, _| seen += 1);
        assert_eq!(seen, want, "radius {radius}");
    }
}

#[test]
fn bounding_radius_empty_grid_is_zero() {
    let g = Grid::new(GridTransform::identity());
    assert_eq!(g.bounding_radius(), 0.0);
}

#[test]
fn bounding_radius_single_chunk_at_origin() {
    // One chunk at (0, 0, 0): bbox is [0, 128) × [0, 128) × [0, 256).
    // Half-extent = (64, 64, 128); length = sqrt(64² + 64² + 128²)
    //   = sqrt(4096 + 4096 + 16384) = sqrt(24576) ≈ 156.7747...
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    // Populate chunk (0, 0, 0) via the edit API.
    g.set_voxel(IVec3::new(0, 0, 0), Some(VoxColor(0x80_88_88_88)));
    let r = g.bounding_radius();
    let expected = ((64.0_f64).powi(2) * 2.0 + (128.0_f64).powi(2)).sqrt();
    assert!(
        (r - expected).abs() < 1e-9,
        "bounding_radius={r} expected={expected}"
    );
}

#[test]
fn sc3_bounding_radius_is_world_scaled() {
    // SC.3 — bounding_radius returns WORLD units, so a vws=3.0 grid's
    // radius is 3× the voxel half-extent. This pairs with the
    // world-distance LOD thresholds so a scaled grid picks the right tier.
    let mut scene = Scene::new();
    let id = scene.add_grid(crate::GridTransform::at_scale(DVec3::ZERO, 3.0));
    let g = scene.grid_mut(id).unwrap();
    g.set_voxel(IVec3::new(0, 0, 0), Some(VoxColor(0x80_88_88_88)));
    let voxel_half = ((64.0_f64).powi(2) * 2.0 + (128.0_f64).powi(2)).sqrt();
    let r = g.bounding_radius();
    assert!(
        (r - voxel_half * 3.0).abs() < 1e-9,
        "world radius must be voxel half-extent × vws: got {r}"
    );
    // select_lod uses world distance vs world thresholds. from_radius(r)
    // sets r_near = r; a camera just inside/outside it flips Near↔Mid.
    g.lod_thresholds = crate::LodThresholds::from_radius(r);
    assert_eq!(
        g.select_lod(DVec3::new(r * 0.5, 0.0, 0.0)),
        crate::Lod::Near
    );
    assert_eq!(
        g.select_lod(DVec3::new(r * 2.0, 0.0, 0.0)),
        crate::Lod::Mid,
        "tier must flip at the WORLD (scaled) distance"
    );
}

#[test]
fn bounding_radius_grows_with_chunk_extent() {
    // Two chunks at (0,0,0) and (3,0,0): x extent is 4 chunks =
    // 512 voxels; y/z are 1 chunk each. Half-extent = (256, 64, 128);
    // length = sqrt(256² + 64² + 128²) = sqrt(65536+4096+16384)
    //        = sqrt(86016) ≈ 293.2848.
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    // Stamp one voxel in chunk (0,0,0).
    g.set_voxel(IVec3::new(0, 0, 0), Some(VoxColor(0x80_88_88_88)));
    // Stamp one voxel in chunk (3,0,0): grid-local x = 3*128 = 384.
    g.set_voxel(IVec3::new(384, 0, 0), Some(VoxColor(0x80_88_88_88)));
    assert_eq!(g.chunks.len(), 2);
    let r = g.bounding_radius();
    let expected = (256.0_f64.powi(2) + 64.0_f64.powi(2) + 128.0_f64.powi(2)).sqrt();
    assert!(
        (r - expected).abs() < 1e-9,
        "bounding_radius={r} expected={expected}"
    );
}

#[test]
fn grid_select_lod_respects_lod_thresholds_field() {
    // Set a non-default threshold and verify the helper picks
    // the right tier for known distances.
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::new(100.0, 0.0, 0.0)));
    let g = scene.grid_mut(id).unwrap();
    g.lod_thresholds = LodThresholds {
        r_near: 50.0,
        r_mid: 200.0,
        ..LodThresholds::always_near()
    };
    // Camera 25 units from grid origin → Near.
    assert_eq!(g.select_lod(DVec3::new(125.0, 0.0, 0.0)), Lod::Near);
    // 100 units → Mid.
    assert_eq!(g.select_lod(DVec3::new(200.0, 0.0, 0.0)), Lod::Mid);
    // 500 units → Far.
    assert_eq!(g.select_lod(DVec3::new(600.0, 0.0, 0.0)), Lod::Far);
}
