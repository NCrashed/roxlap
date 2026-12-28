use glam::{DVec3, IVec3};

use crate::{GridTransform, Scene, VoxColor};

/// CA.4 — the footprint rule: a clipped grid hides world points
/// that map inside its materialised XY chunk footprint with local
/// `z < z_clip`; points below the plane or outside the footprint
/// are never affected, and an unclipped grid hides nothing.
#[test]
fn cutaway_footprint_rule_hides_points() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::new(100.0, 0.0, 0.0)));
    // Materialise chunk (0,0,0) → XY footprint [0, 128)².
    scene
        .grid_mut(id)
        .unwrap()
        .set_voxel(IVec3::new(5, 5, 200), Some(VoxColor(0x80_10_20_30)));
    // No clip yet: nothing is hidden.
    assert!(!scene.cutaway_hides_point(DVec3::new(116.0, 16.0, 50.0)));

    assert!(scene.set_grid_z_clip(id, Some(120)));
    // Inside the footprint, above the plane (local z 50 < 120).
    assert!(scene.cutaway_hides_point(DVec3::new(116.0, 16.0, 50.0)));
    // Below the plane stays.
    assert!(!scene.cutaway_hides_point(DVec3::new(116.0, 16.0, 200.0)));
    // Above the plane but OUTSIDE the XY footprint (local x = 300):
    // a character beside the ship keeps rendering.
    assert!(!scene.cutaway_hides_point(DVec3::new(400.0, 16.0, 50.0)));
    // Behind the grid origin (local x < 0) is outside too.
    assert!(!scene.cutaway_hides_point(DVec3::new(50.0, 16.0, 50.0)));
}

/// CA.4 — `raycast_clipped` lands on what the cut render shows (the
/// exposed interior), while the plain `raycast` keeps hitting the
/// hidden hull — gameplay traces ignore the render-only clip.
#[test]
fn raycast_clipped_lands_on_exposed_interior() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    {
        let g = scene.grid_mut(id).unwrap();
        // Roof plate at z=40 over a floor plate at z=100.
        g.set_rect(
            IVec3::new(0, 0, 40),
            IVec3::new(31, 31, 40),
            Some(VoxColor(0x80_aa_00_00)),
        );
        g.set_rect(
            IVec3::new(0, 0, 100),
            IVec3::new(31, 31, 100),
            Some(VoxColor(0x80_00_aa_00)),
        );
        g.z_clip = Some(80);
    }
    let (o, d) = (DVec3::new(10.5, 10.5, 0.0), DVec3::new(0.0, 0.0, 1.0));
    // Plain raycast: the roof still blocks (clip is render-only).
    let solid = scene.raycast(o, d, 256.0).expect("roof blocks");
    assert_eq!(solid.voxel, IVec3::new(10, 10, 40));
    // Clipped raycast: the roof reads as air; the click lands on
    // the exposed floor — exactly what the cut render shows.
    let cut = scene.raycast_clipped(o, d, 256.0).expect("floor visible");
    assert_eq!(cut.voxel, IVec3::new(10, 10, 100));
    assert!((cut.t - 100.0).abs() < 1e-6, "t≈100, got {}", cut.t);
    // The clip layer itself is kept, the one above it is not.
    for (clip, z) in [(40, 40), (41, 100)] {
        scene.set_grid_z_clip(id, Some(clip));
        let hit = scene.raycast_clipped(o, d, 256.0).expect("a plate");
        assert_eq!(hit.voxel.z, z, "clip {clip}");
    }
    // With the clip removed both variants agree again.
    scene.set_grid_z_clip(id, None);
    let back = scene.raycast_clipped(o, d, 256.0).expect("roof again");
    assert_eq!(back.voxel, IVec3::new(10, 10, 40));
}
