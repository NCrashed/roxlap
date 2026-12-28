//! Grids whose voxels are not one world unit wide.

use roxlap_gpu::GridWorldTransform;

use crate::common::{
    CENTRE, block_chunk, block_chunk_bgra, grid_with, looking_along_y, new_renderer, rgb, try_init,
    upload,
};

#[test]
fn scene_dda_scaled_grid_composites_by_world_depth() {
    // SC.4 — GPU per-grid voxel_world_size. Two grids at the same origin,
    // both blocks on the camera column but different scale, so the world and
    // voxel-frame depth metrics DISAGREE:
    //  - Grid A (vws 1.0): RED block at chunk y=4 → world y-near 128.
    //  - Grid B (vws 2.0): BLUE block at chunk y=3 → world y-near 3·32·2 = 192
    //    (FARTHER in world), but voxel-near 96 (< A's 128).
    // Correct (world depth): A (128) occludes B (192) → RED wins the min-t
    // composite. Without the shader's chunk_dim/vsize × vws the marcher would
    // put B at t≈96 < 128 → BLUE would win.
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    let red = [0x00u8, 0x00, 0xff, 0x80]; // BGRA → R=0xff
    let blue = [0xffu8, 0x00, 0x00, 0x80]; // BGRA → B=0xff
    let grid_a = grid_with(&block_chunk_bgra(vsid, 0, 31, red), [0, 4, 0], [1, 8, 1]);
    let grid_b = grid_with(&block_chunk_bgra(vsid, 0, 31, blue), [0, 3, 0], [1, 8, 1]);
    let scene = upload(&gpu, vec![grid_a, grid_b]);

    let renderer = new_renderer(&gpu);
    // World camera at (16,0,16) looking +y. Both grids sit at origin (0,0,0),
    // so each per-grid (world-local) camera equals the world camera.
    let cam = looking_along_y([16.0, 0.0, 16.0], 60f32.to_radians());
    let xf_a = GridWorldTransform::default(); // vws 1.0
    let xf_b = GridWorldTransform {
        voxel_world_size: 2.0,
        ..GridWorldTransform::default()
    };
    let fb = renderer.render_with_transforms(
        &gpu.device,
        &gpu.queue,
        &scene,
        &[cam, cam],
        &[xf_a, xf_b],
        cam.fov_y_rad,
        64,
        0.0,
    );
    let p = fb[CENTRE];
    let (r, _, b) = rgb(p);
    // Shading scales all channels uniformly, so the R>B ratio is preserved.
    assert!(
        r > b,
        "the world-nearer vws=1 RED grid must win the min-t composite; BLUE \
         here means grid B's vws=2 depth (chunk_dim/vsize × vws) wasn't applied: {p:#08x}"
    );
}

#[test]
fn scene_dda_fine_scaled_grid_composites_by_world_depth() {
    // SC.4 — the vws<1 (fine grid) mirror of the coarse test, for symmetry.
    //  - Grid A (vws 1.0): RED block at chunk y=3 → world y-near 96.
    //  - Grid B (vws 0.5): BLUE block at chunk y=4 → world y-near 4·32·0.5 = 64
    //    (NEARER in world), but voxel-near 128 (> A's 96).
    // Correct (world depth): B (64) occludes A (96) → BLUE wins. Without the
    // × vws the marcher would put B at t≈128 > 96 → RED would win.
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    let red = [0x00u8, 0x00, 0xff, 0x80];
    let blue = [0xffu8, 0x00, 0x00, 0x80];
    let grid_a = grid_with(&block_chunk_bgra(vsid, 0, 31, red), [0, 3, 0], [1, 8, 1]);
    let grid_b = grid_with(&block_chunk_bgra(vsid, 0, 31, blue), [0, 4, 0], [1, 8, 1]);
    let scene = upload(&gpu, vec![grid_a, grid_b]);

    let renderer = new_renderer(&gpu);
    // Camera at (8,0,8): inside both blocks' world x/z spans (grid B's
    // vws=0.5 block only reaches world 16 in x and z).
    let cam = looking_along_y([8.0, 0.0, 8.0], 60f32.to_radians());
    let xf_a = GridWorldTransform::default(); // vws 1.0
    let xf_b = GridWorldTransform {
        voxel_world_size: 0.5,
        ..GridWorldTransform::default()
    };
    let fb = renderer.render_with_transforms(
        &gpu.device,
        &gpu.queue,
        &scene,
        &[cam, cam],
        &[xf_a, xf_b],
        cam.fov_y_rad,
        64,
        0.0,
    );
    let p = fb[CENTRE];
    let (r, _, b) = rgb(p);
    assert!(
        b > r,
        "the world-nearer vws=0.5 BLUE grid must win the min-t composite; RED \
         here means grid B's vws=0.5 depth wasn't applied: {p:#08x}"
    );
}

#[test]
fn scene_dda_scaled_grid_depth_is_world() {
    // SC.4 — the GPU depth buffer stores `best_t` in WORLD units even for a
    // scaled grid, so it agrees with the CPU compose depth. This is the GPU
    // half of the CPU-vs-GPU depth parity: the CPU test
    // `sc1_scaled_grid_depth_is_world` (roxlap-scene) asserts its zbuffer at a
    // world VALUE, and this asserts the GPU depth at a world value too — both
    // world ⇒ they agree. A vws=2 grid whose block near-face is at world
    // y=128 must read depth 128, not the voxel-frame 64.
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    // Block chunk at index y=2 → voxel y 64.. → world y 128.. (× vws 2).
    let scene = upload(
        &gpu,
        vec![grid_with(&block_chunk(vsid, 0, 31), [0, 2, 0], [1, 4, 1])],
    );

    let renderer = new_renderer(&gpu);
    // World camera at (32,0,32) looking +y; centre ray hits the block interior
    // (voxel x=16, z=16 under vws=2). Grid at origin ⇒ per-grid cam == world.
    let cam = looking_along_y([32.0, 0.0, 32.0], 60f32.to_radians());
    let xf = GridWorldTransform {
        voxel_world_size: 2.0,
        ..GridWorldTransform::default()
    };
    let depth = renderer.render_depth_with_transforms(
        &gpu.device,
        &gpu.queue,
        &scene,
        &[cam],
        &[xf],
        cam.fov_y_rad,
        64,
        0.0,
    );
    let d = depth[CENTRE];
    assert!(
        d.is_finite(),
        "centre ray must hit the scaled block, got {d}"
    );
    // Near face: chunk 2 · vsid 32 · vws 2 = world y 128; camera at y=0.
    assert!(
        (d - 128.0).abs() <= 4.0,
        "GPU depth must be WORLD (128); {d} ≈ 64 would mean the voxel-frame \
         t wasn't scaled by vws"
    );
}
