//! Moved, rotated and scaled grids.

use super::*;

/// Identity rotation: pos translates by `-origin`; basis is
/// untouched. This is the byte-identical-to-pre-S5 contract.
#[test]
fn world_camera_to_grid_local_identity_rotation_translates_pos_only() {
    let camera = Camera {
        pos: [110.0, 220.0, 330.0],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, 1.0, 0.0],
    };
    let transform = GridTransform::at(DVec3::new(100.0, 200.0, 300.0));
    let local = super::world_camera_to_grid_local(&camera, &transform);
    // Basis must be bit-for-bit unchanged for the identity case.
    assert_eq!(local.right, camera.right);
    assert_eq!(local.down, camera.down);
    assert_eq!(local.forward, camera.forward);
    // Pos translates by `-origin`.
    for (got, want) in local.pos.iter().zip([10.0, 20.0, 30.0].iter()) {
        assert!((got - want).abs() < 1e-12, "pos got={got} want={want}");
    }
}

/// 90° rotation about +Z: grid-local `+x` aligns with world `+y`.
/// World camera at `(0, 10, 0)` looking world `+y` lives in
/// grid-local at `(10, 0, 0)` looking grid-local `+x`.
#[test]
fn world_camera_to_grid_local_90deg_z_rotates_basis_and_pos() {
    let camera = Camera {
        pos: [0.0, 10.0, 0.0],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, 1.0, 0.0],
    };
    let transform = GridTransform {
        origin: DVec3::ZERO,
        rotation: DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2),
        voxel_world_size: 1.0,
    };
    let local = super::world_camera_to_grid_local(&camera, &transform);
    // World +y == grid-local +x.
    let approx_eq =
        |a: [f64; 3], b: [f64; 3]| a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() < 1e-9);
    assert!(
        approx_eq(local.pos, [10.0, 0.0, 0.0]),
        "pos={:?} expected ~(10, 0, 0)",
        local.pos
    );
    // World +x (right) maps to grid-local -y.
    assert!(
        approx_eq(local.right, [0.0, -1.0, 0.0]),
        "right={:?} expected ~(0, -1, 0)",
        local.right
    );
    // World +z (down) is unchanged — it's the rotation axis.
    assert!(
        approx_eq(local.down, [0.0, 0.0, 1.0]),
        "down={:?} expected ~(0, 0, 1)",
        local.down
    );
    // World +y (forward) maps to grid-local +x.
    assert!(
        approx_eq(local.forward, [1.0, 0.0, 0.0]),
        "forward={:?} expected ~(1, 0, 0)",
        local.forward
    );
}

/// Basis orthonormality + handedness both survive the
/// inverse-rotation transform. Property: any unit-quaternion
/// conjugation preserves the input basis's orthonormality AND
/// its handedness (rotations are orientation-preserving).
#[test]
fn world_camera_to_grid_local_preserves_basis_orthonormality() {
    // Right-handed voxlap basis (`right × down == forward`):
    // looking +y, right = -x makes the cross product land on +y.
    let camera = Camera {
        pos: [3.0, -5.0, 7.0],
        right: [-1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, 1.0, 0.0],
    };
    let transform = GridTransform {
        origin: DVec3::new(1.0, 2.0, 3.0),
        rotation: DQuat::from_axis_angle(glam::DVec3::new(0.3, 0.8, 0.5).normalize(), 0.7),
        voxel_world_size: 1.0,
    };
    let local = super::world_camera_to_grid_local(&camera, &transform);
    let r = DVec3::from_array(local.right);
    let d = DVec3::from_array(local.down);
    let f = DVec3::from_array(local.forward);
    // Norms ≈ 1.
    for v in [r, d, f] {
        assert!(
            (v.length_squared() - 1.0).abs() < 1e-12,
            "basis vec {v:?} not unit length"
        );
    }
    // Orthogonality.
    assert!(r.dot(d).abs() < 1e-12, "right·down = {}", r.dot(d));
    assert!(r.dot(f).abs() < 1e-12, "right·forward = {}", r.dot(f));
    assert!(d.dot(f).abs() < 1e-12, "down·forward = {}", d.dot(f));
    // Right-handed: right × down == forward (voxlap convention).
    let cross = r.cross(d);
    assert!(
        (cross - f).length() < 1e-12,
        "right×down={cross:?} forward={f:?}"
    );
}

/// Pin S5.1's central equivalence: rotating both the grid and the
/// camera by the SAME rotation around the grid's origin must
/// leave the rendered framebuffer unchanged — the grid-local
/// camera pose collapses to the same values in both scenarios.
///
/// We use `DQuat::from_xyzw(0.0, 0.0, 1.0, 0.0)`, the
/// 180°-around-Z unit quaternion. This rotation acts on vectors
/// as `(x, y, z) → (-x, -y, z)`, which only multiplies f64
/// components by 0 or ±1 — bit-exact under glam's standard quat
/// conjugation formula. Other angles (e.g. 90°) would introduce
/// sub-1e-15 noise from sin/cos, breaking byte-identity at
/// chunk / voxel boundaries.
#[test]
fn s5_1_180deg_z_rotated_grid_byte_identical_to_axis_aligned() {
    // Right-handed voxlap basis (right × down == forward).
    let axis_aligned_camera = Camera {
        pos: [40.0, -20.0, 50.0],
        right: [-1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, 1.0, 0.0],
    };
    // R_z(180°): (x, y, z) → (-x, -y, z).
    let rotated_camera = Camera {
        pos: [-40.0, 20.0, 50.0],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, -1.0, 0.0],
    };
    // Sanity: prove the exact-arithmetic rotation lands on the
    // baseline. If glam ever changes its quat*vec formula in a
    // way that loses exactness here, the next two assertions
    // catch it before the framebuffer comparison.
    let q = DQuat::from_xyzw(0.0, 0.0, 1.0, 0.0);
    let rot_pos = q * DVec3::from_array(axis_aligned_camera.pos);
    let rot_fwd = q * DVec3::from_array(axis_aligned_camera.forward);
    assert_eq!(rot_pos.to_array(), rotated_camera.pos);
    assert_eq!(rot_fwd.to_array(), rotated_camera.forward);

    let (mut scene_a, _, _) = build_one_grid_marker_scene(GridTransform::identity());
    let fb_a = render_via_scene(&mut scene_a, &axis_aligned_camera);

    let (mut scene_b, _, _) = build_one_grid_marker_scene(GridTransform {
        origin: DVec3::ZERO,
        rotation: q,
        voxel_world_size: 1.0,
    });
    let fb_b = render_via_scene(&mut scene_b, &rotated_camera);

    assert_eq!(
        fb_a, fb_b,
        "rotating both grid and camera by R about the grid origin must leave the framebuffer unchanged"
    );
}

/// 45° smoke test: rotated grid renders to something non-trivial
/// without panicking. No equivalence assertion (45° quat math is
/// approximate at f64 level; that path is exercised structurally,
/// not bit-exactly). Camera is placed at a fixed world pose where
/// — under the rotation — the marker box stays inside the view
/// frustum.
#[test]
fn s5_1_45deg_z_rotated_grid_renders_marker() {
    let rotation = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_4);
    let (mut scene, _, marker) = build_one_grid_marker_scene(GridTransform {
        origin: DVec3::ZERO,
        rotation,
        voxel_world_size: 1.0,
    });

    // World position of the marker's centre. Grid-local
    // (47.5, 47.5, 47.5) → world `rotation * (47.5, 47.5, 47.5)`.
    // R_z(45°): (47.5, 47.5, 47.5) → (0, 67.18, 47.5) (the x/y
    // components combine into a single +y vector at √2 * 47.5).
    let marker_world = rotation * DVec3::new(47.5, 47.5, 47.5);
    // Camera 80 units south of the marker on the world Y axis,
    // looking +y at the same z. RH basis.
    let camera = Camera {
        pos: [marker_world.x, marker_world.y - 80.0, marker_world.z],
        right: [-1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, 1.0, 0.0],
    };

    let (_engine, mut fb, mut zb) = render_setup(CHUNK_SIZE_XY);
    let fog = CpuFog::default();
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let outcome = render_scene(
        &mut fb,
        &mut zb,
        XRES as usize,
        XRES,
        YRES,
        fog,
        &mut scene,
        &camera,
        &settings,
        None,
    );
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 1 });
    let marker_count = fb.iter().filter(|&&p| p == marker).count();
    assert!(
        marker_count > 50,
        "45°-rotated marker box should be visible — got {marker_count} marker pixels"
    );
}

#[test]
fn sc1_scaled_grid_composites_by_world_depth() {
    // SC.1 — two grids at the same origin, boxes on the SAME world
    // column but different scale, so the raw-written and world depth
    // metrics DISAGREE. Camera at y=-10; perpendicular world depth to a
    // box's near face is `world_y_near + 10`:
    //  - grid B (vws 1.0): box world y-near = 92 → written depth 102
    //    (vws==1 so raw == world).
    //  - grid A (vws 2.0): box world y-near = 104 → world depth 114, but
    //    the ray march writes `world / vws² = 114 / 4 ≈ 28.5` (the scaled
    //    basis shrinks `dir·forward` by vws²). `scale_depth_rect` then
    //    multiplies by vws² = 4 → 114.
    // Correct (world depth): A (114) is FARTHER than B (102) → the
    // world-nearer BLUE box wins.
    // Broken (no `scale_depth_rect`): A's raw 28.5 < B's 102 → RED wins.
    // (This test only pins the ORDER; `sc1_scaled_grid_depth_is_world`
    // pins the exact vws² factor by asserting the world depth value.)
    let red = 0x80_aa_00_00;
    let blue = 0x80_00_00_aa;
    let mut scene = Scene::new();
    // Grid B, unscaled, nearer in world.
    let b = scene.add_grid(GridTransform::at(DVec3::ZERO));
    scene.grid_mut(b).unwrap().set_rect(
        IVec3::new(56, 92, 92),
        IVec3::new(71, 107, 107),
        Some(VoxColor(blue)),
    );
    // Grid A, vws 2.0, farther in world (local coords = world / 2).
    let a = scene.add_grid(GridTransform::at_scale(DVec3::ZERO, 2.0));
    scene.grid_mut(a).unwrap().set_rect(
        IVec3::new(28, 52, 50),
        IVec3::new(35, 57, 57),
        Some(VoxColor(red)),
    );

    let camera = camera_at([64.0, -10.0, 100.0]); // looks +y
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let (outcome, fb, _) = draw(&mut scene, &camera, &settings);
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 2 });

    let centre = (YRES / 2) as usize * XRES as usize + (XRES / 2) as usize;
    assert_eq!(
        fb[centre], blue,
        "the world-nearer unscaled grid must win the depth test; RED here \
         means the scaled grid's depth wasn't converted to world units"
    );
}

#[test]
fn sc1_scaled_grid_depth_is_world() {
    // SC.1 — render ONLY a scaled grid (vws 2.0) and assert the composited
    // depth buffer holds the WORLD perpendicular depth, pinning the vws²
    // factor exactly (the ordering test above only bounds it below).
    //
    // Box A local y 52..57 → world y-near = 52·2 = 104. Camera at y=-10
    // looks +y, centre ray horizontal, so the world perpendicular depth is
    // 104 - (-10) = 114. the ray march writes world/vws² = 114/4 ≈ 28.5;
    // `scale_depth_rect` (×vws²) recovers 114. Wrong factors miss badly:
    // no scale → 28.5, ×vws → 57, ×vws³ → 228. Only ×vws² lands on 114.
    let red = 0x80_aa_00_00;
    let mut scene = Scene::new();
    let a = scene.add_grid(GridTransform::at_scale(DVec3::ZERO, 2.0));
    // Local box centred on the camera column (world x 56..70 → centre 63,
    // world z 100..114 → centre 107) so the centre ray hits the interior.
    scene.grid_mut(a).unwrap().set_rect(
        IVec3::new(28, 52, 50),
        IVec3::new(35, 57, 57),
        Some(VoxColor(red)),
    );

    let camera = camera_at([63.0, -10.0, 107.0]); // looks +y, hits box A
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let (outcome, fb, zb) = draw(&mut scene, &camera, &settings);
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 1 });

    let centre = (YRES / 2) as usize * XRES as usize + (XRES / 2) as usize;
    assert_eq!(fb[centre], red, "centre ray should hit the scaled box");
    let depth = zb[centre];
    assert!(
        (depth - 114.0).abs() <= 3.0,
        "expected WORLD perpendicular depth ≈ 114 (pins the vws² factor); \
         got {depth} — 28.5 means no scale, 57 means ×vws, 228 means ×vws³"
    );
}

#[test]
fn sc3_fine_grid_renders_beyond_unscaled_range() {
    // SC.1/SC.3 finding — the ray-terminating scan cutoff is a WORLD
    // distance divided by vws² (the ray march writes depth = world/vws²). This
    // is the ONE vws<1 test that exercises the clip the fix removes: a
    // fine grid (vws=0.5) with geometry PAST `max_scan_dist·vws²` but
    // within `max_scan_dist` world. Without the /vws² scale the ray stops
    // at `max_scan_dist·vws²` (25 world here) and the box (world y≈50) is
    // clipped to sky; with it the ray reaches 100 world and the box draws.
    let red = 0x80_aa_00_00;
    let mut scene = Scene::new();
    // vws=0.5: local (·) → world (·)/2. Box near face local y=100 →
    // world y=50; local x/z 28..36 → world 14..18 (centre 16).
    let g = scene.add_grid(GridTransform::at_scale(DVec3::ZERO, 0.5));
    scene.grid_mut(g).unwrap().set_rect(
        IVec3::new(28, 100, 28),
        IVec3::new(36, 110, 36),
        Some(VoxColor(red)),
    );

    // Camera in world coords, looking +y at the box.
    let camera = camera_at([16.0, 0.0, 16.0]);
    // max_scan_dist = 100 WORLD. Unscaled reach at vws=0.5 would be
    // 100·0.25 = 25 world (box at 50 clipped); scaled reach is 100.
    let mut settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    settings.max_scan_dist = 100;
    let (outcome, fb, _) = draw(&mut scene, &camera, &settings);
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 1 });
    let centre = (YRES / 2) as usize * XRES as usize + (XRES / 2) as usize;
    assert_eq!(
        fb[centre], red,
        "fine grid's box at world y≈50 (> max_scan_dist·vws²=25) must \
         render; sky here means the scan cutoff wasn't scaled by vws²"
    );
}
