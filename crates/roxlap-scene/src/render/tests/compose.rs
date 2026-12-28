//! Merging grids by depth.

use super::*;

#[test]
fn empty_scene_returns_empty_outcome() {
    let mut scene = Scene::new();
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
        &camera_at([0.0, 0.0, 0.0]),
        &settings,
        None,
    );
    assert_eq!(outcome, RenderOutcome::Empty);
}

#[test]
fn equal_depth_pixels_go_to_the_lowest_grid_id() {
    // Rebuild the scene each time: the order must not depend on the run.
    for _ in 0..8 {
        let mut scene = Scene::new();
        for shade in 1..=6 {
            let id = scene.add_grid(GridTransform::at(DVec3::ZERO));
            scene.grid_mut(id).unwrap().set_rect(
                IVec3::splat(40),
                IVec3::splat(80),
                Some(VoxColor(0x80_00_00_00 | shade)),
            );
        }
        let mut fb = vec![0; pixel_count(XRES, YRES)];
        let mut zb = vec![f32::INFINITY; pixel_count(XRES, YRES)];
        let _ = render_scene_composed(
            &mut fb,
            &mut zb,
            XRES as usize,
            XRES,
            YRES,
            CpuFog::default(),
            &mut scene,
            &camera_at([60.0, -40.0, 60.0]),
            &OpticastSettings::for_oracle_framebuffer(XRES, YRES),
            0,
            None,
        );
        let centre = fb[(YRES / 2 * XRES + XRES / 2) as usize];
        assert_eq!(centre & 0x00ff_ffff, 1, "first grid wins");
    }
}

#[test]
fn compose_into_takes_smaller_z() {
    let mut shared_fb = vec![0xff_ff_ff_ff_u32; 4];
    let mut shared_zb = vec![10.0f32; 4];
    let temp_fb = [0xaa_aa_aa_aa, 0x11_22_33_44, 0x55_66_77_88, 0xde_ad_be_ef];
    let temp_zb = [5.0f32, 20.0, 10.0, f32::INFINITY];
    compose_into(&mut shared_fb, &mut shared_zb, &temp_fb, &temp_zb);
    // i=0: 5 < 10 → take temp.
    assert_eq!(shared_fb[0], 0xaa_aa_aa_aa);
    assert_eq!(shared_zb[0], 5.0);
    // i=1: 20 > 10 → keep shared.
    assert_eq!(shared_fb[1], 0xff_ff_ff_ff);
    assert_eq!(shared_zb[1], 10.0);
    // i=2: 10 == 10 → keep shared (`<` not `<=`).
    assert_eq!(shared_fb[2], 0xff_ff_ff_ff);
    // i=3: INFINITY > 10 → keep shared.
    assert_eq!(shared_fb[3], 0xff_ff_ff_ff);
}

/// Every point of the box lands inside the rectangle, and the corners
/// touch its edges, so it is neither too small nor loose.
#[test]
fn projected_box_rect_is_tight() {
    let mut settings = OpticastSettings::for_oracle_framebuffer(4000, 3000);
    settings.hz = 500.0;
    let camera = camera_at([3.0, -7.0, 2.0]);
    let bounds = (
        DVec3::new(-128.0, 0.0, 0.0),
        DVec3::new(128.0, 128.0, 256.0),
    );
    for step in 0..60 {
        let angle = f64::from(step) * 0.37;
        let transform = GridTransform {
            origin: DVec3::new(angle.sin() * 90.0, 420.0, angle.cos() * 60.0),
            rotation: DQuat::from_euler(glam::EulerRot::ZYX, angle, angle * 0.7, angle * 1.9),
            voxel_world_size: 0.5 + f64::from(step % 3) * 0.25,
        };
        let rect = project_box_to_screen(&camera, &transform, bounds, &settings).unwrap();
        let (mut lo, mut hi) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
        for i in 0..125 {
            let part = DVec3::new((i % 5).into(), (i / 5 % 5).into(), (i / 25).into()) / 4.0;
            let local = bounds.0 + (bounds.1 - bounds.0) * part;
            let d = transform.origin + transform.rotation * (local * transform.voxel_world_size)
                - DVec3::from_array(camera.pos);
            // `camera_at` looks along +y with -x to the right.
            let px = DVec2::new(-d.x, d.z) * 500.0 / d.y + DVec2::new(2000.0, 1500.0);
            (lo, hi) = (lo.min(px), hi.max(px));
        }
        let min = DVec2::new(rect.x0.into(), rect.y0.into());
        let max = DVec2::new(rect.x1.into(), rect.y1.into());
        assert!(((lo - min).cmpge(DVec2::ONE) & (lo - min).cmple(DVec2::splat(3.01))).all());
        assert!(((max - hi).cmpge(DVec2::ONE) & (max - hi).cmple(DVec2::splat(3.01))).all());
    }
    let around = GridTransform::at(DVec3::new(0.0, -50.0, -100.0));
    assert!(project_box_to_screen(&camera, &around, bounds, &settings).is_none());
}

/// Widths around the vector and serial cutoffs, against the plain rule.
#[test]
fn compose_rect_keeps_the_closer_pixel_inside_the_rect_only() {
    let (pitch, height) = (300usize, 200usize);
    let depth = |i: usize, step: usize| match i * step % 11 {
        0 => f32::INFINITY,
        1 => f32::NAN,
        n => n as f32,
    };
    let len = pitch * height;
    let (temp_fb, temp_zb): (Vec<u32>, Vec<f32>) =
        (0..len).map(|i| (i as u32, depth(i, 7))).unzip();
    for (x0, x1, y0, y1) in [
        (3, 4, 5, 6),
        (1, 14, 0, 200),
        (0, 300, 0, 200),
        (9, 9, 0, 9),
    ] {
        let rect = ScreenRect { x0, x1, y0, y1 };
        let mut fb = vec![u32::MAX; len];
        let mut zb: Vec<f32> = (0..len).map(|i| depth(i, 3)).collect();
        let (mut want_fb, mut want_zb) = (fb.clone(), zb.clone());
        for i in rect.rows(pitch).flatten() {
            if temp_zb[i] < want_zb[i] {
                (want_fb[i], want_zb[i]) = (temp_fb[i], temp_zb[i]);
            }
        }
        compose_rect(&mut fb, &mut zb, &temp_fb, &temp_zb, pitch, rect);
        let bits = |z: &[f32]| z.iter().map(|z| z.to_bits()).collect::<Vec<_>>();
        assert!(fb == want_fb && bits(&zb) == bits(&want_zb), "{rect:?}");
    }
}

#[test]
fn render_scene_composed_two_grids_both_visible() {
    // Camera positioned to see both grids' boxes. Grid 0's box
    // at world (~64, ~264, ~100); grid 1's box at world
    // (~264, ~264, ~100). Camera at world (160, 100, 100)
    // looking +y centres both in view.
    let (mut scene, red, blue) = build_two_grid_side_by_side();

    let camera = camera_at([160.0, 100.0, 100.0]);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let (outcome, fb, _) = draw(&mut scene, &camera, &settings);
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 2 });

    // Both colours should appear somewhere in the framebuffer.
    let red_count = fb.iter().filter(|&&p| p == red).count();
    let blue_count = fb.iter().filter(|&&p| p == blue).count();
    assert!(
        red_count > 0,
        "no red pixels: grid 0 (red box) not visible after compose"
    );
    assert!(
        blue_count > 0,
        "no blue pixels: grid 1 (blue box) not visible after compose"
    );
}

/// The per-grid screen scissor (vertical band + lateral/vertical
/// off-screen cull + rect-limited memory passes) must be a pure
/// speed-up: rendering a multi-grid scene with it on
/// (`render_scene_composed`) must produce a **byte-identical**
/// framebuffer to rendering each grid full-frame
/// (`scissor = false`). Includes a third grid placed off the left
/// edge but within scan distance, so the lateral cull (scissor on)
/// vs a sky-only full render (scissor off) must still agree pixel
/// for pixel.
#[test]
fn scissor_render_is_byte_identical_to_full_frame() {
    let (mut scene, red, blue) = build_two_grid_side_by_side();
    // Third grid far to the +x side at the camera's depth: within
    // max_scan_dist (so the distance cull doesn't fire) but its box
    // projects off the left screen edge → screen-culled with the
    // scissor, sky-only when rendered full-frame.
    let g2 = scene.add_grid(GridTransform::at(DVec3::new(700.0, 130.0, 0.0)));
    let g2_id = scene
        .grids()
        .map(|(id, _)| id)
        .max_by_key(|id| id.raw())
        .unwrap();
    let _ = g2;
    scene.grid_mut(g2_id).unwrap().set_rect(
        IVec3::new(56, 56, 92),
        IVec3::new(71, 71, 107),
        Some(VoxColor(0x80_22_88_22)), // green — must never appear (off-screen)
    );

    let camera = camera_at([160.0, 100.0, 100.0]);
    let render = |scene: &mut Scene, scissor: bool| -> Vec<u32> {
        let (fog, sky_color) = (CpuFog::default(), SKY);
        let mut fb = vec![sky_color; pixel_count(XRES, YRES)];
        let mut zb = vec![f32::INFINITY; pixel_count(XRES, YRES)];
        let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
        let mut params = ComposedFrameParams::new(&camera, &settings);
        params.fog = fog;
        params.sky_color = sky_color;
        render_scene_composed_scissored(
            &mut fb,
            &mut zb,
            XRES as usize,
            XRES,
            YRES,
            scene,
            &params,
            scissor,
            &mut SceneRenderScratch::default(),
        );
        fb
    };

    let scissored = render(&mut scene, true);
    let full = render(&mut scene, false);
    assert_eq!(
        scissored, full,
        "the screen scissor changed the framebuffer — it must be a pure speed-up",
    );
    // Sanity: the scene actually drew content (not a vacuous all-sky
    // match), and the off-screen green grid never appears.
    assert!(scissored.iter().any(|&p| p == red || p == blue));
    assert!(
        !scissored.contains(&0x80_22_88_22),
        "off-screen grid leaked pixels",
    );
}

#[test]
fn render_scene_composed_grid_a_in_front_of_grid_b() {
    // Two grids stacked along +y so grid A (closer) occludes
    // grid B (farther). After composition only grid A's colour
    // should appear on the overlap.
    let mut scene = Scene::new();
    let g_a = scene.add_grid(GridTransform::at(DVec3::new(0.0, 50.0, 0.0)));
    scene.grid_mut(g_a).unwrap().set_rect(
        IVec3::new(56, 56, 92),
        IVec3::new(71, 71, 107),
        Some(VoxColor(0x80_aa_00_00)), // red
    );
    let _g_b = scene.add_grid(GridTransform::at(DVec3::new(0.0, 200.0, 0.0)));
    let g_b_id = scene
        .grids()
        .filter(|(id, _)| *id != g_a)
        .map(|(id, _)| id)
        .next()
        .unwrap();
    scene.grid_mut(g_b_id).unwrap().set_rect(
        IVec3::new(56, 56, 92),
        IVec3::new(71, 71, 107),
        Some(VoxColor(0x80_00_00_aa)), // blue
    );

    let (fog, sky_color) = (CpuFog::default(), SKY);
    let mut fb = vec![sky_color; pixel_count(XRES, YRES)];
    let mut zb = vec![f32::INFINITY; pixel_count(XRES, YRES)];

    // Camera at (64, -10, 100) looking +y — both boxes line up
    // along the camera's forward axis.
    let camera = camera_at([64.0, -10.0, 100.0]);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let outcome = render_scene_composed(
        &mut fb,
        &mut zb,
        XRES as usize,
        XRES,
        YRES,
        fog,
        &mut scene,
        &camera,
        &settings,
        sky_color,
        None,
    );
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 2 });

    // Red (closer grid) should be visible. Blue (farther grid)
    // may peek around the edges but the central pixels should
    // be red where both boxes project.
    let red_count = fb.iter().filter(|&&p| p == 0x80_aa_00_00).count();
    assert!(
        red_count > 0,
        "expected red pixels (closer box should win z-test)"
    );

    // Reverse the registration order (force grid B drawn first)
    // and verify that's irrelevant — composition is commutative.
    let mut scene2 = Scene::new();
    let g_b2 = scene2.add_grid(GridTransform::at(DVec3::new(0.0, 200.0, 0.0)));
    scene2.grid_mut(g_b2).unwrap().set_rect(
        IVec3::new(56, 56, 92),
        IVec3::new(71, 71, 107),
        Some(VoxColor(0x80_00_00_aa)),
    );
    let g_a2 = scene2.add_grid(GridTransform::at(DVec3::new(0.0, 50.0, 0.0)));
    scene2.grid_mut(g_a2).unwrap().set_rect(
        IVec3::new(56, 56, 92),
        IVec3::new(71, 71, 107),
        Some(VoxColor(0x80_aa_00_00)),
    );

    let mut fb2 = vec![sky_color; pixel_count(XRES, YRES)];
    let mut zb2 = vec![f32::INFINITY; pixel_count(XRES, YRES)];
    let outcome2 = render_scene_composed(
        &mut fb2,
        &mut zb2,
        XRES as usize,
        XRES,
        YRES,
        fog,
        &mut scene2,
        &camera,
        &settings,
        sky_color,
        None,
    );
    assert_eq!(outcome2, RenderOutcome::Rendered { grids_drawn: 2 });
    assert_eq!(
        fb, fb2,
        "composition should be order-independent — same scene in different add order should produce identical output"
    );
}

#[test]
fn render_scene_composed_empty_scene_returns_empty() {
    let mut scene = Scene::new();
    let camera = camera_at([0.0, 0.0, 0.0]);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let (outcome, fb, _) = draw(&mut scene, &camera, &settings);
    assert_eq!(outcome, RenderOutcome::Empty);
    // fb should be unchanged (still all sky).
    assert!(fb.iter().all(|&p| p == SKY));
}
