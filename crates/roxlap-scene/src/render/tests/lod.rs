//! Coarse mips, impostors of far grids and the view cutout.

use super::*;

/// Build a multi-mip-friendly grid: solid floor spanning the
/// whole chunk at z=100..254 + `generate_mips(3)`. This is the
/// same setup `vxl_generate_mips_on_set_voxel_chunk_renders`
/// uses and is known to render at `mip_levels = 3,
/// mip_scan_dist = 32`.
///
/// Returns `(scene, grid_id)`. The Mid test sets the camera
/// inside the chunk so chunk-local rays reach the floor at
/// short distances; that lets the Mid override use
/// `mip_scan_dist = 16` without busting the ray budget
/// (`mip_scan_dist * 2^(mip_levels-1) = 16 * 4 = 64` covers the
/// distance from camera to floor).
fn build_mip_visible_grid(world_origin: DVec3) -> (Scene, crate::GridId) {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(world_origin));
    let grid = scene.grid_mut(id).unwrap();
    // Solid floor across the entire chunk at z=100..254.
    grid.set_rect(
        IVec3::new(0, 0, 100),
        IVec3::new(127, 127, 254),
        Some(VoxColor(0x80_88_88_88)),
    );
    // Build the per-chunk mip ladder so `gmipnum` can grow past 1.
    grid.chunk_mut(IVec3::ZERO).unwrap().generate_mips(3);
    (scene, id)
}

/// Render `scene` via composed path with `mip_levels = 3,
/// mip_scan_dist = 32` — same values the working
/// `vxl_generate_mips_on_set_voxel_chunk_renders` test uses.
/// Returns the framebuffer.
fn render_with_multi_mip(scene: &mut Scene, camera: &Camera) -> Vec<u32> {
    let (fog, sky_color) = (CpuFog::default(), SKY);
    let mut fb = vec![sky_color; pixel_count(XRES, YRES)];
    let mut zb = vec![f32::INFINITY; pixel_count(XRES, YRES)];
    let mut settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    settings.mip_levels = 3;
    settings.mip_scan_dist = 32;
    let outcome = render_scene_composed(
        &mut fb,
        &mut zb,
        XRES as usize,
        XRES,
        YRES,
        fog,
        scene,
        camera,
        &settings,
        sky_color,
        None,
    );
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 1 });
    fb
}

#[test]
fn mip_levels_override_caps_the_mid_tier() {
    let render = |mid: Option<u32>, cap: Option<u32>| {
        let (mut scene, id) = build_one_grid_scene(DVec3::ZERO);
        let grid = scene.grid_mut(id).unwrap();
        grid.chunk_mut(IVec3::ZERO).unwrap().generate_mips(3);
        grid.lod_thresholds.r_near = 0.0;
        grid.lod_thresholds.mid_mip_levels = mid;
        grid.mip_levels_override = cap;
        render_with_multi_mip(&mut scene, &camera_at([64.0, -40.0, 64.0]))
    };
    let full_detail = render(None, None);
    assert!(render(Some(3), None) != full_detail, "mip 2 is coarser");
    assert!(render(Some(3), Some(1)) == full_detail, "capped at mip 0");
    let capped = render(Some(3), Some(2));
    assert!(capped == render(Some(2), None), "capped at mip 1");
}

#[test]
fn grid_near_the_screen_edge_is_drawn_up_to_the_scan_depth() {
    // Depth 900 is within the 1000 scan range, but the straight-line
    // distance to the grid's bounding sphere is not.
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::new(-850.0, 860.0, -48.0)));
    scene.grid_mut(id).unwrap().set_rect(
        IVec3::splat(40),
        IVec3::splat(55),
        Some(VoxColor(0x80_88_88_88)),
    );
    let mut settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    settings.max_scan_dist = 1000;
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
        &camera_at([0.0; 3]),
        &settings,
        0,
        None,
    );
    assert!(zb.iter().any(|z| z.is_finite()), "block is visible");
}

/// Mid tier with `mid_mip_levels = None` AND
/// `mid_mip_scan_dist = None` must produce a byte-identical
/// framebuffer to Near. This is the graceful-degrade contract
/// — callers can opt into the Mid plumbing without committing
/// to a mip override and stay byte-stable.
#[test]
fn s6_1_mid_without_overrides_byte_identical_to_near() {
    let camera = camera_at([64.0, 0.0, 64.0]);

    // Scene A: default thresholds → Near.
    let (mut scene_a, _) = build_mip_visible_grid(DVec3::ZERO);
    let fb_near = render_with_multi_mip(&mut scene_a, &camera);

    // Scene B: thresholds force Mid but no mip overrides set.
    let (mut scene_b, b_id) = build_mip_visible_grid(DVec3::ZERO);
    scene_b.grid_mut(b_id).unwrap().lod_thresholds = crate::LodThresholds {
        r_near: 0.0,
        r_mid: f64::INFINITY,
        mid_mip_levels: None,
        mid_mip_scan_dist: None,
    };
    let lod = scene_b
        .grid(b_id)
        .unwrap()
        .select_lod(DVec3::from_array(camera.pos));
    assert_eq!(lod, Lod::Mid);
    let fb_mid = render_with_multi_mip(&mut scene_b, &camera);

    // Byte-identical: Mid with no overrides degrades cleanly.
    assert_eq!(
        fb_near, fb_mid,
        "Mid with both overrides=None must byte-match Near"
    );
}

/// Force Far tier via `r_near = 0, r_mid = 0`: any non-zero
/// camera-to-grid distance lands on `Lod::Far`. Renders a small
/// grid at world (0, 200, 0) with default-radius thresholds
/// turned all-Far. The composed framebuffer must contain
/// non-sky pixels from the impostor blit.
#[test]
fn s6_3_far_tier_blits_non_sky_pixels() {
    let (mut scene, id) = build_one_grid_scene(DVec3::new(0.0, 200.0, 0.0));
    scene.grid_mut(id).unwrap().lod_thresholds = crate::LodThresholds {
        r_near: 0.0,
        r_mid: 0.0,
        mid_mip_levels: None,
        mid_mip_scan_dist: None,
    };

    let camera = camera_at([64.0, 0.0, 100.0]);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let (outcome, fb, _) = draw(&mut scene, &camera, &settings);
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 1 });

    // Sanity: picker actually picked Far.
    let lod = scene
        .grid(id)
        .unwrap()
        .select_lod(DVec3::from_array(camera.pos));
    assert_eq!(lod, Lod::Far);

    // Impostor must paint at least some non-sky pixels.
    let non_sky = fb.iter().filter(|&&p| p != SKY).count();
    assert!(
        non_sky > 0,
        "Far-tier render produced no non-sky pixels — billboard blit not firing"
    );
}

/// Lazy populate: cache starts `None`, becomes `Some` after the
/// first Far render.
#[test]
fn s6_3_far_render_lazily_populates_cache() {
    let (mut scene, id) = build_one_grid_scene(DVec3::new(0.0, 200.0, 0.0));
    scene.grid_mut(id).unwrap().lod_thresholds = crate::LodThresholds {
        r_near: 0.0,
        r_mid: 0.0,
        mid_mip_levels: None,
        mid_mip_scan_dist: None,
    };
    assert!(scene.grid(id).unwrap().billboards.is_none());

    let camera = camera_at([64.0, 0.0, 100.0]);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let _ = draw(&mut scene, &camera, &settings);
    let cache = scene
        .grid(id)
        .unwrap()
        .billboards
        .as_ref()
        .expect("Far render should have populated billboards");
    assert_eq!(cache.len(), 26);
}

/// Edit invalidates the cache; a subsequent Far render rebuilds.
#[test]
fn s6_3_edit_invalidates_then_far_render_rebuilds() {
    let (mut scene, id) = build_one_grid_scene(DVec3::new(0.0, 200.0, 0.0));
    scene.grid_mut(id).unwrap().lod_thresholds = crate::LodThresholds {
        r_near: 0.0,
        r_mid: 0.0,
        mid_mip_levels: None,
        mid_mip_scan_dist: None,
    };
    let camera = camera_at([64.0, 0.0, 100.0]);
    let (fog, sky_color) = (CpuFog::default(), SKY);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);

    // First Far render → cache built.
    let mut fb1 = vec![sky_color; pixel_count(XRES, YRES)];
    let mut zb1 = vec![f32::INFINITY; pixel_count(XRES, YRES)];
    let _ = render_scene_composed(
        &mut fb1,
        &mut zb1,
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
    assert!(scene.grid(id).unwrap().billboards.is_some());

    // Edit invalidates.
    scene
        .grid_mut(id)
        .unwrap()
        .set_voxel(IVec3::new(70, 70, 70), Some(VoxColor(0x80_aa_aa_22)));
    assert!(scene.grid(id).unwrap().billboards.is_none());

    // Second Far render rebuilds.
    let mut fb2 = vec![sky_color; pixel_count(XRES, YRES)];
    let mut zb2 = vec![f32::INFINITY; pixel_count(XRES, YRES)];
    let _ = render_scene_composed(
        &mut fb2,
        &mut zb2,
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
    assert!(scene.grid(id).unwrap().billboards.is_some());
}

/// CA — the cutaway clip reaches the Far tier: impostor snapshots
/// render WITH the grid's clip ("world as if removed" holds at
/// every LOD), a clip change rebuilds the cache — via the facade
/// setter (drops it eagerly) or a direct `z_clip` field write (the
/// Far dispatch self-heals on `built_z_clip` mismatch) — and the
/// rebuilt impostor actually loses the clipped voxels.
#[test]
fn cutaway_clip_rebuilds_and_clips_far_billboards() {
    let (mut scene, id) = build_one_grid_scene(DVec3::new(0.0, 200.0, 0.0));
    scene.grid_mut(id).unwrap().lod_thresholds = crate::LodThresholds {
        r_near: 0.0,
        r_mid: 0.0,
        mid_mip_levels: None,
        mid_mip_scan_dist: None,
    };
    let camera = camera_at([64.0, 0.0, 100.0]);
    let (fog, sky_color) = (CpuFog::default(), SKY);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let render = |scene: &mut Scene| {
        let mut fb = vec![sky_color; pixel_count(XRES, YRES)];
        let mut zb = vec![f32::INFINITY; pixel_count(XRES, YRES)];
        let _ = render_scene_composed(
            &mut fb,
            &mut zb,
            XRES as usize,
            XRES,
            YRES,
            fog,
            scene,
            &camera,
            &settings,
            sky_color,
            None,
        );
    };
    // Impostor solid coverage = finite-depth pixels of snapshot 0.
    let solid_px = |scene: &Scene| {
        let c = scene.grid(id).unwrap().billboards.as_ref().unwrap();
        c.snapshots[0]
            .depth
            .iter()
            .filter(|d| d.is_finite())
            .count()
    };

    // Unclipped Far render: cache built with no clip, solid pixels.
    render(&mut scene);
    let unclipped = solid_px(&scene);
    assert!(unclipped > 0, "unclipped impostor must have solid pixels");
    assert_eq!(
        scene
            .grid(id)
            .unwrap()
            .billboards
            .as_ref()
            .unwrap()
            .built_z_clip,
        None
    );

    // Facade setter: hides the WHOLE grid → cache dropped eagerly,
    // the next Far render rebuilds all-sky snapshots.
    assert!(scene.set_grid_z_clip(id, Some(256)));
    assert!(
        scene.grid(id).unwrap().billboards.is_none(),
        "set_grid_z_clip must drop a cache built under another clip"
    );
    render(&mut scene);
    let cache = scene.grid(id).unwrap().billboards.as_ref().unwrap();
    assert_eq!(cache.built_z_clip, Some(256));
    assert_eq!(
        solid_px(&scene),
        0,
        "a fully clipped grid's impostor must be all sky"
    );

    // Direct field write bypasses the setter — the Far dispatch
    // must self-heal on the built_z_clip mismatch.
    scene.grid_mut(id).unwrap().z_clip = None;
    render(&mut scene);
    let cache = scene.grid(id).unwrap().billboards.as_ref().unwrap();
    assert_eq!(cache.built_z_clip, None, "stale-clip cache must rebuild");
    assert_eq!(solid_px(&scene), unclipped, "unclipped impostor restored");
}

/// OC.1 — composed render with only a view cutout set.
fn render_composed_cutout(
    scene: &mut Scene,
    camera: &Camera,
    cutout: Option<&SceneViewCutout>,
) -> Vec<u32> {
    let (fog, sky_color) = (CpuFog::default(), SKY);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let mut fb = vec![sky_color; pixel_count(XRES, YRES)];
    let mut zb = vec![f32::INFINITY; pixel_count(XRES, YRES)];
    let mut params = ComposedFrameParams::new(camera, &settings);
    params.fog = fog;
    params.sky_color = sky_color;
    params.view_cutout = cutout;
    let _ = render_scene_composed_frame(
        &mut fb,
        &mut zb,
        XRES as usize,
        XRES,
        YRES,
        scene,
        &params,
        &mut SceneRenderScratch::default(),
    );
    fb
}

/// OC.1 (hazard 3) — the cutout's world→grid conversion is
/// vws-aware: on a `vws = 0.25` grid the focus (and with it the
/// column + focus plane) must land at `world/vws` voxel
/// coordinates. An unscaled conversion would put the plane at
/// local z 30 instead of 120 — the z-gate would keep the wall and
/// the centre pixel would stay WALL.
#[test]
fn cutout_t_reveal_scales_with_voxel_world_size() {
    const WALL: VoxColor = VoxColor(0x80_C0_40_40);
    const BACK: VoxColor = VoxColor(0x80_40_C0_40);
    let mut scene = Scene::new();
    let mut t = GridTransform::at(DVec3::ZERO);
    t.voxel_world_size = 0.25;
    let id = scene.add_grid(t);
    let grid = scene.grid_mut(id).unwrap();
    // Grid-local planes: wall at y=40 (world y 10), back wall at
    // y=120 (world y 30), both spanning the full x/z extent.
    grid.set_rect(IVec3::new(0, 40, 0), IVec3::new(127, 40, 255), Some(WALL));
    grid.set_rect(IVec3::new(0, 120, 0), IVec3::new(127, 120, 255), Some(BACK));
    // World camera at y=2 looking +y: wall at world depth 8, back
    // wall at world depth 28. Centre ray at world z 16 = local 64.
    let camera = camera_at([16.0, 2.0, 16.0]);
    let centre = (usize::try_from(YRES / 2).unwrap() * XRES as usize) + XRES as usize / 2;
    // Whole-frustum cone; the character column at world y 20 sits
    // between the wall (10) and the back wall (30), so the wall
    // cuts and the back wall survives. Focus plane at local z 120
    // (world z 30), well below the centre ray's local z 64.
    let cut = SceneViewCutout {
        tan_outer: 10.0,
        tan_inner: 10.0,
        focus_world: [16.0, 20.0, 30.0],
        margin: 1.0,
        z_bias: 0.0,
    };
    let fb = render_composed_cutout(&mut scene, &camera, Some(&cut));
    assert_eq!(
        fb[centre], BACK.0,
        "the scaled grid's wall must cut in front of the column, got {:08x}",
        fb[centre]
    );
    // Negative control: no cutout → the wall.
    let fb = render_composed_cutout(&mut scene, &camera, None);
    assert_eq!(fb[centre], WALL.0, "uncut render must show the wall");
}

/// OC.1 (hazard 8) — Far-tier billboards are naturally unaffected:
/// the impostor blit path never consults the cutout, so a Far
/// render with an everything-revealing cutout is byte-identical
/// to the uncut render.
#[test]
fn cutout_far_billboards_unaffected() {
    let (mut scene, id) = build_one_grid_scene(DVec3::new(0.0, 200.0, 0.0));
    scene.grid_mut(id).unwrap().lod_thresholds = crate::LodThresholds {
        r_near: 0.0,
        r_mid: 0.0,
        mid_mip_levels: None,
        mid_mip_scan_dist: None,
    };
    let camera = camera_at([64.0, 0.0, 100.0]);
    let base = render_composed_cutout(&mut scene, &camera, None);
    let cut = SceneViewCutout {
        tan_outer: 10.0,
        tan_inner: 10.0,
        focus_world: [64.0, 400.0, 100.0],
        margin: 0.0,
        z_bias: 0.0,
    };
    let with_cut = render_composed_cutout(&mut scene, &camera, Some(&cut));
    assert_eq!(
        base, with_cut,
        "the Far impostor blit must ignore the view cutout"
    );
}

/// Hybrid scene: one Near grid + one Far grid. Both must render
/// visibly; the Far grid via blit, the Near grid via the ray march.
/// Sanity check that the two paths cohabit one
/// `render_scene_composed` call.
#[test]
fn s6_3_near_and_far_grids_in_same_scene() {
    let mut scene = Scene::new();
    // Grid A: stays Near (default thresholds). Solid box at
    // world (-30..-20, 190..210, 50..70).
    let a_id = scene.add_grid(GridTransform::at(DVec3::new(-100.0, 200.0, 0.0)));
    scene.grid_mut(a_id).unwrap().set_rect(
        IVec3::new(70, 0, 50),
        IVec3::new(85, 15, 70),
        Some(VoxColor(0x80_22_88_22)), // green
    );
    // Grid B: forced Far. Box at world (~100, 200, 100).
    let b_id = scene.add_grid(GridTransform::at(DVec3::new(100.0, 200.0, 0.0)));
    scene.grid_mut(b_id).unwrap().set_rect(
        IVec3::new(0, 0, 80),
        IVec3::new(20, 20, 110),
        Some(VoxColor(0x80_aa_22_22)), // red
    );
    scene.grid_mut(b_id).unwrap().lod_thresholds = crate::LodThresholds {
        r_near: 0.0,
        r_mid: 0.0,
        mid_mip_levels: None,
        mid_mip_scan_dist: None,
    };

    let camera = camera_at([0.0, 0.0, 80.0]);
    // Confirm A is Near, B is Far for this pose.
    assert_eq!(
        scene
            .grid(a_id)
            .unwrap()
            .select_lod(DVec3::from_array(camera.pos)),
        Lod::Near
    );
    assert_eq!(
        scene
            .grid(b_id)
            .unwrap()
            .select_lod(DVec3::from_array(camera.pos)),
        Lod::Far
    );

    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let (outcome, fb, _) = draw(&mut scene, &camera, &settings);
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 2 });

    // Each grid should contribute visible pixels.
    let non_sky = fb.iter().filter(|&&p| p != SKY).count();
    assert!(
        non_sky > 20,
        "hybrid scene produced too few non-sky pixels ({non_sky}); one tier may have failed"
    );
}

/// Empty grid at Far tier: skipped silently (no panic, no
/// allocation), `billboards` stays `None`.
#[test]
fn s6_3_empty_grid_at_far_is_skipped() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::new(100.0, 200.0, 0.0)));
    scene.grid_mut(id).unwrap().lod_thresholds = crate::LodThresholds {
        r_near: 0.0,
        r_mid: 0.0,
        mid_mip_levels: None,
        mid_mip_scan_dist: None,
    };

    let camera = camera_at([0.0, 0.0, 100.0]);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let (outcome, fb, _) = draw(&mut scene, &camera, &settings);
    // No grids contributed.
    assert_eq!(outcome, RenderOutcome::Empty);
    // Cache must NOT have been built for an empty grid.
    assert!(scene.grid(id).unwrap().billboards.is_none());
    // Framebuffer unchanged.
    assert!(fb.iter().all(|&p| p == SKY));
}
