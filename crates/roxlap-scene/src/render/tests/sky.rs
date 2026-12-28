//! Which grids draw sky, and what shows behind them.

use super::*;

/// Two-grid scene where grid B sits behind grid A along +y;
/// grid A is opaque only in the centre of the framebuffer, so
/// the camera's view through grid A is mostly "ray miss". When
/// `A.render_sky = false`, the pixels around A's silhouette
/// must remain whatever grid B (or the shared pre-fill)
/// painted — NOT A's grid-local sky colour. This pins the
/// sentinel-mask path: without it, A's sky would write into
/// the composed framebuffer wherever its sky-z happened to win
/// the min-z race with B's sky-z.
#[test]
fn render_sky_false_drops_grid_sky_pixels() {
    use crate::{GridId, GridTransform};

    // Grid B (far, sky owner) — a wide floor of distinct
    // colour spanning chunk-local x/y so most rays land on it.
    let mut scene = Scene::new();
    let _b_id: GridId = scene.add_grid(GridTransform::at(DVec3::new(0.0, 600.0, 0.0)));
    // Find grid B's id (HashMap iteration; we only just added
    // one grid, so its id is whichever the iterator yields).
    let b_id = scene.grids().next().unwrap().0;
    scene.grid_mut(b_id).unwrap().set_rect(
        IVec3::new(0, 0, 100),
        IVec3::new(127, 127, 110),
        Some(VoxColor(0x80_22_88_22)), // green floor
    );

    // Grid A (near, sky disabled) — a SMALL marker box that
    // covers only a fraction of the screen. Most pixels of A's
    // local render are sky.
    let a_id = scene.add_grid(GridTransform::at(DVec3::new(0.0, 200.0, 0.0)));
    scene.grid_mut(a_id).unwrap().set_rect(
        IVec3::new(60, 60, 60),
        IVec3::new(67, 67, 67),
        Some(VoxColor(0x80_aa_22_22)), // red cube
    );
    scene.grid_mut(a_id).unwrap().render_sky = false;

    let unique_sky: u32 = 0xFF_AB_CD_EF;
    let fog = CpuFog::default();
    let mut fb = vec![unique_sky; pixel_count(XRES, YRES)];
    let mut zb = vec![f32::INFINITY; pixel_count(XRES, YRES)];
    let camera = camera_at([64.0, 0.0, 100.0]);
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
        unique_sky,
        None,
    );
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 2 });

    // The sentinel must never appear in the composed output —
    // every sentinel pixel must have been masked out before
    // compose. If any leak through, the test catches it.
    let leaked = fb
        .iter()
        .filter(|&&p| p == super::SKY_MASK_SENTINEL)
        .count();
    assert_eq!(
        leaked, 0,
        "SKY_MASK_SENTINEL leaked into composed framebuffer ({leaked} pixels)"
    );
    // Grid A's hit (red cube) must still render — render_sky=false
    // only affects sky pixels, not hits.
    let red_count = fb.iter().filter(|&&p| p == 0x80_aa_22_22).count();
    assert!(
        red_count > 0,
        "red cube from sky-disabled grid A is missing — render_sky=false should only mask sky"
    );
    // Grid B's floor must be visible past grid A's silhouette
    // (the sky-disabled grid doesn't hide B's render).
    let green_count = fb.iter().filter(|&&p| p == 0x80_22_88_22).count();
    assert!(
        green_count > 0,
        "grid B's floor invisible — grid A's masked sky may have overwritten it"
    );
}

/// Identity-rotation, single-grid scene with `render_sky = false`
/// must produce a sentinel-free framebuffer. Sanity test for the
/// trivial 1-grid case (no second grid to compose against).
#[test]
fn render_sky_false_single_grid_no_sentinel_leak() {
    let (mut scene, id, _) = build_one_grid_marker_scene(GridTransform::identity());
    scene.grid_mut(id).unwrap().render_sky = false;
    let unique_sky: u32 = 0xFF_12_34_56;
    let fog = CpuFog::default();
    let mut fb = vec![unique_sky; pixel_count(XRES, YRES)];
    let mut zb = vec![f32::INFINITY; pixel_count(XRES, YRES)];
    let camera = camera_at([64.0, 0.0, 64.0]);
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
        unique_sky,
        None,
    );
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 1 });
    let leaked = fb
        .iter()
        .filter(|&&p| p == super::SKY_MASK_SENTINEL)
        .count();
    assert_eq!(leaked, 0, "SKY_MASK_SENTINEL leaked ({leaked} pixels)");
    // Pixels that would have been the grid's sky now show
    // through to the pre-fill (unique_sky).
    let prefill_count = fb.iter().filter(|&&p| p == unique_sky).count();
    assert!(
        prefill_count > 0,
        "no pre-fill pixels survived — render_sky=false should leave non-hit pixels untouched"
    );
}

/// Without fog, glass in front of nothing shows the sky colour behind it.
#[test]
fn glass_over_a_plain_sky_is_tinted_sky() {
    const GLASS: VoxColor = VoxColor(0x8000_0064);
    for render_sky in [true, false] {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::at(DVec3::ZERO));
        let grid = scene.grid_mut(id).unwrap();
        grid.render_sky = render_sky;
        grid.set_rect(IVec3::splat(40), IVec3::splat(80), Some(GLASS));

        let mut materials = MaterialTable::new();
        materials.set(1, roxlap_formats::material::Material::alpha_blend(51));
        let map = [(GLASS.rgb_part(), 1)];
        let camera = camera_at([60.0, -40.0, 60.0]);
        let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
        let mut params = ComposedFrameParams::new(&camera, &settings);
        params.sky_color = SKY;
        params.materials = Some(&materials);
        params.terrain_materials = &map;
        let mut fb = vec![SKY; pixel_count(XRES, YRES)];
        let mut zb = vec![f32::INFINITY; pixel_count(XRES, YRES)];
        let _ = render_scene_composed_frame(
            &mut fb,
            &mut zb,
            XRES as usize,
            XRES,
            YRES,
            &mut scene,
            &params,
            &mut SceneRenderScratch::default(),
        );
        // One layer of 20% `GLASS` over `SKY`.
        let centre = fb[(YRES / 2 * XRES + XRES / 2) as usize];
        assert_eq!(centre, 0x80_6c_a5_d0, "render_sky {render_sky}");
    }
}
