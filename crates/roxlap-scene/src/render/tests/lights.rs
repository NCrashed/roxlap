//! Lights and shadows across grids.

use super::*;

/// XS.1 — cross-grid hard shadows: a block in grid **B** casts a sun
/// shadow onto the floor of grid **A**. Renders the two-grid scene with
/// the sun shadow-casting vs not; the shadow only exists if the shadow
/// ray from A's floor crossed into B, so the shadowed render must be
/// strictly (and non-trivially) darker.
#[test]
fn cross_grid_sun_shadow_darkens_other_grid() {
    // Grid A: a wide floor at world z∈[60,62]. Grid B (same origin): a
    // 10-tall block at x∈[50,60]. Sun grazes from +x and above, so B's
    // shadow lands on A's floor at x≈[40,50] — visible to a straight-down
    // camera (B itself occludes only x∈[50,60]).
    let mut scene = Scene::new();
    let a = scene.add_grid(GridTransform::at(DVec3::ZERO));
    scene.grid_mut(a).unwrap().set_rect(
        IVec3::new(30, 30, 60),
        IVec3::new(90, 90, 62),
        Some(VoxColor(0x80_88_88_88)),
    );
    let b = scene.add_grid(GridTransform::at(DVec3::ZERO));
    scene.grid_mut(b).unwrap().set_rect(
        IVec3::new(50, 50, 40),
        IVec3::new(60, 60, 50),
        Some(VoxColor(0x80_60_60_60)),
    );

    // Straight-down camera over the floor (voxlap z-down ⇒ forward +z).
    let cam = Camera {
        pos: [55.0, 55.0, 6.0],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 1.0, 0.0],
        forward: [0.0, 0.0, 1.0],
    };
    let inv = 1.0f32 / 2.0f32.sqrt();
    let base = CpuLights {
        enabled: true,
        sun: true,
        sun_dir: [inv, 0.0, -inv], // to-sun: +x and up
        sun_color: [1.0; 3],
        sun_intensity: 1.0,
        ambient: [0.3; 3],
        shadow_strength: 0.85,
        shadow_bias: 1.5,
        shadow_max_dist: 128.0,
        ..CpuLights::default()
    };
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let mut sum_lum = |lights: CpuLights| -> u64 {
        let n = (XRES as usize) * (YRES as usize);
        let mut fb = vec![0u32; n];
        let mut zb = vec![f32::INFINITY; n];
        let mut params = ComposedFrameParams::new(&cam, &settings);
        params.sky_color = 0x0011_2233;
        params.lights = lights;
        render_scene_composed_scissored(
            &mut fb,
            &mut zb,
            XRES as usize,
            XRES,
            YRES,
            &mut scene,
            &params,
            false,
            &mut SceneRenderScratch::default(),
        );
        fb.iter()
            .map(|&p| u64::from((p & 0xff) + ((p >> 8) & 0xff) + ((p >> 16) & 0xff)))
            .sum()
    };
    let lit = sum_lum(CpuLights {
        sun_casts_shadow: false,
        ..base
    });
    let shadowed = sum_lum(CpuLights {
        sun_casts_shadow: true,
        ..base
    });
    assert!(
        shadowed < lit,
        "B's shadow must darken A's floor: shadowed={shadowed} lit={lit}"
    );
    assert!(
        (lit - shadowed) * 200 > lit,
        "cross-grid shadow should remove >0.5% of total luminance: lit={lit} shadowed={shadowed}"
    );
}

#[test]
fn caustics_project_from_scaled_grid_voxels_to_world_units() {
    let field = roxlap_core::Caustics {
        surface_z: 1.0,
        spacing: 6.0,
        time: 4.0,
        half_depth: 8.0,
        color: [1.0; 3],
    };
    let world = CpuLights {
        enabled: true,
        caustics: Some((field, glam::Affine3A::IDENTITY)),
        ..CpuLights::default()
    };
    let grid = GridTransform {
        origin: DVec3::new(10.0, 20.0, 30.0),
        rotation: glam::DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2),
        voxel_world_size: 0.5,
    };
    let mut scratch = Vec::new();
    let local = grid_local_lights(&world, &grid, &mut scratch, None);
    let (projection, basis) = local.caustics.unwrap();
    assert_eq!(projection, field);
    let p = DVec3::new(1.0, 4.0, 6.0);
    assert!(
        basis
            .transform_point3(p.as_vec3())
            .abs_diff_eq(glam::Vec3::new(13.0, 22.0, 29.5), 0.0001)
    );
}

#[test]
fn sc2_sun_shadow_cap_is_world_uniform() {
    // SC.2 finding #1 — `shadow_max_dist` is a WORLD distance. The sun
    // shadow ray marches the grid's VOXEL frame, so the per-grid cap is
    // `shadow_max_dist / vws`: a fine grid (vws<1) then reaches MORE
    // voxels (= the same world distance), a coarse grid fewer. Without
    // this a global cap gives `shadow_max_dist·vws` world reach — a
    // flying vws=0.25 grid would only see occluders within 1/4 the range.
    let world = CpuLights {
        enabled: true,
        sun: true,
        shadow_max_dist: 40.0,
        ..CpuLights::default()
    };
    let mut scratch = Vec::new();
    // vws == 1.0: unchanged (byte-identical to pre-SC).
    let unit = grid_local_lights(&world, &GridTransform::identity(), &mut scratch, None);
    assert!((unit.shadow_max_dist - 40.0).abs() < 1e-3);
    // vws == 0.5 (fine grid): the voxel cap doubles → same 40 world units.
    let fine = grid_local_lights(
        &world,
        &GridTransform::at_scale(DVec3::ZERO, 0.5),
        &mut scratch,
        None,
    );
    assert!(
        (fine.shadow_max_dist - 80.0).abs() < 1e-3,
        "vws=0.5 sun cap must be 40/0.5 = 80 voxels (40 world): got {}",
        fine.shadow_max_dist
    );
    // vws == 4.0 (coarse grid): the voxel cap quarters → same 40 world.
    let coarse = grid_local_lights(
        &world,
        &GridTransform::at_scale(DVec3::ZERO, 4.0),
        &mut scratch,
        None,
    );
    assert!(
        (coarse.shadow_max_dist - 10.0).abs() < 1e-3,
        "vws=4.0 sun cap must be 40/4 = 10 voxels (40 world): got {}",
        coarse.shadow_max_dist
    );
}

#[test]
fn sc2_scaled_grid_casts_world_correct_shadow() {
    // SC.2 — a SCALED occluder grid must drop its shadow at the same WORLD
    // place as the equivalent unscaled block. Grid B at vws 2.0 with a
    // block at local [25,25,20]..[29,29,24] fills world [50,60)×[50,60)×
    // [40,50) — the identical world box the unscaled [50,50,40]..[59,59,49]
    // block fills. Its shadow on A's unscaled floor must MATCH the
    // unscaled reference, not merely darken. Without the occluder-side
    // /vws the world shadow ray (x≈55) would miss B's voxel AABB
    // (x∈[25,30]) entirely → zero shadow (scaled_delta ≈ 0 fails).
    let cam = Camera {
        pos: [55.0, 55.0, 6.0],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 1.0, 0.0],
        forward: [0.0, 0.0, 1.0],
    };
    let inv = 1.0f32 / 2.0f32.sqrt();
    let base = CpuLights {
        enabled: true,
        sun: true,
        sun_dir: [inv, 0.0, -inv], // to-sun: +x and up
        sun_color: [1.0; 3],
        sun_intensity: 1.0,
        ambient: [0.3; 3],
        shadow_strength: 0.85,
        shadow_bias: 1.5,
        shadow_max_dist: 128.0,
        ..CpuLights::default()
    };
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);

    // Render A (unscaled floor) + B (block at `b_vws`), return luminance.
    let render_lum = |b_vws: f64, b_lo: IVec3, b_hi: IVec3, casts: bool| -> u64 {
        let mut scene = Scene::new();
        let a = scene.add_grid(GridTransform::at(DVec3::ZERO));
        scene.grid_mut(a).unwrap().set_rect(
            IVec3::new(30, 30, 60),
            IVec3::new(90, 90, 62),
            Some(VoxColor(0x80_88_88_88)),
        );
        let b = scene.add_grid(GridTransform::at_scale(DVec3::ZERO, b_vws));
        scene
            .grid_mut(b)
            .unwrap()
            .set_rect(b_lo, b_hi, Some(VoxColor(0x80_60_60_60)));
        let n = (XRES as usize) * (YRES as usize);
        let mut fb = vec![0u32; n];
        let mut zb = vec![f32::INFINITY; n];
        let mut params = ComposedFrameParams::new(&cam, &settings);
        params.sky_color = 0x0011_2233;
        params.lights = CpuLights {
            sun_casts_shadow: casts,
            ..base
        };
        render_scene_composed_scissored(
            &mut fb,
            &mut zb,
            XRES as usize,
            XRES,
            YRES,
            &mut scene,
            &params,
            false,
            &mut SceneRenderScratch::default(),
        );
        fb.iter()
            .map(|&p| u64::from((p & 0xff) + ((p >> 8) & 0xff) + ((p >> 16) & 0xff)))
            .sum()
    };

    let unscaled_lo = IVec3::new(50, 50, 40);
    let unscaled_hi = IVec3::new(59, 59, 49);
    let scaled_lo = IVec3::new(25, 25, 20);
    let scaled_hi = IVec3::new(29, 29, 24);
    let lit = render_lum(1.0, unscaled_lo, unscaled_hi, false);
    let ref_shadow = render_lum(1.0, unscaled_lo, unscaled_hi, true);
    let scaled_shadow = render_lum(2.0, scaled_lo, scaled_hi, true);

    assert!(ref_shadow < lit, "sanity: the unscaled block must shadow A");
    assert!(
        scaled_shadow < lit,
        "the scaled occluder must cast a shadow — a missing occluder-side \
         /vws makes the world ray miss its voxel AABB: scaled={scaled_shadow} lit={lit}"
    );
    // World-correctness: the scaled block fills the identical world box, so
    // its shadow footprint tracks the unscaled reference (only voxel edge
    // quantization differs). A mis-scaled ray would land elsewhere / miss.
    let ref_delta = lit - ref_shadow;
    let scaled_delta = lit - scaled_shadow;
    assert!(
        scaled_delta * 10 > ref_delta * 7 && scaled_delta * 7 < ref_delta * 10,
        "scaled shadow must match the unscaled world shadow within ~30% \
         (world-placement check): ref_delta={ref_delta} scaled_delta={scaled_delta}"
    );
}
