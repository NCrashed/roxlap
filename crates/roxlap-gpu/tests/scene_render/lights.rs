//! Side shades, sun, point and spot lights, emissive and volumetric light.

use roxlap_formats::Rgb;
use roxlap_formats::material::{Material, MaterialTable};
use roxlap_gpu::VolumetricLight;
use roxlap_gpu::{GpuLight, GridUpload, HeadlessSceneRenderer, SceneLights, decompress_chunk};

use crate::common::{
    CENTRE, block_chunk_bgra, draw, floor_chunk, floor_with_wall_chunk, is_block_color,
    looking_down, lum, new_renderer, one_chunk, rgb, try_init, upload,
};

/// GPU side-shade (voxlap setsideshades) darkens a grid face. Camera
/// looks straight down at a floor plane; the floor is hit via a +z
/// step, so its shade comes from the `bot` lane. Rendering with
/// `bot = 64` must darken the floor ~half vs the unshaded baseline,
/// proving the scene-DDA face detection + brightness reduction work.
/// (Exact CPU parity needs visual inspection; this guards the
/// mechanism + uniform plumbing against regressions.)
#[test]
fn scene_dda_side_shades_darken_floor() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    // floor voxel at z=100
    let scene = upload(&gpu, vec![one_chunk(&floor_chunk(vsid))]);

    let mut renderer = new_renderer(&gpu);
    // Above the floor (z=50 < 100), looking straight down (+z, voxlap
    // z-down). right × down == forward.
    let cam = looking_down([16.0, 16.0, 50.0], 60f32.to_radians());

    let fb0 = draw(&gpu, &renderer, &scene, &cam);
    let base = fb0[CENTRE];
    assert!(
        is_block_color(base),
        "centre should be the lit floor, got {base:#08x}",
    );

    // Darken the floor face (bot lane = side_shades[1]).
    renderer.set_side_shades([0, 64, 0, 0, 0, 0]);
    let fb1 = draw(&gpu, &renderer, &scene, &cam);
    let shaded = fb1[CENTRE];
    assert!(
        lum(shaded) < lum(base),
        "side-shade should darken the floor: {base:#08x} -> {shaded:#08x}",
    );
    // bot=64 of 128 → ~half brightness, still textured (not black sky).
    assert_ne!(
        shaded & 0x00ff_ffff,
        0,
        "half-shaded floor must not be black"
    );
}

/// DL.1 — the directional sun (N·L diffuse) lights a grid face by its
/// facing. Camera looks straight down a floor (hit via +z step ⇒ top-face
/// normal = -z = up). A sun coming from above (to-sun = up = -z) gives
/// N·L = 1 → the floor is brighter than the baked-only baseline; a sun
/// from below (to-sun = +z) gives N·L = 0 → no sun term. Proves the
/// albedo/ambient split, face-normal, sun_dir plumbing, and `sun_flags`
/// gate end-to-end through `scene_dda.wgsl`.
#[test]
fn scene_dda_sun_lights_floor_by_facing() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    // floor voxel at z=100
    let scene = upload(&gpu, vec![one_chunk(&floor_chunk(vsid))]);

    let mut renderer = new_renderer(&gpu);
    let cam = looking_down([16.0, 16.0, 50.0], 60f32.to_radians());
    let render = |r: &mut HeadlessSceneRenderer| draw(&gpu, r, &scene, &cam)[CENTRE];

    // Baseline: no lights (baked-only path).
    let baked = render(&mut renderer);
    assert!(
        is_block_color(baked),
        "centre should be the floor: {baked:#08x}"
    );

    // A single white grid is identity-aligned, so grid-local == world. Sun
    // from above: to-sun direction is up (-z, voxlap z-down).
    let sun = |to_sun: [f32; 3]| SceneLights {
        enabled: true,
        grid_sun_dirs: vec![to_sun],
        sun_color: [1.0; 3],
        sun_intensity: 1.0,
        ambient: [1.0; 3],
        ..SceneLights::default()
    };

    renderer.set_scene_lights(sun([0.0, 0.0, -1.0]));
    let lit_above = render(&mut renderer);
    renderer.set_scene_lights(sun([0.0, 0.0, 1.0]));
    let lit_below = render(&mut renderer);

    assert!(
        lum(lit_above) > lum(baked),
        "sun from above must brighten the floor: baked {baked:#08x} -> {lit_above:#08x}",
    );
    assert!(
        lum(lit_above) > lum(lit_below),
        "sun facing the surface must beat a back-facing sun: {lit_above:#08x} vs {lit_below:#08x}",
    );
}

/// DL.6 — stylized cel banding terraces the sun's diffuse. Two sun
/// directions giving distinct smooth N·L (0.8 vs 0.9 on the flat floor)
/// land on the **same** band at `bands = 2` (both round to the top level),
/// so the stylized floor renders identically while the smooth floor differs.
#[test]
fn scene_dda_cel_banding_terraces_sun() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    let scene = upload(&gpu, vec![one_chunk(&floor_chunk(vsid))]);

    let mut renderer = new_renderer(&gpu);
    let cam = looking_down([16.0, 16.0, 50.0], 60f32.to_radians());
    let render = |r: &mut HeadlessSceneRenderer| draw(&gpu, r, &scene, &cam)[CENTRE];

    // Floor top normal = up (-z); N·L = -to_sun.z. Two sun elevations:
    // ndl = 0.8 and 0.9 (distinct), both rounding to the top band at bands=2.
    let a = [0.6_f32, 0.0, -0.8]; // ndl 0.8
    let b = [0.435_89_f32, 0.0, -0.9]; // ndl 0.9
    let rig = |to_sun: [f32; 3], bands: u32| SceneLights {
        enabled: true,
        grid_sun_dirs: vec![to_sun],
        sun_color: [1.0; 3],
        sun_intensity: 1.0,
        ambient: [0.1; 3],
        style_bands: bands,
        shadow_tint: [0.1, 0.1, 0.2],
        ..SceneLights::default()
    };

    // Smooth (bands = 0): the two elevations differ.
    renderer.set_scene_lights(rig(a, 0));
    let smooth_a = render(&mut renderer);
    renderer.set_scene_lights(rig(b, 0));
    let smooth_b = render(&mut renderer);
    assert_ne!(
        smooth_a, smooth_b,
        "smooth diffuse must vary with N·L: {smooth_a:#08x} vs {smooth_b:#08x}",
    );

    // Stylized (bands = 2): both N·L round to the same band ⇒ identical.
    renderer.set_scene_lights(rig(a, 2));
    let cel_a = render(&mut renderer);
    renderer.set_scene_lights(rig(b, 2));
    let cel_b = render(&mut renderer);
    assert_eq!(
        cel_a, cel_b,
        "cel banding must terrace both N·L to one level: {cel_a:#08x} vs {cel_b:#08x}",
    );
}

/// DL.2 — point lights: N·L diffuse + distance falloff + hard radius cut.
/// Floor viewed straight down (top-face normal = up = -z). A point light
/// hovering just above the floor centre brightens it vs the baked baseline;
/// a light below the top face contributes nothing (back-facing); a distant
/// light (still above) is dimmer than a near one (falloff).
#[test]
fn scene_dda_point_light_brightens_by_distance_and_facing() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    // floor at z=100
    let scene = upload(&gpu, vec![one_chunk(&floor_chunk(vsid))]);

    let mut renderer = new_renderer(&gpu);
    let cam = looking_down([16.0, 16.0, 50.0], 60f32.to_radians());
    let render = |r: &mut HeadlessSceneRenderer| draw(&gpu, r, &scene, &cam)[CENTRE];

    // Baseline: no lights (ambient only via the baked path).
    let baked = render(&mut renderer);
    assert!(
        is_block_color(baked),
        "centre should be the floor: {baked:#08x}"
    );

    // Identity grid ⇒ grid-local == world. The floor centre is ~(16,16,100).
    let one_point = |pos: [f32; 3]| SceneLights {
        enabled: true,
        ambient: [1.0; 3],
        grid_point_lights: vec![vec![GpuLight {
            position: pos,
            radius: 64.0,
            color: [1.0; 3],
            intensity: 2.0,
            casts_shadow: false,
            // SL — `-1.0` outer cosine ⇒ a pure point light (no cone mask).
            spot_dir: [0.0, 0.0, 1.0],
            cos_inner: -1.0,
            cos_outer: -1.0,
        }]],
        ..SceneLights::default()
    };

    renderer.set_scene_lights(one_point([16.0, 16.0, 98.0])); // 2 above the top
    let near_above = render(&mut renderer);
    renderer.set_scene_lights(one_point([16.0, 16.0, 60.0])); // 40 above the top
    let far_above = render(&mut renderer);
    renderer.set_scene_lights(one_point([16.0, 16.0, 110.0])); // below the top face
    let below = render(&mut renderer);

    assert!(
        lum(near_above) > lum(baked),
        "a near point light must brighten the floor: baked {baked:#08x} -> {near_above:#08x}",
    );
    assert!(
        lum(near_above) > lum(far_above),
        "distance falloff: near must beat far: {near_above:#08x} vs {far_above:#08x}",
    );
    assert!(
        lum(below) <= lum(baked) + 2,
        "a back-facing point light must not light the top face: {below:#08x} vs baked {baked:#08x}",
    );
}

/// SL — spot (cone) lights. Same floor-viewed-straight-down setup as the
/// point-light test. A spot hovering just above the centre and aimed straight
/// down (on-axis, `cd == 1`, inside the inner cone) must render **identically**
/// to the equivalent point light — proving the fold passes colour/intensity
/// and that the cone factor saturates to 1 inside the inner half-angle. The
/// same spot aimed sideways puts the centre outside the cone, so it masks to
/// zero and matches the unlit baked baseline (masking + the early-out).
#[test]
fn scene_dda_spot_cone_matches_point_on_axis_and_masks_off_axis() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    // floor at z=100
    let scene = upload(&gpu, vec![one_chunk(&floor_chunk(vsid))]);

    let mut renderer = new_renderer(&gpu);
    let cam = looking_down([16.0, 16.0, 50.0], 60f32.to_radians());
    let render = |r: &mut HeadlessSceneRenderer| draw(&gpu, r, &scene, &cam)[CENTRE];

    // Light 2 units above the floor top (z=98 < 100), over the centre (16,16).
    let pos = [16.0, 16.0, 98.0];
    // A wide cone: the light sits close to the surface, so the centre pixel's
    // exact hit is a few degrees off the axis — well inside a 40° inner angle
    // (cone == 1), while a sideways-aimed copy leaves it ~90° off (masked).
    let cos_inner = 40f32.to_radians().cos();
    let cos_outer = 60f32.to_radians().cos();
    let light = |spot_dir: [f32; 3], ci: f32, co: f32| SceneLights {
        enabled: true,
        ambient: [1.0; 3],
        grid_point_lights: vec![vec![GpuLight {
            position: pos,
            radius: 64.0,
            color: [1.0; 3],
            intensity: 2.0,
            casts_shadow: false,
            spot_dir,
            cos_inner: ci,
            cos_outer: co,
        }]],
        ..SceneLights::default()
    };

    let baked = render(&mut renderer); // no lights set yet ⇒ ambient/baked only
    // A pure point light (cone disabled, cos_outer = -1).
    renderer.set_scene_lights(light([0.0, 0.0, 1.0], -1.0, -1.0));
    let point = render(&mut renderer);
    // A real cone aimed straight down (+z) at the floor ⇒ centre on-axis.
    renderer.set_scene_lights(light([0.0, 0.0, 1.0], cos_inner, cos_outer));
    let spot_on = render(&mut renderer);
    // The same cone aimed sideways ⇒ the centre is outside it.
    renderer.set_scene_lights(light([1.0, 0.0, 0.0], cos_inner, cos_outer));
    let spot_off = render(&mut renderer);

    assert!(
        lum(point) > lum(baked),
        "sanity: the point light must brighten the floor: {baked:#08x} -> {point:#08x}",
    );
    assert_eq!(
        spot_on, point,
        "on-axis spot (cd=1, inside inner cone) must equal the point light: \
         {spot_on:#08x} vs {point:#08x}",
    );
    assert_eq!(
        spot_off, baked,
        "off-cone spot must contribute nothing (masked to zero): \
         {spot_off:#08x} vs baked {baked:#08x}",
    );
}

/// EV — headless material plumbing + GPU emissive parity: an emissive
/// terrain mapping renders full-bright through the real `scene_dda.wgsl`
/// pipeline, matching the CPU `emissive_shade` ladder exactly, and is
/// independent of both the baked byte and a hostile dynamic rig. Also
/// gates: an empty map re-renders byte-identically to the pre-material
/// baseline (the fast path stays byte-exact).
#[test]
fn scene_dda_emissive_ignores_lighting() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    // A **dim** floor at z=100: baked byte 0x40 ⇒ the baked path renders at
    // half albedo, so full-bright emissive is unmistakable. BGRA, R=0xff.
    let scene = upload(
        &gpu,
        vec![one_chunk(&block_chunk_bgra(
            vsid,
            100,
            100,
            [0x00, 0x80, 0xff, 0x40],
        ))],
    );

    let mut renderer = new_renderer(&gpu);
    let cam = looking_down([16.0, 16.0, 50.0], 60f32.to_radians());
    let render = |r: &mut HeadlessSceneRenderer| draw(&gpu, r, &scene, &cam);
    // Readback is 0xAABBGGRR — R in the low byte.

    // Baseline: the dim baked floor (≈ half of R=0xff / G=0x80).
    let baked_fb = render(&mut renderer);
    let (br, bg, _) = rgb(baked_fb[CENTRE]);
    assert!(
        (100..=160).contains(&br) && bg < 90,
        "baked floor should be dim orange: {:#010x}",
        baked_fb[CENTRE]
    );

    // Map the floor colour to an opaque **emissive** material: the centre
    // must hit the exact CPU ladder value — emissive_shade(0xff8000, 255)
    // = (255, 255, 0) — ignoring the dim baked byte.
    let mut table = MaterialTable::new();
    table.set(1, Material::OPAQUE.with_emissive(255));
    renderer.set_terrain_materials(&table, &[(Rgb(0x00ff_8000), 1)]);
    let glow = render(&mut renderer)[CENTRE];
    assert_eq!(
        rgb(glow),
        (255, 255, 0),
        "emissive must ignore the baked byte and match the CPU ladder: {glow:#010x}"
    );

    // A hostile rig (zero ambient, back-facing sun) blacks out a plain
    // floor but must not touch the emissive one.
    renderer.set_scene_lights(SceneLights {
        enabled: true,
        grid_sun_dirs: vec![[0.0, 0.0, 1.0]], // to-sun below: N·L = 0 on top
        sun_color: [1.0; 3],
        sun_intensity: 1.0,
        ambient: [0.0; 3],
        ..SceneLights::default()
    });
    let glow_lit = render(&mut renderer)[CENTRE];
    assert_eq!(
        rgb(glow_lit),
        (255, 255, 0),
        "emissive must outrank the dynamic rig: {glow_lit:#010x}"
    );
    renderer.set_terrain_materials(&table, &[]); // gate off again
    let (dr, dg, db) = rgb(render(&mut renderer)[CENTRE]);
    assert!(
        dr == 0 && dg == 0 && db == 0,
        "zero rig must black out the plain floor: ({dr},{dg},{db})"
    );

    // Byte-exactness gate: with the rig off and an empty map the whole
    // frame is identical to the pre-material baseline.
    renderer.set_scene_lights(SceneLights::default());
    assert_eq!(
        render(&mut renderer),
        baked_fb,
        "empty material map must re-render byte-identically"
    );
}

#[test]
fn volumetric_light_respects_occluders_cones_and_camera_depth() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let grid = GridUpload {
        vsid: 32,
        origin_chunk: [0; 3],
        chunks_dims: [1; 3],
        pool_dims: [1; 3],
        chunks: vec![(
            [0; 3],
            decompress_chunk(&floor_with_wall_chunk(32, 16, 18, 70)),
        )],
    };
    let scene = upload(&gpu, vec![grid]);
    // The last tile is partial on both axes. The horizontal sun never
    // illuminates the floor, so every red byte is light in the air.
    let mut r = HeadlessSceneRenderer::new(&gpu.device, &gpu.queue, 49, 37);
    let render = |renderer: &HeadlessSceneRenderer, x, z| {
        let cam = looking_down([x, 16.0, z], 0.35);
        draw(&gpu, renderer, &scene, &cam)
    };
    let sun = SceneLights {
        enabled: true,
        grid_sun_dirs: vec![[1.0, 0.0, 0.0]],
        sun_color: [1.0, 0.0, 0.0],
        sun_intensity: 1.0,
        sun_casts_shadow: true,
        shadow_strength: 1.0,
        shadow_max_dist: 100.0,
        shadow_max_steps: 128,
        ..SceneLights::default()
    };
    r.set_scene_lights(sun.clone());
    let off = render(&r, 23.0, 80.0);
    let volume = VolumetricLight {
        density: 0.03,
        max_distance: 32.0,
        steps: 32,
    };
    r.set_volumetric_light(Some(volume));
    let clear = render(&r, 23.0, 80.0);
    let center = 18 * 49 + 24;
    let red = |x, z| render(&r, x, z)[center] & 255;
    assert!(clear.iter().all(|p| p & 255 > 90 && *p >> 24 == 255));
    // 255 * (1 - exp(-0.03 * min(depth, 32))) at the centre ray.
    assert!(red(23.0, 80.0).abs_diff(115) <= 1);
    assert!(red(23.0, 50.0).abs_diff(157) <= 1);
    assert_eq!(red(10.0, 80.0), 0, "wall blocks light in air");
    assert!(red(23.0, 99.0) < 12, "near floor clips the integral");
    // A single slice still covers the full range in uniform light.
    r.set_volumetric_light(Some(VolumetricLight { steps: 1, ..volume }));
    assert!((render(&r, 23.0, 50.0)[center] & 255).abs_diff(157) <= 1);
    r.set_volumetric_light(None);
    assert_eq!(off, render(&r, 23.0, 80.0));
    r.set_volumetric_light(Some(volume));
    r.set_scene_lights(SceneLights {
        sun_casts_shadow: false,
        ..sun.clone()
    });
    assert_eq!(off, render(&r, 23.0, 80.0), "fill lights add no haze");
    let spot = |axis| SceneLights {
        grid_sun_dirs: vec![],
        grid_point_lights: vec![vec![GpuLight {
            position: [25.0, 16.0, 90.0],
            radius: 25.0,
            color: [0.0, 0.0, 1.0],
            intensity: 3.0,
            casts_shadow: true,
            spot_dir: axis,
            cos_inner: 0.8,
            cos_outer: 0.7,
        }]],
        ..sun.clone()
    };
    r.set_scene_lights(spot([-1.0, 0.0, 0.0]));
    let blue = |x| (render(&r, x, 80.0)[center] >> 16) & 255;
    assert!(blue(20.0) > 40);
    assert_eq!(blue(10.0), 0);
    r.set_scene_lights(spot([1.0, 0.0, 0.0]));
    assert_eq!((render(&r, 20.0, 80.0)[center] >> 16) & 255, 0);

    // Remove the cone, and keep the floor outside the light's radius.
    let mut point = spot([1.0, 0.0, 0.0]);
    point.grid_point_lights[0][0].cos_outer = -1.0;
    point.grid_point_lights[0][0].radius = 8.0;
    r.set_scene_lights(point);
    let blue = |x| (render(&r, x, 80.0)[center] >> 16) & 255;
    assert!(blue(20.0) > 5);
    assert_eq!(blue(12.0), 0);
}
