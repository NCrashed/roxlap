//! Sun shadows within a grid and between grids.

use roxlap_formats::color::VoxColor;
use roxlap_formats::vxl::Vxl;
use roxlap_gpu::{
    Camera, GridUpload, GridWorldTransform, HeadlessSceneRenderer, SceneLights, decompress_chunk,
};

use crate::common::{
    CENTRE, block_chunk, blue, draw, floor_chunk, floor_with_wall_chunk, looking_down, lum,
    new_renderer, one_chunk, try_init, upload,
};

/// DL.3 — stylized hard shadows. A short wall stands on the floor at x≈16;
/// the camera looks straight down at the floor point (14,16) — which the
/// wall does NOT block from above. An angled sun (toward +x and up) is
/// occluded by the wall on its way to that point, so with shadow-casting ON
/// the point is darker than with the same sun and shadows OFF. Proves the
/// `shadow_occluded` DDA, the normal bias, and the `casts_shadow` gate.
#[test]
fn scene_dda_sun_shadow_darkens_occluded_floor() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    // Wall at x ∈ [16,18), 10 voxels tall above the floor (z 90..100).
    let scene = upload(
        &gpu,
        vec![one_chunk(&floor_with_wall_chunk(vsid, 16, 18, 90))],
    );

    let mut renderer = new_renderer(&gpu);
    // Directly above the floor point (14,16): the centre pixel shows it, and
    // the wall at x=16 doesn't block this straight-down view.
    let cam = looking_down([14.0, 16.0, 50.0], 60f32.to_radians());
    let render = |r: &mut HeadlessSceneRenderer| draw(&gpu, r, &scene, &cam)[CENTRE];

    // Sun toward +x and up (to-sun = normalize(1,0,-1)): it reaches (14,16)
    // only by passing through the wall at x=16 → occluded when shadows cast.
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let sun = |casts_shadow: bool| SceneLights {
        enabled: true,
        grid_sun_dirs: vec![[s, 0.0, -s]],
        sun_color: [1.0; 3],
        sun_intensity: 3.0,
        sun_casts_shadow: casts_shadow,
        ambient: [0.5; 3],
        shadow_strength: 1.0, // full black shadow
        shadow_bias: 1.5,
        shadow_max_dist: 512.0,
        shadow_max_steps: 256,
        ..SceneLights::default()
    };

    renderer.set_scene_lights(sun(false));
    let lit = render(&mut renderer); // sun reaches the floor (no shadow test)
    renderer.set_scene_lights(sun(true));
    let shadowed = render(&mut renderer); // wall occludes the sun → darker

    // Both are the floor (low blue), not the bluish sky — even at intensity 3
    // the floor's blue stays 0 while sky is ~0xdc.
    assert!(
        blue(lit) < 70 && blue(shadowed) < 70,
        "expected floor, not sky"
    );
    assert!(
        lum(shadowed) < lum(lit),
        "wall must cast a sun shadow on the floor: lit {lit:#08x} -> shadowed {shadowed:#08x}",
    );
}

/// Open, flat ground has nothing to cast a shadow on it, at any mip.
#[test]
fn scene_dda_flat_ground_never_shadows_itself() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 64u32;
    let scene = upload(&gpu, vec![one_chunk(&block_chunk(vsid, 96, 200))]);
    let mut renderer = HeadlessSceneRenderer::new(&gpu.device, &gpu.queue, 32, 32);
    // Straight down from 56 voxels above the ground.
    let cam = looking_down([32.0, 32.0, 40.0], 40f32.to_radians());
    // Shorter scan distances pick coarser mips: 0, 1, 2 and 3 here.
    for mip_scan_dist in [0.0, 25.0, 12.0, 6.0] {
        for (style_bands, degrees) in [(0, 10f32), (3, 10.0), (3, 20.0), (3, 30.0), (3, 60.0)] {
            let (s, c) = degrees.to_radians().sin_cos();
            let mut render = |sun_casts_shadow| {
                renderer.set_scene_lights(SceneLights {
                    enabled: true,
                    grid_sun_dirs: vec![[c, 0.0, -s]],
                    sun_color: [1.0; 3],
                    sun_intensity: 3.0,
                    sun_casts_shadow,
                    ambient: [0.2; 3],
                    shadow_strength: 1.0,
                    shadow_bias: 1.5,
                    shadow_max_dist: 512.0,
                    shadow_max_steps: 256,
                    style_bands,
                    shadow_tint: [0.1; 3],
                    ..SceneLights::default()
                });
                let (device, queue) = (&gpu.device, &gpu.queue);
                renderer.render(
                    device,
                    queue,
                    &scene,
                    &[cam],
                    cam.fov_y_rad,
                    64,
                    mip_scan_dist,
                )
            };
            assert!(
                render(true) == render(false),
                "bands {style_bands}, mip scan {mip_scan_dist}, sun at {degrees} degrees",
            );
        }
    }
}

/// XS.3 — cross-grid sun shadow: a wall in grid **B** (placed at a world
/// offset) shadows the floor of grid **A**. The shadow only appears if the
/// shadow ray crosses from A into B in world space, so shadows-on must be
/// darker than shadows-off. Exercises the per-grid world transform packing +
/// `shadow_occluded_world`.
#[test]
fn scene_dda_cross_grid_sun_shadow() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    // Grid A: plain floor at z=100, world origin (0,0,0).
    let grid_a = one_chunk(&floor_chunk(vsid));
    // Grid B: a wall (x∈[16,18), z 90..100) — moved to world (+2,0,0) below, so
    // its wall sits at world x∈[18,20), on the to-sun ray from A's floor point
    // (the ray reaches it at z≈96, inside the wall's z-span).
    let grid_b = one_chunk(&floor_with_wall_chunk(vsid, 16, 18, 90));
    let scene = upload(&gpu, vec![grid_a, grid_b]);

    let mut renderer = new_renderer(&gpu);
    // Straight down over A's floor point (14,16). World camera.
    let cam = looking_down([14.0, 16.0, 50.0], 60f32.to_radians());
    // Per-grid local cameras: A is identity; B is offset by world (2,0,0).
    let cam_b = Camera {
        position: [14.0 - 2.0, 16.0, 50.0],
        ..cam
    };
    // Per-grid world transforms: A identity, B translated +2 in x.
    let xf_a = GridWorldTransform::default();
    let xf_b = GridWorldTransform {
        origin: [2.0, 0.0, 0.0],
        ..GridWorldTransform::default()
    };
    let render = |r: &mut HeadlessSceneRenderer| {
        r.render_with_transforms(
            &gpu.device,
            &gpu.queue,
            &scene,
            &[cam, cam_b],
            &[xf_a, xf_b],
            cam.fov_y_rad,
            64,
            0.0,
        )[CENTRE]
    };

    // Sun toward +x and up: reaches A's floor (14,16,100) only by crossing
    // grid B's wall at world x≈24 → occluded when shadows cast.
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let sun = |casts_shadow: bool| SceneLights {
        enabled: true,
        grid_sun_dirs: vec![[s, 0.0, -s], [s, 0.0, -s]], // both grids identity-rot
        sun_color: [1.0; 3],
        sun_intensity: 3.0,
        sun_casts_shadow: casts_shadow,
        ambient: [0.5; 3],
        shadow_strength: 1.0,
        shadow_bias: 1.5,
        shadow_max_dist: 512.0,
        shadow_max_steps: 256,
        ..SceneLights::default()
    };

    renderer.set_scene_lights(sun(false));
    let lit = render(&mut renderer);
    renderer.set_scene_lights(sun(true));
    let shadowed = render(&mut renderer);

    assert!(
        blue(lit) < 70 && blue(shadowed) < 70,
        "expected A's floor, not sky: lit={lit:#08x} shadowed={shadowed:#08x}"
    );
    assert!(
        lum(shadowed) < lum(lit),
        "grid B's wall must cast a cross-grid sun shadow on grid A: lit {lit:#08x} -> shadowed {shadowed:#08x}",
    );
}

#[test]
fn scene_dda_fine_occluder_cross_grid_shadow_survives_lod() {
    // SC.4 bug: on the GPU a fine (vws < 1) grid casts NO cross-grid sun
    // shadow when LOD is on (the demo: a mini ship over a coarse planet). The
    // shadow ray marches the occluder at pick_mip(receiver world-t), and a
    // coarse mip of a small fine grid mis-resolves → the shadow vanishes.
    // Repro: an unscaled floor + a fine (vws=0.25) slab above it, rendered
    // with LOD OFF (mip_scan_dist=0) and ON (>0); the shadow must survive.
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    let grid_a = one_chunk(&floor_chunk(vsid));
    // Fine slab low in its chunk (local z 8..12); decompress_chunk builds its
    // mip ladder, so LOD can pick a coarse mip for the shadow march.
    let grid_b = one_chunk(&block_chunk(vsid, 8, 12));
    let scene = upload(&gpu, vec![grid_a, grid_b]);

    let mut renderer = new_renderer(&gpu);
    let cam = looking_down([14.0, 16.0, 50.0], 60f32.to_radians());
    let b_origin = [10.0f32, 12.0, 30.0];
    let cam_b = Camera {
        position: [
            cam.position[0] - b_origin[0],
            cam.position[1] - b_origin[1],
            cam.position[2] - b_origin[2],
        ],
        ..cam
    };
    let xf_a = GridWorldTransform::default();
    let xf_b = GridWorldTransform {
        origin: b_origin,
        voxel_world_size: 0.25,
        ..GridWorldTransform::default()
    };
    let render = |r: &mut HeadlessSceneRenderer, msd: f32| -> u32 {
        r.render_with_transforms(
            &gpu.device,
            &gpu.queue,
            &scene,
            &[cam, cam_b],
            &[xf_a, xf_b],
            cam.fov_y_rad,
            64,
            msd,
        )[CENTRE]
    };

    let sd = glam::Vec3::new(0.12, 0.0, -0.99).normalize();
    let sun = |casts_shadow: bool| SceneLights {
        enabled: true,
        grid_sun_dirs: vec![[sd.x, sd.y, sd.z], [sd.x, sd.y, sd.z]],
        sun_color: [1.0; 3],
        sun_intensity: 3.0,
        sun_casts_shadow: casts_shadow,
        ambient: [0.5; 3],
        shadow_strength: 1.0,
        shadow_bias: 1.5,
        shadow_max_dist: 512.0,
        shadow_max_steps: 768,
        ..SceneLights::default()
    };

    renderer.set_scene_lights(sun(false));
    let lit = render(&mut renderer, 0.0);
    renderer.set_scene_lights(sun(true));
    let shadowed_lod_off = render(&mut renderer, 0.0);
    let shadowed_lod_on = render(&mut renderer, 8.0);
    eprintln!(
        "fine occluder LOD: lit={}({}) lod_off={}({}) lod_on={}({})",
        lit,
        lum(lit),
        shadowed_lod_off,
        lum(shadowed_lod_off),
        shadowed_lod_on,
        lum(shadowed_lod_on),
    );

    // The fine occluder must cast a cross-grid shadow with LOD off…
    assert!(
        lum(shadowed_lod_off) < lum(lit),
        "fine occluder must cast a shadow (LOD off): lit {lit:#08x} -> {shadowed_lod_off:#08x}"
    );
    // …and it must NOT vanish when LOD is on (the reported bug).
    assert!(
        lum(shadowed_lod_on) < lum(lit),
        "fine occluder shadow must survive LOD (the ship-over-planet bug): \
         lit {lit:#08x} -> lod_on {shadowed_lod_on:#08x}"
    );
}

/// CA follow-up — cross-grid sun shadow under a TELE camera (the deck
/// view): a hull grid must darken the ground grid beside it even when
/// the receiver sits ~1150 world units from the eye. Regression for
/// the Decks report "GPU shows no hull shadow" — the CPU backend
/// renders it, so a miss here is a backend divergence.
#[test]
fn scene_dda_cross_grid_shadow_survives_tele_distance() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 128u32;
    // Ground grid: plate z ∈ [420, 440] (deep in chunk z=1 → the
    // upload uses chunk (0,0,1) like the demo).
    let ground_vxl = Vxl::from_dense(vsid, |_, _, z| {
        (164..=184).contains(&z).then_some(VoxColor(0x80_4A_5E_3C))
    });
    // The demo's ground plate lives at z 420..440 = chunk 1, local 164..184.
    let ground = GridUpload {
        vsid,
        origin_chunk: [0, 0, 0],
        chunks_dims: [2, 1, 2],
        pool_dims: [2, 1, 2],
        chunks: vec![
            ([0, 0, 1], decompress_chunk(&ground_vxl)),
            ([1, 0, 1], decompress_chunk(&ground_vxl)),
        ],
    };
    // Hull grid: a HOLLOW box (roof plate + perimeter walls + deck
    // floors, like the demo shiplet) x 24..104, y 32..96, z 240..313,
    // split over stacked chunks (0,0,0) + (0,0,1), world origin z=106.
    let hull_at = |x: u32, y: u32, z: i32| -> bool {
        let inside = (24..104).contains(&x) && (32..96).contains(&y) && (240..=313).contains(&z);
        if !inside {
            return false;
        }
        let roof = z <= 241;
        let wall = x <= 25 || x >= 102 || y <= 33 || y >= 94;
        let floor = matches!(z, 259..=262 | 283..=286 | 307..=310 | 311..=313);
        roof || wall || floor
    };
    let hull_c0 = Vxl::from_dense(vsid, |x, y, z| {
        hull_at(x, y, i32::try_from(z).unwrap()).then_some(VoxColor(0x80_62_66_70))
    });
    let hull_c1 = Vxl::from_dense(vsid, |x, y, z| {
        hull_at(x, y, i32::try_from(z).unwrap() + 256).then_some(VoxColor(0x80_62_66_70))
    });
    let ship = GridUpload {
        vsid,
        origin_chunk: [0, 0, 0],
        chunks_dims: [1, 1, 2],
        pool_dims: [1, 1, 2],
        chunks: vec![
            ([0, 0, 0], decompress_chunk(&hull_c0)),
            ([0, 0, 1], decompress_chunk(&hull_c1)),
        ],
    };
    let scene = upload(&gpu, vec![ground, ship]);

    let (w, h) = (128u32, 128u32);
    let renderer = HeadlessSceneRenderer::new(&gpu.device, &gpu.queue, w, h);
    // Tele camera: straight down from ~1150 world units, framing the
    // shadow band EAST of the hull (sun travel [0.45, 0.35, 0.82] ⇒
    // the hull's shadow falls on its +x/+y side, extending ~40 voxels
    // past the wall from the 74-voxel drop to the ground).
    let cam = looking_down([120.0, 70.0, 420.0 - 1150.0], 0.15);
    let cam_ship = Camera {
        position: [cam.position[0], cam.position[1], cam.position[2] - 106.0],
        ..cam
    };
    let xf_ground = GridWorldTransform::default();
    let xf_ship = GridWorldTransform {
        origin: [0.0, 0.0, 106.0],
        ..GridWorldTransform::default()
    };
    let mut r = renderer;
    let render = |r: &mut HeadlessSceneRenderer| {
        r.render_with_transforms(
            &gpu.device,
            &gpu.queue,
            &scene,
            &[cam, cam_ship],
            &[xf_ground, xf_ship],
            cam.fov_y_rad,
            64,
            640.0, // the demo's tele LOD override
        )
    };
    let s = |casts: bool| SceneLights {
        enabled: true,
        grid_sun_dirs: vec![[-0.45, -0.35, -0.82], [-0.45, -0.35, -0.82]],
        sun_color: [1.0, 0.95, 0.85],
        sun_intensity: 1.1,
        sun_casts_shadow: casts,
        ambient: [0.4, 0.42, 0.48],
        shadow_strength: 0.8,
        shadow_bias: 1.5,
        shadow_max_dist: 200.0,
        shadow_max_steps: 768,
        ..SceneLights::default()
    };
    let sum = |fb: &[u32]| fb.iter().map(|&p| u64::from(lum(p))).sum::<u64>();
    r.set_scene_lights(s(false));
    let lit = render(&mut r);
    r.set_scene_lights(s(true));
    let shadowed = render(&mut r);
    // Compare total luminance over the frame: with the hull shadow
    // present a visible patch of ground darkens.
    let (l0, l1) = (sum(&lit), sum(&shadowed));
    assert!(
        l1 < l0 && (l0 - l1) * 100 > l0,
        "hull must cast a visible cross-grid shadow at tele distance: \
         lit {l0} shadowed {l1}"
    );
}
