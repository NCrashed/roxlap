//! The per-grid clip plane.

use roxlap_formats::color::VoxColor;
use roxlap_formats::vxl::Vxl;
use roxlap_gpu::{GridWorldTransform, HeadlessSceneRenderer, SceneLights};

use crate::common::{
    CENTRE, blue, floor_with_wall_chunk, graded_block_chunk, looking_down, lum, new_renderer,
    one_chunk, rgb, try_init, upload,
};

/// CA.3 — cutaway parity gate, primary rays: the per-grid clip lane
/// hides `z < z_clip` through the real `scene_dda.wgsl` pipeline, the
/// cut face shows EXACTLY the voxel layer at the plane (matching the
/// CPU sampler's stored-colour/run-top rule — the fixture stores a
/// z-graded colour per voxel, so any off-by-one or wrong-layer fetch
/// changes the byte), a fully-clipped grid is all sky, and a `None`
/// clip re-renders byte-identically to the unclipped baseline.
#[test]
fn scene_dda_cutaway_clips_and_pins_cut_face_colour() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    // Solid block z ∈ [100, 140], blue byte = z.
    let scene = upload(&gpu, vec![one_chunk(&graded_block_chunk(vsid, 100, 140))]);

    let mut renderer = new_renderer(&gpu);
    let cam = looking_down([16.0, 16.0, 50.0], 60f32.to_radians());
    let render = |r: &mut HeadlessSceneRenderer, clip: Option<i32>| {
        r.render_with_transforms(
            &gpu.device,
            &gpu.queue,
            &scene,
            &[cam],
            &[GridWorldTransform {
                z_clip: clip,
                ..GridWorldTransform::default()
            }],
            cam.fov_y_rad,
            64,
            0.0,
        )
    };
    // Readback is 0xAABBGGRR — R low byte, B bits 16..23.

    // Unclipped: the top surface at z=100 (blue byte 100).
    let base = render(&mut renderer, None);
    assert_eq!(
        rgb(base[CENTRE]),
        (255, 0, 100),
        "unclipped top face must be the z=100 layer: {:#010x}",
        base[CENTRE]
    );
    // Clip mid-run: the cut face is EXACTLY the z=120 layer.
    let cut = render(&mut renderer, Some(120));
    assert_eq!(
        rgb(cut[CENTRE]),
        (255, 0, 120),
        "cut face must be the z=120 layer: {:#010x}",
        cut[CENTRE]
    );
    // Pixel classification: clipping only REMOVES geometry, so every
    // block pixel of the cut render must be a block pixel of the base
    // render too (edge rays that grazed the block's side above the
    // plane legitimately become sky — the reverse never happens).
    for (i, (&b, &c)) in base.iter().zip(cut.iter()).enumerate() {
        assert!(
            (b & 0xff) > 180 || (c & 0xff) <= 180,
            "pixel {i} was sky and became block: base={b:#010x} cut={c:#010x}"
        );
    }
    // Clip just past the block's bottom: voxlap columns are BEDROCK
    // below the last slab, so the cut face is the (colourless) bedrock
    // layer at z=141 — the colour fetch falls back to the nearest
    // stored colour, the run's z=140 byte. Pins the interior-fallback
    // rule the CPU sampler uses (`surface_color_mip` run-top/bottom).
    let bedrock = render(&mut renderer, Some(141));
    assert_eq!(
        rgb(bedrock[CENTRE]),
        (255, 0, 140),
        "bedrock cut face must fall back to the run's stored colour: {:#010x}",
        bedrock[CENTRE]
    );
    // Clip past the chunk's full depth: nothing left — all sky.
    let gone = render(&mut renderer, Some(256));
    assert!(
        gone.iter().all(|&p| (p & 0xff) <= 180),
        "clip=256 must hide the entire chunk"
    );
    // Standing gate: clip=None is byte-identical to the baseline.
    let none_again = render(&mut renderer, None);
    assert_eq!(
        none_again, base,
        "z_clip=None must re-render byte-identically"
    );
}

/// CA.3 — the GPU clip uses the CPU's exact `ceil(z_clip / 2^mip)` (round
/// UP) formula. Two 1-voxel plates with real air between them (P at
/// z=100, Q at z=140) and `z_clip = 101`: at mip 0 plate P (z=100 < 101)
/// is hidden and the ray reaches Q; at ANY coarse mip the round-up plane
/// keeps P's straddling cell HIDDEN too (`ceil(101/2)=51 > 50`), so Q
/// wins at BOTH mips — no boundary-layer leak (the plain floor let P poke
/// through as a ring past the mip-0 radius, `GPU_ZCLIP_MIP_BUG`). The
/// plates' blue bytes (100 vs 140) name the winning layer exactly.
#[test]
fn scene_dda_cutaway_mip_formula_ceils() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    // B = z for each plate (BGRA upload order is handled by from_dense).
    let vxl = Vxl::from_dense(vsid, |_, _, z| match z {
        100 => Some(VoxColor(0x80ff_0064)), // P: R=0xff, B=100
        140 => Some(VoxColor(0x80ff_008c)), // Q: R=0xff, B=140
        _ => None,
    });
    let scene = upload(&gpu, vec![one_chunk(&vxl)]);

    let renderer = new_renderer(&gpu);
    let xf = GridWorldTransform {
        z_clip: Some(101),
        ..GridWorldTransform::default()
    };
    // Camera OUTSIDE the chunk (z = -200), so the chunk is entered at
    // t ≈ 200 and `mip_scan_dist` alone dictates the marched mip.
    let cam = looking_down([16.0, 16.0, -200.0], 20f32.to_radians());
    let render_at = |mip_scan_dist: f32| {
        renderer.render_with_transforms(
            &gpu.device,
            &gpu.queue,
            &scene,
            &[cam],
            &[xf],
            cam.fov_y_rad,
            64,
            mip_scan_dist,
        )[CENTRE]
    };
    // LOD off → mip 0 → P hidden, the ray lands on Q (blue 140).
    let p_mip0 = render_at(0.0);
    assert_eq!(
        blue(p_mip0),
        140,
        "mip 0: clip=101 must hide plate P and hit Q: {p_mip0:#010x}"
    );
    // mip ≥ 1 (t_enter ≈ 200 ≥ 2·mip_scan_dist): the round-up plane keeps
    // P's straddling cell HIDDEN (no leak), so the ray still reaches Q —
    // blue 140, the SAME as mip 0.
    let p_coarse = render_at(100.0);
    assert_eq!(
        blue(p_coarse),
        140,
        "coarse mip: ceil formula must still hide plate P and hit Q: {p_coarse:#010x}"
    );
}

/// CA.3 — cutaway shadow parity: a clipped-away wall stops casting sun
/// shadow on the floor next to it (the shadow march applies the same
/// per-grid clip as the primary rays — "world as if removed").
#[test]
fn scene_dda_cutaway_hidden_wall_stops_shadowing() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    // Floor at z=100 + wall x ∈ [16,18) rising z ∈ [90, 100].
    let scene = upload(
        &gpu,
        vec![one_chunk(&floor_with_wall_chunk(vsid, 16, 18, 90))],
    );

    let mut renderer = new_renderer(&gpu);
    let cam = looking_down([14.0, 16.0, 50.0], 60f32.to_radians());
    let render = |r: &mut HeadlessSceneRenderer, clip: Option<i32>| {
        r.render_with_transforms(
            &gpu.device,
            &gpu.queue,
            &scene,
            &[cam],
            &[GridWorldTransform {
                z_clip: clip,
                ..GridWorldTransform::default()
            }],
            cam.fov_y_rad,
            64,
            0.0,
        )[CENTRE]
    };
    // Sun toward +x and up: the wall at x ∈ [16,18) occludes the floor
    // point (14,16,100) — the to-sun ray crosses it at z ≈ 96..94.
    let s = std::f32::consts::FRAC_1_SQRT_2;
    renderer.set_scene_lights(SceneLights {
        enabled: true,
        grid_sun_dirs: vec![[s, 0.0, -s]],
        sun_color: [1.0; 3],
        sun_intensity: 3.0,
        sun_casts_shadow: true,
        ambient: [0.5; 3],
        shadow_strength: 1.0,
        shadow_bias: 1.5,
        shadow_max_dist: 512.0,
        shadow_max_steps: 256,
        ..SceneLights::default()
    });
    let shadowed = render(&mut renderer, None);
    // Clip at z=100: the wall body (z 90..99) vanishes, the floor layer
    // itself (z=100) stays visible AND sun-lit.
    let unshadowed = render(&mut renderer, Some(100));
    assert!(
        blue(shadowed) < 70 && blue(unshadowed) < 70,
        "both renders must show the floor, not sky: {shadowed:#010x} / {unshadowed:#010x}"
    );
    assert!(
        lum(unshadowed) > lum(shadowed),
        "a clipped-away wall must stop shadowing: shadowed {shadowed:#010x} -> clipped {unshadowed:#010x}",
    );
}
