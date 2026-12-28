//! Grids of many chunks, stacked and streamed.

use super::*;

/// FNV-1a 64-bit hash. Same offset/prime as the
/// `roxlap-oracle::fnv1a64` helper used by the wasm-render
/// goldens; pinning a render hash here is the same flavour of
/// regression catch.
fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Two-chunk-wide grid: a recognisable shape spans the chunk
/// boundary at `virtual_x = 128`. The render must not have a
/// horizontal seam line at the boundary.
#[test]
fn render_scene_two_chunk_x_grid_no_seam() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::new(0.0, 200.0, 0.0)));
    let g = scene.grid_mut(id).unwrap();
    // 100-voxel-tall stripe spanning x=[120..136] across the
    // x=128 chunk seam at z=200, y=[60..68]. After bake-free
    // render, every column in the stripe paints the same colour
    // at the same z; a seam at x=128 would show as missing
    // pixels in the column at virtual_x=128 / 129 / ...
    g.set_rect(
        IVec3::new(120, 60, 200),
        IVec3::new(136, 67, 215),
        Some(VoxColor(0x80_aa_55_22)),
    );
    // Sanity: ensure both chunks were materialised.
    assert_eq!(g.chunk_count(), 2);

    // Render with a camera positioned to look at the stripe
    // straight on. Stripe at world (120..136, 260..268, 200..215).
    // Camera at (128, 100, 207) looking +y centres on it.
    let camera = camera_at([128.0, 100.0, 207.0]);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let (outcome, fb, _) = draw(&mut scene, &camera, &settings);
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 1 });

    // Stripe colour should appear in roughly the centre of the
    // framebuffer. A chunk-edge seam would manifest as a thin
    // sky-coloured vertical line splitting the stripe in two.
    let stripe = 0x80_aa_55_22;
    let stripe_count = fb.iter().filter(|&&p| p == stripe).count();
    assert!(
        stripe_count > 200,
        "stripe rendered too few pixels ({stripe_count}) — chunks may not be stitching"
    );

    let row = &fb[(YRES / 2 * XRES) as usize..][..XRES as usize];
    let first = row.iter().position(|&p| p == stripe).unwrap();
    let last = row.iter().rposition(|&p| p == stripe).unwrap();
    assert!(row[first..=last].iter().all(|&p| p == stripe), "gap in row");

    // Frozen output of the DDA renderer; update it only for an intended
    // change.
    let bytes: Vec<u8> = fb.iter().flat_map(|p| p.to_ne_bytes()).collect();
    assert_eq!(fnv1a64(&bytes), 0x4867_4db5_5738_7065);
}

/// Mip-0 preservation when mips are generated on the combined
/// view but `mip_levels = 1` in the render settings.
/// Confirms `generate_mips` only APPENDS data — mip-0
/// prefix is unchanged.
#[test]
fn render_with_mips_present_still_renders_mip0() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::ZERO));
    scene.grid_mut(id).unwrap().set_rect(
        IVec3::new(40, 40, 40),
        IVec3::new(55, 55, 55),
        Some(VoxColor(0x80_88_88_88)),
    );
    // Build coarser mips on the chunk itself.
    {
        let grid = scene.grid_mut(id).unwrap();
        let chunk = grid.chunks.get_mut(&IVec3::ZERO).unwrap();
        chunk.generate_mips(3);
    }

    let camera = camera_at([64.0, 0.0, 64.0]);
    // mip_scan_dist huge → renderer never transitions past mip-0
    // so this test pins mip-0 correctness only.
    let mut settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    settings.mip_scan_dist = 100_000;
    let (outcome, fb, _) = draw(&mut scene, &camera, &settings);
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 1 });
    let non_sky = fb.iter().filter(|&&p| p != SKY).count();
    assert!(
        non_sky > 0,
        "render of single-grid scene with mips present rendered all-sky: mip-0 may be corrupted by generate_mips"
    );
}

/// Looking straight down through stacked chunks, every pixel must show
/// the first slab its ray reaches, at the right depth, whichever chunk
/// layers the camera and the slabs are in.
#[test]
fn stacked_chunks_seen_from_above_are_exact() {
    type Slab = (std::ops::RangeInclusive<i32>, i32, u32);
    let floor = |z| -> Slab { (60..=72, z, 0x80_33_66_99) };
    let hills: Slab = (0..=127, 336, 0x80_22_88_44);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    for (eye, slabs) in [
        (280, vec![floor(306)]),        // both in layer 1
        (100, vec![floor(306)]),        // from empty layer 0 into layer 1
        (540, vec![floor(562)]),        // both in layer 2
        (100, vec![floor(150), hills]), // past a peak onto the layer below
    ] {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let grid = scene.grid_mut(id).unwrap();
        grid.ensure_chunk(IVec3::ZERO);
        for (span, z, color) in &slabs {
            let lo = IVec3::new(*span.start(), *span.start(), *z);
            let hi = IVec3::new(*span.end(), *span.end(), z + 4);
            grid.set_rect(lo, hi, Some(VoxColor(*color)));
        }
        let camera = Camera {
            pos: [66.0, 66.0, f64::from(eye)],
            right: [1.0, 0.0, 0.0],
            down: [0.0, 1.0, 0.0],
            forward: [0.0, 0.0, 1.0],
        };
        let (_, fb, zb) = draw(&mut scene, &camera, &settings);

        let mut on_edge = 0;
        for (i, (&color, &depth)) in fb.iter().zip(&zb).enumerate() {
            let px = glam::Vec2::new((i % XRES as usize) as f32, (i / XRES as usize) as f32);
            let ray = (px - glam::Vec2::new(settings.hx, settings.hy)) / settings.hz;
            let mut want = (SKY, f32::INFINITY);
            let mut near_edge = false;
            for (span, z, slab_color) in slabs.iter().rev() {
                let at = ray * (z - eye) as f32 + 66.0;
                let (lo, hi) = (*span.start() as f32, *span.end() as f32 + 1.0);
                near_edge |=
                    (at - lo).abs().min_element() < 1e-3 || (at - hi).abs().min_element() < 1e-3;
                if at.min_element() >= lo && at.max_element() < hi {
                    want = (*slab_color, (z - eye) as f32);
                }
            }
            if near_edge {
                on_edge += 1; // rounding decides these
            } else {
                assert_eq!(color, want.0, "eye {eye}, pixel {px}");
                assert!(
                    depth == want.1 || (depth - want.1).abs() < 0.01,
                    "{px}: {depth}"
                );
            }
        }
        assert!(on_edge < fb.len() / 20, "{on_edge} pixels skipped");
    }
}

/// The camera's own column is air through chunk layer 0 and solid only
/// in layer 1. A mountain entirely inside layer 0, in another column,
/// must still be drawn.
#[test]
fn stacked_chz0_distant_mountain_visible_from_chz0_camera() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::ZERO));
    let g = scene.grid_mut(id).unwrap();
    // chz=0 mountain at a column DISTANT from the camera —
    // entirely in chz=0 (world z=100..200), so chz=1 at the
    // same XY is all-air-bedrock.
    g.set_rect(
        IVec3::new(100, 100, 100),
        IVec3::new(124, 124, 200),
        Some(VoxColor(0x80_aa_55_22)), // distinct brown
    );
    // chz=1 hills filling the floor at world z=336..360 across
    // the chunk EXCEPT a hole around the mountain XY (so the
    // mountain doesn't sit on a green tower).
    g.set_rect(
        IVec3::new(0, 0, 336),
        IVec3::new(128, 128, 360),
        Some(VoxColor(0x80_22_88_44)),
    );
    g.set_rect(IVec3::new(100, 100, 336), IVec3::new(124, 124, 360), None);
    // Materialise chz=0 + chz=1 (chz=0 has the mountain; chz=1
    // has the hills).
    assert!(g.chunk(IVec3::new(0, 0, 0)).is_some());
    assert!(g.chunk(IVec3::new(0, 0, 1)).is_some());

    // Camera at (40, 40, 60) — chz=0 air, FAR from the mountain
    // XY (100..124, 100..124). Yaw=π/4 (look toward +x+y =
    // mountain direction), pitch=0.72 rad (≈ 41° down) so the
    // ray bisecting the screen aims at the chz=0 mountain centre
    // ≈ (112, 112, 150).
    let camera = Camera::from_yaw_pitch([40.0, 40.0, 60.0], std::f64::consts::FRAC_PI_4, 0.72);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let (outcome, fb, _) = draw(&mut scene, &camera, &settings);
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 1 });
    let mountain_count = fb.iter().filter(|&&p| p == 0x80_aa_55_22).count();
    let hill_count = fb.iter().filter(|&&p| p == 0x80_22_88_44).count();
    eprintln!("chz0-distant-mountain: mountain_chz0={mountain_count} hill_chz1={hill_count}");
    // chz=1 hills are reachable via seed-time cross-chunk
    // look-down.
    assert!(
        hill_count > 50,
        "expected chz=1 hills via cross-chunk look-down — got {hill_count}"
    );
    // The proper-fix assertion: chz=0 distant mountain SHOULD be
    // visible. Currently fails — pins the limitation.
    assert!(
        mountain_count > 50,
        "expected chz=0 distant mountain visible — got {mountain_count} (S4B.6.l limitation)"
    );
}

/// Floor-stamping generator for S7.4 render tests. Produces a
/// 10-voxel-thick floor at the bottom of every chunk it
/// generates (chunk-local `z = 230..239`, all xy). Visible as
/// a green stripe along the bottom of the framebuffer when
/// the camera looks +y across populated chunks.
#[derive(Debug)]
struct FloorGenerator;

impl crate::ChunkGenerator for FloorGenerator {
    fn generate(&self, _chunk_idx: IVec3) -> roxlap_formats::vxl::Vxl {
        // Lean on `Grid::ensure_chunk` for the empty-chunk
        // builder, then carve a floor via `set_rect`. Detach
        // the chunk from the temporary grid and return it.
        let mut tmp = crate::Grid::new(GridTransform::identity());
        tmp.ensure_chunk(IVec3::ZERO);
        let mut vxl = tmp.chunks.remove(&IVec3::ZERO).unwrap();
        roxlap_formats::edit::set_rect(
            &mut vxl,
            glam::IVec3::new(0, 0, 230).into(),
            glam::IVec3::new((CHUNK_SIZE_XY - 1) as i32, (CHUNK_SIZE_XY - 1) as i32, 239).into(),
            Some(VoxColor(0x80_22_aa_22)),
        );
        vxl
    }
}

#[test]
fn render_scene_composed_unpumped_streaming_grid_renders_all_sky() {
    // S7.4(a): a grid with a generator + active stream radius
    // but no pump_streaming call has zero chunks. The render
    // walks the grid (chunk_xyz_backing returns None for an
    // empty chunk map → grid is skipped), framebuffer stays
    // sky.
    use std::sync::Arc;
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::ZERO));
    let g = scene.grid_mut(id).unwrap();
    g.set_generator(Some(Arc::new(FloorGenerator)));
    g.stream_radius = crate::StreamRadius::new(300.0, 600.0);
    assert!(g.chunks.is_empty(), "no pump yet → no chunks");

    // Camera at (64, -100, 200) looking +y so it would see
    // chunks ahead once they exist.
    let camera = camera_at([64.0, -100.0, 200.0]);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let (_, fb, _) = draw(&mut scene, &camera, &settings);
    assert!(
        fb.iter().all(|&p| p == SKY),
        "unpumped streaming grid must render as all sky"
    );
}

#[test]
fn render_scene_composed_picks_up_streamed_chunks_after_sync_pump() {
    // S7.4(a): once the streaming pump installs chunks, the
    // next render shows them. Using pump_streaming_sync for
    // deterministic timing — pump_streaming (async) lands
    // the same way modulo a frame of latency.
    use std::sync::Arc;
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::ZERO));
    let g = scene.grid_mut(id).unwrap();
    g.set_generator(Some(Arc::new(FloorGenerator)));
    // Cover chunks ahead of the camera (y=0, y=128, y=256).
    g.stream_radius = crate::StreamRadius::new(300.0, 600.0);

    // Render BEFORE pump: zero floor pixels.
    let (fog, sky_color) = (CpuFog::default(), SKY);
    let mut fb = vec![sky_color; pixel_count(XRES, YRES)];
    let mut zb = vec![f32::INFINITY; pixel_count(XRES, YRES)];
    let camera = camera_at([64.0, -100.0, 200.0]);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let _ = render_scene_composed(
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
    let pre_floor = fb.iter().filter(|&&p| p == 0x80_22_aa_22).count();
    assert_eq!(pre_floor, 0, "pre-pump frame has no streamed chunks");

    // Pump synchronously — `world_pos` matches the camera so
    // chunks ahead of it (within r_active = 300) stream in.
    scene.pump_streaming_sync(DVec3::new(64.0, -100.0, 200.0));
    let g = scene.grid(id).unwrap();
    assert!(
        !g.chunks.is_empty(),
        "pump should have streamed at least one chunk"
    );

    // Render AFTER pump: the floor should now be visible. Reset
    // the framebuffer to sky first.
    fb.iter_mut().for_each(|p| *p = sky_color);
    zb.iter_mut().for_each(|z| *z = f32::INFINITY);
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
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 1 });
    let post_floor = fb.iter().filter(|&&p| p == 0x80_22_aa_22).count();
    assert!(
        post_floor > 100,
        "post-pump frame should show the streamed floor — got {post_floor} green pixels"
    );
}

#[test]
fn render_scene_composed_partial_streaming_renders_pending_chunks_as_air() {
    // S7.4(a): mixed state — some r_active chunks are
    // materialised, others are still pending (not in
    // `chunks`). The render must treat pending chunks as
    // implicit-air. Verified by stamping one chunk via the
    // generator + skipping the others, then confirming the
    // framebuffer has fewer floor pixels than the
    // fully-pumped baseline.
    use std::sync::Arc;
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::ZERO));
    let g = scene.grid_mut(id).unwrap();
    g.set_generator(Some(Arc::new(FloorGenerator)));
    // r_active must be set so the later pump_streaming_sync
    // sanity-check actually streams more chunks in.
    g.stream_radius = crate::StreamRadius::new(400.0, 800.0);

    // Materialise ONLY chunk (0, 0, 0) manually via the
    // sync helper — leave (0, 1, 0), (0, 2, 0) absent.
    let installed = g.ensure_chunk_generated(IVec3::ZERO);
    assert!(installed, "manual install of one chunk");
    assert_eq!(g.chunks.len(), 1);
    // Make sure (0, 1, 0), (0, 2, 0) are NOT present.
    assert!(g.chunk(IVec3::new(0, 1, 0)).is_none());
    assert!(g.chunk(IVec3::new(0, 2, 0)).is_none());

    let (fog, sky_color) = (CpuFog::default(), SKY);
    let mut fb = vec![sky_color; pixel_count(XRES, YRES)];
    let mut zb = vec![f32::INFINITY; pixel_count(XRES, YRES)];
    // Camera inside chunk (0, 0, 0); looking +y means the
    // floor of (0, 0, 0) gets rendered until the ray walks
    // off the chunk into implicit-air space at y=128. No
    // floor pixels past that distance.
    let camera = camera_at([64.0, 32.0, 200.0]);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let _ = render_scene_composed(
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
    let floor_pixels = fb.iter().filter(|&&p| p == 0x80_22_aa_22).count();
    // Visible floor inside chunk (0,0,0); pending neighbours
    // contribute nothing. The number isn't pinned exactly —
    // it just needs to be non-zero (we have content) and
    // less than what a fully-streamed scene would produce.
    assert!(
        floor_pixels > 0,
        "should see at least some floor from the loaded chunk"
    );
    // Sanity: stream the missing chunks; verify the floor
    // pixel count goes up.
    scene.pump_streaming_sync(DVec3::new(64.0, 32.0, 200.0));
    assert!(scene.grid(id).unwrap().chunk_count() >= 2);
    fb.iter_mut().for_each(|p| *p = sky_color);
    zb.iter_mut().for_each(|z| *z = f32::INFINITY);
    let _ = render_scene_composed(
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
    let floor_pixels_full = fb.iter().filter(|&&p| p == 0x80_22_aa_22).count();
    assert!(
        floor_pixels_full > floor_pixels,
        "fully-streamed scene should show more floor than partial: \
         partial={floor_pixels} full={floor_pixels_full}"
    );
}

/// Digger ghost-wall probe (docs/handover-stale-mips-volume-edits.md) —
/// the CPU half of `roxlap-gpu/tests/digger_repro.rs`. A vws=16 grid
/// whose terrain slab spans the chz -1|0 boundary; a shaft carved
/// through the boundary; camera hovers above looking straight down.
/// The voxel at chunk-local z=255 (grid z -1) is uncarvable
/// (voxlap `delslab` clamps z1 to MAXZDIM-1), so if the renderer
/// draws it, the centre depth reads ~284 (ghost) instead of ~444
/// (shaft floor at grid z 9, world 144; camera z -300).
/// GREEN since CT.6 (docs/porting/PORTING-CARVE.md): CT.1 removed
/// the uncarvable z=255 bedrock layer (would read ≈284), CT.6
/// decoupled the CPU hit verdict from the colour fetch and taught
/// the grid-view walkers the air-terminal (pre-CT.6 the marcher
/// fell through the carve-exposed untextured top to ≈540). Kept as
/// the CPU regression gate for the digger root cause.
#[test]
fn digger_bedrock_boundary_layer_cpu_probe() {
    let orange = 0x80_ff_80_00;
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at_scale(DVec3::ZERO, 16.0));
    let grid = scene.grid_mut(id).unwrap();
    // Terrain slab grid z -8..15 (crosses the chz boundary at z 0),
    // negative x like the digger's mirrored addressing.
    grid.set_rect(
        IVec3::new(-32, 0, -8),
        IVec3::new(-1, 31, 15),
        Some(VoxColor(orange)),
    );
    // 2×2 shaft through the boundary: grid z -8..8, floor at z 9.
    grid.set_rect(IVec3::new(-16, 16, -8), IVec3::new(-15, 17, 8), None);
    for z in [-9, -8, -2, -1, 0, 8, 9, 10, 14, 15, 16] {
        eprintln!(
            "data probe shaft (-16,16,{z}): solid={} colour={:?}",
            grid.voxel_solid(IVec3::new(-16, 16, z)),
            grid.voxel_color(IVec3::new(-16, 16, z))
        );
    }
    for z in [-9, -8, -1, 0, 15, 16] {
        eprintln!(
            "data probe wall  (-20,16,{z}): solid={} colour={:?}",
            grid.voxel_solid(IVec3::new(-20, 16, z)),
            grid.voxel_color(IVec3::new(-20, 16, z))
        );
    }

    // Hover above the shaft mouth looking straight down
    // (right × down == forward).
    let camera = Camera {
        pos: [-240.0, 272.0, -300.0],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 1.0, 0.0],
        forward: [0.0, 0.0, 1.0],
    };
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let (outcome, fb, zb) = draw(&mut scene, &camera, &settings);
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 1 });
    let centre = (YRES / 2) as usize * XRES as usize + (XRES / 2) as usize;
    eprintln!(
        "CPU digger probe: centre depth {} colour {:#010x} (444 = shaft \
         floor, 284 = uncarvable z=255 bedrock layer at the chz boundary)",
        zb[centre], fb[centre]
    );
    assert!(
        (zb[centre] - 444.0).abs() < 20.0,
        "centre ray must reach the shaft floor at ≈444, got {} \
         (≈284 = the uncarvable local-z-255 bedrock layer renders)",
        zb[centre]
    );
}
