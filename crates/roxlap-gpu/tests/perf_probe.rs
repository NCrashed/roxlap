//! Perf probe: time the headless scene march at demo resolution on the
//! live adapter — no swapchain, no egui, no present. Discriminates "the
//! marcher / driver is slow" from "the surface/present path is slow"
//! (e.g. the 2026-07 nixos mesa update that deadlocked nouveau↔i915
//! PRIME explicit-sync fences: this probe showed a healthy ~10 ms march
//! while windowed frames took ~2.5 s and the drm scheduler killed the
//! channel). Checks colour and depth parity. Timing is informational.
//! `cargo test -p roxlap-gpu --release --test perf_probe -- --nocapture`

#![allow(clippy::cast_precision_loss)]

use roxlap_formats::{
    Rgb,
    material::{Material, MaterialTable},
    vxl::Vxl,
};
use roxlap_gpu::{
    Camera, GpuRendererSettings, GpuSceneResident, GridUpload, HeadlessGpu, HeadlessSceneRenderer,
    SceneLights, SceneUpload, decompress_chunk,
};

/// One textured floor voxel per column at z = 100 (same as scene_render.rs).
fn floor_chunk(vsid: u32) -> Vxl {
    let n_cols = (vsid as usize) * (vsid as usize);
    let mut data: Vec<u8> = Vec::with_capacity(n_cols * 8);
    let mut column_offset: Vec<u32> = Vec::with_capacity(n_cols + 1);
    let bgra = [0x00u8, 0x80, 0xff, 0x80];
    for _ in 0..n_cols {
        column_offset.push(u32::try_from(data.len()).expect("offset fits"));
        data.extend_from_slice(&[0, 100, 100, 0]);
        data.extend_from_slice(&bgra);
    }
    column_offset.push(u32::try_from(data.len()).expect("offset fits"));
    Vxl {
        vsid,
        ipo: [0.0; 3],
        ist: [1.0, 0.0, 0.0],
        ihe: [0.0, 0.0, 1.0],
        ifo: [0.0, 1.0, 0.0],
        data: data.into_boxed_slice(),
        column_offset: column_offset.into_boxed_slice(),
        mip_base_offsets: Box::new([0, n_cols + 1]),
        vbit: Box::new([]),
        vbiti: 0,
    }
}

#[test]
fn headless_march_timing() {
    let Ok(gpu) = HeadlessGpu::new_blocking(GpuRendererSettings::default()) else {
        eprintln!("no adapter — skipping");
        return;
    };
    eprintln!("perf_probe: adapter = {}", gpu.adapter_info);

    let vsid = 128u32;
    let mut chunks = Vec::new();
    for cy in 0..2i32 {
        for cx in 0..2i32 {
            chunks.push(([cx, cy, 0], decompress_chunk(&floor_chunk(vsid))));
        }
    }
    let grid = GridUpload {
        vsid,
        origin_chunk: [0, 0, 0],
        chunks_dims: [2, 2, 1],
        pool_dims: [2, 2, 1],
        chunks,
    };
    let scene = GpuSceneResident::upload(&gpu.device, &SceneUpload { grids: vec![grid] });

    let (w, h) = (860u32, 520u32);
    let mut renderer = HeadlessSceneRenderer::new(&gpu.device, &gpu.queue, w, h);
    let cam = Camera {
        position: [128.0, 128.0, 60.0],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, 1.0, 0.0],
        fov_y_rad: 60f32.to_radians(),
    };
    let draw = |r: &HeadlessSceneRenderer| {
        r.render(
            &gpu.device,
            &gpu.queue,
            &scene,
            &[cam],
            cam.fov_y_rad,
            64,
            64.0,
        )
    };
    let measure = |label: &str, r: &HeadlessSceneRenderer| {
        let pixels = draw(r);
        let mut times = [0.0; 40];
        for ms in &mut times {
            let start = std::time::Instant::now();
            let _ = draw(r);
            *ms = start.elapsed().as_secs_f64() * 1e3;
        }
        times.sort_by(f64::total_cmp);
        eprintln!(
            "perf_probe: {label} 860x520 incl. readback, median {:.2} ms, p95 {:.2} ms",
            f64::midpoint(times[19], times[20]),
            times[37]
        );
        let depth = r.render_depth_with_transforms(
            &gpu.device,
            &gpu.queue,
            &scene,
            &[cam],
            &[],
            cam.fov_y_rad,
            64,
            64.0,
        );
        (pixels, depth)
    };
    let simple = measure("opaque", &renderer);
    // Map an absent colour to force the layered shader on the same floor.
    let mut table = MaterialTable::new();
    table.set(1, Material::alpha_blend(125));
    renderer.set_terrain_materials(&table, &[(Rgb(0x0000_ff00), 1)]);
    let full = measure("layered", &renderer);
    assert!(simple.1.iter().any(|&d| d < 1.0e29));
    assert!(simple.1.iter().any(|&d| d >= 1.0e29));
    assert!(simple.0 == full.0, "colour differs between scene pipelines");
    assert!(simple.1 == full.1, "depth differs between scene pipelines");

    // A mapped glow needs the palette but still stops at the first voxel.
    // The visible floor receives real sun rays in both variants.
    let sun = std::f32::consts::FRAC_1_SQRT_2;
    renderer.set_scene_lights(SceneLights {
        enabled: true,
        grid_sun_dirs: vec![[sun, 0., -sun]],
        sun_color: [1., 0.6, 0.3],
        sun_intensity: 1.4,
        sun_casts_shadow: true,
        ambient: [0.35; 3],
        shadow_strength: 0.9,
        shadow_bias: 1.5,
        shadow_max_dist: 120.,
        shadow_max_steps: 256,
        ..SceneLights::default()
    });
    table.set(2, Material::glow(175));
    let glow = (Rgb(0x0000_00ff), 2);
    renderer.set_terrain_materials(&table, &[glow]);
    let opaque = measure("sun + glow palette", &renderer);
    renderer.set_terrain_materials(&table, &[glow, (Rgb(0x0000_ff00), 1)]);
    let layers = measure("sun + layered", &renderer);
    assert!(opaque.0 != simple.0, "sun did not change any pixels");
    assert!(opaque.0 == layers.0, "shadowed colour differs");
    assert!(opaque.1 == layers.1, "shadowed depth differs");

    // Change the visible floor itself and switch back on the same renderer.
    // The unused palette entry above only verifies the two shading sites.
    renderer.set_terrain_materials(&table, &[(Rgb(0x00ff_8000), 1)]);
    let glass = measure("sun + glass floor", &renderer);
    assert!(glass.0 != opaque.0, "glass rendered as solid");
    renderer.set_terrain_materials(&table, &[glow]);
    assert!(
        draw(&renderer) == opaque.0,
        "stale glass after palette reset"
    );
}
