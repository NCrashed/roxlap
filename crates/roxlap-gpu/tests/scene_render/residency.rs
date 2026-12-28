//! Chunks coming, going and moving between slots.

use roxlap_formats::vxl::Vxl;
use roxlap_gpu::decompress::{decompress_backdrop, decompress_detail};
use roxlap_gpu::scene::GridAllocation;
use roxlap_gpu::{
    ChunkUpload, GpuSceneResident, GridUpload, HeadlessSceneRenderer, RefreshOutcome, SceneUpload,
    decompress_chunk,
};

use crate::common::{
    block_chunk, block_chunk_bgra, draw, is_block_color, looking_along_y, new_renderer, try_init,
    upload,
};

#[test]
fn aabb_tracks_streaming_refresh_and_evict() {
    // GPU.13.0 — the early-out box is maintained live: installing a
    // chunk at a new index must GROW the AABB (so the shader never
    // skips streamed-in terrain), and evicting it must SHRINK it back.
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    let grid = GridUpload {
        vsid,
        origin_chunk: [0, 0, 0],
        chunks_dims: [1, 1, 1],
        pool_dims: [8, 8, 1], // room for streamed indices
        chunks: vec![([0, 0, 0], decompress_chunk(&block_chunk(vsid, 0, 31)))],
    };
    let mut scene = upload(&gpu, vec![grid]);
    assert_eq!(scene.static_meta[0].aabb_min, [0, 0, 0]);
    assert_eq!(scene.static_meta[0].aabb_max, [0, 0, 0]);

    // Stream in a far chunk at (3, 2, 0) → AABB grows to cover it.
    let far = decompress_chunk(&block_chunk(vsid, 0, 31));
    scene.refresh_chunk(&gpu.queue, 0, [3, 2, 0], &far);
    assert_eq!(scene.static_meta[0].aabb_min, [0, 0, 0]);
    assert_eq!(scene.static_meta[0].aabb_max, [3, 2, 0]);

    // Evict it → AABB shrinks back to the lone origin chunk.
    scene.evict_chunk(&gpu.queue, 0, [3, 2, 0]);
    assert_eq!(scene.static_meta[0].aabb_min, [0, 0, 0]);
    assert_eq!(scene.static_meta[0].aabb_max, [0, 0, 0]);
}

#[test]
fn hierarchical_skip_hits_far_chunk_and_tracks_evict() {
    // GPU.13.1 — a ray crossing a long run of EMPTY chunks (stepped
    // read-free under the chunk-occupancy pyramid) must still enter
    // the far occupied chunk exactly — the integer block test cannot
    // overshoot it. Evicting the chunk must clear the pyramid (same
    // view → pure sky), and re-installing must set it again.
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    let chunk = decompress_chunk(&block_chunk(vsid, 0, 31));
    let grid = GridUpload {
        vsid,
        origin_chunk: [0, 0, 0],
        chunks_dims: [1, 8, 1],
        pool_dims: [1, 8, 1],
        chunks: vec![([0, 7, 0], chunk.clone())], // 7 empty chunks in front
    };
    let mut scene = upload(&gpu, vec![grid]);
    // Pool [1,8,1] → 3 pyramid levels above L0.
    assert_eq!(scene.static_meta[0].chunk_occ_levels, 3);

    let renderer = new_renderer(&gpu);
    let cam = looking_along_y([vsid as f32 * 0.5, 8.0, 16.0], 30f32.to_radians());
    let render = |scene: &GpuSceneResident| {
        let fb = draw(&gpu, &renderer, scene, &cam);
        fb.iter().filter(|&&p| is_block_color(p)).count()
    };

    let visible = render(&scene);
    assert!(
        visible > 0,
        "far chunk must render through the skipped empty run"
    );

    scene.evict_chunk(&gpu.queue, 0, [0, 7, 0]);
    // The maintenance path re-ORed the ancestors down to all-empty.
    assert!(
        scene
            .chunk_occ_pyramid(0)
            .iter()
            .all(|lvl| lvl.iter().all(|&w| w == 0)),
        "evicting the only chunk empties every pyramid level"
    );
    assert_eq!(render(&scene), 0, "evicted chunk leaves pure sky");

    scene.refresh_chunk(&gpu.queue, 0, [0, 7, 0], &chunk);
    assert_eq!(
        render(&scene),
        visible,
        "re-installed chunk renders exactly as before"
    );
}

#[test]
fn compact_payloads_match_full_render_after_relocation_and_reuse() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let side = 32;
    let red = decompress_chunk(&block_chunk_bgra(side, 0, 31, [0, 0, 255, 128]));
    let blue = decompress_chunk(&block_chunk_bgra(side, 0, 31, [255, 0, 0, 128]));
    let near = [0, -5, 0];
    let far = [0, 1, 0];
    let info = SceneUpload {
        grids: vec![GridUpload {
            vsid: side,
            origin_chunk: near,
            chunks_dims: [1, 7, 1],
            pool_dims: [1, 8, 1],
            chunks: vec![(near, red.clone()), (far, blue.clone())],
        }],
    };
    let mut full = GpuSceneResident::upload(&gpu.device, &info);
    let mut compact = GpuSceneResident::upload_with_allocation(
        &gpu.device,
        &info,
        |_| GridAllocation::Compact { spare: 0 },
        |_| {},
    );
    assert!(compact.resident_bytes() < full.resident_bytes() / 3);
    let renderer = HeadlessSceneRenderer::new(&gpu.device, &gpu.queue, 32, 32);
    let cam = looking_along_y([16., -192., 16.], 30f32.to_radians());
    let render = |scene: &GpuSceneResident, dist| {
        renderer.render(
            &gpu.device,
            &gpu.queue,
            scene,
            &[cam],
            cam.fov_y_rad,
            64,
            dist,
        )
    };
    let first = render(&full, 0.);
    assert_eq!(first, render(&compact, 0.));
    for scene in [&mut full, &mut compact] {
        assert!(scene.evict_chunk(&gpu.queue, 0, near));
    }
    let second = render(&full, 8.);
    assert_ne!(first, second);
    assert_eq!(second, render(&compact, 8.));
    for scene in [&mut full, &mut compact] {
        assert_eq!(
            scene.refresh_chunk(&gpu.queue, 0, [0, -4, 0], &red),
            RefreshOutcome::Ok
        );
    }
    let third = render(&full, 0.);
    assert_ne!(second, third);
    assert_eq!(third, render(&compact, 0.));
}

#[test]
fn streamed_detail_reuses_one_slot_without_losing_the_distant_grid() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let side = 32;
    let mut a = block_chunk_bgra(side, 1, 21, [0, 0, 250, 128]);
    let mut b = block_chunk_bgra(side, 2, 24, [240, 0, 0, 128]);
    for block in [&mut a, &mut b] {
        for x in (0..side as usize).step_by(2) {
            let off = block.column_offset[x] as usize;
            for z in 0..21 {
                block.data[off + 4 + 4 * z + 1] = 230;
            }
        }
    }
    let grid = |v: &Vxl, decode: fn(&Vxl) -> ChunkUpload| GridUpload {
        vsid: side,
        origin_chunk: [0; 3],
        chunks_dims: [1; 3],
        pool_dims: [1; 3],
        chunks: vec![([0; 3], decode(v))],
    };
    let info = |decode| SceneUpload {
        grids: vec![grid(&a, decode), grid(&b, decode)],
    };
    let full = GpuSceneResident::upload(&gpu.device, &info(decompress_chunk));
    let mut scene = GpuSceneResident::upload_with_allocation(
        &gpu.device,
        &info(decompress_backdrop),
        |_| GridAllocation::Streamed {
            slots: 1,
            color_words: 32 * 32 * 24,
        },
        |_| {},
    );
    let renderer = HeadlessSceneRenderer::new(&gpu.device, &gpu.queue, 32, 32);
    let cam = looking_along_y([16., -28., 12.], 46f32.to_radians());
    let mut far = cam;
    far.position[0] = 3000.;
    let view = |s: &GpuSceneResident, first: bool, dist: f32| {
        let cams = if first { [cam, far] } else { [far, cam] };
        renderer.render(&gpu.device, &gpu.queue, s, &cams, cam.fov_y_rad, 64, dist)
    };
    assert_eq!(scene.detail_capacity(), 1);
    assert_eq!(
        scene.refresh_chunk(&gpu.queue, 0, [0; 3], &decompress_chunk(&a)),
        RefreshOutcome::ChunkOutOfBbox
    );
    let coarse = view(&scene, true, 0.);
    let fine = view(&full, true, 0.);
    assert_ne!(coarse, fine);
    assert_eq!(view(&scene, true, 14.), view(&full, true, 14.));
    assert!(scene.install_detail(&gpu.queue, 0, 0, [0; 3], &decompress_detail(&a)));
    assert_eq!(view(&scene, true, 0.), fine);
    assert!(!scene.install_detail(&gpu.queue, 0, 1, [1, 0, 0], &decompress_detail(&b)));
    assert_eq!(view(&scene, true, 0.), fine);
    assert!(scene.install_detail(&gpu.queue, 0, 1, [0; 3], &decompress_detail(&b)));
    assert_eq!(view(&scene, false, 0.), view(&full, false, 0.));
    assert_eq!(view(&scene, true, 0.), coarse);
    scene.release_detail(&gpu.queue, 0);
    assert_ne!(view(&scene, false, 0.), view(&full, false, 0.));
}

/// A slot table smaller than the grid's bounding box draws the same
/// picture as long as no two chunks share a slot.
#[test]
fn small_slot_table_draws_far_apart_chunks() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32;
    let renderer = HeadlessSceneRenderer::new(&gpu.device, &gpu.queue, 64, 64);
    let cam = looking_along_y([16.0, 0.0, 16.0], 60f32.to_radians());
    let render = |pool_dims| {
        let near = block_chunk_bgra(vsid, 24, 31, [0x00, 0x00, 0xff, 0x80]);
        let far = block_chunk_bgra(vsid, 0, 31, [0xff, 0x00, 0x00, 0x80]);
        let grid = GridUpload {
            vsid,
            origin_chunk: [0, 2, 0],
            chunks_dims: [1, 20, 1],
            pool_dims,
            chunks: vec![
                ([0, 2, 0], decompress_chunk(&near)),
                ([0, 21, 0], decompress_chunk(&far)),
            ],
        };
        let scene = GpuSceneResident::upload_with_allocation(
            &gpu.device,
            &SceneUpload { grids: vec![grid] },
            |_| GridAllocation::Compact { spare: 0 },
            |_| {},
        );
        draw(&gpu, &renderer, &scene, &cam)
    };
    let full = render([1, 32, 1]);
    let has = |shift: u32| {
        full.iter()
            .any(|p| (p >> shift) & 0xff > 0x40 && (p >> (16 - shift)) & 0xff == 0)
    };
    assert!(has(0) && has(16), "both chunks are in view");
    assert_eq!(full, render([1, 2, 1]));
}
