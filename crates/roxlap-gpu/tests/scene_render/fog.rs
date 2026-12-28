//! The fog-of-war mask.

use roxlap_gpu::HeadlessSceneRenderer;
use roxlap_gpu::fow::{FogMask, pack_fog_mask};

use crate::common::{
    CENTRE, H, W, draw, floor_chunk, is_block_color, looking_down, lum, new_renderer, one_chunk,
    try_init, upload,
};

/// FW.3 — a `fog_mask` for one 1-deck grid (slot 0, band z∈[0,255]) over
/// cells `[0, vsid)²` at origin `(0, 0)`, every cell set to `state` (2 =
/// Visible, 1 = Memory, 0 = Unseen) at `intensity` (0..=63), styled by
/// `memory_dim`. Built via the SHARED `pack_fog_mask`
/// (one header owner — the same packer the production path uses).
fn fog_mask_uniform(vsid: u32, state: u8, intensity: u8, memory_dim: f32) -> Vec<u32> {
    let byte = (state << 6) | (intensity & 63);
    let cells = vec![byte; (vsid * vsid) as usize];
    pack_fog_mask(&FogMask {
        grid_index: 0,
        origin_cell: [0, 0],
        width: vsid,
        height: vsid,
        cell_span: 1,
        decks: &[[0, 255]],
        active_deck: 0,
        memory_dim,
        memory_desaturate: 0.0,
        unseen_occludes: false,
        cells: &cells,
    })
}

/// FW.3 — the GPU fog mask hides Unseen cells (renders sky) and shows
/// Visible cells (renders the floor, dim=1), mirroring the CPU verdict.
#[test]
fn scene_dda_fog_mask_hides_unseen_shows_visible() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    // floor voxel at z=100
    let scene = upload(&gpu, vec![one_chunk(&floor_chunk(vsid))]);
    let mut renderer = new_renderer(&gpu);
    let cam = looking_down([16.0, 16.0, 50.0], 60f32.to_radians());
    let render = |r: &mut HeadlessSceneRenderer| draw(&gpu, r, &scene, &cam)[CENTRE];

    // No fog → the floor draws.
    let base = render(&mut renderer);
    assert!(is_block_color(base), "baseline floor, got {base:#08x}");

    // All-Visible fog at full intensity → still the floor (dim=1 identity).
    renderer.set_fog_mask(&fog_mask_uniform(vsid, 2, 63, 1.0));
    let visible = render(&mut renderer);
    assert!(is_block_color(visible), "visible floor, got {visible:#08x}");

    // All-Unseen fog → the floor is Hidden (treated as air) → sky.
    renderer.set_fog_mask(&fog_mask_uniform(vsid, 0, 0, 1.0));
    let unseen = render(&mut renderer);
    assert!(
        !is_block_color(unseen),
        "unseen cell must render as sky, got {unseen:#08x}"
    );

    // Clearing the mask restores the floor (byte-identical to baseline).
    renderer.set_fog_mask(&[]);
    let cleared = render(&mut renderer);
    assert_eq!(cleared, base, "disabled fog is byte-identical");
}

/// A mask CELL may be wider than a grid column (`VisionConfig::
/// cell_span`): the shader shifts a voxel's XY down by the span's `log2`
/// before indexing. Two things have to hold, and a mask that merely fits
/// would pass the first alone — so this checks both: a span-4 mask a
/// quarter the width still covers the whole floor (the shift happens at
/// all), and blanking ONE cell of it blanks exactly its own block, with
/// the neighbouring block still drawn (the index lands where it should).
#[test]
fn scene_dda_fog_mask_spans_blocks_of_columns() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    // floor voxel at z=100
    let scene = upload(&gpu, vec![one_chunk(&floor_chunk(vsid))]);
    let mut renderer = new_renderer(&gpu);
    let cam = looking_down([16.0, 16.0, 50.0], 60f32.to_radians());
    let px = |dx: u32| ((H / 2) * W + W / 2 + dx) as usize;
    let render = |r: &mut HeadlessSceneRenderer| draw(&gpu, r, &scene, &cam);

    // A span-4 mask over the same ground: 8x8 cells, not 32x32 columns.
    let span = 4u32;
    let cells_wide = vsid / span;
    let mask = |cells: &[u8]| {
        pack_fog_mask(&FogMask {
            grid_index: 0,
            origin_cell: [0, 0],
            width: cells_wide,
            height: cells_wide,
            cell_span: span,
            decks: &[[0, 255]],
            active_deck: 0,
            memory_dim: 1.0,
            memory_desaturate: 0.0,
            unseen_occludes: false,
            cells,
        })
    };

    let visible = vec![2u8 << 6 | 63; (cells_wide * cells_wide) as usize];
    renderer.set_fog_mask(&mask(&visible));
    let all = render(&mut renderer);
    assert!(
        is_block_color(all[px(0)]),
        "a quarter-width mask must still cover the floor — the shader \
         did not shift, got {:#08x}",
        all[px(0)],
    );

    // The camera sits over column (16, 16) — cell (4, 4) at this span —
    // and eight pixels right is about seven columns, so it lands in the
    // NEXT cell along. Blank the centre cell only.
    let mut one_out = visible.clone();
    one_out[(4 * cells_wide + 4) as usize] = 0;
    renderer.set_fog_mask(&mask(&one_out));
    let holed = render(&mut renderer);
    assert!(
        !is_block_color(holed[px(0)]),
        "the blanked block must read as sky, got {:#08x}",
        holed[px(0)],
    );
    assert!(
        is_block_color(holed[px(8)]),
        "…and only that block: its neighbour is still floor, got {:#08x}",
        holed[px(8)],
    );
}

/// FW.3 — a Memory cell at low intensity renders dimmer than the live
/// floor (the `memory_dim` taper), mirroring the CPU `fow_style`.
#[test]
fn scene_dda_fog_memory_dims_floor() {
    let Some((gpu, _lock)) = try_init() else {
        return;
    };
    let vsid = 32u32;
    let scene = upload(&gpu, vec![one_chunk(&floor_chunk(vsid))]);
    let mut renderer = new_renderer(&gpu);
    let cam = looking_down([16.0, 16.0, 50.0], 60f32.to_radians());
    let render = |r: &mut HeadlessSceneRenderer| draw(&gpu, r, &scene, &cam)[CENTRE];

    // Visible at full intensity (dim 1).
    renderer.set_fog_mask(&fog_mask_uniform(vsid, 2, 63, 0.4));
    let visible = render(&mut renderer);
    // Memory at intensity 0 → dim = memory_dim = 0.4.
    renderer.set_fog_mask(&fog_mask_uniform(vsid, 1, 0, 0.4));
    let memory = render(&mut renderer);
    assert!(is_block_color(visible), "visible floor, got {visible:#08x}");
    assert!(
        lum(memory) < lum(visible),
        "memory floor must be dimmer: {visible:#08x} -> {memory:#08x}"
    );
    assert_ne!(memory & 0x00ff_ffff, 0, "dimmed memory is not black");
}
