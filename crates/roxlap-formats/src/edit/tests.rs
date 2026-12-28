use super::*;

/// Build a sentinel-terminated `spans` from a list of solid slabs.
/// The buffer has slack at the tail so split-style ops have room
/// to shift.
fn build_b2(slabs: &[(i32, i32)]) -> Vec<i32> {
    let mut buf: Vec<i32> = Vec::new();
    for &(top, bot) in slabs {
        assert!(top < bot, "slab top must be < bot");
        assert!(bot < MAXZDIM, "slab bot must fit below MAXZDIM");
        buf.push(top);
        buf.push(bot);
    }
    // Sentinel pair. the slab decode terminates with
    // bot = MAXZDIM; top is unread (writes only).
    buf.push(MAXZDIM);
    buf.push(MAXZDIM);
    // Slack — accommodates worst-case growth for any test.
    buf.resize(buf.len() + 32, 0);
    buf
}

/// Read back the slab list before the sentinel.
fn read_slabs(spans: &[i32]) -> Vec<(i32, i32)> {
    let mut out = Vec::new();
    let mut i = 0;
    while spans[i + 1] < MAXZDIM {
        out.push((spans[i], spans[i + 1]));
        i += 2;
    }
    out
}

// ---- delslab ----------------------------------------------------

#[test]
fn delslab_noop_y0_ge_y1() {
    let mut spans = build_b2(&[(10, 20)]);
    delslab(&mut spans, 15, 15);
    assert_eq!(read_slabs(&spans), [(10, 20)]);
    delslab(&mut spans, 20, 10);
    assert_eq!(read_slabs(&spans), [(10, 20)]);
}

#[test]
fn delslab_split_inside_one_slab() {
    let mut spans = build_b2(&[(10, 30)]);
    delslab(&mut spans, 15, 20);
    assert_eq!(read_slabs(&spans), [(10, 15), (20, 30)]);
}

#[test]
fn delslab_shrink_bot_of_slab() {
    let mut spans = build_b2(&[(10, 30)]);
    delslab(&mut spans, 20, 30);
    assert_eq!(read_slabs(&spans), [(10, 20)]);
}

#[test]
fn delslab_shrink_top_of_slab() {
    let mut spans = build_b2(&[(10, 30)]);
    delslab(&mut spans, 5, 15);
    assert_eq!(read_slabs(&spans), [(15, 30)]);
}

#[test]
fn delslab_carve_full_slab() {
    let mut spans = build_b2(&[(10, 30)]);
    delslab(&mut spans, 5, 35);
    assert_eq!(read_slabs(&spans), Vec::<(i32, i32)>::new());
}

#[test]
fn delslab_in_air_noop() {
    let mut spans = build_b2(&[(10, 30)]);
    delslab(&mut spans, 0, 8);
    assert_eq!(read_slabs(&spans), [(10, 30)]);
    delslab(&mut spans, 35, 50);
    assert_eq!(read_slabs(&spans), [(10, 30)]);
}

#[test]
fn delslab_span_two_slabs_carve_middle() {
    let mut spans = build_b2(&[(10, 30), (50, 70)]);
    delslab(&mut spans, 20, 60);
    assert_eq!(read_slabs(&spans), [(10, 20), (60, 70)]);
}

#[test]
fn delslab_carve_two_full_slabs_keep_third() {
    let mut spans = build_b2(&[(10, 20), (30, 40), (50, 60)]);
    delslab(&mut spans, 5, 45);
    assert_eq!(read_slabs(&spans), [(50, 60)]);
}

/// CT.1 — inverted from `delslab_y1_clamped_to_maxzdim_minus_1`:
/// `y1 == MAXZDIM` now carves THROUGH the world bottom instead of
/// being clamped to 255 (the old behaviour left `[10, 100)` plus
/// the run's z∈[100,200) tail deleted but kept z=255 uncarvable
/// on full-height carves).
#[test]
fn delslab_y1_reaches_world_bottom() {
    // Partial: the run survives truncated, pure terminator after.
    let mut spans = build_b2(&[(10, 200)]);
    delslab(&mut spans, 100, MAXZDIM);
    assert_eq!(read_slabs(&spans), [(10, 100)]);
    assert_eq!(&spans[2..4], &[MAXZDIM, MAXZDIM], "pure terminator");

    // Full: the only run is consumed → pure terminator alone.
    let mut spans = build_b2(&[(10, 200)]);
    delslab(&mut spans, 10, MAXZDIM);
    assert_eq!(read_slabs(&spans), []);
    assert_eq!(&spans[0..2], &[MAXZDIM, MAXZDIM]);

    // Multi-run: everything below y0 goes, runs above survive.
    let mut spans = build_b2(&[(10, 20), (30, 40), (50, 60)]);
    delslab(&mut spans, 35, MAXZDIM);
    assert_eq!(read_slabs(&spans), [(10, 20), (30, 35)]);

    // Empty column: bottom-reaching carve is a no-op.
    let mut spans = vec![MAXZDIM, MAXZDIM, 0, 0];
    delslab(&mut spans, 0, MAXZDIM);
    assert_eq!(&spans[0..2], &[MAXZDIM, MAXZDIM]);
}

/// CT.1 — insslab re-inserts into an emptied column (in front of
/// the pure terminator), and a full-height insert restores a
/// bottom-reaching run.
#[test]
fn insslab_into_pure_terminator_column() {
    let mut spans = vec![MAXZDIM, MAXZDIM, 0, 0, 0, 0];
    insslab(&mut spans, 40, 60);
    assert_eq!(read_slabs(&spans), [(40, 60)]);
    assert_eq!(&spans[2..4], &[MAXZDIM, MAXZDIM], "terminator kept");

    let mut spans = vec![MAXZDIM, MAXZDIM, 0, 0, 0, 0];
    insslab(&mut spans, 0, MAXZDIM);
    // A run reaching the bottom IS the sentinel pair again.
    assert_eq!(&spans[0..2], &[0, MAXZDIM]);
}

/// CT.1 — expandrle decodes the empty-column sentinel bytes to the
/// pure terminator (no runs, no implicit bedrock).
#[test]
fn expandrle_empty_sentinel_is_pure_terminator() {
    let mut uind = vec![0i32; 8];
    expandrle(&crate::vxl::EMPTY_COLUMN_SLAB, &mut uind);
    assert_eq!(&uind[0..2], &[MAXZDIM, MAXZDIM]);
}

#[test]
fn delslab_carve_top_edge_of_slab() {
    // y1 == top of slab → should leave the slab untouched (the
    // carve range ends right at the surface).
    let mut spans = build_b2(&[(10, 30)]);
    delslab(&mut spans, 5, 10);
    assert_eq!(read_slabs(&spans), [(10, 30)]);
}

#[test]
fn delslab_carve_bot_edge_of_slab() {
    // y0 == bot of slab → no overlap.
    let mut spans = build_b2(&[(10, 30)]);
    delslab(&mut spans, 30, 35);
    assert_eq!(read_slabs(&spans), [(10, 30)]);
}

#[test]
fn delslab_carve_exact_full_slab_keeps_neighbors() {
    let mut spans = build_b2(&[(10, 20), (30, 40), (50, 60)]);
    delslab(&mut spans, 30, 40);
    assert_eq!(read_slabs(&spans), [(10, 20), (50, 60)]);
}

// ---- insslab ----------------------------------------------------

#[test]
fn insslab_noop_y0_ge_y1() {
    let mut spans = build_b2(&[(10, 20)]);
    insslab(&mut spans, 15, 15);
    assert_eq!(read_slabs(&spans), [(10, 20)]);
    insslab(&mut spans, 20, 10);
    assert_eq!(read_slabs(&spans), [(10, 20)]);
}

#[test]
fn insslab_into_pure_air() {
    let mut spans = build_b2(&[]);
    insslab(&mut spans, 10, 30);
    assert_eq!(read_slabs(&spans), [(10, 30)]);
}

#[test]
fn insslab_into_air_gap_above_slab() {
    let mut spans = build_b2(&[(50, 70)]);
    insslab(&mut spans, 10, 30);
    assert_eq!(read_slabs(&spans), [(10, 30), (50, 70)]);
}

#[test]
fn insslab_into_air_gap_between_slabs() {
    let mut spans = build_b2(&[(10, 20), (60, 70)]);
    insslab(&mut spans, 30, 50);
    assert_eq!(read_slabs(&spans), [(10, 20), (30, 50), (60, 70)]);
}

#[test]
fn insslab_into_air_gap_below_all_slabs() {
    let mut spans = build_b2(&[(10, 20)]);
    insslab(&mut spans, 30, 50);
    assert_eq!(read_slabs(&spans), [(10, 20), (30, 50)]);
}

#[test]
fn insslab_extend_top_of_slab() {
    let mut spans = build_b2(&[(50, 70)]);
    insslab(&mut spans, 30, 60);
    assert_eq!(read_slabs(&spans), [(30, 70)]);
}

#[test]
fn insslab_extend_bot_of_slab() {
    let mut spans = build_b2(&[(50, 70)]);
    insslab(&mut spans, 60, 80);
    assert_eq!(read_slabs(&spans), [(50, 80)]);
}

#[test]
fn insslab_merge_into_last_slab_writes_sentinel() {
    // Repro for the multi-call set_spans / terrain bug: inserting
    // [105, 255) into a column that already has runs (100, 105)
    // and (255, MAXZDIM) should produce a single run (100,
    // MAXZDIM), with a clean sentinel at spans[2..]. Pre-fix this
    // left phantom values at spans[2..4] = (255, MAXZDIM) that
    // compilerle then re-emitted as overlapping garbage (column
    // collapsed to just the first voxel at z=100).
    // Built manually because `build_b2` rejects bot == MAXZDIM —
    // expandrle does produce that pattern (the bedrock slab at
    // z=255 lands as the last run with bot=MAXZDIM).
    let mut spans: Vec<i32> = vec![100, 105, 255, MAXZDIM, MAXZDIM, MAXZDIM];
    spans.resize(spans.len() + 32, 0); // slack
    insslab(&mut spans, 105, 255);
    // After: single run from z=100 to the bedrock-equivalent
    // sentinel. read_slabs returns until spans[i+1] < MAXZDIM.
    assert_eq!(spans[0], 100);
    assert!(
        spans[1] >= MAXZDIM,
        "expected merged run to extend to MAXZDIM, got spans[1] = {}",
        spans[1]
    );
    // The phantom (255, MAXZDIM) slot must NOT still be there —
    // sentinel-stamping in the merge branch fix.
    assert!(
        spans[2] >= MAXZDIM,
        "spans[2] should be sentinel, got {} (pre-fix this was 255 from the un-shifted phantom slab)",
        spans[2]
    );
}

#[test]
fn insslab_touch_top_merges() {
    // y1 == top of slab → adjacent insert merges (extends top).
    let mut spans = build_b2(&[(50, 70)]);
    insslab(&mut spans, 30, 50);
    assert_eq!(read_slabs(&spans), [(30, 70)]);
}

#[test]
fn insslab_touch_bot_merges() {
    // y0 == bot of slab → adjacent insert merges (extends bot).
    let mut spans = build_b2(&[(50, 70)]);
    insslab(&mut spans, 70, 80);
    assert_eq!(read_slabs(&spans), [(50, 80)]);
}

#[test]
fn insslab_merge_two_slabs() {
    let mut spans = build_b2(&[(10, 30), (50, 70)]);
    insslab(&mut spans, 20, 60);
    assert_eq!(read_slabs(&spans), [(10, 70)]);
}

#[test]
fn insslab_engulf_inner_slabs() {
    let mut spans = build_b2(&[(10, 20), (30, 40), (50, 60)]);
    insslab(&mut spans, 5, 70);
    assert_eq!(read_slabs(&spans), [(5, 70)]);
}

#[test]
fn insslab_engulf_then_keep_lower() {
    let mut spans = build_b2(&[(10, 20), (30, 40), (60, 80)]);
    insslab(&mut spans, 5, 50);
    assert_eq!(read_slabs(&spans), [(5, 50), (60, 80)]);
}

#[test]
fn insslab_engulf_then_merge_lower() {
    let mut spans = build_b2(&[(10, 20), (30, 40), (60, 80)]);
    insslab(&mut spans, 5, 60);
    assert_eq!(read_slabs(&spans), [(5, 80)]);
}

#[test]
fn insslab_chain_of_touching_inserts() {
    let mut spans = build_b2(&[]);
    insslab(&mut spans, 10, 20);
    insslab(&mut spans, 20, 30);
    insslab(&mut spans, 30, 40);
    assert_eq!(read_slabs(&spans), [(10, 40)]);
}

#[test]
fn insslab_carve_then_insert_round_trip() {
    // Land on slab, carve the middle, fill it back: end result
    // is identical to the original.
    let original = [(10, 50)];
    let mut spans = build_b2(&original);
    delslab(&mut spans, 20, 30);
    assert_eq!(read_slabs(&spans), [(10, 20), (30, 50)]);
    insslab(&mut spans, 20, 30);
    assert_eq!(read_slabs(&spans), original);
}

#[test]
fn insslab_into_sentinel_only_buffer_with_z_advance() {
    // Insert below an existing slab — z advances past slab[0].
    let mut spans = build_b2(&[(10, 20)]);
    insslab(&mut spans, 100, 150);
    assert_eq!(read_slabs(&spans), [(10, 20), (100, 150)]);
}

// ---- expandrle (CD.2.3) ------------------------------------------

/// Strip the `[top, bot, top, bot, ..., MAXZDIM]` decoded shape
/// off a `spans` produced by [`expandrle`]. Last bot is the sentinel
/// (== MAXZDIM); preceding pairs are the solid runs.
fn read_uind(uind: &[i32]) -> Vec<(i32, i32)> {
    let mut out = Vec::new();
    let mut i = 0;
    while uind[i + 1] < MAXZDIM {
        out.push((uind[i], uind[i + 1]));
        i += 2;
    }
    // Last solid run terminated by sentinel.
    out.push((uind[i], uind[i + 1]));
    out
}

#[test]
fn expandrle_single_slab_fully_solid_column() {
    // On-disk encoding for solid [0, MAXZDIM) — the on-disk fixture
    // we see for "ground all the way down" columns.
    // [nextptr=0, z1=0, z1c=MAXZDIM-1, z0=0] + MAXZDIM × 4 colours.
    let z1c = u8::try_from(MAXZDIM - 1).expect("MAXZDIM-1 fits in u8");
    let mut slab = vec![0u8, 0, z1c, 0];
    slab.extend(std::iter::repeat_n(0u8, (MAXZDIM as usize) * 4));
    let mut uind = vec![0i32; 16];
    expandrle(&slab, &mut uind);
    // One solid run from z=0 to MAXZDIM, followed by sentinel.
    assert_eq!(uind[0], 0);
    assert_eq!(uind[1], MAXZDIM);
}

#[test]
fn expandrle_single_slab_partial_floor() {
    // [nextptr=0, z1=64, z1c=66, z0=0] + 3 colours (don't matter).
    // Solid run = [64, MAXZDIM) — the format treats below-floor as
    // implicit solid.
    let slab = [0u8, 64, 66, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0];
    let mut uind = vec![0i32; 16];
    expandrle(&slab, &mut uind);
    assert_eq!(uind[0], 64);
    assert_eq!(uind[1], MAXZDIM);
}

#[test]
fn expandrle_two_slabs_with_cave() {
    // Slab 0: nextptr=2 (advance 8 bytes), z1=10, z1c=12, z0=0.
    // Floor list: 3 colours = 12 bytes; total slab 0 = 4 + 12 - 4 = 12?
    // Actually slab 0 size = nextptr * 4 = 8 bytes. So with floor
    // list shorter than (z1c - z1 + 1) = 3 colours = 12 bytes, size
    // would be 16. To fit nextptr=2 (= 8 bytes), z1c-z1+1 must be 1
    // colour = 4 bytes (8 = 4 header + 4 colour).
    //
    // Layout: [2, 10, 10, 0, c0, c0, c0, c0, 0, 50, 52, 30, ...].
    // Slab 0: 1-voxel floor, then implicit solid [11, 30) (between
    // slab 0 floor end and slab 1 ceiling top).
    // Slab 1: ceiling [30, 50), floor [50, 53), implicit below.
    //
    // expandrle output:
    //   uind[0] = v[1]_s0 = 10
    //   advance to slab 1; v[3]=30 < v[1]=50 → write
    //   uind[1] = 30, uind[2] = 50, i = 4
    //   slab 1 nextptr=0 → exit loop
    //   uind[3] = MAXZDIM
    let slab = [
        2u8, 10, 10, 0, // slab 0 header
        0xaa, 0, 0, 0, // slab 0 1-voxel floor colour
        0, 50, 52, 30, // slab 1 (last) header
        0xbb, 0, 0, 0, // slab 1 floor 0
        0xcc, 0, 0, 0, // slab 1 floor 1
        0xdd, 0, 0, 0, // slab 1 floor 2
    ];
    let mut uind = vec![0i32; 16];
    expandrle(&slab, &mut uind);
    assert_eq!(uind[0], 10);
    assert_eq!(uind[1], 30);
    assert_eq!(uind[2], 50);
    assert_eq!(uind[3], MAXZDIM);
}

#[test]
fn expandrle_skips_degenerate_slab_with_no_ceiling_gap() {
    // Slab 1 has v[3] >= v[1]: ceiling collapses with floor → no
    // air gap above. We skip emitting a new
    // solid run for this slab, merging it with the previous run.
    //
    // Layout:
    //   slab 0: nextptr=2, z1=10, z1c=10, z0=0, 1 floor colour
    //   slab 1: nextptr=0, z1=20, z1c=22, z0=20 (z0 == z1 → skip)
    let slab = [
        2u8, 10, 10, 0, // slab 0 header
        0xaa, 0, 0, 0, // 1 floor colour
        0, 20, 22, 20, // slab 1 (degenerate: z0=z1=20)
        0xbb, 0, 0, 0, 0xcc, 0, 0, 0, 0xdd, 0, 0, 0, // floor colours
    ];
    let mut uind = vec![0i32; 16];
    expandrle(&slab, &mut uind);
    // Only one solid run (slab 0's), since slab 1 was skipped.
    assert_eq!(uind[0], 10);
    assert_eq!(uind[1], MAXZDIM);
}

#[test]
fn expandrle_round_trips_through_b2_helpers() {
    // Decode a 2-slab column, then verify delslab can carve a
    // hole into the air gap (the `read_uind` shape matches the spans
    // shape that delslab/insslab consume).
    let slab = [
        2u8, 10, 10, 0, 0xaa, 0, 0, 0, 0, 50, 52, 30, 0xbb, 0, 0, 0, 0xcc, 0, 0, 0, 0xdd, 0, 0, 0,
    ];
    let mut uind = vec![0i32; 16];
    expandrle(&slab, &mut uind);
    let runs = read_uind(&uind[..4]);
    assert_eq!(runs, [(10, 30), (50, MAXZDIM)]);
}

// ---- build_color_table + compilerle (CD.2.4) ----------------------

/// Build a sentinel-terminated all-air spans buffer for a neighbor.
/// Sized with slack so compilerle's index walks don't run off
/// the end (worst case = n0's voxel count + 1).
fn all_air_neighbor() -> Vec<i32> {
    // Just the sentinel pair + slack.
    let mut buf = vec![MAXZDIM, MAXZDIM];
    buf.resize(buf.len() + MAXZDIM as usize, MAXZDIM);
    buf
}

/// Build a sentinel-terminated spans from a list of solid runs.
/// Compatible with [`compilerle`]'s input shape — the trailing
/// sentinel must come last with bot == MAXZDIM.
fn b2_from_runs(runs: &[(i32, i32)]) -> Vec<i32> {
    let mut buf = Vec::new();
    for &(top, bot) in runs {
        buf.push(top);
        buf.push(bot);
    }
    buf.push(MAXZDIM);
    buf.push(MAXZDIM);
    buf.resize(buf.len() + MAXZDIM as usize, MAXZDIM);
    buf
}

#[test]
fn build_color_table_single_slab_one_floor_voxel() {
    // [nextptr=0, z1=10, z1c=10, z0=0] + 1 colour.
    let slab = [0u8, 10, 10, 0, 0xa1, 0xa2, 0xa3, 0xa4];
    let table = build_color_table(&slab);
    assert_eq!(table.len(), 2);
    assert_eq!(table[0].z_start, 10);
    assert_eq!(table[0].z_end, 11);
    assert_eq!(table[0].colors, &[0xa1, 0xa2, 0xa3, 0xa4]);
    // Sentinel.
    assert_eq!(table[1].z_start, MAXZDIM);
    assert_eq!(table[1].z_end, MAXZDIM);
}

#[test]
fn build_color_table_two_slabs_with_ceiling() {
    // Slab 0: nextptr=4 (16 bytes total) — 4 hdr + 1 floor + 8 ceiling-of-slab1
    //   Layout: [4, 10, 10, 0, F0,F0,F0,F0, C0,C0,C0,C0, C1,C1,C1,C1]
    // Slab 1: [0, 50, 52, 30, ...]
    //   Slab 1's ceiling list = 2 voxels at z=28..30 (stored in slab 0's tail).
    let slab = [
        4u8, 10, 10, 0, // slab 0 header
        0xf0, 0xf0, 0xf0, 0xf0, // 1 floor color
        0xc0, 0xc0, 0xc0, 0xc0, // ceiling color for z=28
        0xc1, 0xc1, 0xc1, 0xc1, // ceiling color for z=29
        0u8, 50, 52, 30, // slab 1 header
        0xfa, 0xfa, 0xfa, 0xfa, // floor z=50
        0xfb, 0xfb, 0xfb, 0xfb, // floor z=51
        0xfc, 0xfc, 0xfc, 0xfc, // floor z=52
    ];
    let table = build_color_table(&slab);
    assert_eq!(table.len(), 4);
    // Slab 0 floor.
    assert_eq!(table[0].z_start, 10);
    assert_eq!(table[0].z_end, 11);
    assert_eq!(table[0].colors.len(), 4);
    // Slab 1 ceiling — 2 voxels at z=28..30.
    assert_eq!(table[1].z_start, 28);
    assert_eq!(table[1].z_end, 30);
    assert_eq!(
        table[1].colors,
        &[0xc0, 0xc0, 0xc0, 0xc0, 0xc1, 0xc1, 0xc1, 0xc1]
    );
    // Slab 1 floor.
    assert_eq!(table[2].z_start, 50);
    assert_eq!(table[2].z_end, 53);
    assert_eq!(table[2].colors.len(), 12);
    // Sentinel.
    assert_eq!(table[3].z_start, MAXZDIM);
}

#[test]
fn compilerle_round_trip_single_slab_solid_to_maxzdim() {
    // Original column: solid from z=10 to MAXZDIM, full floor
    // color list. compilerle with all-air neighbors should
    // re-encode bit-equivalently in spans shape.
    let mut slab = vec![0u8, 10, (MAXZDIM - 1) as u8, 0];
    for z in 10..MAXZDIM {
        // Distinct color per z so we can verify exact output bytes.
        slab.extend_from_slice(&[z as u8, (z + 1) as u8, (z + 2) as u8, 0]);
    }

    // Decode to spans.
    let mut spans = vec![0i32; (MAXZDIM as usize) + 4];
    expandrle(&slab, &mut spans);
    assert_eq!(spans[0], 10);
    assert_eq!(spans[1], MAXZDIM);

    // Re-encode with all-air neighbors → no buried-voxel skip.
    let n_air = all_air_neighbor();
    let mut cbuf = vec![0u8; 1028];
    let mut colfunc_called = 0;
    let mut colfunc = |_x: i32, _y: i32, _z: i32| -> i32 {
        colfunc_called += 1;
        0
    };
    let written = compilerle(&spans, [&n_air; 4], &mut cbuf, &slab, [0, 0], &mut colfunc);
    assert_eq!(
        colfunc_called, 0,
        "all colors should come from the original column"
    );

    // Output should match the input slab byte-for-byte (it's
    // already the minimal full-floor encoding).
    assert_eq!(written, slab.len());
    assert_eq!(&cbuf[..written], &slab[..]);

    // And expandrle on the output reproduces the same spans.
    let mut b2_round = vec![0i32; (MAXZDIM as usize) + 4];
    expandrle(&cbuf[..written], &mut b2_round);
    assert_eq!(b2_round[0], 10);
    assert_eq!(b2_round[1], MAXZDIM);
}

#[test]
fn compilerle_round_trip_two_solid_runs_with_cave() {
    // spans = [10, 30, 50, MAXZDIM] — one cave between two solid runs.
    // Build a synthetic original column that has full floor color
    // lists for both slabs; ceiling list for slab 1 is non-empty.
    // For simplicity construct via compilerle from an all-air-
    // neighbor first encode of the desired spans, then round-trip.

    // Step 1: build a SEED column. We'll compilerle from a
    // hand-rolled "all is colfunc" variant — colfunc returns z as
    // its color, deterministic.
    let dummy = vec![0u8, 0, (MAXZDIM - 1) as u8, 0];
    let mut dummy_full = dummy;
    dummy_full.extend(std::iter::repeat_n(0u8, (MAXZDIM as usize) * 4));

    let n_air = all_air_neighbor();
    let spans = b2_from_runs(&[(10, 30), (50, MAXZDIM)]);
    let mut seed = vec![0u8; 1028];
    let mut colfunc = |_x: i32, _y: i32, z: i32| -> i32 { z };
    let seed_len = compilerle(
        &spans,
        [&n_air; 4],
        &mut seed,
        &dummy_full,
        [0, 0],
        &mut colfunc,
    );
    seed.truncate(seed_len);

    // Step 2: decode the seed back to spans.
    let mut b2_round = vec![0i32; (MAXZDIM as usize) + 4];
    expandrle(&seed, &mut b2_round);
    // Two solid runs followed by sentinel.
    assert_eq!(b2_round[0], 10);
    assert_eq!(b2_round[1], 30);
    assert_eq!(b2_round[2], 50);
    assert_eq!(b2_round[3], MAXZDIM);

    // Step 3: compilerle again using the seed as the original
    // column — should produce byte-identical output (idempotent
    // round trip).
    let mut cbuf = vec![0u8; 1028];
    let mut never_called = 0;
    let mut colfunc2 = |_x: i32, _y: i32, _z: i32| -> i32 {
        never_called += 1;
        0
    };
    let written = compilerle(&spans, [&n_air; 4], &mut cbuf, &seed, [0, 0], &mut colfunc2);
    assert_eq!(never_called, 0, "second pass needs no colfunc");
    assert_eq!(written, seed_len);
    assert_eq!(&cbuf[..written], &seed[..]);
}

#[test]
fn compilerle_buried_voxel_optimization_with_all_solid_neighbors() {
    // All 4 neighbors solid means every voxel below the top one is
    // buried — the first buried voxel closes the floor list right
    // after writing the first exposed voxel.

    // Self column: solid [10, MAXZDIM). The spans convention has
    // the last real solid run extending to MAXZDIM (solid below is
    // implicit), so we never transition into the sentinel slab.
    let spans = b2_from_runs(&[(10, MAXZDIM)]);
    let n_solid = b2_from_runs(&[(0, MAXZDIM)]);
    // Original column over-encoded with a full floor color list so
    // colfunc is never needed (verifies the original column lookup for buried
    // voxels we'd otherwise skip).
    let mut slab = vec![0u8, 10, (MAXZDIM - 1) as u8, 0];
    for z in 10..MAXZDIM {
        slab.extend_from_slice(&[z as u8, 0, 0, 0]);
    }
    let mut cbuf = vec![0u8; 1028];
    let mut colfunc_called = 0;
    let mut colfunc = |_x: i32, _y: i32, _z: i32| -> i32 {
        colfunc_called += 1;
        0
    };
    let written = compilerle(
        &spans,
        [&n_solid; 4],
        &mut cbuf,
        &slab,
        [0, 0],
        &mut colfunc,
    );
    assert_eq!(
        colfunc_called, 0,
        "the original column should cover every voxel"
    );
    // Compressed output: only the top voxel exposed (z=10) →
    // 4-byte header + 1 color = 8 bytes.
    assert_eq!(written, 8);
    assert_eq!(cbuf[0], 0); // terminator nextptr
    assert_eq!(cbuf[1], 10); // z1
    assert_eq!(cbuf[2], 10); // z1c (only one exposed voxel)
    assert_eq!(cbuf[3], 0); // z0 dummy
    // expandrle on output reproduces the spans shape (still solid
    // from z=10 onward, despite the compressed encoding).
    let mut b2_round = vec![0i32; (MAXZDIM as usize) + 4];
    expandrle(&cbuf[..written], &mut b2_round);
    assert_eq!(b2_round[0], 10);
    assert_eq!(b2_round[1], MAXZDIM);
}

// ---- ScumCtx (CD.2.5) ---------------------------------------------

/// Build a 1×1 Vxl with a single fully-solid column. Minimal slab
/// encoding: 1 floor color = 8 bytes total.
fn build_1x1_min_solid_vxl() -> Vxl {
    let column = vec![0u8, 0, 0, 0, 0xff, 0x80, 0x40, 0x20];
    let column_offset = vec![0u32, column.len() as u32].into_boxed_slice();
    Vxl {
        vsid: 1,
        ipo: [0.0; 3],
        ist: [1.0, 0.0, 0.0],
        ihe: [0.0, 0.0, 1.0],
        ifo: [0.0, 1.0, 0.0],
        data: column.into_boxed_slice(),
        column_offset,
        mip_base_offsets: Box::new([0, 2]),
        vbit: Box::new([]),
        vbiti: 0,
    }
}

#[test]
fn scum2_no_edit_round_trip_1x1_minimal_column() {
    // Open a batch on a minimal-encoded 1×1 column, run scum2 +
    // finish without mutating, verify the column's spans shape is
    // preserved.
    let mut vxl = build_1x1_min_solid_vxl();
    vxl.reserve_edit_capacity(4096);

    let mut ctx = ScumCtx::new(&mut vxl);
    let _b2 = ctx.scum2(0, 0).expect("column 0,0 in bounds");
    ctx.finish();

    let column = vxl.column_data(0);
    let mut b2_after = vec![0i32; SPAN_STRIDE];
    expandrle(column, &mut b2_after);
    assert_eq!(b2_after[0], 0);
    assert_eq!(b2_after[1], MAXZDIM);
}

#[test]
fn scum2_carve_edit_1x1_creates_air_gap() {
    // Carve a hole in a fully-solid column; verify the post-edit
    // spans reflects the carve.
    let mut vxl = build_1x1_min_solid_vxl();
    vxl.reserve_edit_capacity(4096);

    let mut ctx = ScumCtx::new(&mut vxl);
    ctx.set_colfunc(|_x, _y, _z| VoxColor(0x80_60_40_20));
    {
        let spans = ctx.scum2(0, 0).expect("column 0,0 in bounds");
        // Carve [50, 100) to air.
        delslab(spans, 50, 100);
    }
    ctx.finish();

    let column = vxl.column_data(0);
    let mut b2_after = vec![0i32; SPAN_STRIDE];
    expandrle(column, &mut b2_after);
    // Two solid runs now: [0, 50) and [100, MAXZDIM).
    assert_eq!(b2_after[0], 0);
    assert_eq!(b2_after[1], 50);
    assert_eq!(b2_after[2], 100);
    assert_eq!(b2_after[3], MAXZDIM);
}

/// Build a 4×4 Vxl with all 16 columns sharing the same minimal
/// fully-solid encoding. Useful for testing batch edits.
fn build_4x4_min_solid_vxl() -> Vxl {
    const COL: [u8; 8] = [0, 0, 0, 0, 0xff, 0x80, 0x40, 0x20];
    let mut data = Vec::with_capacity(16 * 8);
    let mut offsets = Vec::with_capacity(17);
    for i in 0..16 {
        offsets.push((i * 8) as u32);
        data.extend_from_slice(&COL);
    }
    offsets.push((16 * 8) as u32);
    Vxl {
        vsid: 4,
        ipo: [0.0; 3],
        ist: [1.0, 0.0, 0.0],
        ihe: [0.0, 0.0, 1.0],
        ifo: [0.0, 1.0, 0.0],
        data: data.into_boxed_slice(),
        column_offset: offsets.into_boxed_slice(),
        mip_base_offsets: Box::new([0, 17]),
        vbit: Box::new([]),
        vbiti: 0,
    }
}

#[test]
fn scum2_batch_edits_multiple_columns_same_row() {
    // Edit columns (1, 2) and (2, 2) — same y row. Both should
    // get the same carve.
    let mut vxl = build_4x4_min_solid_vxl();
    vxl.reserve_edit_capacity(8192);

    let mut ctx = ScumCtx::new(&mut vxl);
    ctx.set_colfunc(|_x, _y, _z| VoxColor(0));
    {
        let spans = ctx.scum2(1, 2).unwrap();
        delslab(spans, 50, 100);
    }
    {
        let spans = ctx.scum2(2, 2).unwrap();
        delslab(spans, 50, 100);
    }
    ctx.finish();

    for x in [1, 2] {
        let idx = 2 * 4 + x;
        let mut b2_after = vec![0i32; SPAN_STRIDE];
        expandrle(vxl.column_data(idx), &mut b2_after);
        assert_eq!(b2_after[0], 0);
        assert_eq!(b2_after[1], 50);
        assert_eq!(b2_after[2], 100);
        assert_eq!(b2_after[3], MAXZDIM);
    }
    // Untouched columns retain their original spans.
    for x in [0, 3] {
        let idx = 2 * 4 + x;
        let mut b2_after = vec![0i32; SPAN_STRIDE];
        expandrle(vxl.column_data(idx), &mut b2_after);
        assert_eq!(b2_after[0], 0);
        assert_eq!(b2_after[1], MAXZDIM);
    }
}

#[test]
fn scum2_batch_edits_across_rows() {
    // Edit column (1, 1) then column (1, 2) — y advances, prior
    // row gets flushed automatically.
    let mut vxl = build_4x4_min_solid_vxl();
    vxl.reserve_edit_capacity(8192);

    let mut ctx = ScumCtx::new(&mut vxl);
    ctx.set_colfunc(|_x, _y, _z| VoxColor(0));
    {
        let spans = ctx.scum2(1, 1).unwrap();
        delslab(spans, 60, 80);
    }
    {
        let spans = ctx.scum2(1, 2).unwrap();
        delslab(spans, 60, 80);
    }
    ctx.finish();

    for y in [1, 2] {
        let idx = y * 4 + 1;
        let mut b2_after = vec![0i32; SPAN_STRIDE];
        expandrle(vxl.column_data(idx), &mut b2_after);
        assert_eq!(b2_after[0], 0);
        assert_eq!(b2_after[1], 60);
        assert_eq!(b2_after[2], 80);
        assert_eq!(b2_after[3], MAXZDIM);
    }
}

#[test]
fn scum2_finish_without_any_edit_is_noop() {
    // Begin then immediately finish without any scum2 call.
    let mut vxl = build_1x1_min_solid_vxl();
    vxl.reserve_edit_capacity(4096);
    let original = vxl.column_data(0).to_vec();
    let ctx = ScumCtx::new(&mut vxl);
    ctx.finish();
    assert_eq!(vxl.column_data(0), &original[..]);
}

#[test]
fn scum2_returns_none_for_out_of_bounds() {
    let mut vxl = build_1x1_min_solid_vxl();
    vxl.reserve_edit_capacity(4096);
    let mut ctx = ScumCtx::new(&mut vxl);
    assert!(ctx.scum2(-1, 0).is_none());
    assert!(ctx.scum2(0, -1).is_none());
    assert!(ctx.scum2(1, 0).is_none());
    assert!(ctx.scum2(0, 1).is_none());
    ctx.finish();
}

// ---- set_spans (CD.3) --------------------------------------------

#[test]
fn set_spans_empty_is_noop() {
    let mut vxl = build_1x1_min_solid_vxl();
    let original = vxl.column_data(0).to_vec();
    set_spans(&mut vxl, &[], None);
    // Nothing should have changed — and we never reserved edit
    // capacity, so this also tests that empty input is fully
    // short-circuited (no ScumCtx::new + assert).
    assert_eq!(vxl.column_data(0), &original[..]);
}

#[test]
fn set_spans_single_carve_creates_air_gap() {
    let mut vxl = build_1x1_min_solid_vxl();
    vxl.reserve_edit_capacity(4096);
    set_spans(
        &mut vxl,
        &[Vspan {
            x: 0,
            y: 0,
            z0: 50,
            z1: 99,
        }],
        None,
    );
    let mut spans = vec![0i32; SPAN_STRIDE];
    expandrle(vxl.column_data(0), &mut spans);
    // Half-open exclusive end is z1+1 = 100.
    assert_eq!(spans[0], 0);
    assert_eq!(spans[1], 50);
    assert_eq!(spans[2], 100);
    assert_eq!(spans[3], MAXZDIM);
}

#[test]
fn set_spans_multi_span_same_column_accumulates() {
    // Two non-overlapping carves on the same column. The
    // setspans correctness relies on the with_column dedup —
    // re-calling scum2 between spans would wipe the first carve.
    let mut vxl = build_1x1_min_solid_vxl();
    vxl.reserve_edit_capacity(4096);
    set_spans(
        &mut vxl,
        &[
            Vspan {
                x: 0,
                y: 0,
                z0: 30,
                z1: 49,
            },
            Vspan {
                x: 0,
                y: 0,
                z0: 100,
                z1: 119,
            },
        ],
        None,
    );
    let mut spans = vec![0i32; SPAN_STRIDE];
    expandrle(vxl.column_data(0), &mut spans);
    // Three solid runs: [0, 30), [50, 100), [120, MAXZDIM).
    assert_eq!(spans[0], 0);
    assert_eq!(spans[1], 30);
    assert_eq!(spans[2], 50);
    assert_eq!(spans[3], 100);
    assert_eq!(spans[4], 120);
    assert_eq!(spans[5], MAXZDIM);
}

#[test]
fn set_spans_insert_color_fills_air() {
    // Start with a column that's already partly carved, fill the
    // air gap back in with a known color.
    let mut vxl = build_1x1_min_solid_vxl();
    vxl.reserve_edit_capacity(4096);
    // First carve [50, 100) to create air.
    set_spans(
        &mut vxl,
        &[Vspan {
            x: 0,
            y: 0,
            z0: 50,
            z1: 99,
        }],
        None,
    );
    // Now fill [60, 80) back to solid with a known color.
    const FILL: VoxColor = VoxColor(0x80_aa_bb_cc);
    set_spans(
        &mut vxl,
        &[Vspan {
            x: 0,
            y: 0,
            z0: 60,
            z1: 79,
        }],
        Some(FILL),
    );
    let mut spans = vec![0i32; SPAN_STRIDE];
    expandrle(vxl.column_data(0), &mut spans);
    // Three solid runs: [0, 50), [60, 80), [100, MAXZDIM).
    assert_eq!(spans[0], 0);
    assert_eq!(spans[1], 50);
    assert_eq!(spans[2], 60);
    assert_eq!(spans[3], 80);
    assert_eq!(spans[4], 100);
    assert_eq!(spans[5], MAXZDIM);
}

#[test]
fn set_spans_skips_out_of_bounds_silently() {
    let mut vxl = build_1x1_min_solid_vxl();
    vxl.reserve_edit_capacity(4096);
    set_spans(
        &mut vxl,
        &[Vspan {
            x: 7,
            y: 9,
            z0: 50,
            z1: 99,
        }],
        None,
    );
    // Column (0,0) untouched — out-of-bounds span had no effect.
    let mut spans = vec![0i32; SPAN_STRIDE];
    expandrle(vxl.column_data(0), &mut spans);
    assert_eq!(spans[0], 0);
    assert_eq!(spans[1], MAXZDIM);
}

#[test]
fn set_spans_with_colfunc_z_dependent_colour() {
    // Insert solid with a colour that depends on z. To make every
    // voxel in [60, 80) exposed (and thus needing a colfunc call
    // each), use a 4x4 world with neighbors carved to air at the
    // same z range. Center column (1, 1) is then surrounded by
    // air on all 4 sides at [60, 80), giving compilerle a full
    // floor list to fill via the closure.
    let mut vxl = build_4x4_min_solid_vxl();
    vxl.reserve_edit_capacity(8192);
    // Step 1: carve [50, 100) on every column so the insert sits
    // in air on every side.
    let carve_spans: Vec<Vspan> = (0..4)
        .flat_map(|y| {
            (0..4).map(move |x| Vspan {
                x,
                y,
                z0: 50,
                z1: 99,
            })
        })
        .collect();
    set_spans(&mut vxl, &carve_spans, None);
    // Step 2: insert [60, 80) on the center column with a
    // z-dependent colour.
    set_spans_with_colfunc(
        &mut vxl,
        &[Vspan {
            x: 1,
            y: 1,
            z0: 60,
            z1: 79,
        }],
        SpanOp::Insert,
        |_x, _y, z| VoxColor(0x80ff_ff00 | z as u32),
    );
    // Walk column (1,1) and find the slab with z1=60; verify each
    // floor colour matches the closure's output.
    let idx = 4 + 1; // y=1, x=1 in a 4-wide world
    let column = vxl.column_data(idx);
    let mut v = 0usize;
    let mut found = false;
    loop {
        let nextptr = column[v];
        let z1 = column[v + 1];
        if z1 == 60 {
            let z1c = column[v + 2];
            assert_eq!(z1c, 79, "z1c");
            let n_voxels = usize::from(z1c) - usize::from(z1) + 1;
            for i in 0..n_voxels {
                let off = v + 4 + i * 4;
                let c = u32::from_le_bytes([
                    column[off],
                    column[off + 1],
                    column[off + 2],
                    column[off + 3],
                ]);
                let z = u32::from(z1) + (i as u32);
                assert_eq!(
                    c,
                    0x80ff_ff00 | z,
                    "z={z}: expected colour {:#010x}, got {:#010x}",
                    0x80ff_ff00 | z,
                    c
                );
            }
            found = true;
            break;
        }
        if nextptr == 0 {
            break;
        }
        v += usize::from(nextptr) * 4;
    }
    assert!(found, "did not find a slab with z1=60");
}

// ---- set_cube / set_rect / set_sphere (CD.4) ---------------------

#[test]
fn set_cube_carves_single_voxel() {
    let mut vxl = build_4x4_min_solid_vxl();
    vxl.reserve_edit_capacity(4096);
    set_cube(&mut vxl, 1, 1, 100, None);
    let mut spans = vec![0i32; SPAN_STRIDE];
    expandrle(vxl.column_data(4 + 1), &mut spans);
    // Solid runs: [0, 100), [101, MAXZDIM).
    assert_eq!(spans[0], 0);
    assert_eq!(spans[1], 100);
    assert_eq!(spans[2], 101);
    assert_eq!(spans[3], MAXZDIM);
}

#[test]
fn set_cube_skips_oob() {
    let mut vxl = build_4x4_min_solid_vxl();
    vxl.reserve_edit_capacity(4096);
    // Negative x, oversized y, z >= MAXZDIM, all silently no-op.
    set_cube(&mut vxl, -1, 1, 100, None);
    set_cube(&mut vxl, 5, 1, 100, None);
    set_cube(&mut vxl, 1, 1, 256, None);
    // Column (1, 1) untouched.
    let mut spans = vec![0i32; SPAN_STRIDE];
    expandrle(vxl.column_data(4 + 1), &mut spans);
    assert_eq!(spans[0], 0);
    assert_eq!(spans[1], MAXZDIM);
}

#[test]
fn set_rect_carves_aabb() {
    let mut vxl = build_4x4_min_solid_vxl();
    vxl.reserve_edit_capacity(8192);
    // Carve a 2x2x50 box at (1..=2, 1..=2, 50..=99).
    set_rect(&mut vxl, [1, 1, 50], [2, 2, 99], None);
    for y in 1..=2 {
        for x in 1..=2 {
            let idx = (y * 4 + x) as usize;
            let mut spans = vec![0i32; SPAN_STRIDE];
            expandrle(vxl.column_data(idx), &mut spans);
            assert_eq!(spans[0], 0, "col ({x},{y})");
            assert_eq!(spans[1], 50, "col ({x},{y})");
            assert_eq!(spans[2], 100, "col ({x},{y})");
            assert_eq!(spans[3], MAXZDIM, "col ({x},{y})");
        }
    }
    // Untouched corners still solid through the full column.
    for &(x, y) in &[(0, 0), (3, 3)] {
        let idx = (y * 4 + x) as usize;
        let mut spans = vec![0i32; SPAN_STRIDE];
        expandrle(vxl.column_data(idx), &mut spans);
        assert_eq!(spans[0], 0);
        assert_eq!(spans[1], MAXZDIM);
    }
}

/// CT.1 — inverted from `set_rect_clamps_to_world`: the XY clamp
/// is unchanged, but a carve past the world bottom now empties the
/// columns (empty sentinel) instead of leaving the historically
/// uncarvable z=255 voxel.
#[test]
fn set_rect_carves_through_world_bottom() {
    let mut vxl = build_4x4_min_solid_vxl();
    vxl.reserve_edit_capacity(8192);
    // Box extends well past world bounds — clamps to [0, 3] in
    // each axis; z carves the full [0, 256).
    set_rect(&mut vxl, [-10, -10, -10], [100, 100, 1000], None);
    for idx in 0..16 {
        assert!(vxl.column_is_empty(idx), "col {idx}");
        let mut spans = vec![0i32; SPAN_STRIDE];
        expandrle(vxl.column_data(idx), &mut spans);
        assert_eq!(&spans[0..2], &[MAXZDIM, MAXZDIM], "col {idx}");
    }
}

#[test]
fn set_sphere_carves_centred_sphere() {
    // 4x4 world; sphere radius 1 carves a "+" pattern at z=128
    // (center voxel + 4 axis-adjacent + 2 z-axis voxels).
    let mut vxl = build_4x4_min_solid_vxl();
    vxl.reserve_edit_capacity(8192);
    set_sphere(&mut vxl, [1, 1, 128], 1, None);
    // Voxels carved at: (1,1,127), (1,1,128), (1,1,129) [z axis],
    // (0,1,128), (2,1,128) [x axis], (1,0,128), (1,2,128) [y axis].
    // Center column (1,1) has z range [127, 130) carved.
    let mut spans = vec![0i32; SPAN_STRIDE];
    expandrle(vxl.column_data(4 + 1), &mut spans);
    assert_eq!(spans[0], 0);
    assert_eq!(spans[1], 127);
    assert_eq!(spans[2], 130);
    assert_eq!(spans[3], MAXZDIM);
    // Adjacent column (0, 1) has only z=128 carved.
    let mut spans = vec![0i32; SPAN_STRIDE];
    expandrle(vxl.column_data(4), &mut spans);
    assert_eq!(spans[0], 0);
    assert_eq!(spans[1], 128);
    assert_eq!(spans[2], 129);
    assert_eq!(spans[3], MAXZDIM);
}

#[test]
fn set_sphere_radius_zero_is_single_voxel() {
    let mut vxl = build_4x4_min_solid_vxl();
    vxl.reserve_edit_capacity(4096);
    set_sphere(&mut vxl, [1, 1, 100], 0, None);
    // Same as set_cube — only (1, 1, 100) carved.
    let mut spans = vec![0i32; SPAN_STRIDE];
    expandrle(vxl.column_data(4 + 1), &mut spans);
    assert_eq!(spans[0], 0);
    assert_eq!(spans[1], 100);
    assert_eq!(spans[2], 101);
    assert_eq!(spans[3], MAXZDIM);
}

#[test]
fn set_sphere_with_colfunc_position_dependent_color() {
    // Carve a cave first (so the inserted sphere has air on every
    // side, exposing its surface voxels), then insert a sphere
    // with a colfunc that returns z in the low byte. Verify
    // (a) spans reflects the sphere shape and (b) the top exposed
    // voxel's colour is the colfunc output.
    //
    // Note: the encoder stores colours only for EXPOSED
    // voxels (top of run + skip-forward landings); buried voxels
    // in the middle of a slab don't get colfunc-derived colours
    // recorded. So we can only verify colours for voxels at the
    // run boundary or near them.
    let mut vxl = build_4x4_min_solid_vxl();
    vxl.reserve_edit_capacity(8192);
    // Carve [50, 200) on every column.
    set_rect(&mut vxl, [0, 0, 50], [3, 3, 199], None);
    // Insert a sphere of radius 2 at (1, 1, 128). Center column
    // gets z=126..130 inclusive (5 voxels) inserted.
    set_sphere_with_colfunc(&mut vxl, [1, 1, 128], 2, SpanOp::Insert, |_, _, z| {
        VoxColor(0x80ff_ff00 | z as u32)
    });
    // (a) spans has the expected three solid runs.
    let mut spans = vec![0i32; SPAN_STRIDE];
    expandrle(vxl.column_data(4 + 1), &mut spans);
    assert_eq!(spans[0], 0, "spans first run top");
    assert_eq!(spans[1], 50, "spans first run bot");
    assert_eq!(spans[2], 126, "spans sphere run top");
    assert_eq!(spans[3], 131, "spans sphere run bot");
    assert_eq!(spans[4], 200, "spans third run top");
    assert_eq!(spans[5], MAXZDIM, "spans third run bot");

    // (b) top of the sphere (z=126) is exposed (air above from
    // the carve). Its colour is the FIRST byte of the slab's
    // floor list.
    let column = vxl.column_data(4 + 1).to_vec();
    let mut v = 0usize;
    let mut top_color = None;
    loop {
        let nextptr = column[v];
        let z1 = column[v + 1];
        if z1 == 126 {
            let off = v + 4;
            top_color = Some(u32::from_le_bytes([
                column[off],
                column[off + 1],
                column[off + 2],
                column[off + 3],
            ]));
            break;
        }
        if nextptr == 0 {
            break;
        }
        v += usize::from(nextptr) * 4;
    }
    assert_eq!(
        top_color,
        Some(0x80ff_ff7e),
        "exposed voxel at z=126 should have colfunc-derived colour"
    );
}

#[test]
fn set_spans_4x4_batch_carves_each_listed_column() {
    // Sorted (y, x) ascending; each column gets the same carve.
    let mut vxl = build_4x4_min_solid_vxl();
    vxl.reserve_edit_capacity(8192);
    let spans: Vec<Vspan> = (0..4)
        .flat_map(|y| {
            (0..4).map(move |x| Vspan {
                x,
                y,
                z0: 50,
                z1: 99,
            })
        })
        .collect();
    set_spans(&mut vxl, &spans, None);
    // Every column should have the [50, 100) carve.
    for idx in 0..16 {
        let mut spans = vec![0i32; SPAN_STRIDE];
        expandrle(vxl.column_data(idx), &mut spans);
        assert_eq!(spans[0], 0, "col {idx}");
        assert_eq!(spans[1], 50, "col {idx}");
        assert_eq!(spans[2], 100, "col {idx}");
        assert_eq!(spans[3], MAXZDIM, "col {idx}");
    }
}

#[test]
fn set_sphere_handles_extreme_radii_and_centres() {
    let colour = VoxColor(0x8012_3456);
    for (centre, radius) in [
        ([0, 0, 0], 50_000),
        ([1, 1, 1], u32::MAX),
        ([i32::MAX, 0, 0], i32::MAX as u32),
    ] {
        let mut vxl = Vxl::empty(4);
        set_sphere(&mut vxl, centre, radius, Some(colour));
        assert_eq!(
            vxl.voxel_color(1, 0, 0),
            Some(colour),
            "{centre:?} {radius}"
        );
    }
    // Covers the whole map from as far away as possible.
    let mut vxl = Vxl::empty(4);
    set_sphere(&mut vxl, [i32::MIN, 0, 0], u32::MAX, Some(colour));
    assert!((0..4).all(|i| vxl.voxel_color(i, i, 0) == Some(colour)));
    // The surface passes between x = 1 and x = 2.
    let mut vxl = Vxl::empty(4);
    set_sphere(&mut vxl, [i32::MIN, 0, 0], (1 << 31) + 1, Some(colour));
    assert_eq!(vxl.voxel_color(1, 0, 0), Some(colour));
    assert!(!vxl.column_is_empty(0) && vxl.column_is_empty(2));
    // Far outside the world.
    let mut vxl = Vxl::empty(4);
    set_sphere(&mut vxl, [i32::MIN, i32::MAX, 0], 9, Some(colour));
    assert!((0..16).all(|i| vxl.column_is_empty(i)));
}
