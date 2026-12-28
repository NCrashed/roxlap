use std::io::Read;

use flate2::read::GzDecoder;

use super::*;

/// Gzipped `oracle.vxl` produced by voxlaptest's oracle binary
/// (run with `ROXLAP_SAVE_VXL=oracle.vxl`). At VSID = 2048 the raw
/// file is ~37 MB but compresses to ~200 KB thanks to the largely
/// uniform solid block surrounding the 448³ playable carve.
const ORACLE_VXL_GZ: &[u8] = include_bytes!("../../../../assets/oracle.vxl.gz");

fn decode_oracle() -> Vec<u8> {
    let mut decoder = GzDecoder::new(ORACLE_VXL_GZ);
    let mut out = Vec::with_capacity(40 * 1024 * 1024);
    decoder.read_to_end(&mut out).expect("ungzip oracle.vxl.gz");
    out
}

#[test]
fn parse_oracle_header() {
    let bytes = decode_oracle();
    let vxl = parse(&bytes).expect("parse oracle.vxl");
    // voxlaptest's fork uses VSID = 2048.
    assert_eq!(vxl.vsid, 2048);
    // The placeholder camera vectors written by oracle.c match the
    // values we set in tests/oracle/oracle.c's savevxl call. Compare
    // bit patterns to dodge clippy::float_cmp — these are exact
    // integer-valued doubles so the comparison is well-defined.
    let bits = |a: [f64; 3]| a.map(f64::to_bits);
    assert_eq!(bits(vxl.ipo), bits([1024.0, 1024.0, 128.0]));
    assert_eq!(bits(vxl.ist), bits([1.0, 0.0, 0.0]));
    assert_eq!(bits(vxl.ihe), bits([0.0, 0.0, 1.0]));
    assert_eq!(bits(vxl.ifo), bits([0.0, 1.0, 0.0]));
    // 2048 * 2048 = 4_194_304 columns; column_offset has one extra entry.
    assert_eq!(vxl.column_offset.len(), 4_194_304 + 1);
}

#[test]
fn oracle_columns_partition_data_exactly() {
    let bytes = decode_oracle();
    let vxl = parse(&bytes).expect("parse oracle.vxl");
    // First column starts at offset 0, last sentinel equals data.len().
    assert_eq!(vxl.column_offset[0], 0);
    assert_eq!(
        vxl.column_offset[vxl.column_offset.len() - 1] as usize,
        vxl.data.len()
    );
    // Every column has at least one 4-byte slab header.
    let n_cols = (vxl.vsid as usize) * (vxl.vsid as usize);
    let min_col_len = (0..n_cols)
        .map(|i| vxl.column_data(i).len())
        .min()
        .expect("at least one column");
    assert!(min_col_len >= 4);
}

#[test]
fn oracle_solid_corner_column_has_minimal_slab() {
    let bytes = decode_oracle();
    let vxl = parse(&bytes).expect("parse oracle.vxl");
    // The carve in tests/oracle/oracle.c is at x=800..1248, y=800..1248.
    // Column (0, 0) is well outside that range — solid block all the
    // way down, so its slab list should be the minimal one-slab form.
    let col = vxl.column_data(0);
    // Last slab nextptr == 0 must occur somewhere; the simplest valid
    // column is exactly one slab (header only or header + a few colours).
    // We assert column length is small (≤ 32 bytes — much less than a
    // carved column would be).
    assert!(
        col.len() <= 32,
        "solid corner column should be tiny; got {} bytes",
        col.len()
    );
}

#[test]
fn oracle_roundtrips_byte_equal() {
    let bytes = decode_oracle();
    let vxl = parse(&bytes).expect("parse oracle.vxl");
    let out = serialize(&vxl);
    assert_eq!(out.len(), bytes.len(), "length differs");
    assert_eq!(out, bytes, "byte content differs");
}

/// Minimal valid Vxl with `vsid = 2`, four columns, each one slab
/// with a single floor voxel at z = 10. Every column carries a
/// distinct BGRA colour.
fn build_synthetic_2x2(colours: [u32; 4]) -> Vxl {
    // Per-column slab bytes: header [0, 10, 10, 0] + colour record
    // (4 bytes) = 8 bytes per column. 4 columns = 32 bytes total.
    let mut data = Vec::with_capacity(32);
    for col_colour in colours {
        data.extend_from_slice(&[0, 10, 10, 0]);
        data.extend_from_slice(&col_colour.to_le_bytes());
    }
    let column_offset: Box<[u32]> = vec![0u32, 8, 16, 24, 32].into_boxed_slice();
    Vxl {
        vsid: 2,
        ipo: [0.0; 3],
        ist: [1.0, 0.0, 0.0],
        ihe: [0.0, 0.0, 1.0],
        ifo: [0.0, 1.0, 0.0],
        data: data.into_boxed_slice(),
        column_offset,
        mip_base_offsets: Box::new([0, 5]),
        vbit: Box::new([]),
        vbiti: 0,
    }
}

#[test]
fn voxel_color_reads_floor_surface() {
    // 4 columns, each a floor voxel at z=10 with a distinct BGRA.
    let colours = [0x0080_ff00u32, 0x00ff_0000, 0x0000_ff00, 0x8040_2010];
    let vxl = build_synthetic_2x2(colours);
    for (i, &c) in colours.iter().enumerate() {
        #[allow(clippy::cast_possible_truncation)]
        let (x, y) = ((i % 2) as u32, (i / 2) as u32);
        assert_eq!(
            vxl.voxel_color(x, y, 10),
            Some(VoxColor(c)),
            "surface colour, col {i}"
        );
        assert_eq!(vxl.voxel_color(x, y, 9), None, "air below the floor");
        assert_eq!(vxl.voxel_color(x, y, 11), None, "air above the floor");
    }
    // Out of bounds → None.
    assert_eq!(vxl.voxel_color(2, 0, 10), None, "x OOB");
    assert_eq!(vxl.voxel_color(0, 0, 256), None, "z OOB");
}

#[test]
fn voxel_color_zero_rgb_is_untextured() {
    // A column whose only "voxel" has zero RGB (the empty-chunk
    // placeholder shape) reads as air, not a black surface.
    let vxl = build_synthetic_2x2([0x8000_0000, 0x8000_0000, 0x8000_0000, 0x8000_0000]);
    assert_eq!(vxl.voxel_color(0, 0, 10), None);
}

#[test]
fn packed_base_keeps_scattered_columns_and_drops_the_edit_arena() {
    let mut v = Vxl::empty(8);
    crate::edit::set_cube(&mut v, 3, 5, 80, Some(crate::color::VoxColor(0x8012_3456)));
    v.generate_mips(3);
    v.reserve_edit_capacity(16 * 1024);
    crate::edit::set_cube(&mut v, 0, 7, 42, Some(crate::color::VoxColor(0x80ab_cdef)));
    let packed = v.packed_base();
    assert_eq!(packed.mip_count(), 1);
    assert!(packed.vbit.is_empty());
    assert_eq!(packed.vbiti, 0);
    assert_eq!(
        packed.data.len(),
        (0..64).map(|i| v.column_data(i).len()).sum::<usize>()
    );
    assert_eq!(packed.column_offset.len(), 65);
    assert_eq!(packed.column_offset[64] as usize, packed.data.len());
    assert_eq!(serialize(&packed), serialize(&v));
}

#[test]
fn generate_mips_skips_when_max_le_1() {
    let mut vxl = build_synthetic_2x2([1, 2, 3, 4]);
    let before_data_len = vxl.data.len();
    vxl.generate_mips(0);
    vxl.generate_mips(1);
    assert_eq!(vxl.mip_count(), 1);
    assert_eq!(vxl.data.len(), before_data_len);
    assert_eq!(vxl.mip_base_offsets.as_ref(), &[0usize, 5]);
}

#[test]
fn generate_mips_2x2_produces_one_voxel_at_z5() {
    // Source: 4 columns, each one floor voxel at z = 10 with a
    // unique BGRA colour. Mip-1 collapses them to one column with
    // a single voxel at z = 5 (= 10 >> 1) coloured by the average.
    let colours = [
        0x0001_0101u32,
        0x0002_0202u32,
        0x0003_0303u32,
        0x0004_0404u32,
    ];
    let mut vxl = build_synthetic_2x2(colours);
    vxl.generate_mips(2);

    assert_eq!(vxl.mip_count(), 2);
    // Mip-0 sub-table preserved.
    assert_eq!(vxl.column_offset_for_mip(0).len(), 5);
    // Mip-1 has 1 column + sentinel = 2 entries.
    assert_eq!(vxl.column_offset_for_mip(1).len(), 2);

    // Single mip-1 column: header + 1 voxel = 8 bytes.
    let col = vxl.column_data_for_mip(1, 0);
    assert_eq!(col.len(), 8, "mip-1 column bytes: {col:?}");
    // Header: nextptr=0 (last slab), z1=z1c=5, z0=0 (dummy).
    assert_eq!(col[0], 0);
    assert_eq!(col[1], 5);
    assert_eq!(col[2], 5);
    assert_eq!(col[3], 0);

    // Voxel colour: average of inputs through voxlap's QMULMIP[3]
    // kernel. Sum of B/G/R is 1+2+3+4 = 10 per channel; sum of A
    // bytes is 0. avg(B/G/R) = ((10*2+1) * 0x2000) >> 16 = 2;
    // avg(A) = ((0*2+1) * 0x2000) >> 16 = 0.
    assert_eq!(col[4], 2, "B");
    assert_eq!(col[5], 2, "G");
    assert_eq!(col[6], 2, "R");
    assert_eq!(col[7], 0, "A");
}

#[test]
fn generate_mips_single_voxel_supplies_the_floor_colour() {
    use crate::edit::set_rect;

    let mut v = Vxl::empty(8);
    let paint = VoxColor(0x8012_3456);
    set_rect(&mut v, [2, 2, 10], [2, 2, 10], Some(paint));
    v.generate_mips(2);
    let column = v.column_data_for_mip(1, 5);
    assert_eq!(&column[4..8], paint.0.to_le_bytes());
}

#[test]
fn generate_mips_single_voxel_supplies_the_last_ceiling_colour() {
    use crate::edit::set_rect;

    let mut v = Vxl::empty(8);
    let paint = VoxColor(0x8076_5432);
    set_rect(&mut v, [0, 0, 10], [7, 7, 20], Some(VoxColor(0x8012_3456)));
    set_rect(&mut v, [2, 2, 21], [2, 2, 22], Some(paint));
    v.generate_mips(2);
    let column = v.column_data_for_mip(1, 5);
    // The last ceiling colour precedes the air-terminal header.
    let end = usize::from(column[0]) * 4;
    assert_eq!(&column[end - 4..end], paint.0.to_le_bytes());
}

#[test]
fn generate_mips_separates_disjoint_colours_above_bedrock() {
    // Four solid columns with isolated surface colours at different
    // heights. The first is a floor, the rest need separate ceilings.
    let mut vxl = build_synthetic_2x2([1, 2, 3, 4]);
    for (column, top) in vxl
        .data
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip([10, 20, 30, 40])
    {
        column[1..3].fill(top);
    }
    vxl.generate_mips(2);
    let words = vxl.column_data_for_mip(1, 0).as_chunks::<4>().0;
    assert_eq!(
        words,
        &[
            [3, 5, 5, 0],
            [1, 0, 0, 0],
            [2, 0, 0, 0],
            [2, 11, 10, 11],
            [3, 0, 0, 0],
            [2, 16, 15, 16],
            [4, 0, 0, 0],
            [0, 21, 20, 21],
        ]
    );
}

#[test]
fn generate_mips_buried_floor_at_odd_height_is_untextured() {
    // An exactly empty floor is still solid to bedrock. Rounding
    // [11, 11) outwards leaves one mip voxel with no source colours.
    let mut vxl = build_synthetic_2x2([0; 4]);
    vxl.data = [0, 11, 10, 0].repeat(4).into_boxed_slice();
    vxl.column_offset = Box::new([0, 4, 8, 12, 16]);
    vxl.generate_mips(2);
    assert_eq!(vxl.column_data_for_mip(1, 0), &[0, 5, 5, 0, 0, 0, 0, 0]);
}

#[test]
fn remip_reuses_clean_columns_in_the_dirty_row_and_column() {
    // Use distinct cached bytes so a redundant rebuild is observable.
    let old = build_synthetic_2x2([1, 2, 3, 4]);
    let reuse = MipReuse {
        offsets: &old.column_offset,
        data: &old.data,
        dirty: [0, 0, 0, 0],
    };
    let source = Vxl::empty(4);
    let (bytes, _) = build_mip_level(&source.data, &source.column_offset, 4, 2, Some(&reuse));
    assert_eq!(&bytes[..4], &EMPTY_COLUMN_SLAB);
    assert_eq!(&bytes[4..], &old.data[8..]);
}

#[test]
fn remip_bbox_preserves_neighbouring_colours_and_rebases_offsets() {
    use crate::edit::set_rect;

    let mut vxl = Vxl::from_dense(8, |x, y, z| {
        (10..=20)
            .contains(&z)
            .then_some(VoxColor(0x8010_0000 | (y << 8) | x))
    });
    vxl.generate_mips(4);
    vxl.reserve_edit_capacity(4096);
    set_rect(&mut vxl, [2, 3, 10], [3, 4, 20], None);
    let mut full = vxl.clone();
    full.generate_mips(4);
    vxl.remip_bbox(2, 3, 3, 4, 4);
    assert_eq!(vxl.mip_base_offsets, full.mip_base_offsets);
    assert_eq!(vxl.column_offset, full.column_offset);
    assert_eq!(vxl.data, full.data);
}

#[test]
fn generate_mips_breaks_ties_in_source_order() {
    use crate::edit::set_rect;

    // The earlier column closes at the height where the next opens.
    // An even boundary separates two mip voxels. An odd boundary
    // puts both contributions in one voxel instead.
    let paint = VoxColor(0x8012_3456);
    for ([x, y], [u, v]) in [([0, 0], [1, 0]), ([0, 1], [1, 1]), ([0, 0], [0, 1])] {
        for boundary in [11, 12] {
            let mut vxl = Vxl::empty(2);
            set_rect(&mut vxl, [x, y, 10], [x, y, boundary - 1], Some(paint));
            set_rect(&mut vxl, [u, v, boundary], [u, v, boundary], Some(paint));
            vxl.generate_mips(2);
            let words = vxl.column_data_for_mip(1, 0).as_chunks::<4>().0;
            let colour = paint.0.to_le_bytes();
            if boundary == 11 {
                assert_eq!(words, &[[2, 5, 5, 0], colour, [0, 255, 253, 6]]);
            } else {
                assert_eq!(
                    words,
                    &[[2, 5, 5, 0], colour, [2, 6, 6, 6], colour, [0, 255, 253, 7]]
                );
            }
        }
    }
}

#[test]
fn generate_mips_idempotent_across_calls() {
    // Second invocation should yield bit-identical state.
    let colours = [0x10u32, 0x20, 0x30, 0x40];
    let mut a = build_synthetic_2x2(colours);
    let mut b = build_synthetic_2x2(colours);
    a.generate_mips(2);
    b.generate_mips(2);
    b.generate_mips(2);
    assert_eq!(a.data, b.data);
    assert_eq!(a.column_offset, b.column_offset);
    assert_eq!(a.mip_base_offsets, b.mip_base_offsets);
}

#[test]
fn generate_mips_twice_survives_post_edit_voxalloc_scatter() {
    // Regression for the `reset_to_single_mip` stale-sentinel bug
    // surfaced 2026-05-29 by the scene-demo streaming bake tracker.
    //
    // Setup: a 2x2 chunk, reserve edit capacity (grows `data`),
    // then `set_spans` to force `voxalloc` to scatter columns into
    // the edit pool past the original `column_offset[n_cols]`
    // sentinel. First `generate_mips` works (early-return in
    // `reset_to_single_mip` because `mip_base_offsets.len() == 2`),
    // but the second one used to slice `data[..stale_sentinel]`
    // and panic when subsequent column reads went OOB.
    //
    // After the fix, `reset_to_single_mip` walks columns + `slng`
    // to recompute the actual mip-0 end, so re-mip is sound.
    let mut vxl = build_synthetic_2x2([0xaa, 0xbb, 0xcc, 0xdd]);
    // Grow the data buffer with reserve_edit_capacity so
    // voxalloc has room to scatter columns.
    vxl.reserve_edit_capacity(64);
    // Now carve + re-insert at column (0, 0) so voxalloc moves
    // it into the edit pool past the original 32-byte mip-0
    // footprint. Use the edit-module helpers via the formats
    // crate.
    crate::edit::set_spans(
        &mut vxl,
        &[crate::edit::Vspan {
            x: 0,
            y: 0,
            z0: 5,
            z1: 15,
        }],
        None,
    );
    crate::edit::set_spans(
        &mut vxl,
        &[crate::edit::Vspan {
            x: 0,
            y: 0,
            z0: 5,
            z1: 15,
        }],
        Some(VoxColor(0x80_42_42_42)),
    );

    // First mip build — must succeed.
    vxl.generate_mips(2);
    assert_eq!(vxl.mip_count(), 2, "first generate_mips → 2 mips");
    // Second build (the path the bug fired on). Must not panic
    // and still produce 2 mips.
    vxl.generate_mips(2);
    assert_eq!(
        vxl.mip_count(),
        2,
        "second generate_mips after post-edit scatter → still 2 mips"
    );
    // Third for good measure.
    vxl.generate_mips(2);
    assert_eq!(vxl.mip_count(), 2);
}

#[test]
fn generate_mips_oracle_full_depth() {
    // Smoke test: oracle.vxl is 2048×2048, so 4 mips fit
    // (2048 → 1024 → 512 → 256). Verify each mip's sub-table
    // sizing and that mip-0 stays untouched.
    let bytes = decode_oracle();
    let mut vxl = parse(&bytes).expect("parse oracle.vxl");
    let mip0_data_len = vxl.column_offset[(2048 * 2048) as usize] as usize;
    let mip0_data_snapshot = vxl.data[..mip0_data_len].to_vec();

    vxl.generate_mips(4);
    assert_eq!(vxl.mip_count(), 4);
    for mip in 0..4u32 {
        let dim = (2048u32 >> mip) as usize;
        assert_eq!(
            vxl.column_offset_for_mip(mip).len(),
            dim * dim + 1,
            "mip-{mip} offset table length"
        );
    }
    // Mip-0 byte data must be untouched (multi-mip layout appends).
    assert_eq!(&vxl.data[..mip0_data_len], &mip0_data_snapshot[..]);
}

// ---- slab allocator (CD.2.0/2.1/2.2) ------------------------------

#[test]
fn slng_single_slab_with_one_floor_voxel() {
    // [nextptr=0, z1=10, z1c=10, z0=0] + 4-byte colour = 8 bytes.
    let slab = [0u8, 10, 10, 0, 0xff, 0, 0, 0];
    assert_eq!(slng(&slab), 8);
}

#[test]
fn slng_single_slab_with_three_floor_voxels() {
    // [nextptr=0, z1=10, z1c=12, z0=0] + 3 colours = 16 bytes.
    let slab = [0u8, 10, 12, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0];
    assert_eq!(slng(&slab), 16);
}

#[test]
fn slng_single_slab_empty_floor() {
    // z1c < z1 → no floor colours; voxlap5.c stores n_floor as 0.
    // [nextptr=0, z1=10, z1c=9, z0=0] = 4 bytes only.
    let slab = [0u8, 10, 9, 0];
    assert_eq!(slng(&slab), 4);
}

#[test]
fn slng_two_slab_chain() {
    // Slab 0: nextptr=2 (8 bytes) + 1 ceiling colour record + ...
    //   [2, 10, 11, 0, c0, c0, c0, c0]
    // Slab 1 (last): [0, 20, 22, 12] + 3 floor colours = 16 bytes
    //   total = 8 + 16 = 24.
    let slab = [
        2u8, 10, 11, 0, // slab 0 header
        0xaa, 0, 0, 0, // ceiling colour
        0, 20, 22, 12, // slab 1 (last) header
        0xbb, 0, 0, 0, // floor 0
        0xcc, 0, 0, 0, // floor 1
        0xdd, 0, 0, 0, // floor 2
    ];
    assert_eq!(slng(&slab), 24);
}

#[test]
fn reserve_edit_capacity_grows_data_and_marks_existing() {
    let mut vxl = build_synthetic_2x2([0xaa, 0xbb, 0xcc, 0xdd]);
    let original_len = vxl.data.len();
    assert_eq!(original_len, 32);

    vxl.reserve_edit_capacity(64);

    // Data grew by aligned headroom.
    assert_eq!(vxl.data.len(), 32 + 64);
    // Existing bytes unchanged.
    assert_eq!(vxl.data[0..4], [0, 10, 10, 0]);
    // vbit sized = ceil(96 / 4 / 32) = 1.
    assert_eq!(vxl.vbit.len(), 1);
    // First 8 dwords (32 bytes / 4) marked allocated.
    // bits 0..=7 set → 0xff.
    assert_eq!(vxl.vbit[0], 0xff);
    // vbiti reset.
    assert_eq!(vxl.vbiti, 0);
}

#[test]
fn reserve_edit_capacity_aligns_headroom_up_to_dword() {
    let mut vxl = build_synthetic_2x2([1, 2, 3, 4]);
    // Asking for 5 bytes should round up to 8.
    vxl.reserve_edit_capacity(5);
    assert_eq!(vxl.data.len(), 32 + 8);
}

#[test]
fn voxalloc_returns_offset_in_headroom() {
    let mut vxl = build_synthetic_2x2([1, 2, 3, 4]);
    vxl.reserve_edit_capacity(64);
    let off = vxl.voxalloc(8);
    // First free dword is at byte offset 32 (just past the
    // 8 packed columns).
    assert_eq!(off, 32);
    // Bits 8 and 9 (dwords past existing data) now set.
    assert_eq!(vxl.vbit[0] & ((1 << 8) | (1 << 9)), (1 << 8) | (1 << 9));
}

#[test]
fn voxalloc_successive_returns_non_overlapping() {
    let mut vxl = build_synthetic_2x2([1, 2, 3, 4]);
    vxl.reserve_edit_capacity(128);
    let a = vxl.voxalloc(8);
    let b = vxl.voxalloc(8);
    let c = vxl.voxalloc(16);
    assert_eq!(a, 32);
    assert_eq!(b, 40);
    assert_eq!(c, 48);
}

#[test]
fn voxdealloc_clears_bits() {
    let mut vxl = build_synthetic_2x2([1, 2, 3, 4]);
    vxl.reserve_edit_capacity(128);
    let off = vxl.voxalloc(8);
    // off=32 → dword 8, len=8 → dwords 8..10 marked allocated.
    assert_eq!((vxl.vbit[0] >> 8) & 1, 1);
    assert_eq!((vxl.vbit[0] >> 9) & 1, 1);
    // Plant a valid slab at off so slng can recover the length.
    // [nextptr=0, z1=5, z1c=5, z0=0] + 1 colour = 8 bytes.
    vxl.data[off as usize..off as usize + 8].copy_from_slice(&[0, 5, 5, 0, 0xa1, 0xa2, 0xa3, 0xa4]);
    vxl.voxdealloc(off);
    assert_eq!((vxl.vbit[0] >> 8) & 1, 0);
    assert_eq!((vxl.vbit[0] >> 9) & 1, 0);
}

#[test]
fn voxdealloc_freed_region_reused_after_full_scan() {
    // Pool: 32 (existing) + 24 headroom = 56 bytes = 14 dwords.
    // Three 8-byte allocs fill it completely.
    // After freeing alloc #1, the next voxalloc resets vbiti to 0
    // and finds the freed dwords on the second pass.
    let mut vxl = build_synthetic_2x2([1, 2, 3, 4]);
    vxl.reserve_edit_capacity(24);
    let a = vxl.voxalloc(8);
    let _b = vxl.voxalloc(8);
    let _c = vxl.voxalloc(8);
    vxl.data[a as usize..a as usize + 8].copy_from_slice(&[0, 5, 5, 0, 0xa1, 0xa2, 0xa3, 0xa4]);
    vxl.voxdealloc(a);
    let reused = vxl.voxalloc(8);
    assert_eq!(reused, a, "freed region should be reused on rescan");
}

#[test]
fn voxdealloc_frees_a_slab_at_the_very_end() {
    // 32 bytes of columns + 96 free = 32 dwords, one whole bitmap word.
    let mut vxl = build_synthetic_2x2([1, 2, 3, 4]);
    vxl.reserve_edit_capacity(96);
    let at = vxl.voxalloc(96);
    assert_eq!((at, vxl.vbit[0]), (32, u32::MAX));
    // A terminal slab with 23 colours fills it.
    vxl.data[32..36].copy_from_slice(&[0, 1, 23, 0]);
    vxl.voxdealloc(at);
    assert_eq!(vxl.vbit[..], [0xff]);
}

#[test]
fn voxdealloc_cross_word_boundary() {
    let mut vxl = build_synthetic_2x2([1, 2, 3, 4]);
    // Build a ~200-byte pool: 32 (existing) + 192 headroom = 224 bytes
    // = 56 dwords. Words 0..=1 cover this — dword 31 is bit 31 of word 0,
    // dword 32 is bit 0 of word 1.
    vxl.reserve_edit_capacity(192);
    // Force vbiti up so successive allocs cross word boundary 31/32.
    // At this point bits 0..=7 are set (existing columns).
    // Allocate 24 dwords (96 bytes) starting at dword 8 → covers
    // dwords 8..=31 (still in word 0).
    let _ = vxl.voxalloc(96);
    assert_eq!(vxl.vbiti, 32);
    // Allocate another 16 bytes (4 dwords) — covers dwords 32..=35
    // in word 1.
    let off = vxl.voxalloc(16);
    assert_eq!(off, 32 * 4); // dword 32 → byte 128
    // Place a slab whose slng = 16 at off.
    // [nextptr=0, z1=0, z1c=2, z0=0] + 3 colours = 16 bytes.
    vxl.data[off as usize..off as usize + 16]
        .copy_from_slice(&[0, 0, 2, 0, 0xa, 0, 0, 0, 0xb, 0, 0, 0, 0xc, 0, 0, 0]);
    // The dword range to clear is [32, 36) — but it's within
    // word 1 entirely, so single-word path. Construct a different
    // case: free a span that crosses 31/32.
    // We need an allocation that spans dwords 30..=33 (cross word).
    // Reset: do a fresh upgrade.
    let mut vxl2 = build_synthetic_2x2([1, 2, 3, 4]);
    vxl2.reserve_edit_capacity(192);
    // Skip past existing 8 dwords with a 22-dword pad alloc.
    let pad = vxl2.voxalloc(22 * 4);
    assert_eq!(pad, 32);
    // Now allocate 16 bytes (4 dwords) at dword 30 — crosses 31/32.
    let cross = vxl2.voxalloc(16);
    assert_eq!(cross, 30 * 4);
    // Verify bits 30, 31 in word 0 and bits 0, 1 in word 1 set.
    assert!(
        (vxl2.vbit[0] >> 30) & 1 == 1
            && (vxl2.vbit[0] >> 31) & 1 == 1
            && vxl2.vbit[1] & 1 == 1
            && (vxl2.vbit[1] >> 1) & 1 == 1,
        "bits across word boundary should all be set"
    );
    // Plant a 16-byte slab so slng works.
    vxl2.data[cross as usize..cross as usize + 16]
        .copy_from_slice(&[0, 0, 2, 0, 0xa, 0, 0, 0, 0xb, 0, 0, 0, 0xc, 0, 0, 0]);
    vxl2.voxdealloc(cross);
    // Cross-boundary bits cleared.
    assert_eq!((vxl2.vbit[0] >> 30) & 1, 0);
    assert_eq!((vxl2.vbit[0] >> 31) & 1, 0);
    assert_eq!(vxl2.vbit[1] & 1, 0);
    assert_eq!((vxl2.vbit[1] >> 1) & 1, 0);
}

#[test]
#[should_panic(expected = "voxalloc requires reserve_edit_capacity")]
fn voxalloc_panics_without_reserve() {
    let mut vxl = build_synthetic_2x2([1, 2, 3, 4]);
    let _ = vxl.voxalloc(8);
}

#[test]
#[should_panic(expected = "voxalloc n_bytes must be a positive multiple of 4")]
fn voxalloc_panics_on_bad_size() {
    let mut vxl = build_synthetic_2x2([1, 2, 3, 4]);
    vxl.reserve_edit_capacity(64);
    let _ = vxl.voxalloc(7);
}

#[test]
fn voxalloc_fills_the_pool_then_grows() {
    let mut vxl = build_synthetic_2x2([1, 2, 3, 4]);
    let columns: Vec<_> = (0..4).map(|i| vxl.column_data(i).to_vec()).collect();
    let used = vxl.data.len() as u32;
    vxl.reserve_edit_capacity(16);
    assert_eq!([vxl.voxalloc(8), vxl.voxalloc(8)], [used, used + 8]);
    assert_eq!(vxl.data.len() as u32, used + 16, "an exact fit stays put");
    // A request larger than half the pool must still fit.
    assert_eq!(vxl.voxalloc(400), used + 16);
    assert!(vxl.data.len() as u32 >= used + 416);
    assert_eq!(vxl.vbit.len(), (vxl.data.len() / 4).div_ceil(32));
    for (i, column) in columns.iter().enumerate() {
        assert_eq!(vxl.column_data(i), column, "column {i}");
    }
}

/// Detailed columns need up to four times the default headroom.
#[test]
fn from_dense_fits_the_most_detailed_columns() {
    const C: VoxColor = VoxColor(0x80_12_34_56);
    type Solid = fn(u32, u32, u32) -> bool;
    let models: [(&str, Solid); 3] = [
        ("stripes", |_, _, z| z % 2 == 0),
        ("checkerboard", |x, y, z| (x + y + z) % 2 == 0),
        ("noise", |x, y, z| {
            let h = (x * 73 + y * 179 + z * 283).wrapping_mul(0x9E37_79B1);
            (h ^ (h >> 15)) & 0x100 != 0
        }),
    ];
    for (name, solid) in models {
        let mut vxl = Vxl::from_dense(32, |x, y, z| solid(x, y, z).then_some(C));
        vxl.generate_mips(5);
        for y in 0..32 {
            for x in 0..32 {
                let mut spans = [0; crate::edit::SPAN_STRIDE];
                crate::edit::expandrle(vxl.column_data((y * 32 + x) as usize), &mut spans);
                let mut runs = spans.as_chunks::<2>().0.iter().peekable();
                for z in 0..256 {
                    while runs.peek().is_some_and(|r| r[1] <= z && r[1] < MAXZDIM) {
                        runs.next();
                    }
                    let run = runs.peek().expect("terminated column");
                    let got = (run[0]..run[1]).contains(&z);
                    assert_eq!(got, solid(x, y, z as u32), "{name} ({x}, {y}, {z})");
                }
            }
        }
    }
}

/// Rebuilding the mips trims the spare space behind the last column.
#[test]
fn edits_and_mip_rebuilds_can_alternate() {
    use crate::edit::set_sphere;
    let mut vxl = Vxl::empty(16);
    for i in 0..200 {
        let colour = (i % 3 != 0).then_some(VoxColor(0x80_12_34_56));
        set_sphere(&mut vxl, [8, 8, 20 + i], 5, colour);
        vxl.generate_mips(4);
    }
    assert_eq!(vxl.voxel_color(8, 8, 214), Some(VoxColor(0x80_12_34_56)));
    let end = (0..256).map(|i| vxl.column_offset[i] as usize + vxl.column_data(i).len());
    assert_eq!(Some(vxl.column_offset[256] as usize), end.max());
}

#[test]
fn edits_free_the_space_of_shrunken_columns() {
    use crate::edit::set_sphere;
    let mut vxl = Vxl::empty(16);
    set_sphere(&mut vxl, [8, 8, 100], 7, Some(VoxColor(0x80_12_34_56)));
    set_sphere(&mut vxl, [8, 8, 100], 5, None);
    set_sphere(&mut vxl, [8, 8, 100], 7, None);
    let used = vxl.vbit.clone();
    vxl.resync_vbit();
    assert_eq!(used, vxl.vbit);
}

#[test]
fn empty_is_all_air() {
    let vxl = Vxl::empty(8);
    assert_eq!(vxl.vsid, 8);
    for z in (0..256).step_by(37) {
        for y in 0..8 {
            for x in 0..8 {
                assert_eq!(vxl.voxel_color(x, y, z), None, "({x},{y},{z}) not air");
            }
        }
    }
}

#[test]
fn from_dense_builds_and_round_trips() {
    // A 4³ solid block + one floating voxel elsewhere (no implicit
    // ground beneath either — tests the floating case).
    const BLOCK: VoxColor = VoxColor(0x80_aa_bb_cc);
    const FLOAT: VoxColor = VoxColor(0x80_11_22_33);
    let model = |x: u32, y: u32, z: u32| {
        if (2..6).contains(&x) && (2..6).contains(&y) && (10..14).contains(&z) {
            Some(BLOCK)
        } else if (x, y, z) == (1, 1, 5) {
            Some(FLOAT)
        } else {
            None
        }
    };
    let vxl = Vxl::from_dense(8, model);

    let check = |v: &Vxl, label: &str| {
        // The block's top-of-run surface (z = 10 is the top in
        // z-down) + the isolated floater carry their colour. (Fully
        // buried voxels are uncoloured — voxlap never stores them.)
        assert_eq!(
            v.voxel_color(2, 2, 10),
            Some(BLOCK),
            "{label}: block top corner"
        );
        assert_eq!(v.voxel_color(4, 4, 10), Some(BLOCK), "{label}: block top");
        assert_eq!(
            v.voxel_color(1, 1, 5),
            Some(FLOAT),
            "{label}: floating voxel"
        );
        // Air everywhere else.
        assert_eq!(v.voxel_color(3, 3, 9), None, "{label}: above block");
        assert_eq!(v.voxel_color(3, 3, 14), None, "{label}: below block");
        assert_eq!(v.voxel_color(0, 0, 0), None, "{label}: empty corner");
        assert_eq!(v.voxel_color(1, 1, 6), None, "{label}: below floater");
    };
    check(&vxl, "built");

    // Round-trips through the on-disk .vxl format.
    let bytes = serialize(&vxl);
    let back = parse(&bytes).expect("parse serialized from_dense");
    assert_eq!(back.vsid, 8);
    check(&back, "round-tripped");
}

#[test]
fn from_dense_color_packs_exactly() {
    // The 0x80RRGGBB packing round-trips bit-for-bit.
    let c = VoxColor(0x80_12_34_56);
    let vxl = Vxl::from_dense(4, |x, y, z| ((x, y, z) == (1, 2, 3)).then_some(c));
    assert_eq!(vxl.voxel_color(1, 2, 3), Some(c));
}

// --- CT.0: empty-column sentinel -----------------------------------

/// 2×2 world with column 0 holding the empty sentinel and the other
/// three a single textured floor voxel at z = 100.
fn vxl_with_sentinel_column() -> Vxl {
    let mut data: Vec<u8> = Vec::new();
    let mut column_offset: Vec<u32> = Vec::new();
    for idx in 0..4usize {
        column_offset.push(u32::try_from(data.len()).expect("offset fits"));
        if idx == 0 {
            data.extend_from_slice(&EMPTY_COLUMN_SLAB);
        } else {
            data.extend_from_slice(&[0, 100, 100, 0]);
            data.extend_from_slice(&[0x30, 0x60, 0x90, 0x80]);
        }
    }
    column_offset.push(u32::try_from(data.len()).expect("offset fits"));
    Vxl {
        vsid: 2,
        ipo: [0.0; 3],
        ist: [1.0, 0.0, 0.0],
        ihe: [0.0, 0.0, 1.0],
        ifo: [0.0, 1.0, 0.0],
        data: data.into_boxed_slice(),
        column_offset: column_offset.into_boxed_slice(),
        mip_base_offsets: Box::new([0, 5]),
        vbit: Box::new([]),
        vbiti: 0,
    }
}

/// CT.0 — the sentinel predicate matches exactly the canonical
/// shape, not a real floor voxel and not the bedrock placeholder.
#[test]
fn empty_column_sentinel_shape() {
    assert!(slab_is_empty_column(&EMPTY_COLUMN_SLAB));
    assert_eq!(slng(&EMPTY_COLUMN_SLAB), 4, "sentinel is 4 bytes");
    // A normal one-voxel floor column is NOT empty.
    assert!(!slab_is_empty_column(&[
        0, 100, 100, 0, 0x30, 0x60, 0x90, 0x80
    ]));
    // The historical z=255 bedrock placeholder is NOT empty — it is
    // exactly the solid voxel CT exists to remove.
    assert!(!slab_is_empty_column(&[0, 255, 255, 0, 0, 0, 0, 0x80]));
    // Voxlap's buried-bottom terminal (`z1c == z1 - 1`, an EXACTLY
    // empty floor list — solid to bedrock, zero textured records)
    // is NOT the sentinel: `compilerle` emits it routinely when a
    // column's bottom region is fully buried.
    assert!(!slab_is_empty_column(&[0, 100, 99, 100]));
    assert!(!slab_is_empty_column(&[0, 255, 254, 255]));
}

/// CT.0 — a sentinel column reads as air everywhere, survives the
/// on-disk round-trip byte-equally, and keeps its emptiness.
#[test]
fn empty_column_reads_air_and_round_trips() {
    let vxl = vxl_with_sentinel_column();
    assert!(vxl.column_is_empty(0));
    assert!(!vxl.column_is_empty(1));
    for z in [0, 128, 254, 255] {
        assert_eq!(vxl.voxel_color(0, 0, z), None, "empty column z={z}");
    }
    assert_eq!(
        vxl.voxel_color(1, 0, 100),
        Some(VoxColor(0x8090_6030)),
        "neighbour column keeps its floor voxel"
    );

    let bytes = serialize(&vxl);
    let back = parse(&bytes).expect("parse serialized sentinel world");
    assert_eq!(serialize(&back), bytes, "byte-equal round-trip");
    assert!(back.column_is_empty(0));
    assert!(!back.column_is_empty(1));
}

/// CT.1 — carving a column's full height leaves the empty
/// sentinel, not the historically-uncarvable z=255 floor voxel
/// (docs/porting/PORTING-CARVE.md).
#[test]
fn carve_full_height_empties_column() {
    use crate::edit::set_rect;
    let mut vxl = Vxl::empty(4);
    set_rect(
        &mut vxl,
        [1, 1, 0],
        [1, 1, 255],
        Some(VoxColor(0x80aa_bb00)),
    );
    set_rect(&mut vxl, [1, 1, 0], [1, 1, 255], None);
    let (x, y) = (1u32, 1u32);
    let idx = (y * vxl.vsid + x) as usize;
    assert!(
        vxl.column_is_empty(idx),
        "full-height carve must produce the empty sentinel"
    );
    assert_eq!(vxl.voxel_color(1, 1, 255), None);
}

/// CT.1 — a bottom-reaching carve that leaves survivors above
/// encodes the AIR-TERMINAL chain tail: the surviving run keeps
/// its colours, everything below it (including z=255) reads as
/// air, and the shape round-trips through expandrle and the
/// on-disk format. Re-inserting below restores solidity.
#[test]
fn carve_to_bottom_leaves_air_below_survivor() {
    use crate::edit::{MAXZDIM, expandrle, set_rect};
    let mut vxl = Vxl::empty(4);
    let c = VoxColor(0x80aa_bb00);
    set_rect(&mut vxl, [2, 2, 10], [2, 2, 255], Some(c));
    // Carve from 40 through the bottom: survivor [10, 40).
    set_rect(&mut vxl, [2, 2, 40], [2, 2, 255], None);

    let idx = (2 * vxl.vsid + 2) as usize;
    assert!(!vxl.column_is_empty(idx), "survivor run remains");
    let column = vxl.column_data(idx);
    assert!(
        slab_is_empty_column(&column[column.len() - 4..]),
        "chain tail is the air-terminal: {column:?}"
    );
    let mut spans = vec![0i32; 64];
    expandrle(column, &mut spans);
    assert_eq!(&spans[0..4], &[10, 40, MAXZDIM, MAXZDIM]);
    assert_eq!(vxl.voxel_color(2, 2, 10), Some(c), "survivor top kept");
    for z in [40, 100, 254, 255] {
        assert_eq!(vxl.voxel_color(2, 2, z), None, "air below at z={z}");
    }

    // On-disk round-trip preserves the shape byte-equally.
    let bytes = serialize(&vxl);
    let back = parse(&bytes).expect("parse air-terminal world");
    assert_eq!(serialize(&back), bytes);

    // Re-insert into the carved region: solidity comes back.
    set_rect(&mut vxl, [2, 2, 200], [2, 2, 220], Some(c));
    let mut spans = vec![0i32; 64];
    expandrle(vxl.column_data(idx), &mut spans);
    assert_eq!(&spans[0..6], &[10, 40, 200, 221, MAXZDIM, MAXZDIM]);
}

/// CT.1 — `generate_mips` must not panic on a world containing
/// carved-empty (sentinel) columns: the GPU upload path re-mips
/// carved chunks on every refresh, so sentinels reach the
/// downsampler as soon as any full-height carve lands. Full mip
/// CORRECTNESS for empty columns is CT.3 — this pins no-panic and
/// an untouched mip-0.
#[test]
fn generate_mips_survives_sentinel_columns() {
    use crate::edit::set_rect;
    let mut vxl = Vxl::empty(4);
    set_rect(
        &mut vxl,
        [0, 0, 200],
        [3, 3, 255],
        Some(VoxColor(0x80aa_bb00)),
    );
    set_rect(&mut vxl, [1, 1, 0], [1, 1, 255], None);
    // A partial bottom-carve too: survivor + air-terminal tail.
    set_rect(&mut vxl, [2, 2, 220], [2, 2, 255], None);
    let (x, y) = (1u32, 1u32);
    let idx = (y * vxl.vsid + x) as usize;
    assert!(vxl.column_is_empty(idx), "carve emptied the column");
    vxl.generate_mips(3);
    assert!(vxl.mip_count() >= 2, "mips built");
    assert!(vxl.column_is_empty(idx), "mip-0 sentinel untouched");
    assert_eq!(vxl.voxel_color(1, 1, 255), None);
    assert_eq!(
        vxl.voxel_color(0, 0, 200),
        Some(VoxColor(0x80aa_bb00)),
        "neighbour column keeps its surface at mip-0"
    );
}

/// CT.2 — the downsampler propagates emptiness and air tails up
/// the mip ladder: an all-empty 2×2 cell yields the empty sentinel
/// at the next mip, a content cell whose sources end in air gets
/// the air-terminal tail (no phantom bedrock at coarse mips — the
/// GPU's `solid_mips_are_child_supersets` gate pins the cross-
/// level invariant on top of this).
#[test]
fn generate_mips_empty_and_mixed_cells() {
    use crate::edit::set_rect;
    let mut vxl = Vxl::empty(8);
    // Solid plate on the x∈[4..8) half only: the left half's 2×2
    // cells are all-empty at every mip.
    set_rect(
        &mut vxl,
        [4, 0, 100],
        [7, 7, 140],
        Some(VoxColor(0x80aa_bb00)),
    );
    vxl.generate_mips(3);
    assert_eq!(vxl.mip_count(), 3);
    for (mx, expect_empty) in [(0usize, true), (1, true), (2, false), (3, false)] {
        let col = vxl.column_data_for_mip(1, mx);
        assert_eq!(
            slab_is_empty_column(col),
            expect_empty,
            "mip-1 column x={mx}: {col:?}"
        );
    }
    // The mip-1 content column ends in the air-terminal (plate
    // z 100..=140 → mip z 50..=70; nothing below).
    let col = vxl.column_data_for_mip(1, 2);
    // A colour can also match slab_is_empty_column. Follow the
    // link and check the exact terminal, including the end height.
    let tail = usize::from(col[0]) * 4;
    assert_eq!(&col[tail..], &[0, 255, 253, 71]);
}

/// CT — a tall fully-exposed run over an air tail splits into
/// degenerate continuation slabs (`z0 == z1`, walkers merge them
/// back). Found by the `edit` fuzzer: `nextptr` is a u8 dword
/// count, and the air-terminal made the closing slab
/// NON-terminal, so 255+ records overflowed it (pre-CT such a
/// slab was always the uncapped terminal).
#[test]
fn oversized_exposed_run_splits_slabs() {
    use crate::edit::{MAXZDIM, expandrle, set_rect};
    let mut vxl = Vxl::empty(4);
    vxl.reserve_edit_capacity(16 * 1200);
    let c = VoxColor(0x80_11_22_33);
    // A lone pillar: every voxel side-exposed → one record per
    // voxel, 255 records (> the 254 a u8-counted slab can hold)
    // + the air tail below.
    set_rect(&mut vxl, [1, 1, 0], [1, 1, 254], Some(c));
    let idx = (vxl.vsid + 1) as usize;
    let col = vxl.column_data(idx);
    assert!(
        col.len() > 1024,
        "shape must exceed one slab: {}",
        col.len()
    );
    let mut spans = vec![0i32; 64];
    expandrle(col, &mut spans);
    assert_eq!(&spans[0..4], &[0, 255, MAXZDIM, MAXZDIM]);
    for z in [0u32, 100, 253, 254] {
        assert_eq!(vxl.voxel_color(1, 1, z), Some(c), "z={z}");
    }
    assert_eq!(vxl.voxel_color(1, 1, 255), None, "air below the run");
    let bytes = serialize(&vxl);
    assert_eq!(serialize(&parse(&bytes).expect("parses")), bytes);
}

/// CT.2 — `Vxl::empty` columns are the empty sentinel (the z=255
/// bedrock placeholder is retired, docs/porting/PORTING-CARVE.md).
#[test]
fn vxl_empty_columns_are_sentinel_empty() {
    let vxl = Vxl::empty(2);
    for idx in 0..4 {
        assert!(vxl.column_is_empty(idx), "column {idx}");
    }
}

#[test]
fn a_4096_map_can_be_created_and_edited() {
    let mut vxl = Vxl::empty(4096);
    let colour = VoxColor(0x8012_3456);
    crate::edit::set_cube(&mut vxl, 4095, 4095, 255, Some(colour));
    assert_eq!(vxl.voxel_color(4095, 4095, 255), Some(colour));
    assert!(vxl.column_is_empty(0));
}
