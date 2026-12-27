use super::*;
use crate::decompress::occ_words_per_column_for_mip;

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn upload_counts_real_buffers_once_including_an_empty_scene() {
    use roxlap_formats::{color::VoxColor, vxl::Vxl};
    let Ok(gpu) = crate::HeadlessGpu::new_blocking(crate::GpuRendererSettings::default()) else {
        eprintln!("No headless GPU, skipping upload counters");
        return;
    };
    let voxels = Vxl::from_dense(64, |_, _, z| (z == 60).then_some(VoxColor(0x8077_7777)));
    let grid = GridUpload {
        vsid: 64,
        origin_chunk: [-1, 0, 0],
        chunks_dims: [2, 1, 1],
        pool_dims: [2, 1, 1],
        chunks: vec![([-1, 0, 0], crate::decompress_chunk(&voxels))],
    };
    for grids in [Vec::new(), vec![grid]] {
        let info = SceneUpload { grids };
        let mut writes = Vec::new();
        let mut resident = GpuSceneResident::upload_with_progress(&gpu.device, &info, |step| {
            if let SceneUploadProgress::Upload { done, total } = step {
                writes.push((done, total));
            }
        });
        let bytes = resident.resident_bytes();
        assert_eq!(writes.last(), Some(&(bytes, bytes)));
        assert!(
            writes
                .iter()
                .all(|&(done, total)| done > 0 && total == bytes)
        );
        assert!(writes.windows(2).all(|pair| pair[0].0 < pair[1].0));
        assert_eq!(resident.grid_count, info.grid_count());
        if let Some(grid) = info.grids.first() {
            // Filling the empty neighbour after handoff must produce the
            // same bounds as packing the negative-coordinate slot.
            let chunk = &grid.chunks[0].1;
            let extent = resident.grids[0].solid_z[1];
            assert_ne!(resident.grids[0].solid_z[0], extent);
            assert_eq!(
                resident.refresh_chunk(&gpu.queue, 0, [0; 3], chunk),
                RefreshOutcome::Ok
            );
            assert_eq!(resident.grids[0].solid_z[0], extent);
        }
    }
}

#[test]
fn grid_static_meta_matches_wgsl_std430_size() {
    // The std430 array stride must equal the Rust size.
    assert_eq!(std::mem::size_of::<GridStaticMeta>(), 176);
    assert_eq!(std::mem::align_of::<GridStaticMeta>(), 4);
    // The size matching is NECESSARY but not sufficient: WGSL
    // packs a bare `vec3<i32>` as 12 bytes and the next member
    // lands at ITS OWN alignment, so without the shaders'
    // `@size(16)` on aabb_min/aabb_max every tail field reads 4
    // bytes early while the total stride still agrees (this
    // silently disabled the GPU.13.1 pyramid — its level count
    // read `mip_off[3]`). Pin the host-side tail offsets the
    // annotated WGSL mirrors are written against.
    assert_eq!(std::mem::offset_of!(GridStaticMeta, aabb_min), 112);
    assert_eq!(std::mem::offset_of!(GridStaticMeta, aabb_max), 128);
    assert_eq!(std::mem::offset_of!(GridStaticMeta, chunk_occ_mip_off), 144);
    assert_eq!(std::mem::offset_of!(GridStaticMeta, chunk_occ_levels), 160);
    assert_eq!(std::mem::offset_of!(GridStaticMeta, vox_z_lo), 164);
    assert_eq!(std::mem::offset_of!(GridStaticMeta, vox_z_hi), 168);
}

#[test]
fn mip_layout_offsets_accumulate() {
    // vsid=128 → 6 mips. Relative offsets are cumulative; mip-0
    // sits at 0 so mip-0 reads are byte-identical to pre-mip.
    let l = MipLayout::for_vsid(128);
    assert_eq!(l.mip_count, 6);
    assert_eq!(l.mip_occ_rel[0], 0);
    assert_eq!(l.mip_coff_rel[0], 0);

    // Recompute the strides independently and compare. Each mip
    // stores TWO occupancy bitmaps (textured + solid) back-to-back.
    let mut occ = 0u32;
    let mut coff = 0u32;
    for m in 0..6u32 {
        assert_eq!(l.mip_occ_rel[m as usize], occ, "occ rel mip {m}");
        assert_eq!(l.mip_coff_rel[m as usize], coff, "coff rel mip {m}");
        let v = 128u32 >> m;
        occ += 2 * v * v * occ_words_per_column_for_mip(m);
        coff += v * v + 1;
    }
    assert_eq!(l.occ_words_per_slot, occ);
    assert_eq!(l.offsets_words_per_slot, coff);

    // mip-0 occupancy stride is 2 × the historical vsid²·8 (tex +
    // solid bitmaps).
    assert_eq!(l.mip_occ_rel[1], 2 * 128 * 128 * 8);
    // The whole ladder is only ~1/7 larger than mip-0 alone
    // (geometric 1 + 1/8 + 1/64 + …) — here on the doubled base.
    assert!(l.occ_words_per_slot < 2 * 128 * 128 * 8 * 5 / 4);
}

#[test]
fn stride_leaves_room_over_the_densest_chunk() {
    let floor = COLORS_PER_CHUNK_WORDS as usize;
    assert_eq!(colors_stride_for(0), floor);
    assert_eq!(colors_stride_for(floor / 2), floor);
    // A chunk exactly at the floor still gets room to grow.
    assert_eq!(colors_stride_for(floor), floor + floor / 4);
    assert_eq!(colors_stride_for(72_126), 72_126 + 18_031);
}
