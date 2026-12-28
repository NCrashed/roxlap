use super::*;

/// kv6 → vox → parse → kv6: voxel positions and colours survive
/// exactly while the model has ≤ 255 distinct colours. The
/// brightness byte normalises to the neutral 0x80 on the way
/// back in (it belongs to lighting, not the editor).
#[test]
fn kv6_roundtrips_through_vox_export() {
    let source = Kv6::from_fn(5, 4, 6, |x, y, z| {
        ((x + y + z) % 3 != 0)
            .then(|| VoxColor(0x8000_0000 | (x << 16) | (y << 8) | (z + 40)).with_brightness(0x9a))
    });
    let vox = super::serialize(&VoxFile::from_kv6(&source));
    let back = &parse(&vox)
        .expect("self-authored vox parses")
        .to_kv6_models()[0];

    assert_eq!(
        (back.xsiz, back.ysiz, back.zsiz),
        (source.xsiz, source.ysiz, source.zsiz)
    );
    let key = |k: &Kv6| {
        let mut set = std::collections::BTreeSet::new();
        let mut cursor = 0usize;
        for x in 0..k.xsiz as usize {
            for y in 0..k.ysiz as usize {
                let n = k.ylen[x][y] as usize;
                for v in &k.voxels[cursor..cursor + n] {
                    set.insert((x as u32, y as u32, v.z, v.col & 0x00ff_ffff));
                }
                cursor += n;
            }
        }
        set
    };
    assert_eq!(key(back), key(&source), "positions + RGB round-trip");
}

/// More than 255 distinct colours: the export still parses,
/// every voxel maps to a non-empty palette index, and the
/// quantiser keeps the count inside the format limit.
#[test]
fn kv6_export_quantises_when_palette_overflows() {
    // 8x8x8 gradient = up to 512 distinct colours.
    let source = Kv6::from_fn(8, 8, 8, |x, y, z| {
        Some(VoxColor(
            0x8000_0000 | ((x * 32) << 16) | ((y * 32) << 8) | (z * 32 + (x & 1)),
        ))
    });
    let file = VoxFile::from_kv6(&source);
    let vox = super::serialize(&file);
    let parsed = parse(&vox).expect("quantised vox parses");
    let m = &parsed.models[0];
    assert_eq!(m.voxels.len(), 8 * 8 * 8 - hollow_count(&source));
    for &(_, _, _, i) in &m.voxels {
        assert_ne!(i, 0, "no voxel maps to the empty slot");
    }
}

/// `from_fn` culls enclosed voxels; the gradient cube keeps only
/// its surface shell — mirror that here.
fn hollow_count(k: &Kv6) -> usize {
    let all = (k.xsiz * k.ysiz * k.zsiz) as usize;
    all - k.voxels.len()
}

/// Minimal `.vox` writer for the tests: header + MAIN + the given
/// raw chunks (each already including its 12-byte chunk header).
fn vox_bytes(chunks: &[Vec<u8>]) -> Vec<u8> {
    let children: usize = chunks.iter().map(Vec::len).sum();
    let mut out = Vec::new();
    out.extend_from_slice(b"VOX ");
    out.extend_from_slice(&150u32.to_le_bytes());
    out.extend_from_slice(b"MAIN");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&u32::try_from(children).unwrap().to_le_bytes());
    for c in chunks {
        out.extend_from_slice(c);
    }
    out
}

fn chunk(id: [u8; 4], content: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&id);
    out.extend_from_slice(&u32::try_from(content.len()).unwrap().to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(content);
    out
}

fn size_chunk(x: u32, y: u32, z: u32) -> Vec<u8> {
    let mut c = Vec::new();
    c.extend_from_slice(&x.to_le_bytes());
    c.extend_from_slice(&y.to_le_bytes());
    c.extend_from_slice(&z.to_le_bytes());
    chunk(*b"SIZE", &c)
}

fn xyzi_chunk(voxels: &[(u8, u8, u8, u8)]) -> Vec<u8> {
    let mut c = Vec::new();
    c.extend_from_slice(&u32::try_from(voxels.len()).unwrap().to_le_bytes());
    for &(x, y, z, i) in voxels {
        c.extend_from_slice(&[x, y, z, i]);
    }
    chunk(*b"XYZI", &c)
}

#[test]
fn parses_model_palette_and_converts_to_kv6() {
    // A 2x1x3 model: one voxel at MV (0, 0, 0) [bottom] and one at
    // (1, 0, 2) [top], with a custom palette making index 1 pure
    // red and index 2 pure green (ABGR entries).
    let mut rgba = Vec::new();
    rgba.extend_from_slice(&0xff00_00ffu32.to_le_bytes()); // file[0] → idx 1: red
    rgba.extend_from_slice(&0xff00_ff00u32.to_le_bytes()); // file[1] → idx 2: green
    rgba.extend_from_slice(&vec![0u8; 254 * 4]);
    let bytes = vox_bytes(&[
        size_chunk(2, 1, 3),
        xyzi_chunk(&[(0, 0, 0, 1), (1, 0, 2, 2)]),
        chunk(*b"RGBA", &rgba),
    ]);

    let file = parse(&bytes).expect("parses");
    assert_eq!(file.models.len(), 1);
    assert_eq!(file.palette[1], 0xff00_00ff);
    let kv6 = &file.to_kv6_models()[0];
    assert_eq!((kv6.xsiz, kv6.ysiz, kv6.zsiz), (2, 1, 3));
    assert_eq!(kv6.voxels.len(), 2);
    // z-up → z-down: MV z=0 (bottom) lands at kv6 z=2; MV z=2 at 0.
    let mut cols: Vec<(u32, u16)> = kv6.voxels.iter().map(|v| (v.col, v.z)).collect();
    cols.sort_unstable_by_key(|&(_, z)| z);
    assert_eq!(cols[0], (0x8000_ff00, 0), "green voxel on top");
    assert_eq!(cols[1], (0x80ff_0000, 2), "red voxel at the bottom");
}

#[test]
fn missing_rgba_falls_back_to_default_palette() {
    let bytes = vox_bytes(&[size_chunk(1, 1, 1), xyzi_chunk(&[(0, 0, 0, 1)])]);
    let file = parse(&bytes).expect("parses");
    assert_eq!(file.palette, DEFAULT_PALETTE);
    // Default index 1 is white → 0x80ffffff packed.
    assert_eq!(file.to_kv6_models()[0].voxels[0].col, 0x80ff_ffff);
}

#[test]
fn multi_model_files_yield_models_in_order() {
    let bytes = vox_bytes(&[
        size_chunk(1, 1, 1),
        xyzi_chunk(&[(0, 0, 0, 1)]),
        size_chunk(2, 2, 2),
        xyzi_chunk(&[(1, 1, 1, 3)]),
    ]);
    let file = parse(&bytes).expect("parses");
    assert_eq!(file.models.len(), 2);
    assert_eq!(file.models[1].size_x, 2);
}

#[test]
fn unknown_chunks_are_skipped() {
    let bytes = vox_bytes(&[
        chunk(*b"nTRN", &[0u8; 28]),
        size_chunk(1, 1, 1),
        xyzi_chunk(&[(0, 0, 0, 1)]),
        chunk(*b"MATL", &[1, 2, 3]),
    ]);
    assert_eq!(parse(&bytes).expect("parses").models.len(), 1);
}

// ---- QE.6b adversarial inputs: error, never panic/hang/bomb ----

#[test]
fn rejects_bad_magic_and_truncation() {
    assert!(matches!(parse(b"VOX"), Err(ParseError::TooSmall { .. })));
    assert!(matches!(
        parse(b"XVOX....."),
        Err(ParseError::BadMagic { .. })
    ));
    // Truncated mid-chunk-header is fine (trailing <12 bytes are
    // ignored); truncated CONTENT must error.
    let mut bytes = vox_bytes(&[size_chunk(1, 1, 1)]);
    bytes.truncate(bytes.len() - 4);
    assert!(matches!(
        parse(&bytes),
        Err(ParseError::BadChunkSize { .. } | ParseError::Truncated { .. })
    ));
}

#[test]
fn rejects_huge_declared_sizes_without_allocating() {
    // SIZE outside the spec cap → error, no 4-billion³ scratch grid.
    let bytes = vox_bytes(&[size_chunk(u32::MAX, 1, 1), xyzi_chunk(&[(0, 0, 0, 1)])]);
    assert!(matches!(
        parse(&bytes),
        Err(ParseError::BadModelSize { .. })
    ));
    // XYZI declaring u32::MAX voxels in a 8-byte chunk → error, no
    // 16 GiB with_capacity.
    let mut c = Vec::new();
    c.extend_from_slice(&u32::MAX.to_le_bytes());
    c.extend_from_slice(&[0, 0, 0, 1]);
    let bytes = vox_bytes(&[size_chunk(1, 1, 1), chunk(*b"XYZI", &c)]);
    assert!(matches!(
        parse(&bytes),
        Err(ParseError::BadVoxelCount { .. })
    ));
}

#[test]
fn rejects_orphan_xyzi_and_overrunning_chunk() {
    let bytes = vox_bytes(&[xyzi_chunk(&[(0, 0, 0, 1)])]);
    assert!(matches!(parse(&bytes), Err(ParseError::OrphanXyzi { .. })));

    // A chunk claiming more content than the file holds.
    let mut lying = Vec::new();
    lying.extend_from_slice(b"SIZE");
    lying.extend_from_slice(&u32::MAX.to_le_bytes());
    lying.extend_from_slice(&0u32.to_le_bytes());
    let bytes = vox_bytes(&[lying]);
    assert!(matches!(
        parse(&bytes),
        Err(ParseError::BadChunkSize { .. })
    ));
}

#[test]
fn out_of_size_voxels_are_dropped_not_oob() {
    let bytes = vox_bytes(&[size_chunk(1, 1, 1), xyzi_chunk(&[(5, 5, 5, 1)])]);
    let file = parse(&bytes).expect("parses");
    assert!(file.models[0].voxels.is_empty());
    assert!(file.to_kv6_models()[0].voxels.is_empty());
}

#[test]
fn short_chunks_do_not_consume_a_size_or_change_the_palette() {
    let mut bytes = vox_bytes(&[
        size_chunk(1, 1, 1),
        size_chunk(2, 3, 4),
        chunk(*b"SIZE", &[0; 11]),
        chunk(*b"XYZI", &[0; 3]),
        chunk(*b"RGBA", &[0; 1023]),
        xyzi_chunk(&[(1, 2, 3, 255)]),
    ]);
    // An incomplete next header is ignored, even after a complete model.
    bytes.extend_from_slice(&[0; 11]);
    let file = parse(&bytes).unwrap();
    assert_eq!(file.models.len(), 1);
    let m = &file.models[0];
    assert_eq!((m.size_x, m.size_y, m.size_z), (2, 3, 4));
    assert_eq!(m.voxels, [(1, 2, 3, 255)]);
    assert_eq!(file.palette, DEFAULT_PALETTE);
}

#[test]
fn child_chunks_follow_their_parents_content() {
    let children = [size_chunk(1, 1, 1), xyzi_chunk(&[])].concat();
    let mut parent = chunk(*b"PACK", &[0; 4]);
    parent[8..12].copy_from_slice(&(children.len() as u32).to_le_bytes());
    parent.extend(children);
    let mut bytes = vox_bytes(&[parent]);
    bytes[4..8].copy_from_slice(&200u32.to_le_bytes());
    let file = parse(&bytes).unwrap();
    assert_eq!(file.models.len(), 1);
    assert!(file.models[0].voxels.is_empty());
    let at = bytes.len();
    bytes.extend(xyzi_chunk(&[]));
    assert_eq!(parse(&bytes).unwrap_err(), ParseError::OrphanXyzi { at });
}

#[test]
fn each_dimension_accepts_only_one_through_256() {
    for n in [0, 257] {
        for [x, y, z] in [[n, 1, 1], [1, n, 1], [1, 1, n]] {
            let bytes = vox_bytes(&[size_chunk(x, y, z)]);
            assert_eq!(
                parse(&bytes).unwrap_err(),
                ParseError::BadModelSize { x, y, z }
            );
        }
    }
    let bytes = vox_bytes(&[
        size_chunk(256, 256, 256),
        xyzi_chunk(&[(255, 255, 255, 255)]),
    ]);
    assert_eq!(
        parse(&bytes).unwrap().models[0].voxels,
        [(255, 255, 255, 255)]
    );
}

#[test]
fn only_declared_records_inside_each_axis_survive() {
    let mut records = vec![6, 0, 0, 0];
    for voxel in [
        [0, 0, 0, 0],
        [1, 2, 3, 4],
        [2, 0, 0, 1],
        [0, 3, 0, 2],
        [0, 0, 4, 3],
        [1, 2, 3, 5],
        [0, 1, 1, 6],
    ] {
        records.extend(voxel);
    }
    let bytes = vox_bytes(&[size_chunk(2, 3, 4), chunk(*b"XYZI", &records)]);
    let file = parse(&bytes).unwrap();
    assert_eq!(
        file.models[0].voxels,
        [(0, 0, 0, 0), (1, 2, 3, 4), (1, 2, 3, 5)]
    );
    let back = &file.to_kv6_models()[0];
    assert_eq!(back.voxels.len(), 1);
    assert_eq!(back.voxels[0].col, 0x80ff_ff33);
}

#[test]
fn incomplete_record_cannot_borrow_from_the_next_chunk() {
    let bytes = vox_bytes(&[
        size_chunk(2, 2, 2),
        chunk(*b"XYZI", &[2, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]),
        size_chunk(1, 1, 1),
    ]);
    assert_eq!(
        parse(&bytes).unwrap_err(),
        ParseError::BadVoxelCount {
            declared: 2,
            room_for: 1
        }
    );
}

#[test]
fn errors_identify_the_bad_header_and_keep_the_file_offset() {
    assert_eq!(
        parse(b"VOX \x96\0\0").unwrap_err(),
        ParseError::TooSmall { got: 7 }
    );
    assert_eq!(
        parse(b"ABCDxxxx").unwrap_err(),
        ParseError::BadMagic { got: *b"ABCD" }
    );
    assert!(parse(b"VOX \x96\0\0\0").unwrap().models.is_empty());
    let mut bytes = vox_bytes(&[size_chunk(1, 1, 1)]);
    let at = bytes.len();
    // Even an unknown tag with exactly 12 bytes left is a complete header.
    bytes.extend_from_slice(b"ABCD\x01\0\0\0\0\0\0\0");
    let err = parse(&bytes).unwrap_err();
    assert_eq!(err, ParseError::BadChunkSize { id: *b"ABCD", at });
    assert_eq!(
        err.to_string(),
        "vox: chunk [65, 66, 67, 68] at 44 overruns the file"
    );
}

#[test]
fn last_palette_wins_and_the_unused_entry_stays_empty() {
    let mut rgba = vec![0; 1024];
    rgba[..4].copy_from_slice(&[1, 2, 3, 4]);
    rgba[1016..].copy_from_slice(&[5, 6, 7, 8, 9, 10, 11, 12]);
    let bytes = vox_bytes(&[chunk(*b"RGBA", &[42; 1024]), chunk(*b"RGBA", &rgba)]);
    let file = parse(&bytes).unwrap();
    assert_eq!(file.palette[0], 0);
    assert_eq!(file.palette[1], 0x0403_0201);
    assert_eq!(file.palette[255], 0x0807_0605);
}

#[test]
fn serialized_multiple_models_match_the_wire_format() {
    let mut rgba = vec![0; 1024];
    rgba[..4].copy_from_slice(&[10, 20, 30, 40]);
    rgba[1016..1020].copy_from_slice(&[50, 60, 70, 80]);
    let bytes = vox_bytes(&[
        size_chunk(2, 3, 4),
        xyzi_chunk(&[(0, 1, 2, 1), (1, 2, 3, 255)]),
        size_chunk(1, 1, 1),
        xyzi_chunk(&[]),
        chunk(*b"RGBA", &rgba),
    ]);
    let mut file = parse(&bytes).unwrap();
    file.palette[0] = u32::MAX;
    assert_eq!(serialize(&file), bytes);
}

#[test]
fn all_255_palette_slots_keep_first_seen_order_and_exact_rgb() {
    let kv6 = Kv6::from_fn(256, 1, 1, |x, _, _| {
        Some(VoxColor::rgb(7, 9, (x % 255) as u8).with_brightness(x as u8))
    });
    let file = VoxFile::from_kv6(&kv6);
    for (i, &(_, _, _, slot)) in file.models[0].voxels.iter().enumerate() {
        assert_eq!(usize::from(slot), i % 255 + 1);
        assert_eq!(
            file.palette[slot as usize].to_le_bytes(),
            [7, 9, (i % 255) as u8, 255]
        );
    }
}

#[test]
fn quantized_palette_keeps_frequent_colours_and_breaks_ties_by_rgb() {
    // All 256 buckets occur once. The last occurs twice, with different
    // low bits. The omitted bucket is equally close to two kept blues.
    let kv6 = Kv6::from_fn(129, 2, 1, |x, y, _| {
        let i = 2 * x + y;
        (i <= 256).then(|| {
            let i = i.min(255);
            VoxColor::rgb(3, (i / 64 * 4) as u8, (i % 64 * 4) as u8 + y as u8)
        })
    });
    let file = VoxFile::from_kv6(&kv6);
    assert_eq!(file.palette[1].to_le_bytes(), [0, 12, 252, 255]);
    assert_eq!(file.palette[2].to_le_bytes(), [0, 0, 0, 255]);
    assert_eq!(file.palette[255].to_le_bytes(), [0, 12, 244, 255]);
    assert_eq!(file.models[0].voxels[254].3, 1);
    assert_eq!(file.models[0].voxels[255].3, 1);
    assert_eq!(file.models[0].voxels[256].3, 1);
}

#[test]
fn diagnostics_include_the_offending_values() {
    let truncated = ParseError::from(OutOfBounds { at: 20, need: 4 });
    assert_eq!(truncated.to_string(), "vox: truncated (need 4 bytes at 20)");
    for (bytes, detail) in [
        (b"VOX".to_vec(), "3 bytes"),
        (b"ABCDxxxx".to_vec(), "[65, 66, 67, 68]"),
        (
            vox_bytes(&[size_chunk(1, 257, 3)]),
            "1x257x3 outside 1..=256",
        ),
        (vox_bytes(&[xyzi_chunk(&[])]), "XYZI at 20 without a SIZE"),
        (
            vox_bytes(&[
                size_chunk(1, 1, 1),
                chunk(*b"XYZI", &[2, 0, 0, 0, 0, 0, 0, 1]),
            ]),
            "declares 2 voxels, room for 1",
        ),
    ] {
        let message = parse(&bytes).unwrap_err().to_string();
        assert!(message.contains(detail), "{message}");
    }
}

#[test]
fn converting_a_hand_built_model_skips_empty_and_out_of_bounds_voxels() {
    let model = VoxModel {
        size_x: 2,
        size_y: 2,
        size_z: 2,
        voxels: vec![
            (0, 0, 0, 1),
            (0, 0, 0, 0),
            (2, 0, 0, 3),
            (0, 2, 0, 3),
            (0, 0, 2, 3),
        ],
    };
    let kv6 = model.to_kv6(&DEFAULT_PALETTE);
    assert_eq!(kv6.voxels.len(), 1);
    let v = kv6.voxels[0];
    assert_eq!((v.z, v.col), (1, 0x80ff_ffff));
}

#[test]
fn quantisation_can_merge_256_colours_into_fewer_than_255_slots() {
    let mut kv6 = Kv6::from_fn(256, 1, 1, |x, _, _| Some(VoxColor::rgb(7, 9, x as u8)));
    // A trailing voxel outside the column runs must not affect the palette.
    kv6.voxels.push(kv6.voxels[255]);
    let file = VoxFile::from_kv6(&kv6);
    assert_eq!(file.models[0].voxels.len(), 256);
    assert_eq!(file.palette[64].to_le_bytes(), [4, 8, 252, 255]);
    assert!(file.palette[65..].iter().all(|&entry| entry == 0));
    for (i, &(_, _, _, slot)) in file.models[0].voxels.iter().enumerate() {
        assert_eq!(usize::from(slot), i / 4 + 1);
    }
}

#[test]
fn nearest_palette_slot_weights_green_and_blue_equally() {
    // All buckets occur once. White falls just outside the palette.
    // The two nearest entries differ by four in green or blue, so
    // the lower RGB (green reduced) wins.
    let kv6 = Kv6::from_fn(256, 1, 1, |x, _, _| {
        Some(match x {
            253 => VoxColor::rgb(252, 248, 252),
            254 => VoxColor::rgb(252, 252, 248),
            255 => VoxColor::rgb(252, 252, 252),
            _ => VoxColor::rgb(0, (x / 64 * 4) as u8, (x % 64 * 4) as u8),
        })
    });
    let file = VoxFile::from_kv6(&kv6);
    let slot = file.models[0].voxels[255].3;
    assert_eq!(
        file.palette[usize::from(slot)].to_le_bytes(),
        [252, 248, 252, 255]
    );
}

#[test]
fn export_rejects_models_without_a_vox_form() {
    let bad_size = |x, y, z| Some(super::ExportError::BadModelSize { x, y, z });
    let export = |kv6: &Kv6| VoxFile::try_from_kv6(kv6).err();
    let model = |x, y, z| Kv6::solid_box(x, y, z, VoxColor(0x8012_3456));
    assert_eq!(export(&model(256, 1, 256)), None);
    assert_eq!(export(&model(257, 1, 1)), bad_size(257, 1, 1));
    assert_eq!(export(&model(1, 1, 257)), bad_size(1, 1, 257));
    assert_eq!(export(&model(1, 0, 1)), bad_size(1, 0, 1));

    let broken: [fn(&mut Kv6); 4] = [
        |k| k.voxels[0].z = 2,
        |k| k.voxels.truncate(1),
        |k| k.ylen.truncate(1),
        |k| k.ylen[0].push(0),
    ];
    for (i, damage) in broken.into_iter().enumerate() {
        let mut kv6 = model(2, 2, 2);
        damage(&mut kv6);
        assert_eq!(export(&kv6), Some(super::ExportError::BadColumns), "{i}");
    }
}
