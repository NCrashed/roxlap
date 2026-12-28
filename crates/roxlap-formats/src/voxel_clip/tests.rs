use super::*;

use crate::color::VoxColor;

/// Build a full frame from a dense `solid(x,y,z) -> Option<color>`
/// closure (the authoring shape demiurg / the encoder will use).
fn frame_from_fn(dims: [u32; 3], fill: impl Fn(u32, u32, u32) -> Option<VoxColor>) -> VoxelFrame {
    let owpc = occ_words_per_col(dims) as usize;
    let cols = (dims[0] as usize) * (dims[1] as usize);
    let mut occupancy = vec![0u32; cols * owpc];
    let mut color_offsets = vec![0u32; cols + 1];
    let mut colors = Vec::new();
    for y in 0..dims[1] {
        for x in 0..dims[0] {
            let col = (x + y * dims[0]) as usize;
            color_offsets[col] = colors.len() as u32;
            for z in 0..dims[2] {
                if let Some(c) = fill(x, y, z) {
                    occupancy[col * owpc + (z >> 5) as usize] |= 1u32 << (z & 31);
                    colors.push(c.0);
                }
            }
        }
    }
    color_offsets[cols] = colors.len() as u32;
    VoxelFrame {
        occupancy,
        colors,
        color_offsets,
    }
}

/// A small flame-ish clip: a flickering blob whose top voxel toggles
/// per frame (so most columns are static, a few change — the diff
/// codec's target).
fn flame_clip(
    dims: [u32; 3],
    n_frames: u32,
    keyframe_interval: u32,
) -> (VoxelClip, Vec<VoxelFrame>) {
    let frames: Vec<VoxelFrame> = (0..n_frames)
        .map(|fi| {
            frame_from_fn(dims, |x, y, z| {
                let cx = dims[0] / 2;
                let cy = dims[1] / 2;
                // a static stem in the centre column
                let stem = x == cx && y == cy && z < dims[2] - 2;
                // a flickering tip whose height depends on the frame
                let tip = x == cx && y == cy && z == dims[2] - 2 - (fi % 2);
                if stem || tip {
                    Some(VoxColor(0x80FF_8000 | (fi & 0xF))) // vary low bits per frame
                } else {
                    None
                }
            })
        })
        .collect();
    let clip = VoxelClip::from_frames(
        dims,
        [
            dims[0] as f32 * 0.5,
            dims[1] as f32 * 0.5,
            dims[2] as f32 * 0.5,
        ],
        1.0,
        LoopMode::Loop,
        &frames,
        &[],
        33,
        keyframe_interval,
    );
    (clip, frames)
}

#[test]
fn occ_words_per_col_matches_sprite_model() {
    assert_eq!(occ_words_per_col([8, 8, 1]), 1);
    assert_eq!(occ_words_per_col([8, 8, 32]), 1);
    assert_eq!(occ_words_per_col([8, 8, 33]), 2);
    assert_eq!(occ_words_per_col([8, 8, 256]), 8);
}

#[test]
fn frame_validate_catches_mismatch() {
    let dims = [4, 4, 8];
    let mut f = frame_from_fn(dims, |x, y, z| {
        (x == 0 && y == 0 && z < 3).then_some(VoxColor(0x8000_00FF))
    });
    assert!(f.validate(dims).is_ok());
    // Corrupt column 0: clear one occupancy bit but keep its colour run
    // (popcount 2 ≠ run 3).
    f.occupancy[0] &= !1u32;
    assert!(matches!(
        f.validate(dims),
        Err(FrameError::OccupancyColorMismatch(0))
    ));
}

#[test]
fn validation_reports_the_first_invalid_colour_run() {
    let dims = [3, 1, 33];
    let mut frame = frame_from_fn(dims, |x, _, z| {
        (x != 1 && z == 32).then_some(VoxColor(0x8012_3456))
    });
    assert_eq!(frame.validate(dims), Ok(()));
    for (offsets, expected) in [
        (vec![0, 1, 2], FrameError::OffsetsLen),
        (vec![1, 1, 1, 2], FrameError::OffsetsBounds),
        (vec![0, 1, 1, 3], FrameError::OffsetsBounds),
        (vec![0, 1, 0, 2], FrameError::OffsetsMonotonic),
        (vec![0, 1, 2, 2], FrameError::OccupancyColorMismatch(1)),
        (vec![0, 2, 1, 2], FrameError::OccupancyColorMismatch(0)),
    ] {
        frame.color_offsets = offsets;
        assert_eq!(frame.validate(dims), Err(expected));
    }
}

#[test]
fn sparse_directions_follow_colour_order_across_words_and_columns() {
    let dims = [3, 2, 65];
    // Listed in colour order. Use coordinates directly for neighbour queries.
    let points = [
        [0, 0, 0],
        [0, 0, 31],
        [0, 0, 32],
        [0, 0, 64],
        [1, 0, 1],
        [1, 0, 31],
        [1, 0, 63],
        [2, 0, 64],
        [0, 1, 0],
        [0, 1, 32],
        [2, 1, 0],
        [2, 1, 64],
    ];
    let solid = |x, y, z| points.contains(&[x, y, z]);
    let frame = frame_from_fn(dims, |x, y, z| {
        solid(x.into(), y.into(), z.into()).then_some(VoxColor(0x8000_0000 | z))
    });
    let expected = points.map(|[x, y, z]| u32::from(surface_dir(&solid, x, y, z)));
    assert_eq!(frame.dirs(dims), expected);
    let kv = frame.to_kv6(dims, [0.0; 3]);
    assert_eq!(kv.xlen, [6, 3, 3]);
    assert_eq!(kv.ylen, [vec![4, 2], vec![3, 0], vec![1, 2]]);
    assert!(kv.voxels.iter().all(|v| v.vis == 63 && v.dir == 0));
    assert_eq!(VoxelFrame::from_kv6(&kv), frame);
    let stats = pad_stats(dims, &[frame]);
    assert_eq!(stats.content_dims, dims);
    assert_eq!(stats.solid_voxels, points.len() as u64);
}

#[test]
fn column_walk_ignores_padding_bits_and_stats_skip_short_columns() {
    let dims = [1, 1, 33];
    let mut frame = frame_from_fn(dims, |_, _, z| (z == 32).then_some(VoxColor(0x8012_3456)));
    let expected = frame.dirs(dims);
    frame.occupancy[1] |= 2; // z = 33 is outside the clip
    frame.colors.push(0x8000_0000);
    frame.color_offsets[1] += 1;
    assert_eq!(frame.dirs(dims), expected);
    let kv = frame.to_kv6(dims, [0.0; 3]);
    assert_eq!(kv.voxels.len(), 1);
    assert_eq!(kv.voxels[0].z, 32);
    let stats = pad_stats([2, 1, 33], &[frame]); // second column missing
    assert_eq!(stats.solid_voxels, 1);
    assert_eq!(stats.content_dims, [1; 3]);
}

#[test]
fn decode_reconstructs_every_frame() {
    let dims = [9, 9, 40];
    let (clip, original) = flame_clip(dims, 8, 4);
    let decoded = clip.decode().expect("decode");
    assert_eq!(decoded.frame_count(), original.len());
    for (i, (got, want)) in decoded.frames.iter().zip(&original).enumerate() {
        assert_eq!(got, want, "frame {i} mismatch");
        // dirs are parallel to colours.
        assert_eq!(
            decoded.dirs[i].len(),
            got.colors.len(),
            "frame {i} dirs len"
        );
    }
}

#[test]
fn diff_frames_are_smaller_than_keyframes() {
    let dims = [9, 9, 40];
    let (clip, _) = flame_clip(dims, 8, 0); // only frame 0 is a key
    let keys = clip
        .frames
        .iter()
        .filter(|f| matches!(f, EncodedFrame::Key(_)))
        .count();
    assert_eq!(keys, 1, "keyframe_interval=0 ⇒ exactly one keyframe");
    // Every non-key frame touches only a handful of columns (the tip),
    // far fewer than the dims[0]*dims[1] columns a keyframe rewrites.
    for f in &clip.frames {
        if let EncodedFrame::Delta(changed) = f {
            assert!(
                changed.len() < (dims[0] * dims[1]) as usize,
                "delta should be sparse, got {} columns",
                changed.len()
            );
        }
    }
}

#[test]
fn serialize_parse_round_trips() {
    let dims = [9, 9, 40];
    let (clip, _) = flame_clip(dims, 8, 4);
    let bytes = clip.serialize();
    let parsed = VoxelClip::parse(&bytes).expect("parse");
    assert_eq!(parsed, clip);
    // Re-serialise is byte-identical.
    assert_eq!(parsed.serialize(), bytes);
    // And it still decodes to the same frames.
    let a = clip.decode().expect("decode a");
    let b = parsed.decode().expect("decode b");
    assert_eq!(a.frames, b.frames);
}

#[test]
fn durations_default_when_time_chunk_absent() {
    let dims = [4, 4, 8];
    let (clip, _) = flame_clip(dims, 4, 2);
    assert!(clip.durations.is_empty());
    let decoded = clip.decode().expect("decode");
    assert_eq!(decoded.durations, vec![33; 4]);
    assert_eq!(decoded.total_ms(), 33 * 4);
}

#[test]
fn explicit_durations_round_trip() {
    let dims = [4, 4, 8];
    let frames: Vec<VoxelFrame> = (0..3)
        .map(|fi| {
            frame_from_fn(dims, move |x, y, z| {
                (x == 0 && y == 0 && z == fi).then_some(VoxColor(0x8011_2233))
            })
        })
        .collect();
    let clip = VoxelClip::from_frames(
        dims,
        [0.0; 3],
        1.0,
        LoopMode::Once,
        &frames,
        &[10, 20, 30],
        33,
        0,
    );
    let parsed = VoxelClip::parse(&clip.serialize()).expect("parse");
    assert_eq!(parsed.durations, vec![10, 20, 30]);
    assert_eq!(parsed.decode().unwrap().durations, vec![10, 20, 30]);
    assert_eq!(parsed.loop_mode, LoopMode::Once);
}

#[test]
fn unknown_chunks_preserved() {
    let dims = [4, 4, 8];
    let (mut clip, _) = flame_clip(dims, 2, 0);
    clip.extra_chunks.push((*b"XTRA", vec![1, 2, 3, 4, 5]));
    let parsed = VoxelClip::parse(&clip.serialize()).expect("parse");
    assert_eq!(parsed.extra_chunks, vec![(*b"XTRA", vec![1, 2, 3, 4, 5])]);
}

#[test]
fn bad_magic_and_version_rejected() {
    let dims = [4, 4, 8];
    let (clip, _) = flame_clip(dims, 2, 0);
    let mut bytes = clip.serialize();
    let good = bytes.clone();
    bytes[0] = b'X';
    assert!(matches!(
        VoxelClip::parse(&bytes),
        Err(ParseError::BadMagic { .. })
    ));
    let mut v = good.clone();
    v[4] = 9; // version low byte
    assert!(matches!(
        VoxelClip::parse(&v),
        Err(ParseError::UnsupportedVersion(_))
    ));
}

#[test]
fn frame_at_honours_loop_modes() {
    // 3 frames, 10 ms each (total 30).
    let dims = [4, 4, 8];
    let frames: Vec<VoxelFrame> = (0..3)
        .map(|fi| {
            frame_from_fn(dims, move |x, y, z| {
                (x == 0 && y == 0 && z == fi).then_some(VoxColor(0x8011_2233))
            })
        })
        .collect();
    let mk = |mode| {
        VoxelClip::from_frames(dims, [0.0; 3], 1.0, mode, &frames, &[10, 10, 10], 33, 0)
            .decode()
            .unwrap()
    };

    let loop_c = mk(LoopMode::Loop);
    assert_eq!(loop_c.frame_at(0), 0);
    assert_eq!(loop_c.frame_at(9), 0);
    assert_eq!(loop_c.frame_at(10), 1);
    assert_eq!(loop_c.frame_at(25), 2);
    assert_eq!(loop_c.frame_at(30), 0, "wraps at total");
    assert_eq!(loop_c.frame_at(45), 1);

    let once = mk(LoopMode::Once);
    assert_eq!(once.frame_at(25), 2);
    assert_eq!(once.frame_at(1000), 2, "holds the last frame");

    let ping = mk(LoopMode::PingPong);
    assert_eq!(ping.frame_at(5), 0);
    assert_eq!(ping.frame_at(25), 2);
    assert_eq!(ping.frame_at(35), 2, "mirror: 35→ frame 2");
    assert_eq!(ping.frame_at(55), 0, "mirror back to 0 near 2·total");
}

#[test]
fn delta_before_key_rejected() {
    let dims = [4, 4, 8];
    let clip = VoxelClip {
        dims,
        pivot: [0.0; 3],
        voxel_world_size: 1.0,
        loop_mode: LoopMode::Loop,
        default_frame_ms: 33,
        frames: vec![EncodedFrame::Delta(Vec::new())],
        durations: Vec::new(),
        extra_chunks: Vec::new(),
    };
    assert!(matches!(clip.decode(), Err(DecodeError::DeltaBeforeKey)));
}

// ---- VCL.1: .kv6 → VoxelFrame / VoxelClip import ----------------------

/// A fill whose every solid voxel is isolated (no 6-neighbour solid),
/// so `Kv6::from_fn` (surface-only) keeps all of them — letting the
/// import be compared against the all-voxels `frame_from_fn` reference.
/// Spaced on even coords; the colour encodes `(x, y, z)`.
fn isolated_fill(x: u32, y: u32, z: u32) -> Option<crate::color::VoxColor> {
    (x.is_multiple_of(2) && y.is_multiple_of(2) && z.is_multiple_of(2)).then_some(
        crate::color::VoxColor(0x8000_0000 | (x << 16) | (y << 8) | z),
    )
}

#[test]
fn from_kv6_matches_dense_reference() {
    // Non-square xy exercises the x-major→x-fastest re-index; z = 41
    // (> 32) exercises the 2-word occupancy column.
    let dims = [3u32, 2, 41];
    let kv6 = Kv6::from_fn(dims[0], dims[1], dims[2], isolated_fill);
    let imported = VoxelFrame::from_kv6(&kv6);
    let expected = frame_from_fn(dims, isolated_fill);
    assert_eq!(imported, expected);
    imported.validate(dims).expect("imported frame is valid");
}

#[test]
fn from_kv6_packs_z_across_word_boundary() {
    // A single 1×1 column with voxels straddling the 32-bit word split.
    let kv6 = Kv6::from_fn(1, 1, 41, |_, _, z| match z {
        0 => Some(VoxColor(0x80FF_0000)),
        5 => Some(VoxColor(0x8000_FF00)),
        33 => Some(VoxColor(0x8000_00FF)),
        40 => Some(VoxColor(0x80FF_FF00)),
        _ => None,
    });
    let f = VoxelFrame::from_kv6(&kv6);
    // owpc = 2; word0 bits 0,5; word1 bits 1 (=33-32), 8 (=40-32).
    assert_eq!(f.occupancy, vec![(1 << 0) | (1 << 5), (1 << 1) | (1 << 8)]);
    // Colours ascending z.
    assert_eq!(
        f.colors,
        vec![0x80FF_0000, 0x8000_FF00, 0x8000_00FF, 0x80FF_FF00]
    );
    assert_eq!(f.color_offsets, vec![0, 4]);
    f.validate([1, 1, 41]).expect("valid");
}

#[test]
fn from_kv6_frames_round_trips_through_clip() {
    let dims = [2u32, 2, 3];
    // Two full xy layers at different z's — every voxel surface-exposed.
    let ka = Kv6::from_fn(dims[0], dims[1], dims[2], |_, _, z| {
        (z == 0).then_some(VoxColor(0x80FF_0000))
    });
    let kb = Kv6::from_fn(dims[0], dims[1], dims[2], |_, _, z| {
        (z == 2).then_some(VoxColor(0x8000_FF00))
    });
    let clip = VoxelClip::from_kv6_frames(
        &[ka.clone(), kb.clone()],
        2.0,
        LoopMode::Loop,
        &[100, 200],
        0,
        0,
    )
    .expect("import");
    assert_eq!(clip.dims, dims);
    assert_eq!(clip.voxel_world_size, 2.0);
    assert_eq!(clip.pivot, [ka.xpiv, ka.ypiv, ka.zpiv]);
    assert_eq!(clip.durations, vec![100, 200]);

    let decoded = clip.decode().expect("decode");
    assert_eq!(decoded.frames.len(), 2);
    assert_eq!(decoded.frames[0], VoxelFrame::from_kv6(&ka));
    assert_eq!(decoded.frames[1], VoxelFrame::from_kv6(&kb));
}

#[test]
fn from_kv6_frames_rejects_empty() {
    let err = VoxelClip::from_kv6_frames(&[], 1.0, LoopMode::Loop, &[], 50, 0)
        .expect_err("empty must fail");
    assert_eq!(err, Kv6ImportError::Empty);
}

#[test]
fn from_kv6_frames_rejects_dims_mismatch() {
    let ka = Kv6::from_fn(2, 2, 2, |_, _, z| (z == 0).then_some(VoxColor(0x80FF_FFFF)));
    let kb = Kv6::from_fn(3, 2, 2, |_, _, z| (z == 0).then_some(VoxColor(0x80FF_FFFF)));
    let err = VoxelClip::from_kv6_frames(&[ka, kb], 1.0, LoopMode::Loop, &[], 50, 0)
        .expect_err("mismatch must fail");
    assert_eq!(
        err,
        Kv6ImportError::DimsMismatch {
            frame: 1,
            dims: [3, 2, 2],
            expected: [2, 2, 2],
        }
    );
}

#[test]
fn to_kv6_inverts_from_kv6() {
    // Solid below a per-column threshold (interior + surface voxels), a
    // z-run crossing the 32-bit word boundary, distinct colours.
    let dims = [3u32, 2, 40];
    let frame = frame_from_fn(dims, |x, y, z| {
        (z <= (x + y) * 6 + 3).then_some(VoxColor(0x8000_0000 | (z << 8) | (x * 16 + y)))
    });
    let kv6 = frame.to_kv6(dims, [1.0, 0.5, 20.0]);
    assert_eq!([kv6.xsiz, kv6.ysiz, kv6.zsiz], dims);
    assert_eq!([kv6.xpiv, kv6.ypiv, kv6.zpiv], [1.0, 0.5, 20.0]);
    // from_kv6 ∘ to_kv6 reproduces occupancy + colours exactly.
    assert_eq!(VoxelFrame::from_kv6(&kv6), frame);
}

#[test]
fn voxel_frame_dirs_match_decoded() {
    // `VoxelFrame::dirs` (used by the single-frame edit) must equal the
    // dirs `decode` caches (the register path), so an edited frame's GPU
    // model is identical to a freshly-registered one.
    let dims = [4u32, 3, 8];
    let frame = frame_from_fn(dims, |x, y, z| {
        (z <= x + y).then_some(VoxColor(0x80FF_0000))
    });
    let clip = VoxelClip::from_frames(
        dims,
        [0.0; 3],
        1.0,
        LoopMode::Loop,
        std::slice::from_ref(&frame),
        &[],
        33,
        0,
    );
    let decoded = clip.decode().unwrap();
    assert_eq!(frame.dirs(dims), decoded.dirs[0]);
}

// ---- compression (v2 per-chunk deflate) -------------------------------

#[test]
fn compressed_clip_round_trips_and_shrinks() {
    // A fully-solid frame: every occupancy word all-set, one repeated
    // colour — maximally compressible.
    let dims = [16u32, 16, 32];
    let frame = frame_from_fn(dims, |_, _, _| Some(VoxColor(0x80AB_CDEF)));
    let clip = VoxelClip::from_frames(
        dims,
        [8.0, 8.0, 16.0],
        1.0,
        LoopMode::Loop,
        &[frame],
        &[],
        33,
        0,
    );
    let bytes = clip.serialize();
    // The colour run alone is 16·16·32·4 = 32 KiB raw; deflate of a
    // single repeated colour collapses the whole file far under that.
    let raw_colors_bytes = (dims[0] * dims[1] * dims[2]) as usize * 4;
    assert!(
        bytes.len() < raw_colors_bytes / 4,
        "expected compression: {} serialized bytes vs {raw_colors_bytes} raw colour bytes",
        bytes.len(),
    );
    // Version is 2 and round-trips through parse byte-for-byte (deflate
    // is deterministic).
    assert_eq!(&bytes[4..6], &2u16.to_le_bytes());
    let parsed = VoxelClip::parse(&bytes).expect("parse");
    assert_eq!(parsed, clip);
    assert_eq!(parsed.serialize(), bytes);
}

/// Serialize a keyframe-only clip in the pre-v2 (v1) byte form: no
/// per-chunk `flags` byte, every payload raw.
fn serialize_v1(clip: &VoxelClip) -> Vec<u8> {
    fn chunk(out: &mut Vec<u8>, tag: [u8; 4], payload: &[u8]) {
        out.extend_from_slice(&tag);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
    }
    fn u32_vec(out: &mut Vec<u8>, v: &[u32]) {
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        for w in v {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"RVCL");
    out.extend_from_slice(&1u16.to_le_bytes());

    let mut meta = Vec::new();
    for v in clip.dims {
        meta.extend_from_slice(&v.to_le_bytes());
    }
    for v in clip.pivot {
        meta.extend_from_slice(&v.to_le_bytes());
    }
    meta.extend_from_slice(&clip.voxel_world_size.to_le_bytes());
    meta.push(clip.loop_mode.to_u8());
    meta.extend_from_slice(&clip.default_frame_ms.to_le_bytes());
    meta.extend_from_slice(&(clip.frames.len() as u32).to_le_bytes());
    chunk(&mut out, *b"META", &meta);

    let mut frms = Vec::new();
    for ef in &clip.frames {
        let EncodedFrame::Key(f) = ef else {
            panic!("serialize_v1 test helper handles keyframes only");
        };
        frms.push(0); // keyframe
        u32_vec(&mut frms, &f.occupancy);
        u32_vec(&mut frms, &f.color_offsets);
        u32_vec(&mut frms, &f.colors);
    }
    chunk(&mut out, *b"FRMS", &frms);
    out
}

#[test]
fn legacy_v1_file_still_parses() {
    let dims = [2u32, 2, 3];
    let frame = frame_from_fn(dims, |_, _, z| (z == 0).then_some(VoxColor(0x80FF_0000)));
    let clip = VoxelClip::from_frames(dims, [0.0; 3], 1.0, LoopMode::Once, &[frame], &[], 50, 0);
    let v1 = serialize_v1(&clip);
    assert_eq!(&v1[4..6], &1u16.to_le_bytes(), "helper writes version 1");
    let parsed = VoxelClip::parse(&v1).expect("v1 must still parse");
    assert_eq!(parsed, clip);
}

// ---- StreamingClip (O(1-frame) seekable cursor) -----------------------

/// A 7-frame clip with a rising fill height + per-frame colour, so every
/// frame differs from its neighbour (non-trivial deltas) and frame 6's
/// height crosses the 32-bit occupancy word boundary. `keyframe_interval
/// = 3` ⇒ keyframes at 0/3/6, deltas between (exercises replay).
fn build_varied_clip() -> VoxelClip {
    let dims = [4u32, 3, 40];
    let frames: Vec<VoxelFrame> = (0..7u32)
        .map(|i| {
            let h = 5 + i * 5;
            frame_from_fn(dims, move |_x, _y, z| {
                (z < h).then_some(VoxColor(0x8000_0000 | (i * 0x10)))
            })
        })
        .collect();
    VoxelClip::from_frames(
        dims,
        [2.0, 1.5, 20.0],
        1.0,
        LoopMode::Loop,
        &frames,
        &[],
        33,
        3,
    )
}

#[test]
fn streaming_matches_decoded_forward_and_random() {
    let clip = build_varied_clip();
    let decoded = clip.decode().expect("decode");
    let mut stream = StreamingClip::new(&clip).expect("stream");
    assert_eq!(stream.frame_count(), decoded.frames.len());
    assert_eq!(stream.dims(), decoded.dims);
    assert_eq!(stream.pivot(), decoded.pivot);

    // Sequential forward (incremental stepping).
    for (i, want) in decoded.frames.iter().enumerate() {
        let got = stream.seek(i).expect("seek").clone();
        assert_eq!(&got, want, "frame {i} (forward)");
        assert_eq!(
            stream.current_dirs(),
            decoded.dirs[i].as_slice(),
            "dirs {i}"
        );
        assert_eq!(stream.current_index(), i);
    }
    // Random + backward order (keyframe replay).
    for &i in &[6usize, 0, 4, 1, 5, 2, 3, 0, 6] {
        let got = stream.seek(i).expect("seek").clone();
        assert_eq!(&got, &decoded.frames[i], "frame {i} (random)");
        assert_eq!(stream.current_dirs(), decoded.dirs[i].as_slice());
    }
}

#[test]
fn streaming_seek_clamps_past_end() {
    let clip = build_varied_clip();
    let decoded = clip.decode().unwrap();
    let mut stream = StreamingClip::new(&clip).unwrap();
    let last = decoded.frames.len() - 1;
    let got = stream.seek(999).unwrap().clone();
    assert_eq!(got, decoded.frames[last]);
    assert_eq!(stream.current_index(), last);
}

#[test]
fn streaming_rejects_empty_and_delta_first() {
    let dims = [1u32, 1, 1];
    let mk = |frames: Vec<EncodedFrame>| VoxelClip {
        dims,
        pivot: [0.0; 3],
        voxel_world_size: 1.0,
        loop_mode: LoopMode::Loop,
        default_frame_ms: 1,
        frames,
        durations: Vec::new(),
        extra_chunks: Vec::new(),
    };
    assert_eq!(
        StreamingClip::new(&mk(Vec::new())).map(|_| ()),
        Err(DecodeError::DeltaBeforeKey),
    );
    assert_eq!(
        StreamingClip::new(&mk(vec![EncodedFrame::Delta(Vec::new())])).map(|_| ()),
        Err(DecodeError::DeltaBeforeKey),
    );
}

// ---- pad diagnostics (R3, #5) -----------------------------------------

#[test]
fn pad_stats_tight_clip_is_not_wasteful() {
    // Content reaches both far corners → content bbox == dims.
    let dims = [8u32, 8, 8];
    let frame = frame_from_fn(dims, |x, y, z| {
        ((x == 0 && y == 0 && z == 0) || (x == 7 && y == 7 && z == 7))
            .then_some(VoxColor(0x80FF_FFFF))
    });
    let s = pad_stats(dims, std::slice::from_ref(&frame));
    assert_eq!(s.content_dims, dims);
    assert_eq!(s.solid_voxels, 2);
    assert!((s.pad_ratio() - 1.0).abs() < 1e-6);
    assert!(!s.is_wasteful());
}

#[test]
fn pad_stats_unions_offset_bounds_across_frames() {
    let dims = [7, 5, 65];
    let frames = [[5, 2, 64], [3, 3, 31]].map(|point| {
        frame_from_fn(dims, |x, y, z| {
            ([x, y, z] == point).then_some(VoxColor(0x8012_3456))
        })
    });
    let stats = pad_stats(dims, &frames);
    assert_eq!(stats.content_dims, [3, 2, 34]);
    assert_eq!(stats.solid_voxels, 2);
}

#[test]
fn pad_stats_padded_clip_is_wasteful() {
    // A 40³ bbox but content only in a 10³ corner across 3 frames.
    let dims = [40u32, 40, 40];
    let frames: Vec<VoxelFrame> = (0..3)
        .map(|_| {
            frame_from_fn(dims, |x, y, z| {
                (x < 10 && y < 10 && z < 10).then_some(VoxColor(0x80FF_0000))
            })
        })
        .collect();
    let s = pad_stats(dims, &frames);
    assert_eq!(s.content_dims, [10, 10, 10]);
    assert_eq!(s.solid_voxels, 3 * 1000);
    // 40³ / 10³ = 64.
    assert!((s.pad_ratio() - 64.0).abs() < 1e-3);
    assert!(s.is_wasteful());
}

#[test]
fn pad_stats_empty_clip_is_not_wasteful() {
    let dims = [4u32, 4, 4];
    let empty = frame_from_fn(dims, |_, _, _| None);
    let s = pad_stats(dims, std::slice::from_ref(&empty));
    assert_eq!(s.content_dims, [0, 0, 0]);
    assert_eq!(s.solid_voxels, 0);
    assert!((s.pad_ratio() - 1.0).abs() < 1e-6);
    assert!(!s.is_wasteful());
}

#[test]
fn decoded_clip_pad_stats_delegates() {
    let dims = [20u32, 4, 4];
    let frame = frame_from_fn(dims, |x, _, _| (x < 4).then_some(VoxColor(0x80FF_FFFF)));
    let clip = VoxelClip::from_frames(dims, [0.0; 3], 1.0, LoopMode::Loop, &[frame], &[], 33, 0);
    let s = clip.decode().unwrap().pad_stats();
    assert_eq!(s.content_dims, [4, 4, 4]);
    // 20·4·4 / 4·4·4 = 5.
    assert!((s.pad_ratio() - 5.0).abs() < 1e-3);
    assert!(s.is_wasteful());
}

// ---- auto keyframe heuristic (VCL.1) ----------------------------------

fn is_key(e: &EncodedFrame) -> bool {
    matches!(e, EncodedFrame::Key(_))
}
fn key_positions(clip: &VoxelClip) -> Vec<usize> {
    clip.frames
        .iter()
        .enumerate()
        .filter_map(|(i, e)| is_key(e).then_some(i))
        .collect()
}

#[test]
fn from_frames_auto_round_trips() {
    let dims = [4u32, 3, 40];
    let frames: Vec<VoxelFrame> = (0..7u32)
        .map(|i| {
            let h = 5 + i * 5;
            frame_from_fn(dims, move |_, _, z| {
                (z < h).then_some(VoxColor(0x8000_0000 | (i * 0x10)))
            })
        })
        .collect();
    let clip =
        VoxelClip::from_frames_auto(dims, [0.0; 3], 1.0, LoopMode::Loop, &frames, &[], 33, 0);
    // The key/delta choice never changes the decoded output.
    assert_eq!(clip.decode().unwrap().frames, frames);
    assert!(is_key(&clip.frames[0]), "frame 0 is always a keyframe");
}

#[test]
fn from_frames_auto_keyframes_scene_change_but_deltas_small_change() {
    let dims = [4u32, 4, 8];
    let a = frame_from_fn(dims, |_, _, z| (z < 4).then_some(VoxColor(0x80FF_0000)));
    // Fully different (every column's occupancy + colour changes).
    let scene_cut = frame_from_fn(dims, |_, _, z| (z >= 4).then_some(VoxColor(0x8000_FF00)));
    // `a` plus one extra voxel in a single column.
    let small = frame_from_fn(dims, |x, y, z| {
        ((z < 4) || (x == 0 && y == 0 && z == 4)).then_some(VoxColor(0x80FF_0000))
    });

    let cut = VoxelClip::from_frames_auto(
        dims,
        [0.0; 3],
        1.0,
        LoopMode::Loop,
        &[a.clone(), scene_cut],
        &[],
        33,
        0,
    );
    assert!(is_key(&cut.frames[1]), "scene change → keyframe");

    let tweak =
        VoxelClip::from_frames_auto(dims, [0.0; 3], 1.0, LoopMode::Loop, &[a, small], &[], 33, 0);
    assert!(!is_key(&tweak.frames[1]), "small change → delta");
}

#[test]
fn empty_frame_sequences_have_no_initial_keyframe() {
    for encode in [VoxelClip::from_frames, VoxelClip::from_frames_auto] {
        let clip = encode([1; 3], [0.0; 3], 1.0, LoopMode::Loop, &[], &[], 33, 2);
        assert!(clip.frames.is_empty());
        assert_eq!(VoxelClip::parse(&clip.serialize()).unwrap(), clip);
    }
}

#[test]
fn exact_cost_threshold_starts_a_new_gap_only_in_auto_mode() {
    let dims = [2, 1, 2];
    let a = frame_from_fn(dims, |_, _, _| None);
    let b = frame_from_fn(dims, |x, _, _| (x == 0).then_some(VoxColor(0x8012_3456)));
    // Frame 1 costs 6 words as a delta and 10 as a keyframe.
    let frames = [a, b.clone(), b.clone(), b];
    let encode = |auto, gap| {
        let build = if auto {
            VoxelClip::from_frames_auto
        } else {
            VoxelClip::from_frames
        };
        build(dims, [0.0; 3], 1.0, LoopMode::Loop, &frames, &[], 33, gap)
    };
    assert_eq!(key_positions(&encode(true, 2)), [0, 1, 3]);
    assert_eq!(key_positions(&encode(false, 2)), [0, 2]);
    assert_eq!(key_positions(&encode(false, 0)), [0]);
    assert_eq!(key_positions(&encode(true, 1)), [0, 1, 2, 3]);
}

#[test]
fn small_changes_to_only_colour_or_occupancy_stay_deltas() {
    let dims = [2, 1, 2];
    let first = frame_from_fn(dims, |_, _, z| (z == 0).then_some(VoxColor(0x8012_3456)));
    let mut recoloured = first.clone();
    recoloured.colors[1] = 0x8065_4321;
    let mut moved = recoloured.clone();
    moved.occupancy[0] = 2;
    let frames = [first, recoloured, moved];
    // Each change takes 5 words against a 10-word keyframe.
    let clip =
        VoxelClip::from_frames_auto(dims, [0.0; 3], 1.0, LoopMode::Loop, &frames, &[], 33, 0);
    assert_eq!(key_positions(&clip), [0]);
    assert_eq!(clip.decode().unwrap().frames, frames);
}

#[test]
#[should_panic(expected = "frame 1 invalid: OccupancyLen")]
fn invalid_frame_is_reported_before_duration_mismatch() {
    let dims = [1; 3];
    let frame = frame_from_fn(dims, |_, _, _| None);
    let mut bad = frame.clone();
    bad.occupancy.clear();
    let _ = VoxelClip::from_frames_auto(
        dims,
        [0.0; 3],
        1.0,
        LoopMode::Loop,
        &[frame, bad],
        &[15],
        33,
        1,
    );
}

#[test]
#[should_panic(expected = "durations must be empty or one per frame")]
fn durations_must_match_the_frame_count() {
    let _ = VoxelClip::from_frames([1; 3], [0.0; 3], 1.0, LoopMode::Loop, &[], &[15], 33, 1);
}

#[test]
fn from_frames_auto_gap_caps_keyframe_spacing() {
    let dims = [2u32, 2, 4];
    let f = frame_from_fn(dims, |_, _, z| (z < 2).then_some(VoxColor(0x80FF_FFFF)));
    let frames = vec![f; 7]; // identical → deltas are empty, never cost-forced

    // No cap: only frame 0 is a keyframe.
    let none =
        VoxelClip::from_frames_auto(dims, [0.0; 3], 1.0, LoopMode::Loop, &frames, &[], 33, 0);
    assert_eq!(key_positions(&none), vec![0]);

    // Gap 3: keyframes at 0, 3, 6.
    let capped =
        VoxelClip::from_frames_auto(dims, [0.0; 3], 1.0, LoopMode::Loop, &frames, &[], 33, 3);
    assert_eq!(key_positions(&capped), vec![0, 3, 6]);
    for (i, e) in capped.frames.iter().enumerate() {
        if let EncodedFrame::Delta(d) = e {
            assert!(d.is_empty(), "identical frame {i} → empty delta");
        }
    }
}

#[test]
fn from_kv6_frames_auto_round_trips() {
    let dims = [3u32, 3, 6];
    let ka = Kv6::from_fn(dims[0], dims[1], dims[2], |_, _, z| {
        (z == 0).then_some(VoxColor(0x80FF_0000))
    });
    let kb = Kv6::from_fn(dims[0], dims[1], dims[2], |_, _, z| {
        (z >= 3).then_some(VoxColor(0x8000_FF00))
    });
    let clip =
        VoxelClip::from_kv6_frames_auto(&[ka.clone(), kb.clone()], 1.0, LoopMode::Loop, &[], 33, 0)
            .expect("import");
    let decoded = clip.decode().unwrap();
    assert_eq!(decoded.frames[0], VoxelFrame::from_kv6(&ka));
    assert_eq!(decoded.frames[1], VoxelFrame::from_kv6(&kb));
}

// ---- hardening (review fixes) -----------------------------------------

#[test]
fn from_kv6_does_not_panic_on_malformed_kv6() {
    // `ylen` claims far more voxels than exist, has a column beyond `ny`,
    // and counts overrun `voxels` — an external/parsed kv6 could be bad.
    let bad = Kv6 {
        xsiz: 2,
        ysiz: 2,
        zsiz: 4,
        xpiv: 0.0,
        ypiv: 0.0,
        zpiv: 0.0,
        voxels: vec![Voxel {
            col: 0x80FF_FFFF,
            z: 0,
            vis: 63,
            dir: 0,
        }],
        xlen: vec![5, 5],                       // lies
        ylen: vec![vec![3, 3], vec![3, 3, 99]], // > ny + huge counts
        palette: None,
    };
    let f = VoxelFrame::from_kv6(&bad); // must not panic
    // The result is still a consistent frame (only the one real voxel,
    // mapped into column 0).
    f.validate([2, 2, 4]).expect("frame is well-formed");
    assert_eq!(f.colors, vec![0x80FF_FFFF]);
}

#[test]
fn frame_at_no_overflow_for_huge_durations() {
    // total ≈ u32::MAX so `2·total` overflows u32; must stay correct in
    // u64 and return a valid frame index, not panic.
    let durations = vec![u32::MAX / 2, u32::MAX / 2];
    let f = frame_at(&durations, LoopMode::PingPong, u32::MAX);
    assert!(f < durations.len());
    // Loop + Once likewise.
    assert!(frame_at(&durations, LoopMode::Loop, u32::MAX) < durations.len());
    assert!(frame_at(&durations, LoopMode::Once, u32::MAX) < durations.len());
}

/// PF.13 (S4): `frame_at_prefix` over `duration_prefix_sums` must agree
/// with the linear-walk `frame_at` everywhere — including zero-duration
/// frames (skipped), the exact frame-boundary instants, past-the-end
/// holds, and degenerate (empty / single / all-zero) timelines.
#[test]
fn frame_at_prefix_matches_linear_walk() {
    let timelines: [&[u32]; 7] = [
        &[],
        &[100],
        &[100, 100, 100],
        &[50, 0, 50, 200],
        &[0, 0, 0],
        &[1, 1, 1, 1, 1],
        &[u32::MAX / 2, u32::MAX / 2],
    ];
    let modes = [LoopMode::Loop, LoopMode::Once, LoopMode::PingPong];
    for durations in timelines {
        let prefix = duration_prefix_sums(durations);
        for mode in modes {
            for t in (0u32..700).chain([u32::MAX - 1, u32::MAX]) {
                assert_eq!(
                    frame_at_prefix(&prefix, mode, t),
                    frame_at(durations, mode, t),
                    "durations={durations:?} mode={mode:?} t={t}"
                );
            }
        }
    }
}

/// The working set must not be allocated until a keyframe has proven
/// that the file holds data for `dims`. These dims need about 128 TiB,
/// so allocating up front aborts instead of passing by lazy zeroing.
#[test]
fn oversized_dims_do_not_allocate_without_matching_keyframe() {
    let mut clip = VoxelClip {
        dims: [1 << 20, 1 << 20, 1024],
        pivot: [0.0; 3],
        voxel_world_size: 1.0,
        loop_mode: LoopMode::Loop,
        default_frame_ms: 1,
        frames: Vec::new(),
        durations: Vec::new(),
        extra_chunks: Vec::new(),
    };
    assert!(clip.decode().expect("no frames").frames.is_empty());
    assert_eq!(
        StreamingClip::new(&clip).err(),
        Some(DecodeError::DeltaBeforeKey)
    );

    clip.frames.push(EncodedFrame::Key(VoxelFrame {
        occupancy: Vec::new(),
        colors: Vec::new(),
        color_offsets: Vec::new(),
    }));
    let short = Some(DecodeError::Frame(FrameError::OccupancyLen));
    assert_eq!(clip.decode().err(), short);
    assert_eq!(StreamingClip::new(&clip).err(), short);
}

#[test]
fn repeated_heights_in_a_kv6_column_keep_the_last_colour() {
    let mut kv6 = Kv6::from_fn(1, 1, 4, |_, _, z| (z < 2).then_some(VoxColor(z + 1)));
    kv6.voxels[1].z = 0;
    let frame = VoxelFrame::from_kv6(&kv6);
    frame.validate([1, 1, 4]).unwrap();
    assert_eq!((&*frame.occupancy, &*frame.colors), (&[1][..], &[2][..]));
}

#[test]
fn a_failed_seek_does_not_disturb_later_ones() {
    let dims = [2, 1, 4];
    let frame = |z: u32| {
        let kv6 = Kv6::from_fn(2, 1, 4, |x, _, at| {
            (x == 0 && at == z).then_some(VoxColor(z + 1))
        });
        VoxelFrame::from_kv6(&kv6)
    };
    let frames = [frame(0), frame(1), frame(2), frame(3)];
    let mut clip = VoxelClip::from_frames(dims, [0.0; 3], 1.0, LoopMode::Loop, &frames, &[], 9, 0);
    // The last frame first fills the other column, then names a bad one.
    let delta = |col| ColumnDelta {
        col,
        occ: vec![1],
        colors: vec![7],
    };
    clip.frames[3] = EncodedFrame::Delta(vec![delta(1), delta(99)]);

    let mut stream = StreamingClip::new(&clip).unwrap();
    stream.seek(1).unwrap();
    assert_eq!(stream.seek(3), Err(DecodeError::ColumnOutOfRange(99)));
    assert_eq!(
        (stream.current_index(), stream.current_frame()),
        (1, &frames[1])
    );
    assert_eq!(stream.seek(2), Ok(&frames[2]));
}

#[test]
fn a_delta_with_a_wrong_word_count_is_rejected() {
    let dims = [1, 1, 4];
    let kv6 = Kv6::from_fn(1, 1, 4, |_, _, z| (z == 0).then_some(VoxColor(1)));
    let frame = VoxelFrame::from_kv6(&kv6);
    let frames = [frame.clone(), frame];
    let mut clip = VoxelClip::from_frames(dims, [0.0; 3], 1.0, LoopMode::Loop, &frames, &[], 9, 0);
    for occ in [vec![], vec![1, 0]] {
        clip.frames[1] = EncodedFrame::Delta(vec![ColumnDelta {
            col: 0,
            occ,
            colors: vec![1],
        }]);
        assert!(matches!(
            clip.decode(),
            Err(DecodeError::ColumnOutOfRange(0))
        ));
    }
}

#[test]
fn ping_pong_mirrors_to_the_millisecond() {
    let durations = [1, 1, 1];
    let shown = [0, 1, 2, 3, 4, 5, 6].map(|t| frame_at(&durations, LoopMode::PingPong, t));
    assert_eq!(shown, [0, 1, 2, 2, 1, 0, 0]);
}
