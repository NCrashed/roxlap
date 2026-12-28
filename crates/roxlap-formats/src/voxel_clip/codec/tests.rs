use super::*;
use crate::voxel_clip::DecodeError;

// Build raw chunks independently of the writer, including malformed ones.
fn parse_v2(chunks: &[(&[u8; 4], u8, &[u8])]) -> Result<VoxelClip, ParseError> {
    let mut bytes = b"RVCL\x02\x00".to_vec();
    for &(tag, flags, payload) in chunks {
        bytes.extend_from_slice(tag);
        bytes.push(flags);
        bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        bytes.extend_from_slice(payload);
    }
    VoxelClip::parse(&bytes)
}

fn meta(dims: [u32; 3], count: u32) -> Vec<u8> {
    let mut bytes: Vec<_> = dims.into_iter().flat_map(u32::to_le_bytes).collect();
    bytes.extend_from_slice(&[0; 16]); // pivot and voxel size
    bytes.push(1); // once
    bytes.extend_from_slice(&33u32.to_le_bytes());
    bytes.extend_from_slice(&count.to_le_bytes());
    bytes
}

#[test]
fn last_known_chunk_wins_and_unknown_chunks_keep_their_order() {
    // One delta with two occupancy words and one colour, then a trailing byte.
    let mut delta = vec![1];
    for word in [1u32, 3, 0, 1, 1, 0x8012_3456] {
        delta.extend_from_slice(&word.to_le_bytes());
    }
    delta.push(99);
    let clip = parse_v2(&[
        (b"META", 0, &[]),
        (b"FRMS", 0, &[99]),
        (b"TIME", 0, &[]),
        (b"XTRA", 0, b"one"),
        (b"FRMS", 0x80, &delta),
        (b"TIME", 0, &[42, 0, 0, 0, 99]),
        (b"XTRA", 0, b"two"),
        (b"META", 0, &meta([4, 1, 33], 1)),
    ])
    .unwrap();
    assert_eq!(clip.durations, [42]);
    assert_eq!(
        clip.extra_chunks,
        [(*b"XTRA", b"one".to_vec()), (*b"XTRA", b"two".to_vec())]
    );
    assert_eq!(
        clip.frames,
        [EncodedFrame::Delta(vec![ColumnDelta {
            col: 3,
            occ: vec![0, 1],
            colors: vec![0x8012_3456],
        }])]
    );
    assert_eq!(clip.decode().unwrap_err(), DecodeError::DeltaBeforeKey);
}

#[test]
fn framing_errors_precede_missing_chunks_and_invalid_contents() {
    use ParseError::*;
    assert_eq!(parse_v2(&[]), Err(MissingChunk(*b"META")));
    assert_eq!(parse_v2(&[(b"META", 0, &[])]), Err(MissingChunk(*b"FRMS")));
    assert_eq!(parse_v2(&[(b"XTRA", 1, &[1, 2, 3])]), Err(BadDeflate));
    assert_eq!(
        parse_v2(&[(b"META", 1, &[0; 2]), (b"META", 0, &[])]),
        Err(BadDeflate)
    );
    let parse =
        |m: &[u8], f: &[u8]| parse_v2(&[(b"TIME", 0, &[]), (b"FRMS", 0, f), (b"META", 0, m)]);
    for dims in [[1, 0, 1], [1, 1, 4097]] {
        assert_eq!(parse(&meta(dims, 1)[..12], &[99]), Err(BadDims { dims }));
    }
    let mut m = meta([4096, 1, 1], 1);
    assert_eq!(parse(&m, &[99]), Err(BadFrameKind(99)));
    assert_eq!(parse(&m, &[1, 0, 0, 0, 0]), Err(Truncated));
    m[28] = 3;
    assert_eq!(parse(&m, &[99]), Err(BadLoopMode));
}

#[test]
fn huge_declared_counts_do_not_preallocate() {
    let parse = |count, frames: &[u8]| {
        parse_v2(&[(b"META", 0, &meta([4, 4, 8], count)), (b"FRMS", 0, frames)])
    };
    assert_eq!(parse(u32::MAX, &[]), Err(ParseError::Truncated));
    for kind in [0, 1] {
        let mut frames = vec![kind];
        frames.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(parse(1, &frames), Err(ParseError::Truncated));
    }
}

#[test]
fn deflated_chunks_require_a_bounded_matching_length_and_valid_data() {
    let mut body = 3u32.to_le_bytes().to_vec();
    body.extend(miniz_oxide::deflate::compress_to_vec(b"abc", 1));
    let parse = |bytes: &[u8]| parse_v2(&[(b"XTRA", 0x81, bytes)]);
    assert_eq!(parse(&body), Err(ParseError::MissingChunk(*b"META")));
    for declared in [2u32, 4, u32::MAX] {
        body[..4].copy_from_slice(&declared.to_le_bytes());
        assert_eq!(parse(&body), Err(ParseError::BadDeflate));
    }
    assert_eq!(
        parse(&[99, 0, 0, 0, 0xde, 0xad]),
        Err(ParseError::BadDeflate)
    );
}

#[test]
fn inflate_limit_is_inclusive() {
    // Check the header without actually inflating 64 MiB in a unit test.
    let limit = 64u32 << 20;
    let read = |len: u32| read_inflated_len(&mut Cursor::new(&len.to_le_bytes()));
    assert_eq!(read(limit), Ok(limit as usize));
    assert_eq!(read(limit + 1), Err(ParseError::BadDeflate));
}

#[test]
fn compression_must_save_space_including_the_length_prefix() {
    // Nine repeated bytes deflate to five bytes plus the four-byte prefix.
    let mut clip = parse_v2(&[(b"META", 0, &meta([1; 3], 0)), (b"FRMS", 0, &[])]).unwrap();
    clip.extra_chunks.push((*b"XTRA", vec![b'*'; 9]));
    assert!(clip.serialize().ends_with(b"XTRA\0\x09\0\0\0*********"));
}

/// The parser refuses to inflate more than `MAX_CHUNK_INFLATE`.
#[test]
fn clips_over_the_inflate_limit_round_trip() {
    let dims = [256, 256, 256];
    let frame = VoxelFrame {
        occupancy: vec![0; 256 * 256 * 8],
        color_offsets: vec![0; 256 * 256 + 1],
        colors: Vec::new(),
    };
    let clip = VoxelClip::from_frames(
        dims,
        [0.0; 3],
        1.0,
        LoopMode::Loop,
        &vec![frame; 30],
        &[],
        100,
        1,
    );
    let bytes = clip.serialize();
    assert!(bytes.len() > super::MAX_CHUNK_INFLATE);
    let same = VoxelClip::parse(&bytes).unwrap() == clip;
    assert!(same, "the clip changed");
}
