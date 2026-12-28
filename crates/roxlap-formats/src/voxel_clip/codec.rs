//! Read legacy and current .rvc clips and write current clips.

use std::borrow::Cow;

use crate::bytes::Cursor;

use super::{
    ColumnDelta, EncodedFrame, LoopMode, ParseError, VoxelClip, VoxelFrame, occ_words_per_col,
};

#[cfg(test)]
mod tests;

const MAGIC: [u8; 4] = *b"RVCL";
/// Current on-disk version. v2 adds a per-chunk `flags` byte (deflate).
const VERSION: u16 = 2;
/// v1 had no per-chunk `flags` byte and stored every payload raw; still
/// readable.
const VERSION_LEGACY: u16 = 1;

const TAG_META: [u8; 4] = *b"META";
const TAG_FRMS: [u8; 4] = *b"FRMS";
const TAG_TIME: [u8; 4] = *b"TIME";

/// Chunk `flags` bit: the payload is raw-deflated (`raw_len(u32) | data`).
const CHUNK_FLAG_DEFLATED: u8 = 0x01;
/// Cap on a deflated chunk's claimed uncompressed size (decompression-bomb
/// guard). A larger claim is rejected before it can drive a giant
/// allocation, so the writer stores larger chunks raw.
const MAX_CHUNK_INFLATE: usize = 64 << 20; // 64 MiB

/// QE.6b - per-axis clip dimension cap. Keeps `cols * owpc` far from usize
/// overflow on 32-bit targets (wasm). The occupancy of one frame can still
/// reach about 8 GiB at 4096 cubed, so it is only allocated once a keyframe
/// of that size is present.
const MAX_CLIP_DIM: u32 = 4096;
/// miniz_oxide deflate level for `.rvc` writes (clips are written once,
/// read often — favour ratio over encode speed, but level 10 is overkill).
const DEFLATE_LEVEL: u8 = 8;

const FRAME_KIND_KEY: u8 = 0;
const FRAME_KIND_DELTA: u8 = 1;

impl VoxelClip {
    /// Serialise to the `.rvc` byte form. Round-trips byte-equally with
    /// [`VoxelClip::parse`].
    #[must_use]
    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());

        write_chunk(&mut out, TAG_META, |b| {
            for v in self.dims {
                b.extend_from_slice(&v.to_le_bytes());
            }
            for v in self.pivot {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&self.voxel_world_size.to_le_bytes());
            b.push(self.loop_mode.to_u8());
            b.extend_from_slice(&self.default_frame_ms.to_le_bytes());
            let fc = u32::try_from(self.frames.len()).expect("frame count fits u32");
            b.extend_from_slice(&fc.to_le_bytes());
        });

        write_chunk(&mut out, TAG_FRMS, |b| {
            for ef in &self.frames {
                write_frame(b, ef);
            }
        });

        if !self.durations.is_empty() {
            write_chunk(&mut out, TAG_TIME, |b| {
                write_words(b, &self.durations);
            });
        }

        for (tag, payload) in &self.extra_chunks {
            write_chunk(&mut out, *tag, |b| b.extend_from_slice(payload));
        }

        out
    }

    /// Parse the `.rvc` byte form.
    ///
    /// # Errors
    /// [`ParseError`] for a bad magic, unsupported version, truncation,
    /// missing required chunk or malformed frame stream.
    pub fn parse(bytes: &[u8]) -> Result<Self, ParseError> {
        let mut cur = Cursor::new(bytes);
        let version = read_header(&mut cur)?;
        let mut chunks = Chunks::default();
        while cur.remaining() != 0 {
            let tag = cur.read_array()?;
            let payload = read_payload(&mut cur, version)?;
            match tag {
                TAG_META => chunks.meta = Some(payload),
                TAG_FRMS => chunks.frames = Some(payload),
                TAG_TIME => chunks.time = Some(payload),
                _ => chunks.extra.push((tag, payload.into_owned())),
            }
        }
        chunks.into_clip()
    }
}

fn read_header(cur: &mut Cursor<'_>) -> Result<u16, ParseError> {
    let magic = cur.read_array()?;
    if magic != MAGIC {
        return Err(ParseError::BadMagic { got: magic });
    }
    match cur.read_u16()? {
        version @ (VERSION_LEGACY | VERSION) => Ok(version),
        version => Err(ParseError::UnsupportedVersion(version)),
    }
}

// Read every payload (including overwritten and unknown chunks) before
// interpreting the last META, FRMS and TIME. Raw chunks borrow the input.
fn read_payload<'a>(cur: &mut Cursor<'a>, version: u16) -> Result<Cow<'a, [u8]>, ParseError> {
    let flags = if version == VERSION_LEGACY {
        0
    } else {
        cur.read_u8()?
    };
    let len = cur.read_u32()? as usize;
    let stored = cur.read_bytes(len)?;
    if flags & CHUNK_FLAG_DEFLATED != 0 {
        inflate_chunk(stored).map(Cow::Owned)
    } else {
        Ok(Cow::Borrowed(stored))
    }
}

#[derive(Default)]
struct Chunks<'a> {
    meta: Option<Cow<'a, [u8]>>,
    frames: Option<Cow<'a, [u8]>>,
    time: Option<Cow<'a, [u8]>>,
    extra: Vec<([u8; 4], Vec<u8>)>,
}

impl Chunks<'_> {
    fn into_clip(self) -> Result<VoxelClip, ParseError> {
        let meta = self.meta.ok_or(ParseError::MissingChunk(TAG_META))?;
        let frames = self.frames.ok_or(ParseError::MissingChunk(TAG_FRMS))?;
        let meta = read_meta(&meta)?;
        let owpc = occ_words_per_col(meta.dims) as usize;
        // The smallest frame is an empty delta (kind byte and u32 count).
        let frames =
            Cursor::new(&frames).read_vec(meta.frame_count, 5, |cur| read_frame(cur, owpc))?;
        let durations = match self.time {
            Some(bytes) => read_words(&mut Cursor::new(&bytes), meta.frame_count)?,
            None => Vec::new(),
        };
        Ok(VoxelClip {
            dims: meta.dims,
            pivot: meta.pivot,
            voxel_world_size: meta.voxel_world_size,
            loop_mode: meta.loop_mode,
            default_frame_ms: meta.default_frame_ms,
            frames,
            durations,
            extra_chunks: self.extra,
        })
    }
}

struct Meta {
    dims: [u32; 3],
    pivot: [f32; 3],
    voxel_world_size: f32,
    loop_mode: LoopMode,
    default_frame_ms: u32,
    frame_count: usize,
}

fn read_meta(bytes: &[u8]) -> Result<Meta, ParseError> {
    let mut cur = Cursor::new(bytes);
    let dims = cur.read_u32x3()?;
    if !dims.iter().all(|d| (1..=MAX_CLIP_DIM).contains(d)) {
        return Err(ParseError::BadDims { dims });
    }
    Ok(Meta {
        dims,
        pivot: cur.read_f32x3()?,
        voxel_world_size: cur.read_f32()?,
        loop_mode: LoopMode::from_u8(cur.read_u8()?).ok_or(ParseError::BadLoopMode)?,
        default_frame_ms: cur.read_u32()?,
        frame_count: cur.read_u32()? as usize,
    })
}

fn read_frame(cur: &mut Cursor<'_>, owpc: usize) -> Result<EncodedFrame, ParseError> {
    match cur.read_u8()? {
        FRAME_KIND_KEY => Ok(EncodedFrame::Key(VoxelFrame {
            occupancy: read_u32_vec(cur)?,
            color_offsets: read_u32_vec(cur)?,
            colors: read_u32_vec(cur)?,
        })),
        FRAME_KIND_DELTA => read_delta(cur, owpc).map(EncodedFrame::Delta),
        kind => Err(ParseError::BadFrameKind(kind)),
    }
}

fn read_delta(cur: &mut Cursor<'_>, owpc: usize) -> Result<Vec<ColumnDelta>, ParseError> {
    let count = cur.read_u32()? as usize;
    // A fixed header (index, occupancy, colour count) precedes each colour run.
    let header_bytes = 8 + 4 * owpc;
    cur.read_vec(count, header_bytes, |cur| {
        let mut header = Cursor::new(cur.read_bytes(header_bytes)?);
        let col = header.read_u32()?;
        let occ = read_words(&mut header, owpc)?;
        let colors = read_words(cur, header.read_u32()? as usize)?;
        Ok(ColumnDelta { col, occ, colors })
    })
}

fn read_u32_vec(cur: &mut Cursor<'_>) -> Result<Vec<u32>, ParseError> {
    let count = cur.read_u32()? as usize;
    read_words(cur, count)
}

fn read_words(cur: &mut Cursor<'_>, count: usize) -> Result<Vec<u32>, ParseError> {
    // Check the whole range before allocating, including on 32-bit targets.
    let len = count.checked_mul(4).ok_or(ParseError::Truncated)?;
    let bytes = cur.read_bytes(len)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect())
}

fn write_frame(b: &mut Vec<u8>, ef: &EncodedFrame) {
    match ef {
        EncodedFrame::Key(frame) => {
            b.push(FRAME_KIND_KEY);
            write_u32_vec(b, &frame.occupancy);
            write_u32_vec(b, &frame.color_offsets);
            write_u32_vec(b, &frame.colors);
        }
        EncodedFrame::Delta(changed) => {
            b.push(FRAME_KIND_DELTA);
            let n = u32::try_from(changed.len()).expect("changed count fits u32");
            b.extend_from_slice(&n.to_le_bytes());
            for d in changed {
                b.extend_from_slice(&d.col.to_le_bytes());
                // occ is a fixed occ_words_per_col count → no length prefix.
                write_words(b, &d.occ);
                write_u32_vec(b, &d.colors);
            }
        }
    }
}

/// Write a v2 chunk: `tag(4) | flags(u8) | len(u32) | payload`. The body is
/// built into a scratch buffer, deflated, and stored compressed
/// (`CHUNK_FLAG_DEFLATED`, payload = `raw_len(u32) | deflate_bytes`) only
/// when that actually shrinks it — small/incompressible chunks stay raw.
fn write_chunk(out: &mut Vec<u8>, tag: [u8; 4], body: impl FnOnce(&mut Vec<u8>)) {
    let mut raw = Vec::new();
    body(&mut raw);
    out.extend_from_slice(&tag);

    // The parser refuses to inflate anything larger.
    let deflated = (raw.len() <= MAX_CHUNK_INFLATE)
        .then(|| miniz_oxide::deflate::compress_to_vec(&raw, DEFLATE_LEVEL))
        // `+4` accounts for the raw-length prefix a deflated payload carries.
        .filter(|deflated| deflated.len() + 4 < raw.len());
    if let Some(deflated) = deflated {
        out.push(CHUNK_FLAG_DEFLATED);
        let len = u32::try_from(deflated.len() + 4).expect("chunk length fits u32");
        out.extend_from_slice(&len.to_le_bytes());
        let raw_len = u32::try_from(raw.len()).expect("raw length fits u32");
        out.extend_from_slice(&raw_len.to_le_bytes());
        out.extend_from_slice(&deflated);
    } else {
        out.push(0);
        let len = u32::try_from(raw.len()).expect("chunk length fits u32");
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&raw);
    }
}

// Bound the declared size before passing it to the decompressor.
fn read_inflated_len(cur: &mut Cursor<'_>) -> Result<usize, ParseError> {
    let len = cur.read_u32().map_err(|_| ParseError::BadDeflate)? as usize;
    if len > MAX_CHUNK_INFLATE {
        return Err(ParseError::BadDeflate);
    }
    Ok(len)
}

/// Inflate a `CHUNK_FLAG_DEFLATED` payload (`raw_len(u32) | deflate_bytes`).
/// The stored `raw_len` bounds the output (decompression-bomb guard) and is
/// checked against the actual inflated length.
fn inflate_chunk(payload: &[u8]) -> Result<Vec<u8>, ParseError> {
    let mut cur = Cursor::new(payload);
    let raw_len = read_inflated_len(&mut cur)?;
    let out = miniz_oxide::inflate::decompress_to_vec_with_limit(cur.rest(), raw_len)
        .map_err(|_| ParseError::BadDeflate)?;
    if out.len() != raw_len {
        return Err(ParseError::BadDeflate);
    }
    Ok(out)
}

/// Length-prefixed (`u32`) array of `u32`s.
fn write_u32_vec(out: &mut Vec<u8>, v: &[u32]) {
    let n = u32::try_from(v.len()).expect("u32 array length fits u32");
    out.extend_from_slice(&n.to_le_bytes());
    write_words(out, v);
}

fn write_words(out: &mut Vec<u8>, v: &[u32]) {
    for w in v {
        out.extend_from_slice(&w.to_le_bytes());
    }
}
