//! MagicaVoxel `.vox` importer (QE.6a) — the industry-standard voxel
//! authoring format, hand-parsed in the house style (shared
//! `Cursor`, per-format `ParseError`, no external decoder deps).
//!
//! Scope: the chunks every `.vox` build writes — `SIZE` + `XYZI`
//! model pairs and the `RGBA` palette — which covers plain models
//! and multi-model files. The scene graph (`nTRN`/`nGRP`/`nSHP`
//! transforms), materials, and cameras are **skipped**: a multi-model
//! file yields its models in file order without world placement (the
//! host positions them). Files without an `RGBA` chunk fall back to
//! the official default palette.
//!
//! Coordinate mapping in [`VoxModel::to_kv6`](crate::vox::VoxModel::to_kv6): MagicaVoxel is
//! z-**up**, voxlap/roxlap is z-**down**, so `(x, y, z)` maps to
//! `(x, y, zsiz - 1 - z)` — a model right-side-up in the editor is
//! right-side-up in the engine. Colours become voxlap-packed
//! `0x80_RR_GG_BB` (neutral brightness; alpha is dropped — pair the
//! import with a colour→material map for translucency, exactly like
//! the GIF/PNG importers).
//!
//! ```no_run
//! use roxlap_formats::vox;
//! let bytes = std::fs::read("castle.vox").unwrap();
//! let file = vox::parse(&bytes).unwrap();
//! let models = file.to_kv6_models(); // ready for add_sprite_model
//! ```

use std::fmt;

use crate::bytes::{Cursor, OutOfBounds};
use crate::color::VoxColor;
use crate::kv6::Kv6;

/// Per-axis model size cap, from the format spec (MagicaVoxel's own
/// editor limit). Also bounds [`VoxModel::to_kv6`]'s dense scratch
/// grid to 256³ = 16 MiB — a crafted `SIZE` chunk can't allocation-
/// bomb the importer (QE.6b).
pub const MAX_MODEL_DIM: u32 = 256;

/// Errors from [`parse`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseError {
    /// File too small for the 8-byte `VOX ` header.
    TooSmall {
        /// Actual file size in bytes.
        got: usize,
    },
    /// First 4 bytes are not the `"VOX "` magic.
    BadMagic {
        /// The 4 bytes actually found.
        got: [u8; 4],
    },
    /// A read of `need` bytes at offset `at` would run past the end
    /// of the buffer.
    Truncated {
        /// Byte offset of the failed read.
        at: usize,
        /// Number of bytes the read required.
        need: usize,
    },
    /// A chunk header declares more content/children bytes than the
    /// file has left.
    BadChunkSize {
        /// The chunk's 4-byte tag (e.g. `b"XYZI"`).
        id: [u8; 4],
        /// Byte offset of the chunk header.
        at: usize,
    },
    /// A `SIZE` chunk with a zero or > [`MAX_MODEL_DIM`] dimension.
    BadModelSize {
        /// Declared x dimension, in voxels.
        x: u32,
        /// Declared y dimension, in voxels.
        y: u32,
        /// Declared z dimension, in voxels.
        z: u32,
    },
    /// An `XYZI` chunk with no preceding unpaired `SIZE` chunk.
    OrphanXyzi {
        /// Byte offset of the orphan `XYZI` chunk.
        at: usize,
    },
    /// An `XYZI` voxel count inconsistent with the chunk's size.
    BadVoxelCount {
        /// The voxel count the chunk header declared.
        declared: u32,
        /// How many 4-byte voxel records the payload actually has room
        /// for.
        room_for: u32,
    },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TooSmall { got } => write!(f, "vox: {got} bytes is too small"),
            Self::BadMagic { got } => write!(f, "vox: bad magic {got:?}"),
            Self::Truncated { at, need } => {
                write!(f, "vox: truncated (need {need} bytes at {at})")
            }
            Self::BadChunkSize { id, at } => {
                write!(f, "vox: chunk {id:?} at {at} overruns the file")
            }
            Self::BadModelSize { x, y, z } => {
                write!(f, "vox: model size {x}x{y}x{z} outside 1..={MAX_MODEL_DIM}")
            }
            Self::OrphanXyzi { at } => write!(f, "vox: XYZI at {at} without a SIZE"),
            Self::BadVoxelCount { declared, room_for } => {
                write!(
                    f,
                    "vox: XYZI declares {declared} voxels, room for {room_for}"
                )
            }
        }
    }
}

impl std::error::Error for ParseError {}

impl From<OutOfBounds> for ParseError {
    fn from(e: OutOfBounds) -> Self {
        Self::Truncated {
            at: e.at,
            need: e.need,
        }
    }
}

/// One model: its size plus the sparse voxel list, exactly as stored
/// (MagicaVoxel coordinates, palette indices).
#[derive(Debug, Clone)]
pub struct VoxModel {
    /// Model extent along MagicaVoxel x (right).
    pub size_x: u32,
    /// Model extent along MagicaVoxel y (into the screen).
    pub size_y: u32,
    /// Model extent along MagicaVoxel z (**up** — flipped by
    /// [`Self::to_kv6`]).
    pub size_z: u32,
    /// Voxels as `(x, y, z, colour_index)`. Indices are 1..=255 into
    /// [`VoxFile::palette`]; out-of-size voxels are dropped at parse.
    pub voxels: Vec<(u8, u8, u8, u8)>,
}

impl VoxModel {
    /// Convert to a [`Kv6`] sprite model: z-up → z-down flip, palette
    /// colours → voxlap-packed `0x80_RR_GG_BB` (see the module docs).
    /// Surface-only like every KV6 (interiors culled).
    #[must_use]
    pub fn to_kv6(&self, palette: &[u32; 256]) -> Kv6 {
        // Dense colour-index scratch, bounded by MAX_MODEL_DIM³.
        let (sx, sy, sz) = (
            self.size_x as usize,
            self.size_y as usize,
            self.size_z as usize,
        );
        let mut grid = vec![0u8; sx * sy * sz];
        for &(x, y, z, i) in &self.voxels {
            let (x, y, z) = (x as usize, y as usize, z as usize);
            if x < sx && y < sy && z < sz && i != 0 {
                grid[(z * sy + y) * sx + x] = i;
            }
        }
        Kv6::from_fn(self.size_x, self.size_y, self.size_z, |x, y, z| {
            // z-up (MagicaVoxel) → z-down (voxlap).
            let mz = (self.size_z - 1 - z) as usize;
            let idx = grid[(mz * sy + y as usize) * sx + x as usize];
            if idx == 0 {
                return None;
            }
            let abgr = palette[idx as usize];
            let (r, g, b) = (abgr & 0xff, (abgr >> 8) & 0xff, (abgr >> 16) & 0xff);
            Some(VoxColor(0x8000_0000 | (r << 16) | (g << 8) | b))
        })
    }
}

/// A parsed `.vox` file: every model plus the palette (the file's
/// `RGBA` chunk, or the official default when absent). Palette slot 0
/// is "empty" and never referenced by a stored voxel.
#[derive(Debug, Clone)]
pub struct VoxFile {
    /// Models in file order (multi-model files: the scene-graph
    /// placement is not parsed — see the module docs).
    pub models: Vec<VoxModel>,
    /// 256 ABGR entries (`0xAABBGGRR`, the format's own packing).
    pub palette: [u32; 256],
}

impl VoxFile {
    /// Convert every model via [`VoxModel::to_kv6`] with this file's
    /// palette.
    #[must_use]
    pub fn to_kv6_models(&self) -> Vec<Kv6> {
        self.models
            .iter()
            .map(|m| m.to_kv6(&self.palette))
            .collect()
    }
}

/// Parse a `.vox` byte buffer. See the module docs for scope.
///
/// # Errors
/// [`ParseError`] on truncation, bad magic, overrunning chunk sizes,
/// out-of-spec model dimensions, or inconsistent voxel counts —
/// malformed input can never panic, hang, or allocation-bomb (QE.6b).
pub fn parse(bytes: &[u8]) -> Result<VoxFile, ParseError> {
    if bytes.len() < 8 {
        return Err(ParseError::TooSmall { got: bytes.len() });
    }
    let mut c = Cursor::new(bytes);
    let magic = c.read_bytes(4)?;
    if magic != b"VOX " {
        return Err(ParseError::BadMagic {
            got: [magic[0], magic[1], magic[2], magic[3]],
        });
    }
    let _version = c.read_u32()?; // 150 / 200; chunk-tagged, no dispatch needed

    let mut models: Vec<VoxModel> = Vec::new();
    let mut palette = DEFAULT_PALETTE;
    let mut pending_size: Option<(u32, u32, u32)> = None;

    // Chunk walk. The MAIN wrapper carries everything in its children;
    // walking the byte stream linearly and skipping unknown chunks by
    // their declared size handles that without recursion (child chunks
    // simply follow their parent's 12-byte header).
    while c.remaining() >= 12 {
        let at = c.pos;
        let id_bytes = c.read_bytes(4)?;
        let id = [id_bytes[0], id_bytes[1], id_bytes[2], id_bytes[3]];
        let content = c.read_u32()? as usize;
        let _children = c.read_u32()? as usize;
        if content > c.remaining() {
            return Err(ParseError::BadChunkSize { id, at });
        }
        match &id {
            b"SIZE" if content >= 12 => {
                let mut sc = Cursor::new(c.read_bytes(content)?);
                let (x, y, z) = (sc.read_u32()?, sc.read_u32()?, sc.read_u32()?);
                if x == 0
                    || y == 0
                    || z == 0
                    || x > MAX_MODEL_DIM
                    || y > MAX_MODEL_DIM
                    || z > MAX_MODEL_DIM
                {
                    return Err(ParseError::BadModelSize { x, y, z });
                }
                pending_size = Some((x, y, z));
            }
            b"XYZI" if content >= 4 => {
                let Some((sx, sy, sz)) = pending_size.take() else {
                    return Err(ParseError::OrphanXyzi { at });
                };
                let mut xc = Cursor::new(c.read_bytes(content)?);
                let declared = xc.read_u32()?;
                // Every voxel is 4 bytes; the count must fit the chunk
                // (QE.6b — a crafted count can't drive a huge
                // with_capacity).
                let room_for = u32::try_from((content - 4) / 4).unwrap_or(u32::MAX);
                if declared > room_for {
                    return Err(ParseError::BadVoxelCount { declared, room_for });
                }
                let mut voxels = Vec::with_capacity(declared as usize);
                for _ in 0..declared {
                    let v = xc.read_bytes(4)?;
                    // Out-of-size voxels are dropped (defensive; the
                    // editor never writes them).
                    if u32::from(v[0]) < sx && u32::from(v[1]) < sy && u32::from(v[2]) < sz {
                        voxels.push((v[0], v[1], v[2], v[3]));
                    }
                }
                models.push(VoxModel {
                    size_x: sx,
                    size_y: sy,
                    size_z: sz,
                    voxels,
                });
            }
            b"RGBA" if content >= 256 * 4 => {
                let mut pc = Cursor::new(c.read_bytes(content)?);
                // File entry i maps to palette index i+1 (index 0 is
                // "empty"); entry 255 is unreachable and dropped.
                for i in 0..255 {
                    palette[i + 1] = pc.read_u32()?;
                }
            }
            _ => {
                // Unknown / undersized chunk: skip its content (its
                // children follow linearly and get walked normally).
                let _ = c.read_bytes(content)?;
            }
        }
    }
    Ok(VoxFile { models, palette })
}

// ---- export (kv6 → vox) ---------------------------------------------------

impl VoxFile {
    /// Build a single-model file from a kv6 sprite — the inverse of
    /// [`VoxModel::to_kv6`] up to palette quantisation: voxlap z-down
    /// flips back to MagicaVoxel z-up, brightness bytes are dropped
    /// (they belong to the engine's lighting, not the editor), and
    /// the colour set is packed into the 255 usable palette slots.
    /// With ≤ 255 distinct colours the mapping is exact; beyond that,
    /// colours quantise to 6-bit-per-channel buckets and the 255 most
    /// frequent buckets win (the rest snap to their nearest kept
    /// entry). The kv6 pivot has no `.vox` counterpart and is lost.
    #[must_use]
    pub fn from_kv6(kv6: &Kv6) -> Self {
        // kv6 voxels carry (z, col) grouped per (x, y) column via the
        // ylen table — walk it to recover the coordinates.
        let mut placed: Vec<(u8, u8, u8, u32)> = Vec::with_capacity(kv6.voxels.len());
        let mut cursor = 0usize;
        for x in 0..kv6.xsiz as usize {
            for y in 0..kv6.ysiz as usize {
                let n = kv6.ylen[x][y] as usize;
                for v in &kv6.voxels[cursor..cursor + n] {
                    // z-down → z-up; sizes are ≤ 256 so u8 fits.
                    let mz = kv6.zsiz - 1 - u32::from(v.z);
                    #[allow(clippy::cast_possible_truncation)]
                    placed.push((x as u8, y as u8, mz as u8, v.col & 0x00ff_ffff));
                }
                cursor += n;
            }
        }

        // Distinct RGB set, insertion-ordered for stable output.
        let mut order: Vec<u32> = Vec::new();
        let mut seen = std::collections::HashMap::new();
        for &(_, _, _, rgb) in &placed {
            seen.entry(rgb).or_insert_with(|| {
                order.push(rgb);
                order.len() - 1
            });
        }

        // > 255 distinct: quantise to 6-bit buckets by frequency.
        let exact = order.len() <= 255;
        let chosen: Vec<u32> = if exact {
            order
        } else {
            let mut freq = std::collections::HashMap::new();
            for &(_, _, _, rgb) in &placed {
                *freq.entry(quant6(rgb)).or_insert(0u32) += 1;
            }
            let mut buckets: Vec<(u32, u32)> = freq.into_iter().collect();
            buckets.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            buckets.truncate(255);
            buckets.into_iter().map(|(rgb, _)| rgb).collect()
        };

        // Palette: internal layout, slot 0 empty, ABGR entries.
        let mut palette = [0u32; 256];
        for (i, &rgb) in chosen.iter().enumerate() {
            let (r, g, b) = ((rgb >> 16) & 0xff, (rgb >> 8) & 0xff, rgb & 0xff);
            palette[i + 1] = 0xff00_0000 | (b << 16) | (g << 8) | r;
        }

        let index_of = |rgb: u32| -> u8 {
            if exact {
                #[allow(clippy::cast_possible_truncation)]
                return (seen[&rgb] + 1) as u8;
            }
            let q = quant6(rgb);
            // Exact bucket if kept, else nearest kept bucket.
            let mut best = (u32::MAX, 1u8);
            for (i, &c) in chosen.iter().enumerate() {
                let d = colour_dist2(q, c);
                if d < best.0 {
                    #[allow(clippy::cast_possible_truncation)]
                    {
                        best = (d, (i + 1) as u8);
                    }
                    if d == 0 {
                        break;
                    }
                }
            }
            best.1
        };

        let voxels = placed
            .into_iter()
            .map(|(x, y, z, rgb)| (x, y, z, index_of(rgb)))
            .collect();
        Self {
            models: vec![VoxModel {
                size_x: kv6.xsiz,
                size_y: kv6.ysiz,
                size_z: kv6.zsiz,
                voxels,
            }],
            palette,
        }
    }
}

/// Round an RGB word to 6 bits per channel (the bucket key the > 255
/// colour quantiser groups by).
fn quant6(rgb: u32) -> u32 {
    rgb & 0x00fc_fcfc
}

fn colour_dist2(a: u32, b: u32) -> u32 {
    let d = |sh: u32| {
        let (x, y) = ((a >> sh) & 0xff, (b >> sh) & 0xff);
        x.abs_diff(y).pow(2)
    };
    d(16) + d(8) + d(0)
}

/// Serialise a [`VoxFile`] to `.vox` bytes (VOX version 150: `SIZE` +
/// `XYZI` per model and the `RGBA` palette — the exact subset
/// [`parse`] reads, so files round-trip; MagicaVoxel opens them).
#[must_use]
pub fn serialize(file: &VoxFile) -> Vec<u8> {
    fn chunk(out: &mut Vec<u8>, id: [u8; 4], content: &[u8]) {
        out.extend_from_slice(&id);
        out.extend_from_slice(
            &u32::try_from(content.len())
                .expect("chunk fits u32")
                .to_le_bytes(),
        );
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(content);
    }

    let mut body = Vec::new();
    for m in &file.models {
        let mut size = Vec::with_capacity(12);
        size.extend_from_slice(&m.size_x.to_le_bytes());
        size.extend_from_slice(&m.size_y.to_le_bytes());
        size.extend_from_slice(&m.size_z.to_le_bytes());
        chunk(&mut body, *b"SIZE", &size);
        let mut xyzi = Vec::with_capacity(4 + m.voxels.len() * 4);
        xyzi.extend_from_slice(
            &u32::try_from(m.voxels.len())
                .expect("voxel count fits u32")
                .to_le_bytes(),
        );
        for &(x, y, z, i) in &m.voxels {
            xyzi.extend_from_slice(&[x, y, z, i]);
        }
        chunk(&mut body, *b"XYZI", &xyzi);
    }
    // RGBA: file entry i = internal palette slot i + 1 (the parse
    // convention, and the spec's off-by-one); the last entry is the
    // unreachable slot and writes as zero.
    let mut rgba = Vec::with_capacity(1024);
    for i in 0..255 {
        rgba.extend_from_slice(&file.palette[i + 1].to_le_bytes());
    }
    rgba.extend_from_slice(&0u32.to_le_bytes());
    chunk(&mut body, *b"RGBA", &rgba);

    let mut out = Vec::with_capacity(20 + body.len());
    out.extend_from_slice(b"VOX ");
    out.extend_from_slice(&150u32.to_le_bytes());
    out.extend_from_slice(b"MAIN");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(
        &u32::try_from(body.len())
            .expect("body fits u32")
            .to_le_bytes(),
    );
    out.extend_from_slice(&body);
    out
}

/// The official default palette (ABGR), applied when a file has no
/// `RGBA` chunk. Verbatim from the format spec
/// (`ephtracy/voxel-model`, `MagicaVoxel-file-format-vox.txt`).
// Verbatim spec table - separators would only obscure the diff against
// the upstream source.
#[allow(clippy::unreadable_literal)]
#[rustfmt::skip]
pub const DEFAULT_PALETTE: [u32; 256] = [
    0x00000000, 0xffffffff, 0xffccffff, 0xff99ffff, 0xff66ffff, 0xff33ffff, 0xff00ffff, 0xffffccff,
    0xffccccff, 0xff99ccff, 0xff66ccff, 0xff33ccff, 0xff00ccff, 0xffff99ff, 0xffcc99ff, 0xff9999ff,
    0xff6699ff, 0xff3399ff, 0xff0099ff, 0xffff66ff, 0xffcc66ff, 0xff9966ff, 0xff6666ff, 0xff3366ff,
    0xff0066ff, 0xffff33ff, 0xffcc33ff, 0xff9933ff, 0xff6633ff, 0xff3333ff, 0xff0033ff, 0xffff00ff,
    0xffcc00ff, 0xff9900ff, 0xff6600ff, 0xff3300ff, 0xff0000ff, 0xffffffcc, 0xffccffcc, 0xff99ffcc,
    0xff66ffcc, 0xff33ffcc, 0xff00ffcc, 0xffffcccc, 0xffcccccc, 0xff99cccc, 0xff66cccc, 0xff33cccc,
    0xff00cccc, 0xffff99cc, 0xffcc99cc, 0xff9999cc, 0xff6699cc, 0xff3399cc, 0xff0099cc, 0xffff66cc,
    0xffcc66cc, 0xff9966cc, 0xff6666cc, 0xff3366cc, 0xff0066cc, 0xffff33cc, 0xffcc33cc, 0xff9933cc,
    0xff6633cc, 0xff3333cc, 0xff0033cc, 0xffff00cc, 0xffcc00cc, 0xff9900cc, 0xff6600cc, 0xff3300cc,
    0xff0000cc, 0xffffff99, 0xffccff99, 0xff99ff99, 0xff66ff99, 0xff33ff99, 0xff00ff99, 0xffffcc99,
    0xffcccc99, 0xff99cc99, 0xff66cc99, 0xff33cc99, 0xff00cc99, 0xffff9999, 0xffcc9999, 0xff999999,
    0xff669999, 0xff339999, 0xff009999, 0xffff6699, 0xffcc6699, 0xff996699, 0xff666699, 0xff336699,
    0xff006699, 0xffff3399, 0xffcc3399, 0xff993399, 0xff663399, 0xff333399, 0xff003399, 0xffff0099,
    0xffcc0099, 0xff990099, 0xff660099, 0xff330099, 0xff000099, 0xffffff66, 0xffccff66, 0xff99ff66,
    0xff66ff66, 0xff33ff66, 0xff00ff66, 0xffffcc66, 0xffcccc66, 0xff99cc66, 0xff66cc66, 0xff33cc66,
    0xff00cc66, 0xffff9966, 0xffcc9966, 0xff999966, 0xff669966, 0xff339966, 0xff009966, 0xffff6666,
    0xffcc6666, 0xff996666, 0xff666666, 0xff336666, 0xff006666, 0xffff3366, 0xffcc3366, 0xff993366,
    0xff663366, 0xff333366, 0xff003366, 0xffff0066, 0xffcc0066, 0xff990066, 0xff660066, 0xff330066,
    0xff000066, 0xffffff33, 0xffccff33, 0xff99ff33, 0xff66ff33, 0xff33ff33, 0xff00ff33, 0xffffcc33,
    0xffcccc33, 0xff99cc33, 0xff66cc33, 0xff33cc33, 0xff00cc33, 0xffff9933, 0xffcc9933, 0xff999933,
    0xff669933, 0xff339933, 0xff009933, 0xffff6633, 0xffcc6633, 0xff996633, 0xff666633, 0xff336633,
    0xff006633, 0xffff3333, 0xffcc3333, 0xff993333, 0xff663333, 0xff333333, 0xff003333, 0xffff0033,
    0xffcc0033, 0xff990033, 0xff660033, 0xff330033, 0xff000033, 0xffffff00, 0xffccff00, 0xff99ff00,
    0xff66ff00, 0xff33ff00, 0xff00ff00, 0xffffcc00, 0xffcccc00, 0xff99cc00, 0xff66cc00, 0xff33cc00,
    0xff00cc00, 0xffff9900, 0xffcc9900, 0xff999900, 0xff669900, 0xff339900, 0xff009900, 0xffff6600,
    0xffcc6600, 0xff996600, 0xff666600, 0xff336600, 0xff006600, 0xffff3300, 0xffcc3300, 0xff993300,
    0xff663300, 0xff333300, 0xff003300, 0xffff0000, 0xffcc0000, 0xff990000, 0xff660000, 0xff330000,
    0xff0000ee, 0xff0000dd, 0xff0000bb, 0xff0000aa, 0xff000088, 0xff000077, 0xff000055, 0xff000044,
    0xff000022, 0xff000011, 0xff00ee00, 0xff00dd00, 0xff00bb00, 0xff00aa00, 0xff008800, 0xff007700,
    0xff005500, 0xff004400, 0xff002200, 0xff001100, 0xffee0000, 0xffdd0000, 0xffbb0000, 0xffaa0000,
    0xff880000, 0xff770000, 0xff550000, 0xff440000, 0xff220000, 0xff110000, 0xffeeeeee, 0xffdddddd,
    0xffbbbbbb, 0xffaaaaaa, 0xff888888, 0xff777777, 0xff555555, 0xff444444, 0xff222222, 0xff111111,
];

#[cfg(test)]
mod tests;
