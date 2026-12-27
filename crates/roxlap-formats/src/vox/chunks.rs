//! A VOX chunk contains a tag, two byte lengths, content and then children.
//! Walk children in file order. Only the content length advances the cursor
//! past a chunk's payload, even for an unknown tag or a short record.

use crate::bytes::Cursor;

use super::{DEFAULT_PALETTE, MAX_MODEL_DIM, ParseError, VoxFile, VoxModel};

const FILE_HEADER: usize = 8;
const CHUNK_HEADER: usize = 12;
const PALETTE_BYTES: usize = 256 * 4;

fn tag(input: &mut Cursor<'_>) -> Result<[u8; 4], ParseError> {
    let bytes = input.read_bytes(4)?;
    Ok([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn file_contents(bytes: &[u8]) -> Result<Cursor<'_>, ParseError> {
    if bytes.len() < FILE_HEADER {
        return Err(ParseError::TooSmall { got: bytes.len() });
    }
    let mut input = Cursor::new(bytes);
    let magic = tag(&mut input)?;
    if &magic != b"VOX " {
        return Err(ParseError::BadMagic { got: magic });
    }
    let _version = input.read_u32()?; // Versions 150 and 200 use the same tags.
    Ok(input)
}

struct Chunk<'a> {
    at: usize,
    id: [u8; 4],
    words: &'a [[u8; 4]],
}

impl<'a> Chunk<'a> {
    fn read(input: &mut Cursor<'a>) -> Result<Self, ParseError> {
        let at = input.pos;
        let id = tag(input)?;
        let len = input.read_u32()? as usize;
        let _children = input.read_u32()?;
        let content = input
            .read_bytes(len)
            .map_err(|_| ParseError::BadChunkSize { id, at })?;
        // Consume any trailing bytes, but only expose complete records.
        let (words, _) = content.as_chunks::<4>();
        Ok(Self { at, id, words })
    }

    fn apply(self, file: &mut VoxFile, pending: &mut Option<[u32; 3]>) -> Result<(), ParseError> {
        let Self { at, id, words } = self;
        match (&id, words) {
            (b"SIZE", [x, y, z, ..]) => {
                *pending = Some(model_size([*x, *y, *z])?);
            }
            (b"XYZI", [count, records @ ..]) => {
                let size = pending.take().ok_or(ParseError::OrphanXyzi { at })?;
                file.models
                    .push(model(size, u32::from_le_bytes(*count), records)?);
            }
            (b"RGBA", entries) if entries.len() >= file.palette.len() => {
                // File entry zero supplies slot one. The last entry is unused.
                for (slot, &entry) in file.palette[1..].iter_mut().zip(entries) {
                    *slot = u32::from_le_bytes(entry);
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// Parse a `.vox` byte buffer. See the module docs for scope.
///
/// # Errors
/// Returns a [`ParseError`] for a short file header, bad magic, overrunning
/// chunk content, invalid model dimensions or an inconsistent voxel count.
/// An incomplete trailing chunk header and undersized chunks are ignored.
pub fn parse(bytes: &[u8]) -> Result<VoxFile, ParseError> {
    let mut input = file_contents(bytes)?;
    let mut file = VoxFile {
        models: Vec::new(),
        palette: DEFAULT_PALETTE,
    };
    let mut pending_size = None;
    while input.remaining() >= CHUNK_HEADER {
        Chunk::read(&mut input)?.apply(&mut file, &mut pending_size)?;
    }
    Ok(file)
}

fn model_size(words: [[u8; 4]; 3]) -> Result<[u32; 3], ParseError> {
    let size @ [x, y, z] = words.map(u32::from_le_bytes);
    if size.iter().all(|n| (1..=MAX_MODEL_DIM).contains(n)) {
        Ok(size)
    } else {
        Err(ParseError::BadModelSize { x, y, z })
    }
}

fn model(
    [sx, sy, sz]: [u32; 3],
    declared: u32,
    records: &[[u8; 4]],
) -> Result<VoxModel, ParseError> {
    // Limit allocation to records present in this chunk. Count and chunk
    // length are both u32, so the number of complete records always fits.
    let records = records
        .get(..declared as usize)
        .ok_or(ParseError::BadVoxelCount {
            declared,
            room_for: records.len() as u32,
        })?;
    let mut voxels = Vec::with_capacity(records.len());
    for &[x, y, z, index] in records {
        if u32::from(x) < sx && u32::from(y) < sy && u32::from(z) < sz {
            voxels.push((x, y, z, index));
        }
    }
    Ok(VoxModel {
        size_x: sx,
        size_y: sy,
        size_z: sz,
        voxels,
    })
}

fn header(out: &mut Vec<u8>, id: [u8; 4], content: usize, children: usize) {
    out.extend_from_slice(&id);
    for len in [content, children] {
        out.extend_from_slice(&u32::try_from(len).expect("chunk fits u32").to_le_bytes());
    }
}

/// Serialise a [`VoxFile`] to VOX version 150 with a `SIZE` and `XYZI`
/// per model followed by a single `RGBA` palette.
#[must_use]
pub fn serialize(file: &VoxFile) -> Vec<u8> {
    // Write straight into the final buffer. MAIN needs its children's
    // combined byte count before the first child is written.
    let xyzi_bytes = |m: &VoxModel| 4 + 4 * m.voxels.len();
    let size_bytes = 3 * 4;
    let models: usize = file
        .models
        .iter()
        .map(|m| 2 * CHUNK_HEADER + size_bytes + xyzi_bytes(m))
        .sum();
    let body = models + CHUNK_HEADER + PALETTE_BYTES;
    let mut out = Vec::with_capacity(FILE_HEADER + CHUNK_HEADER + body);
    out.extend_from_slice(b"VOX ");
    out.extend_from_slice(&150u32.to_le_bytes());
    header(&mut out, *b"MAIN", 0, body);
    for m in &file.models {
        header(&mut out, *b"SIZE", size_bytes, 0);
        for size in [m.size_x, m.size_y, m.size_z] {
            out.extend_from_slice(&size.to_le_bytes());
        }
        header(&mut out, *b"XYZI", xyzi_bytes(m), 0);
        out.extend_from_slice(&(m.voxels.len() as u32).to_le_bytes());
        for &(x, y, z, index) in &m.voxels {
            out.extend_from_slice(&[x, y, z, index]);
        }
    }
    header(&mut out, *b"RGBA", PALETTE_BYTES, 0);
    for colour in &file.palette[1..] {
        out.extend_from_slice(&colour.to_le_bytes());
    }
    out.extend_from_slice(&0u32.to_le_bytes());
    out
}
