//! Offline encoding for the permanent mip levels of a streamed grid.
//! All words are little endian. Shapes follow the shader, so no length
//! supplied by the file is used to size a GPU allocation.
use crate::decompress::{
    ChunkUpload, MipUpload, decompress_backdrop, gpu_mip_count, occ_words_per_column_for_mip,
};
use roxlap_formats::vxl::Vxl;

/// Bake the permanent mip levels once, on the build host.
#[must_use]
pub fn encode(v: &Vxl) -> Vec<u8> {
    let c = decompress_backdrop(v);
    let (lo, hi) = c.source_z.unwrap_or((u32::MAX, 0));
    let mut bytes = b"RBD1".to_vec();
    let mut append = |words: &[u32]| bytes.extend(words.iter().flat_map(|w| w.to_le_bytes()));
    append(&[v.vsid, lo, hi]);
    for m in c.mips {
        append(&m.occupancy);
        append(&m.solid_occupancy);
        append(&m.color_offsets);
        append(&m.colors);
    }
    bytes
}

fn take(input: &mut &[u8], n: usize) -> Option<Vec<u32>> {
    let (block, tail) = input.split_at_checked(n.checked_mul(4)?)?;
    *input = tail;
    Some(
        block
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect(),
    )
}

fn level(input: &mut &[u8], side: u32, mip: u32, cursor: &mut u32) -> Option<MipUpload> {
    let vsid = side >> mip;
    let cz = 256 >> mip;
    let occ_words_per_col = occ_words_per_column_for_mip(mip);
    let cols = (vsid * vsid) as usize;
    let len = cols * occ_words_per_col as usize;
    let occupancy = take(input, len)?;
    let solid_occupancy = take(input, len)?;
    let color_offsets = take(input, cols + 1)?;
    if color_offsets[0] != *cursor || color_offsets.windows(2).any(|p| p[0] > p[1]) {
        return None;
    }
    let colors = take(input, (color_offsets[cols] - *cursor) as usize)?;
    *cursor = color_offsets[cols];
    Some(MipUpload {
        vsid,
        cz,
        occ_words_per_col,
        occupancy,
        solid_occupancy,
        color_offsets,
        colors,
    })
}

fn levels(mut input: &[u8], side: u32) -> Option<Vec<MipUpload>> {
    let mut cursor = 0;
    let mips = (1..gpu_mip_count(side))
        .map(|m| level(&mut input, side, m, &mut cursor))
        .collect::<Option<Vec<_>>>()?;
    input.is_empty().then_some(mips)
}

fn read_header(bytes: &[u8], side: u32) -> Option<(&[u8], u32, u32)> {
    let mut input = bytes.strip_prefix(b"RBD1")?;
    let header = take(&mut input, 3)?;
    if header[0] != side || !(2..=1024).contains(&side) {
        return None;
    }
    Some((input, header[1], header[2]))
}

/// Decode a backdrop for the specified grid side. A version mismatch or a
/// malformed record lets the loader fall back to the original VXL.
#[must_use]
pub fn decode(bytes: &[u8], side: u32) -> Option<ChunkUpload> {
    let (input, lo, hi) = read_header(bytes, side)?;
    let source_z = match (lo, hi) {
        (u32::MAX, 0) => None,
        (lo, hi) if lo <= hi && hi < 256 => Some((lo, hi)),
        _ => return None,
    };
    let mips = levels(input, side)?;
    let first = &mips[0];
    Some(ChunkUpload {
        vsid: side,
        source_z,
        occupancy: first.occupancy.clone(),
        colors: first.colors.clone(),
        color_offsets: first.color_offsets.clone(),
        mips,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_formats::color::VoxColor;
    #[test]
    fn archived_levels_match_original_and_reject_bad_inputs() {
        let v = Vxl::from_dense(16, |x, y, z| {
            (x < y && z == 17).then_some(VoxColor(0x8012_3456))
        });
        let direct = decompress_backdrop(&v);
        let mut bytes = encode(&v);
        let restored = decode(&bytes, 16).unwrap();
        assert_eq!(restored.source_z, direct.source_z);
        assert_eq!(restored.mips.len(), direct.mips.len());
        for (a, b) in restored.mips.iter().zip(&direct.mips) {
            assert_eq!(a.occupancy, b.occupancy);
            assert_eq!(a.solid_occupancy, b.solid_occupancy);
            assert_eq!(a.color_offsets, b.color_offsets);
            assert_eq!(a.colors, b.colors);
        }
        assert!(decode(&bytes, 32).is_none());
        assert!(decode(&bytes[..bytes.len() - 1], 16).is_none());
        bytes.push(0);
        assert!(decode(&bytes, 16).is_none());
        bytes.pop();
        bytes[12..16].copy_from_slice(&256_u32.to_le_bytes());
        assert!(decode(&bytes, 16).is_none());
        let empty = Vxl::from_dense(16, |_, _, _| None);
        assert_eq!(decode(&encode(&empty), 16).unwrap().source_z, None);
    }
}
