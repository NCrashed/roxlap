//! Wire data common to the KV6 and KVX sprite formats.

use crate::Rgb6;

pub(crate) const PALETTE_LEN: usize = 256 * 3;

pub(crate) fn palette(bytes: &[u8; PALETTE_LEN]) -> [Rgb6; 256] {
    let (entries, _) = bytes.as_chunks::<3>();
    std::array::from_fn(|i| {
        let [r, g, b] = entries[i];
        Rgb6 { r, g, b }
    })
}

pub(crate) fn write_palette(out: &mut Vec<u8>, palette: &[Rgb6; 256]) {
    for entry in palette {
        out.extend_from_slice(&[entry.r, entry.g, entry.b]);
    }
}

// KV6 stores lengths, KVX stores offsets. Both write a flat u32 table
// followed by rows of u16 values, including any format-specific sentinels.
pub(crate) fn table_bytes(x: &[u32], xy: &[Vec<u16>]) -> usize {
    size_of_val(x)
        + xy.iter()
            .map(|row| size_of_val(row.as_slice()))
            .sum::<usize>()
}

pub(crate) fn write_tables(out: &mut Vec<u8>, x: &[u32], xy: &[Vec<u16>]) {
    for value in x {
        out.extend_from_slice(&value.to_le_bytes());
    }
    for value in xy.iter().flatten() {
        out.extend_from_slice(&value.to_le_bytes());
    }
}
