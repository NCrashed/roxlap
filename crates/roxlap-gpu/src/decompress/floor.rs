//! A terminal floor needs no run list or scan of the implicit solid below it.
pub(super) fn decode(
    slab: &[u8],
    height: u32,
    occupancy: &mut [u32],
    solid: &mut [u32],
    colors: &mut Vec<u32>,
) {
    let top = usize::from(slab[1]);
    let end = (usize::from(slab[2]) + 1).min(height as usize);
    let before = colors.len();
    for (z, bytes) in (top..end).zip(slab[4..].as_chunks::<4>().0) {
        let color = u32::from_le_bytes(*bytes);
        if color & 0x00ff_ffff != 0 {
            let bit = 1 << (z % 32);
            occupancy[z / 32] |= bit;
            solid[z / 32] |= bit;
            colors.push(color);
        }
    }
    // Empty sentinels, buried terminals and zero-RGB placeholders have
    // no visible surface. They must not acquire an implicit floor.
    if colors.len() > before && end < height as usize {
        let last = (height as usize - 1) / 32;
        solid[end / 32] |= u32::MAX << (end % 32);
        solid[end / 32 + 1..=last].fill(u32::MAX);
        solid[last] &= u32::MAX >> (height.wrapping_neg() % 32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_columns_match_the_slab_walker_at_every_mip_and_word_boundary() {
        for height in [8u32, 16, 32, 64, 128, 256] {
            for top in 0..height {
                for len in [0, 1, 2, 9, 32, 63] {
                    let end = (top + len).min(256);
                    let mut slab = vec![0, top as u8, end.wrapping_sub(1) as u8, 0];
                    if end == 0 {
                        continue;
                    }
                    for z in top..end {
                        let color = if z % 3 == 0 {
                            0x8000_0000
                        } else {
                            0x8001_0200 | z
                        };
                        slab.extend_from_slice(&color.to_le_bytes());
                    }
                    let n = height.div_ceil(32) as usize;
                    let blank = || (vec![0; n], vec![0; n], vec![77]);
                    let (mut occ, mut solid, mut colors) = blank();
                    let (mut o, mut s, mut c) = blank();
                    super::super::decode_chain(&slab, height, &mut o, &mut s, &mut c);
                    decode(&slab, height, &mut occ, &mut solid, &mut colors);
                    assert_eq!(
                        (occ, solid, colors),
                        (o, s, c),
                        "height {height} z {top}..{end}"
                    );
                }
            }
        }
    }
}
