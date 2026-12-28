//! The fog-of-war mask as the shaders read it. [`pack_fog_mask`] is the
//! only writer of the header layout, for the renderer and for tests.
//!
//! Buffer layout (mirrors `grid_march.wgsl`'s `FOG_*` consts):
//! word 0 `FOG_FLAGS` (0 = off; bit 0 on, bit 1
//! [`FOG_FLAG_UNSEEN_OCCLUDES`], bits 8-12 [`FOG_SPAN_SHIFT`]) · 1
//! `FOG_GRID` (per-grid slot) · 2
//! `FOG_DECKS_N` · 3–4 origin cell (i32) · 5 width · 6 height · 7–8
//! `memory_dim`/`memory_desaturate` (f32 bits) · 9.. up to
//! [`FOG_MAX_DECKS`] `(z_top, z_bottom)` i32 pairs · then
//! `FOG_ACTIVE_DECK` (the observer's deck — every voxel is classified
//! against it, not its own z) · [`FOG_HEADER_WORDS`].. deck-major,
//! row-major mask bytes packed 4 cells / u32.

/// Header word count before the packed cells (`FOG_CELLS_BASE` in WGSL).
pub const FOG_HEADER_WORDS: usize = 18;
/// Word 0, bit 0: fog is on at all. A zero word 0 is the disabled buffer.
pub const FOG_FLAG_ON: u32 = 1;
/// Word 0, bit 1: never-seen ground on the observer's OWN deck renders
/// opaque black rather than as air
/// ([`VisionConfig::unseen_occludes`](../../roxlap_scene/fow/struct.VisionConfig.html)).
///
/// A flag bit in word 0 rather than a new header word, because the header
/// layout is mirrored by hand in three places and widening it is the
/// change most likely to go wrong quietly.
pub const FOG_FLAG_UNSEEN_OCCLUDES: u32 = 2;
/// Word 0, bits 8–12: `log2` of the mask's cell span — how many grid
/// columns one mask cell covers, per axis
/// ([`VisionConfig::cell_span`](../../roxlap_scene/fow/struct.VisionConfig.html)).
/// The shader shifts a voxel's grid-local XY down by this before
/// indexing, so `0` is the mask-cell-per-column mask this was before a
/// span existed.
///
/// In the flags word for the reason [`FOG_FLAG_UNSEEN_OCCLUDES`] is: the
/// header layout is mirrored by hand in three places, and a span is five
/// bits, not a word.
pub const FOG_SPAN_SHIFT: u32 = 8;
/// Max decks the shader's `fog_mask` deck loop scans (`FOG_MAX_DECKS`).
pub const FOG_MAX_DECKS: usize = 4;
/// Word index of the observer's active deck (`FOG_ACTIVE_DECK` in WGSL),
/// just past the [`FOG_MAX_DECKS`] band pairs (`9 + 2*4`).
pub const FOG_ACTIVE_DECK: usize = 17;

/// One grid's fog, for [`pack_fog_mask`].
#[derive(Clone, Copy, Debug)]
pub struct FogMask<'a> {
    /// Index of the grid in the scene upload.
    pub grid_index: u32,
    /// Mask cell of the first entry of `cells`, in grid space.
    pub origin_cell: [i32; 2],
    /// Mask size in cells.
    pub width: u32,
    /// See [`Self::width`].
    pub height: u32,
    /// Grid columns per cell and axis, rounded down to a power of two.
    pub cell_span: u32,
    /// Inclusive `[z_top, z_bottom]` bands. The shader only knows the first
    /// [`FOG_MAX_DECKS`]; more are dropped with a warning.
    pub decks: &'a [[i32; 2]],
    /// The observer's deck. It classifies every voxel, whatever its own z,
    /// so stairs seen through a hole read as part of the deck you stand
    /// on. Clamped to the last deck.
    pub active_deck: usize,
    /// Brightness of remembered ground, from 0 to 1.
    pub memory_dim: f32,
    /// How grey remembered ground looks, from 0 to 1.
    pub memory_desaturate: f32,
    /// Draw ground of the observer's deck that was never seen as black
    /// instead of leaving it out.
    pub unseen_occludes: bool,
    /// One byte per cell: decks first, then rows.
    pub cells: &'a [u8],
}

/// Pack a fog mask for `set_fog_mask`.
#[must_use]
pub fn pack_fog_mask(mask: &FogMask) -> Vec<u32> {
    if mask.decks.len() > FOG_MAX_DECKS {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            log::warn!(
                "fog-of-war mask has {} decks; the GPU shader scans only {FOG_MAX_DECKS} — \
                 decks {FOG_MAX_DECKS}+ render Hidden on GPU (split the ship or raise \
                 FOG_MAX_DECKS)",
                mask.decks.len(),
            );
        });
    }
    let deck_count = mask.decks.len().min(FOG_MAX_DECKS);
    let mut words = vec![0; FOG_HEADER_WORDS];
    words[0] = FOG_FLAG_ON | (mask.cell_span.max(1).ilog2() << FOG_SPAN_SHIFT);
    if mask.unseen_occludes {
        words[0] |= FOG_FLAG_UNSEEN_OCCLUDES;
    }
    words[1] = mask.grid_index;
    words[2] = deck_count as u32;
    words[3] = mask.origin_cell[0] as u32;
    words[4] = mask.origin_cell[1] as u32;
    words[5] = mask.width;
    words[6] = mask.height;
    words[7] = mask.memory_dim.to_bits();
    words[8] = mask.memory_desaturate.to_bits();
    let decks = mask.decks[..deck_count].as_flattened();
    for (word, &z) in words[9..FOG_ACTIVE_DECK].iter_mut().zip(decks) {
        *word = z as u32;
    }
    // In range even for a stale deck, as the shader indexes with it.
    words[FOG_ACTIVE_DECK] = mask.active_deck.min(deck_count.saturating_sub(1)) as u32;
    let (cells, rest) = mask.cells.as_chunks::<4>();
    words.extend(cells.iter().map(|&c| u32::from_le_bytes(c)));
    if !rest.is_empty() {
        let mut last = [0; 4];
        last[..rest.len()].copy_from_slice(rest);
        words.push(u32::from_le_bytes(last));
    }
    words
}

/// The disabled fog buffer (`FOG_ENABLED == 0`): the shader reads
/// one word and skips, so a scene with no fog is byte-identical. Bound as
/// the dummy at build and written when `FrameParams::fow` clears.
#[must_use]
pub fn disabled_fog_mask() -> Vec<u32> {
    vec![0u32; 4]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_layout() {
        let w = pack_fog_mask(&FogMask {
            grid_index: 3,
            origin_cell: [-128, 256],
            width: 2,
            height: 1,
            cell_span: 1,
            decks: &[[10, 20], [30, 40]],
            active_deck: 1,
            memory_dim: 0.5,
            memory_desaturate: 0.25,
            unseen_occludes: false,
            cells: &[0xC1, 0x02, 0x83, 0x00],
        });
        assert_eq!(w[0], FOG_FLAG_ON);
        assert_eq!(w[1], 3);
        assert_eq!(w[2], 2);
        assert_eq!(w[3] as i32, -128);
        assert_eq!(w[4], 256);
        assert_eq!(w[5], 2);
        assert_eq!(w[6], 1);
        assert_eq!(f32::from_bits(w[7]), 0.5);
        assert_eq!(f32::from_bits(w[8]), 0.25);
        assert_eq!((w[9] as i32, w[10] as i32), (10, 20));
        assert_eq!((w[11] as i32, w[12] as i32), (30, 40));
        assert_eq!(w[FOG_ACTIVE_DECK], 1, "active deck");
        assert_eq!(w[18], 0x0083_02C1);
        assert_eq!(w.len(), 19);
    }

    #[test]
    fn truncates_excess_decks() {
        let decks = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]; // 5 > MAX 4
        let w = pack_fog_mask(&FogMask {
            grid_index: 0,
            origin_cell: [0, 0],
            width: 1,
            height: 1,
            cell_span: 1,
            decks: &decks,
            active_deck: 0,
            memory_dim: 1.0,
            memory_desaturate: 0.0,
            unseen_occludes: false,
            cells: &[0],
        });
        assert_eq!(w[2], FOG_MAX_DECKS as u32, "deck count clamps to MAX");
    }

    /// The span rides word 0 above the flag bits, as its `log2` — the
    /// shader shifts by it, so a span that is not a power of two is
    /// rounded down rather than turned into a fractional shift nothing
    /// can perform. A span of one leaves word 0 exactly as it was before
    /// spans existed, which is what keeps every hull mask byte-stable.
    #[test]
    fn the_cell_span_rides_word_zero_as_a_shift() {
        let pack = |span| {
            pack_fog_mask(&FogMask {
                grid_index: 0,
                origin_cell: [0, 0],
                width: 1,
                height: 1,
                cell_span: span,
                decks: &[[0, 1]],
                active_deck: 0,
                memory_dim: 1.0,
                memory_desaturate: 0.0,
                unseen_occludes: false,
                cells: &[0],
            })
        };
        assert_eq!(pack(1)[0], FOG_FLAG_ON, "span 1 is shift 0");
        assert_eq!(pack(16)[0] >> FOG_SPAN_SHIFT, 4);
        assert_eq!(pack(0)[0] >> FOG_SPAN_SHIFT, 0, "no span is one column");
        assert_eq!(pack(24)[0] >> FOG_SPAN_SHIFT, 4, "rounded down to 16");
        // …and the flags underneath are untouched by any of it.
        assert_eq!(pack(16)[0] & 0xff, FOG_FLAG_ON);
    }

    /// The occlude-unexplored choice rides word 0 beside the on bit, so a
    /// shader that reads word 0 as a plain boolean would silently treat a
    /// shrouded map as fog-off. Both bits, checked together.
    #[test]
    fn unseen_occludes_is_a_flag_beside_the_on_bit() {
        let plain = pack_fog_mask(&FogMask {
            grid_index: 0,
            origin_cell: [0, 0],
            width: 1,
            height: 1,
            cell_span: 1,
            decks: &[[0, 1]],
            active_deck: 0,
            memory_dim: 1.0,
            memory_desaturate: 0.0,
            unseen_occludes: false,
            cells: &[0],
        });
        assert_eq!(plain[0], FOG_FLAG_ON);
        assert_eq!(plain[0] & FOG_FLAG_UNSEEN_OCCLUDES, 0);

        let shrouded = pack_fog_mask(&FogMask {
            grid_index: 0,
            origin_cell: [0, 0],
            width: 1,
            height: 1,
            cell_span: 1,
            decks: &[[0, 1]],
            active_deck: 0,
            memory_dim: 1.0,
            memory_desaturate: 0.0,
            unseen_occludes: true,
            cells: &[0],
        });
        assert_eq!(shrouded[0] & FOG_FLAG_ON, FOG_FLAG_ON, "still on");
        assert_eq!(
            shrouded[0] & FOG_FLAG_UNSEEN_OCCLUDES,
            FOG_FLAG_UNSEEN_OCCLUDES
        );
        assert_ne!(shrouded[0], 0, "a zero word 0 is the disabled buffer");
    }

    #[test]
    fn active_deck_clamps_to_deck_count() {
        // A stale/over-range active deck must not index past the layers.
        let w = pack_fog_mask(&FogMask {
            grid_index: 0,
            origin_cell: [0, 0],
            width: 1,
            height: 1,
            cell_span: 1,
            decks: &[[0, 1], [2, 3]],
            active_deck: 9,
            memory_dim: 1.0,
            memory_desaturate: 0.0,
            unseen_occludes: false,
            cells: &[0],
        });
        assert_eq!(w[FOG_ACTIVE_DECK], 1, "clamped to last valid deck");
    }
}
