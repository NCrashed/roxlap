//! Vxl → (occupancy bitmap, colour offsets, packed colour
//! array). Pure CPU; no wgpu deps in this module. Shape:
//!
//! * `occupancy[x, y]` is 8 contiguous u32 words covering z=0..256,
//!   one bit per voxel with z-innermost ordering. Bit position of
//!   voxel `(x, y, z)` is `z + (x + y*vsid)*CHUNK_Z`; the word
//!   index is `(x + y*vsid)*8 + z/32` and the bit-in-word is `z & 31`.
//!   This packs each column's 256 z-bits into 8 contiguous u32s so
//!   the GPU shader can rank-count solid voxels in O(8 popcount)
//!   instead of O(z) sequential bit fetches.
//! * `color_offsets[x + y*vsid]` — u32 = base index into `colors`
//!   for that column's voxels in ascending z. `vsid*vsid + 1`
//!   entries; trailing sentinel = `colors.len()`.
//! * `colors[..]` — packed u32 per occupied voxel, ordered first by
//!   column index then by ascending z within the column.
//!
//! The voxlap slab format interleaves floor and ceiling colour
//! ranges across slab boundaries, with implicit "bedrock" voxels
//! filling the gap between a slab's textured floor and the next
//! slab's air-gap top. Bedrock has no per-voxel colour in the slab
//! data — voxlap stores only textured surfaces.
//!
//! **Bedrock-as-solid** (cliff-face fix): each [`MipUpload`] carries
//! *two* bitmaps — `occupancy` (textured voxels only, for the colour
//! rank) and `solid_occupancy` (textured surfaces **plus** the
//! implicit bedrock interior below them). The marcher hit-tests
//! `solid_occupancy`, so vertical wall/cliff faces are opaque; a
//! bedrock hit (solid but uncoloured) inherits the colour of the
//! textured surface above it. Bedrock is still stored as **1 bit**,
//! not a per-voxel colour, so the colour array stays
//! `O(textured voxels)` — storing bedrock colours would balloon a
//! vsid=128 chunk from ~80 KiB to ~10 MiB. The cost is one extra
//! occupancy bitmap (occupancy storage doubles; colours unchanged).
//!
//! (Originally "bedrock-as-air", GPU.4: bedrock was dropped entirely,
//! which left cliff faces transparent to the sky.)
//!
//! This is `O(textured voxels)` work; not on the render hot path.

#![allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    clippy::verbose_bit_mask
)]

pub(crate) mod edits;
mod floor;

use roxlap_formats::vxl::Vxl;

/// Z-extent of every voxlap column — matches `roxlap_formats`'
/// private `MAXZDIM` (`voxlap5.h:10`). Re-declared here so this
/// module stays a pure consumer of the public `Vxl` surface.
pub const CHUNK_Z: u32 = 256;

/// CPU-decompressed chunk ready to upload to the GPU.
#[derive(Debug, Clone)]
pub struct ChunkUpload {
    /// Exact mip-zero bounds, even if the fine level is streamed.
    pub source_z: Option<(u32, u32)>,
    /// XY extent of the chunk in voxels — typically `roxlap-scene`'s
    /// `CHUNK_SIZE_XY = 128`. Same as `Vxl::vsid`.
    pub vsid: u32,
    /// Mips in finest-first order. Full uploads start at mip zero.
    /// Streamed backdrops start at mip one and are only for scenes using
    /// a shared detail cache.
    pub mips: Vec<MipUpload>,
}

/// Number of u32 words per column in the occupancy bitmap
/// (`CHUNK_Z` bits packed 32-per-word). With `CHUNK_Z = 256` this is
/// exactly 8 — the rank-count loop in the GPU shader runs in 8
/// iterations max.
pub const OCC_WORDS_PER_COLUMN: u32 = CHUNK_Z / 32;

/// number of mip levels [`decompress_chunk`] builds per
/// chunk (capped by the chunk's own `vsid` / `CHUNK_Z` halving).
/// Matches the CPU demo's `OpticastSettings::mip_levels = 6`, so the
/// GPU mip ladder reaches the same ray-depth as the CPU path
/// (`mip_scan_dist · 2⁵`). The per-mip relative-offset tables in
/// [`crate::scene::GridStaticMeta`] are sized to this.
pub const GPU_MAX_MIPS: u32 = 6;

/// how many mip levels a chunk of side `vsid` actually
/// yields under [`GPU_MAX_MIPS`]. Mirrors the stopping rule in
/// [`Vxl::generate_mips`] (`src_vsid > 1 && src_z > 1 && n < max`)
/// so the upload, the per-slot stride math in [`crate::scene`], and
/// the shader all agree on the level count for a given `vsid`.
/// Always `>= 1` (mip-0).
#[must_use]
pub fn gpu_mip_count(vsid: u32) -> u32 {
    let mut n = 1u32;
    let mut v = vsid;
    let mut z = CHUNK_Z as i32;
    while v > 1 && z > 1 && n < GPU_MAX_MIPS {
        v >>= 1;
        z >>= 1;
        n += 1;
    }
    n
}

/// number of occupancy u32 words per column at a given mip
/// (`(CHUNK_Z >> mip)` bits packed 32-per-word, min 1). Mip-0 is
/// [`OCC_WORDS_PER_COLUMN`] (= 8).
#[must_use]
pub fn occ_words_per_column_for_mip(mip: u32) -> u32 {
    (CHUNK_Z >> mip).div_ceil(32).max(1)
}

/// a chunk's SOLID voxel z-extent (inclusive, in-chunk
/// `0..CHUNK_Z`) from its mip-0 solid bitmap, or `None` for an
/// all-air chunk. Feeds the per-grid `vox_z_lo/hi` marcher clamp in
/// [`crate::scene::GridStaticMeta`]. One pass over the bitmap words
/// (columns are z-major, so a word's z window is
/// `(word % words_per_col) * 32`).
#[must_use]
pub fn solid_z_extent(mip0: &MipUpload) -> Option<(u32, u32)> {
    let wpc = mip0.occ_words_per_col;
    let mut lo = u32::MAX;
    let mut hi = 0u32;
    let mut any = false;
    for (i, &w) in mip0.solid_occupancy.iter().enumerate() {
        if w == 0 {
            continue;
        }
        any = true;
        let zbase = (i as u32 % wpc) * 32;
        lo = lo.min(zbase + w.trailing_zeros());
        hi = hi.max(zbase + 31 - w.leading_zeros());
    }
    any.then_some((lo, hi))
}

/// one mip level of a chunk in the GPU upload shape. Mip-N
/// has `(vsid >> mip)²` columns spanning z = 0..`CHUNK_Z >> mip`.
///
/// `color_offsets` are **absolute within the chunk's whole colour
/// block** (cumulative across mips): mip-0's run [0..n0], mip-1's
/// run [n0..n0+n1], etc. So `colors` of all mips concatenated in
/// level order index directly via `chunk_colors_base + offset +
/// rank` — the same formula the shader already uses for mip-0,
/// independent of which mip is being read.
#[derive(Debug, Clone)]
pub struct MipUpload {
    /// XY column extent at this mip = `vsid >> mip`.
    pub vsid: u32,
    /// Z-extent at this mip = `CHUNK_Z >> mip`.
    pub cz: u32,
    /// Occupancy words per column at this mip = `cz.div_ceil(32)`.
    pub occ_words_per_col: u32,
    /// `vsid² * occ_words_per_col` packed **textured** occupancy bits
    /// (one set bit per voxel that has an explicit colour). The shader
    /// rank-counts these for the colour lookup.
    pub occupancy: Vec<u32>,
    /// Same shape as `occupancy`, but one set bit per **solid** voxel
    /// — textured surfaces *and* the implicit bedrock interior below
    /// them. The marcher hit-tests against this so vertical
    /// wall/cliff faces are opaque; bedrock hits inherit the colour of
    /// the textured surface above them. (Fixes the "cliff face shows
    /// sky" bedrock-as-air artifact.)
    pub solid_occupancy: Vec<u32>,
    /// `vsid² + 1` cumulative-within-chunk colour offsets.
    pub color_offsets: Vec<u32>,
    /// This mip's packed BGRA colours (ascending z within a column,
    /// columns in `x + y*vsid` order).
    pub colors: Vec<u32>,
}

impl ChunkUpload {
    /// Helper for tests / debug — looks up the colour at `(x, y, z)`
    /// if solid, else `None`. CPU-side mirror of what the GPU shader
    /// computes.
    #[must_use]
    pub fn voxel_at(&self, x: u32, y: u32, z: u32) -> Option<u32> {
        let mip = &self.mips[0];
        if mip.vsid != self.vsid || x >= self.vsid || y >= self.vsid || z >= CHUNK_Z {
            return None;
        }
        let column = (x + y * self.vsid) as usize;
        let words = OCC_WORDS_PER_COLUMN as usize;
        let mask = &mip.occupancy[column * words..][..words];
        let (word, bit) = ((z / 32) as usize, 1 << (z % 32));
        if mask[word] & bit == 0 {
            return None;
        }
        // Colours ascend in z, so count the voxels before this one.
        let before: u32 = mask[..word].iter().map(|w| w.count_ones()).sum();
        let rank = before + (mask[word] & (bit - 1)).count_ones();
        Some(mip.colors[(mip.color_offsets[column] + rank) as usize])
    }
}

/// Decompress a `Vxl` chunk into the GPU upload shape, building the
/// full mip ladder ([`gpu_mip_count`]`(vsid)` levels). Caller
/// guarantees `vxl` is shaped as a roxlap-scene chunk (`vsid`
/// square). If `vxl` already carries at least that many mips (the
/// common scene path — the bake generates 6), they are read
/// directly; otherwise the chunk is cloned and re-mipped so the
/// upload always carries a deterministic, vsid-uniform level count.
#[must_use]
pub fn decompress_chunk(vxl: &Vxl) -> ChunkUpload {
    decode_levels(vxl, 0)
}

/// Decode only mip zero. No mip generation, no copy of the edit arena.
#[must_use]
pub fn decompress_detail(vxl: &Vxl) -> MipUpload {
    decompress_mip(vxl, 0, 0)
}

/// Build the permanent part of a streamed chunk. Its first stored level
/// is mip one. Use exclusively with `GridAllocation::Streamed`.
#[must_use]
pub fn decompress_backdrop(vxl: &Vxl) -> ChunkUpload {
    decode_levels(vxl, 1)
}

fn decode_levels(vxl: &Vxl, first: u32) -> ChunkUpload {
    let vsid = vxl.vsid;
    let target = gpu_mip_count(vsid);

    // Ensure `target` mips are available without mutating the
    // caller's borrow. The terrain + streaming bake already builds
    // 6, so the fast path takes the existing tables (no clone).
    let owned;
    let src: &Vxl = if vxl.mip_count() >= target {
        vxl
    } else {
        // Do not clone the mutable pool or append every mip to its unused tail.
        let mut c = vxl.packed_base();
        c.generate_mips(GPU_MAX_MIPS);
        owned = c;
        &owned
    };

    let mut mips: Vec<MipUpload> = Vec::with_capacity(target as usize);
    let mut color_base = 0u32;
    for m in first..target {
        let mip = decompress_mip(src, m, color_base);
        color_base = *mip.color_offsets.last().expect("offsets non-empty");
        mips.push(mip);
    }

    let m0 = &mips[0];
    ChunkUpload {
        source_z: if first == 0 {
            solid_z_extent(m0)
        } else {
            backdrop_bounds(vxl)
        },
        vsid,
        mips,
    }
}

// A rounded mip-one bound can leak an extra row of pixels at the skyline.
// Once the bottom is known, skip all columns that cannot lower the top.
fn backdrop_bounds(vxl: &Vxl) -> Option<(u32, u32)> {
    let mut lo = u32::MAX;
    let mut hi = 0;
    let mut colors = Vec::new();
    for column in 0..(vxl.vsid * vxl.vsid) as usize {
        let slab = vxl.column_data(column);
        if roxlap_formats::vxl::slab_is_empty_column(slab)
            || (hi == CHUNK_Z - 1 && u32::from(slab[1]) >= lo)
        {
            continue;
        }
        let mut solid = [0; 8];
        colors.clear();
        decompress_column(slab, CHUNK_Z, &mut [0; 8], &mut solid, &mut colors);
        for (i, bits) in solid.into_iter().enumerate().filter(|(_, bits)| *bits != 0) {
            let z = i as u32 * 32;
            lo = lo.min(z + bits.trailing_zeros());
            hi = hi.max(z + 31 - bits.leading_zeros());
        }
    }
    (lo <= hi).then_some((lo, hi))
}

/// Decompress a single mip level `mip` of `src` into a [`MipUpload`].
/// `color_base` is the cumulative colour count of all finer mips
/// (mips `< mip`) so this level's `color_offsets` stay absolute
/// within the chunk's whole colour block.
#[must_use]
fn decompress_mip(src: &Vxl, mip: u32, color_base: u32) -> MipUpload {
    let vsid = src.vsid >> mip;
    let cz = CHUNK_Z >> mip;
    let occ_words_per_col = occ_words_per_column_for_mip(mip);
    let columns = vsid as usize * vsid as usize;
    let words = occ_words_per_col as usize;
    let mut occupancy = vec![0; columns * words];
    let mut solid_occupancy = vec![0; columns * words];
    let mut color_offsets = Vec::with_capacity(columns + 1);
    let mut colors = Vec::with_capacity(columns * 4);

    color_offsets.push(color_base);
    let masks = occupancy.chunks_exact_mut(words);
    for (column, (textured, solid)) in masks
        .zip(solid_occupancy.chunks_exact_mut(words))
        .enumerate()
    {
        let slab = src.column_data_for_mip(mip, column);
        decompress_column(slab, cz, textured, solid, &mut colors);
        color_offsets.push(color_base + u32::try_from(colors.len()).expect("colours fit in u32"));
    }

    MipUpload {
        vsid,
        cz,
        occ_words_per_col,
        occupancy,
        solid_occupancy,
        color_offsets,
        colors,
    }
}

/// Decode one column of `cz` voxels into two masks and its colours, in
/// ascending z.
///
/// A voxel is *textured* if it has a colour. The buried rock below a
/// textured voxel is *solid* but has none, and takes the colour of the
/// surface above it when drawn. A black colour marks the placeholder of an
/// empty column and counts as air.
pub(crate) fn decompress_column(
    slab: &[u8],
    cz: u32,
    textured: &mut [u32],
    solid: &mut [u32],
    colors: &mut Vec<u32>,
) {
    if slab[0] == 0 {
        floor::decode(slab, cz, textured, solid, colors);
    } else {
        decode_chain(slab, cz, textured, solid, colors);
    }
}

fn decode_chain(
    slab: &[u8],
    cz: u32,
    textured: &mut [u32],
    solid: &mut [u32],
    colors: &mut Vec<u32>,
) {
    let mut ranges = ColorRanges::new(slab);
    let mut range = ranges.next();
    let mut have_surface = false;
    for (top, bottom) in SolidRuns::new(slab, cz as i32) {
        let mut z = top;
        while z < bottom {
            while range.as_ref().is_some_and(|r| z >= r.end) {
                range = ranges.next();
            }
            // Rock up to the next voxel with a colour.
            let next = range.as_ref().map_or(bottom, |r| r.start.min(bottom));
            if z < next {
                if have_surface {
                    fill(solid, z, next);
                }
                z = next;
                continue;
            }
            let Some(r) = &range else { break };
            let end = r.end.min(bottom);
            let bytes = &r.colors[(z - r.start) as usize * 4..(end - r.start) as usize * 4];
            for (z, &color) in (z as usize..).zip(bytes.as_chunks::<4>().0) {
                let color = u32::from_le_bytes(color);
                if color & 0x00ff_ffff != 0 {
                    textured[z / 32] |= 1 << (z % 32);
                    solid[z / 32] |= 1 << (z % 32);
                    colors.push(color);
                    have_surface = true;
                }
            }
            z = end;
        }
    }
}

/// Set the bits `from..to`.
fn fill(mask: &mut [u32], from: i32, to: i32) {
    let (from, to) = (from as usize, to as usize);
    for (i, word) in mask
        .iter_mut()
        .enumerate()
        .take(to.div_ceil(32))
        .skip(from / 32)
    {
        let start = i * 32;
        let low = u32::MAX << from.saturating_sub(start);
        let high = u32::MAX >> (32 - (to - start).min(32));
        *word |= low & high;
    }
}

/// The solid `[top, bottom)` ranges of a column, as voxlap's `expandrle`
/// finds them. The last one reaches down to `cz`, unless the column ends
/// in air.
struct SolidRuns<'s> {
    slab: &'s [u8],
    at: usize,
    top: Option<i32>,
    cz: i32,
}

impl<'s> SolidRuns<'s> {
    fn new(slab: &'s [u8], cz: i32) -> Self {
        let empty = roxlap_formats::vxl::slab_is_empty_column(slab);
        Self {
            slab,
            at: 0,
            top: (!empty).then(|| i32::from(slab[1])),
            cz,
        }
    }
}

impl Iterator for SolidRuns<'_> {
    type Item = (i32, i32);

    fn next(&mut self) -> Option<(i32, i32)> {
        let top = self.top?;
        while self.slab[self.at] != 0 {
            self.at += usize::from(self.slab[self.at]) * 4;
            let [next, z1, z1c, z0] = header(self.slab, self.at);
            // The chain ends in air. `z1c == z1 - 1` doesn't mean that:
            // it is a floor buried in rock.
            if next == 0 && z1c + 1 < z1 {
                self.top = None;
                return Some((top, z0));
            }
            if z0 < z1 {
                self.top = Some(z1);
                return Some((top, z0));
            }
        }
        self.top = None;
        Some((top, self.cz))
    }
}

fn header(slab: &[u8], at: usize) -> [i32; 4] {
    [0, 1, 2, 3].map(|i| i32::from(slab[at + i]))
}

/// Colours for the voxels `start..end`, four bytes each.
struct ColorRange<'s> {
    start: i32,
    end: i32,
    colors: &'s [u8],
}

/// The coloured voxels of a column from the top down, as in voxlap's
/// `compilerle`. Each slab stores its floor colours, then the ceiling
/// colours of the slab after it.
struct ColorRanges<'s> {
    slab: &'s [u8],
    at: usize,
    floor_next: bool,
    done: bool,
}

impl<'s> ColorRanges<'s> {
    fn new(slab: &'s [u8]) -> Self {
        Self {
            slab,
            at: 0,
            floor_next: true,
            done: false,
        }
    }
}

impl<'s> Iterator for ColorRanges<'s> {
    type Item = ColorRange<'s>;

    fn next(&mut self) -> Option<ColorRange<'s>> {
        if self.done {
            return None;
        }
        let [next, z1, z1c, _] = header(self.slab, self.at);
        if self.floor_next {
            self.floor_next = false;
            self.done = next == 0;
            let first = self.at + 4;
            let len = (z1c + 1 - z1).max(0) as usize * 4;
            return Some(ColorRange {
                start: z1,
                end: z1c + 1,
                colors: &self.slab[first..first + len],
            });
        }
        self.floor_next = true;
        self.at += next as usize * 4;
        let [.., end] = header(self.slab, self.at);
        let start = end + z1c - z1 - next + 2;
        let len = (end - start).max(0) as usize * 4;
        Some(ColorRange {
            start,
            end,
            colors: &self.slab[self.at - len..self.at],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_formats::vxl::Vxl;

    /// Build a tiny `Vxl` (4×4 columns) where every column is a
    /// single-slab "one floor voxel at z=100" with colour
    /// `0xAARRGGBB = 0x80ff_8000` (red-orange). Used as the
    /// canonical fixture for both CPU and GPU round-trip tests.
    pub(crate) fn fixture_one_voxel_per_column() -> Vxl {
        let vsid: u32 = 4;
        let n_cols = (vsid as usize) * (vsid as usize);
        let mut data = Vec::with_capacity(n_cols * 8);
        let mut column_offset = Vec::with_capacity(n_cols + 1);
        // 0x80ff_8000 little-endian bytes = [0x00, 0x80, 0xff, 0x80]
        // = [B=0x00, G=0x80, R=0xff, A=0x80 (neutral brightness)].
        // Alpha=0x80 keeps the fixture non-empty under the
        // alpha-zero placeholder filter in `decompress_column`.
        let bgra = [0x00, 0x80, 0xff, 0x80];
        for _ in 0..n_cols {
            column_offset.push(u32::try_from(data.len()).expect("offset fits"));
            data.extend_from_slice(&[0, 100, 100, 0]); // nextptr=0, z1=100, z1c=100, z0=0
            data.extend_from_slice(&bgra);
        }
        column_offset.push(u32::try_from(data.len()).expect("offset fits"));

        Vxl {
            vsid,
            ipo: [0.0; 3],
            ist: [1.0, 0.0, 0.0],
            ihe: [0.0, 0.0, 1.0],
            ifo: [0.0, 1.0, 0.0],
            data: data.into_boxed_slice(),
            column_offset: column_offset.into_boxed_slice(),
            mip_base_offsets: Box::new([0, n_cols + 1]),
            vbit: Box::new([]),
            vbiti: 0,
        }
    }

    #[test]
    fn fixture_textured_voxel_carries_slab_colour() {
        let vxl = fixture_one_voxel_per_column();
        let chunk = decompress_chunk(&vxl);
        assert_eq!(chunk.voxel_at(1, 2, 100), Some(0x80ff_8000));
    }

    #[test]
    fn fixture_air_above_textured_is_empty() {
        let vxl = fixture_one_voxel_per_column();
        let chunk = decompress_chunk(&vxl);
        for z in 0..100 {
            assert_eq!(chunk.voxel_at(1, 2, z), None, "z={z} expected air");
        }
    }

    #[test]
    fn fixture_below_textured_is_air_after_bedrock_strip() {
        // Bedrock-as-air refactor (GPU.4 prereq): z>z1c is no
        // longer reported as solid by the GPU decompressor.
        let vxl = fixture_one_voxel_per_column();
        let chunk = decompress_chunk(&vxl);
        for z in 101..CHUNK_Z {
            assert_eq!(
                chunk.voxel_at(1, 2, z),
                None,
                "z={z} expected air (bedrock stripped)"
            );
        }
    }

    #[test]
    fn only_textured_voxels_are_marked_solid() {
        let vxl = fixture_one_voxel_per_column();
        let chunk = decompress_chunk(&vxl);
        // 1 textured voxel per column.
        let solid: u32 = chunk.mips[0].occupancy.iter().map(|w| w.count_ones()).sum();
        let expected = chunk.vsid * chunk.vsid;
        assert_eq!(solid, expected);
    }

    // ---- GPU.11 mip-ladder tests ------------------------------------

    #[test]
    fn gpu_mip_count_matches_generate_mips() {
        // vsid=128 chunk supports the full GPU_MAX_MIPS=6.
        assert_eq!(gpu_mip_count(128), 6);
        // Small vsid caps the ladder where halving hits 1.
        assert_eq!(gpu_mip_count(4), 3); // 4 -> 2 -> 1
        assert_eq!(gpu_mip_count(2), 2); // 2 -> 1
        assert_eq!(gpu_mip_count(1), 1);
    }

    #[test]
    fn occ_words_per_column_halves_with_z() {
        assert_eq!(occ_words_per_column_for_mip(0), 8); // 256/32
        assert_eq!(occ_words_per_column_for_mip(1), 4); // 128/32
        assert_eq!(occ_words_per_column_for_mip(2), 2); // 64/32
        assert_eq!(occ_words_per_column_for_mip(3), 1); // 32/32
        assert_eq!(occ_words_per_column_for_mip(4), 1); // 16 -> min 1
        assert_eq!(occ_words_per_column_for_mip(5), 1); // 8 -> min 1
    }

    #[test]
    fn mip0_has_the_chunk_dimensions() {
        let vxl = fixture_one_voxel_per_column();
        let chunk = decompress_chunk(&vxl);
        assert!(chunk.mips.len() >= 2, "fixture should build a mip ladder");
        let m0 = &chunk.mips[0];
        assert_eq!(m0.vsid, 4);
        assert_eq!(m0.cz, CHUNK_Z);
        assert_eq!(m0.occ_words_per_col, OCC_WORDS_PER_COLUMN);
        assert_eq!(m0.color_offsets[0], 0, "mip-0 starts at colour 0");
    }

    #[test]
    fn each_mip_popcount_equals_color_count() {
        // The 1:1 occupancy-bit ↔ colour invariant must hold at every
        // mip level (the shader's rank-count colour lookup relies on
        // it). The fixture's clone+generate_mips path exercises the
        // coarse levels.
        let vxl = fixture_one_voxel_per_column();
        let chunk = decompress_chunk(&vxl);
        assert_eq!(chunk.mips.len() as u32, gpu_mip_count(4));
        for (m, mip) in chunk.mips.iter().enumerate() {
            let solid: u32 = mip.occupancy.iter().map(|w| w.count_ones()).sum();
            let in_mip = mip.colors.len() as u32;
            assert_eq!(
                solid, in_mip,
                "mip {m}: {solid} solid bits but {in_mip} colours",
            );
            assert_eq!(mip.vsid, 4 >> m as u32);
            assert_eq!(mip.cz, CHUNK_Z >> m as u32);
            assert_eq!(
                mip.occ_words_per_col,
                occ_words_per_column_for_mip(m as u32)
            );
            assert_eq!(
                mip.occupancy.len() as u32,
                mip.vsid * mip.vsid * mip.occ_words_per_col,
            );
            assert_eq!(mip.color_offsets.len() as u32, mip.vsid * mip.vsid + 1);
        }
    }

    #[test]
    fn solid_occupancy_fills_bedrock_below_surface() {
        // The cliff-face fix: every mip's `solid_occupancy` is solid
        // from the textured surface down through the bedrock interior,
        // while `occupancy` (textured) marks only the surface.
        let vxl = fixture_one_voxel_per_column(); // textured at z=100
        let chunk = decompress_chunk(&vxl);
        let m0 = &chunk.mips[0];
        let base = 0usize; // column (0,0)
        let bit = |buf: &[u32], z: u32| (buf[base + (z / 32) as usize] >> (z & 31)) & 1 == 1;

        assert!(bit(&m0.occupancy, 100), "surface textured");
        assert!(bit(&m0.solid_occupancy, 100), "surface solid");
        assert!(!bit(&m0.occupancy, 150), "bedrock is not textured");
        assert!(
            bit(&m0.solid_occupancy, 150),
            "bedrock below surface is solid"
        );
        assert!(bit(&m0.solid_occupancy, 255), "bedrock fills to the bottom");
        assert!(
            !bit(&m0.solid_occupancy, 50),
            "air above the surface stays air"
        );
        // The textured popcount still equals the colour count.
        let solid: u32 = m0.solid_occupancy.iter().map(|w| w.count_ones()).sum();
        let tex: u32 = m0.occupancy.iter().map(|w| w.count_ones()).sum();
        assert!(solid > tex, "solid (surface + bedrock) exceeds textured");
    }

    #[test]
    fn color_offsets_are_absolute_and_monotonic_across_mips() {
        let vxl = fixture_one_voxel_per_column();
        let chunk = decompress_chunk(&vxl);
        let mut prev_end = 0u32;
        for (m, mip) in chunk.mips.iter().enumerate() {
            // Within a mip, offsets are non-decreasing.
            for w in mip.color_offsets.windows(2) {
                assert!(w[0] <= w[1], "mip {m} offsets not monotonic");
            }
            // First offset continues where the previous mip's colours
            // ended (cumulative within the chunk's whole colour block).
            assert_eq!(
                mip.color_offsets[0], prev_end,
                "mip {m} colour base not contiguous",
            );
            // Trailing sentinel == base + this mip's colour count.
            assert_eq!(
                *mip.color_offsets.last().unwrap(),
                prev_end + mip.colors.len() as u32,
            );
            prev_end = *mip.color_offsets.last().unwrap();
        }
    }

    #[test]
    fn color_offsets_partition_colours_correctly() {
        let vxl = fixture_one_voxel_per_column();
        let chunk = decompress_chunk(&vxl);
        let n_cols = (chunk.vsid * chunk.vsid) as usize;
        assert_eq!(chunk.mips[0].color_offsets.len(), n_cols + 1);
        assert_eq!(chunk.mips[0].color_offsets[0], 0);
        // Bedrock is stripped — only the 1 textured voxel/column
        // ends up in colours.
        let per_col = 1;
        for (i, &offset) in chunk.mips[0].color_offsets.iter().enumerate() {
            assert_eq!(
                offset,
                u32::try_from(i).expect("test fixture small") * per_col,
            );
        }
        assert_eq!(
            *chunk.mips[0].color_offsets.last().unwrap() as usize,
            chunk.mips[0].colors.len()
        );
    }

    /// The GPU shadow march's empty-block skip jumps 8³
    /// cell boxes whose mip-(m+3) SOLID bit is clear, so every solid
    /// mip level must be a **superset** of its children: a clear
    /// parent bit must imply all 8 child bits clear, or the skip could
    /// jump over a real occluder. Adjacent-level supersets compose to
    /// any span. Checked over fixtures with terrain, thin plates with
    /// real air gaps, carved caves and isolated pillars.
    #[test]
    fn solid_mips_are_child_supersets() {
        use roxlap_formats::color::VoxColor;
        let c = VoxColor(0x80_60_60_60);
        let fixtures: Vec<(&str, Vxl)> = vec![
            (
                "hilly terrain",
                Vxl::from_dense(64, |x, y, z| {
                    let surf = 20 + ((x / 3 + y / 5) % 17);
                    (z >= surf).then_some(c)
                }),
            ),
            (
                "plates with air gaps",
                Vxl::from_dense(64, |_, _, z| matches!(z, 33 | 100 | 101 | 200).then_some(c)),
            ),
            (
                "carved + pillars",
                Vxl::from_dense(64, |x, y, z| {
                    let solid = z >= 40;
                    let cave = {
                        let (dx, dy, dz) = (x as i32 - 32, y as i32 - 32, z as i32 - 60);
                        dx * dx + dy * dy + dz * dz <= 15 * 15
                    };
                    let pillar = x % 23 == 1 && y % 19 == 2 && z >= 10;
                    ((solid && !cave) || pillar).then_some(c)
                }),
            ),
        ];
        let bit = |m: &MipUpload, x: u32, y: u32, z: u32| -> bool {
            let w = (x + y * m.vsid) * m.occ_words_per_col + (z >> 5);
            (m.solid_occupancy[w as usize] >> (z & 31)) & 1 != 0
        };
        for (name, vxl) in &fixtures {
            let up = decompress_chunk(vxl);
            for l in 0..up.mips.len() - 1 {
                let (fine, coarse) = (&up.mips[l], &up.mips[l + 1]);
                for y in 0..coarse.vsid {
                    for x in 0..coarse.vsid {
                        for z in 0..coarse.cz {
                            if bit(coarse, x, y, z) {
                                continue;
                            }
                            for d in 0..8u32 {
                                let (fx, fy, fz) =
                                    (2 * x + (d & 1), 2 * y + ((d >> 1) & 1), 2 * z + (d >> 2));
                                if fx < fine.vsid && fy < fine.vsid && fz < fine.cz {
                                    assert!(
                                        !bit(fine, fx, fy, fz),
                                        "{name}: mip {} clear at ({x},{y},{z}) but child \
                                         ({fx},{fy},{fz}) solid at mip {l}",
                                        l + 1,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
