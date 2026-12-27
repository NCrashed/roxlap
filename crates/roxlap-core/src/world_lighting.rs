//! World-voxel lighting bake.
//!
//! Walks every visible voxel inside a 3D bounding box and writes its
//! per-voxel brightness byte (the high byte of the packed colour, which
//! the renderer multiplies into the RGB — see [`crate::dda`]'s `shade`)
//! from the engine's current `LightSrc` set + lightmode.
//!
//! Lighting modes:
//! - `lightmode == 1`: cheap directional bake — every voxel gets
//!   shading from a single fixed sun direction:
//!   `(n.y * 0.5 + n.z) * 64 + 103.5` clamped to `[0, 255]`.
//! - `lightmode == 2`: per-light point-light bake — for each light in
//!   range, subtract `g * h * sc`, where `g = 1/(d·d²) - 1/(r·r²)`
//!   (cube-falloff with a hard cutoff at radius `r`) and
//!   `h = surface_normal · light_delta` (front-lit faces contribute;
//!   back faces are skipped). Subtracted from a base
//!   `(n.y * 0.5 + n.z) * 16 + 47.5`.
//! - `lightmode == 3`: bake [ambient occlusion](EstNormCache::ambient_occlusion)
//!   with a neutral level of 128.
//! - [`MODULATE_AO`]: apply that occlusion to existing light once.
//!
//! The surface normal `n` comes from [`EstNormCache::estnorm`] — the
//! occupancy gradient of a voxel's 5×5×5 neighbourhood.

use glam::{IVec2, IVec3, Vec3};
use rayon::prelude::*;
use roxlap_formats::edit::MAXZDIM;

use crate::color::NEUTRAL;
use crate::engine::LightSrc;

// Values of `lightmode`. 1 is the directional bake; everything from
// `POINT_LIGHTS` up except `AMBIENT_OCCLUSION` bakes point lights.
const UNLIT: u32 = 0;
const POINT_LIGHTS: u32 = 2;
const AMBIENT_OCCLUSION: u32 = 3;

/// Bytes per slab record: a header or one voxel colour.
const RECORD: i32 = 4;
/// Where the alpha (brightness) byte is in a voxel colour.
const ALPHA: i32 = 3;

/// One column's voxels, a bit each: bit `z` is set if it is solid.
type ColumnBits = [u32; COLUMN_WORDS];
const COLUMN_WORDS: usize = MAXZDIM as usize / 32;

/// Estnorm neighbourhood radius. The surface normal at a voxel is
/// estimated from the solid/air pattern in the surrounding
/// `(2*RAD+1)³ = 5×5×5` cube.
pub const ESTNORMRAD: i32 = 2;

/// AO.2 — ambient-occlusion sampling radius (≤ `ESTNORMRAD`, so the same
/// cache padding suffices). The per-exposed-face method (see
/// [`EstNormCache::ambient_occlusion`]) is concave-only at any radius; this
/// just sets how far a concave contact's darkening reaches. `1` keeps it a
/// tight 1-voxel edge; raise for a wider contact band.
pub(crate) const AO_RAD: i32 = 1;
const _: () = assert!(AO_RAD <= ESTNORMRAD);

/// AO.0 — how dark a fully-occluded voxel gets, as a fraction removed from
/// the open-voxel ambient. `0.8` ⇒ a deep crevice keeps 20% of the ambient.
pub(crate) const AO_STRENGTH: f32 = 0.8;

/// Like lightmode 3, but multiply the existing brightness by the AO
/// factor. Apply once to a freshly lit surface, since this accumulates.
pub const MODULATE_AO: u32 = 4;

/// AO.2 — tunable ambient-occlusion bake parameters (the `lightmode == 3`
/// knobs). [`Default`] matches the AO.0/AO.1 constants.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AoParams {
    /// Fraction of ambient removed at full occlusion (`0` = off, `1` = black
    /// crevices before `min_floor`).
    pub strength: f32,
    /// Sampling reach in voxels (clamped to `ESTNORMRAD`). `1` = tight edge.
    pub radius: i32,
    /// Lower bound on the darkening factor — crevices never dim below
    /// `min_floor` of the open ambient (`0` ⇒ governed by `strength` alone).
    pub min_floor: f32,
}

impl Default for AoParams {
    fn default() -> Self {
        Self {
            strength: AO_STRENGTH,
            radius: AO_RAD,
            min_floor: 0.0,
        }
    }
}

/// `bits k..31 set, low k bits clear` (`!0 << k`). Used by
/// [`expandbit256`] to fill from an air→solid transition up to the
/// top of a 32-bit word.
pub(crate) const fn xbsflor(k: usize) -> u32 {
    u32::MAX.unbounded_shl(k as u32)
}

/// `~xbsflor[k]` — low `k` bits set. Fills from the bottom of a word
/// up to a solid→air transition.
pub(crate) const fn xbsceil(k: usize) -> u32 {
    !xbsflor(k)
}

/// Decode a `.vxl` slab column into a 256-bit "voxel solid" bitset,
/// low-bit-first / low-z-first.
///
/// In the output, bit `z` is set iff the voxel at depth `z` in this column is
/// solid (including the hidden interior between a slab's coloured top
/// and the next slab). This is a straight read of the `.vxl` column
/// layout: each slab record's byte 1 is its top z (air→solid) and byte
/// 3 the next slab's bottom (solid→air). Whole 32-bit words between
/// transitions are flushed as all-air (`0`) or all-solid (`!0`); the
/// word holding a transition gets a partial mask via
/// [`xbsflor`] / [`xbsceil`].
pub(crate) fn expandbit256(column: &[u8], bits: &mut ColumnBits) {
    let mut src_idx: usize = 0;
    let mut dst_idx: usize = 0;
    let mut bitpos: i32 = 32;
    let mut word: u32 = 0;

    // First iteration: jump straight to the v[1] transition (no
    // preceding slab whose v[3] we'd need to flush).
    let mut go_to_v3 = false;

    'outer: loop {
        if go_to_v3 {
            // v[3] : solid → air transition.
            if src_idx + 3 >= column.len() {
                break;
            }
            let mut delta = i32::from(column[src_idx + 3]) - bitpos;
            while delta >= 0 {
                if dst_idx >= bits.len() {
                    break 'outer;
                }
                bits[dst_idx] = word;
                dst_idx += 1;
                word = u32::MAX;
                bitpos += 32;
                delta -= 32;
            }
            word &= xbsceil((delta + 32) as usize);
        }
        go_to_v3 = true;

        // v[1] : air → solid transition.
        if src_idx + 1 >= column.len() {
            break;
        }
        let mut delta = i32::from(column[src_idx + 1]) - bitpos;
        while delta >= 0 {
            if dst_idx >= bits.len() {
                break 'outer;
            }
            bits[dst_idx] = word;
            dst_idx += 1;
            word = 0;
            bitpos += 32;
            delta -= 32;
        }
        word |= xbsflor((delta + 32) as usize);

        let next_len = i32::from(column[src_idx]);
        if next_len == 0 {
            break;
        }
        src_idx += (next_len * RECORD) as usize;
    }

    // Flush the word in progress; everything below the last slab is solid.
    if bitpos <= bits.len() as i32 * 32 {
        while dst_idx < bits.len() {
            bits[dst_idx] = word;
            dst_idx += 1;
            word = u32::MAX;
        }
    }
}

/// Read bit `z` (`0..256`) of a `[u32; 8]` z-column bitset.
#[inline]
pub(crate) fn bit256(bits: &ColumnBits, z: usize) -> bool {
    (bits[z >> 5] >> (z & 31)) & 1 != 0
}

/// Side of the neighbourhood, and how many voxels it has.
const CUBE: i32 = 2 * ESTNORMRAD + 1;
const CUBE_VOXELS: usize = CUBE.pow(3) as usize;
// The masks and `sum_offsets` are made for 5x5x5 voxels.
const _: () = assert!(ESTNORMRAD == 2);

/// Bit of the voxel at offset `(dx, dy, dz)`, each `-2..=2`, in a
/// 5x5x5 neighbourhood mask. Ascending bits follow the `dy, dx, dz` loops.
const fn cube_bit(dx: i32, dy: i32, dz: i32) -> usize {
    let [x, y, z] = [dx + ESTNORMRAD, dy + ESTNORMRAD, dz + ESTNORMRAD];
    ((y * CUBE + x) * CUBE + z) as usize
}

/// Inverse of [`cube_bit`]: `[dx, dy, dz]`.
const fn cube_offset(bit: usize) -> [i32; 3] {
    let b = bit as i32;
    let [x, y, z] = [b / CUBE % CUBE, b / (CUBE * CUBE), b % CUBE];
    [x - ESTNORMRAD, y - ESTNORMRAD, z - ESTNORMRAD]
}

/// The inner 3x3x3 voxels (offsets `-1..=1`).
const INNER_CUBE: u128 = {
    let mut mask = 0;
    let mut bit = 0;
    while bit < CUBE_VOXELS {
        let [dx, dy, dz] = cube_offset(bit);
        if dx.abs() <= 1 && dy.abs() <= 1 && dz.abs() <= 1 {
            mask |= 1 << bit;
        }
        bit += 1;
    }
    mask
};

/// Masks for adding up offsets along one axis by counting bits. Entry `k`
/// holds the voxels whose `offset + 2` (`0..=4`) has binary digit `k` set.
const X_OFFSET: [u128; 3] = offset_digits(0);
const Y_OFFSET: [u128; 3] = offset_digits(1);
const Z_OFFSET: [u128; 3] = offset_digits(2);

const fn offset_digits(axis: usize) -> [u128; 3] {
    let mut masks = [0; 3];
    let mut bit = 0;
    while bit < CUBE_VOXELS {
        let value = cube_offset(bit)[axis] + ESTNORMRAD;
        let mut k = 0;
        while k < 3 {
            if (value >> k) & 1 != 0 {
                masks[k] |= 1 << bit;
            }
            k += 1;
        }
        bit += 1;
    }
    masks
}

/// Sum of the offsets of all solid voxels along one axis.
#[inline]
fn sum_offsets(cube: u128, digits: &[u128; 3]) -> i32 {
    let count = |mask: u128| (cube & mask).count_ones() as i32;
    // Digits are worth 1, 2 and 4. They encode `offset + 2`, so take the 2
    // back off once per solid voxel.
    count(digits[0]) + 2 * count(digits[1]) + 4 * count(digits[2]) - ESTNORMRAD * count(!0)
}

/// One side of a voxel, as neighbourhood masks.
#[derive(Clone, Copy)]
struct AoFace {
    /// The voxel touching this side; if solid, the side is covered.
    neighbour: u128,
    /// All voxels in front of this side, within the radius.
    front: u128,
}

const FACES: usize = 6;

/// Ambient occlusion lookups for one radius.
struct AoTable {
    faces: [AoFace; FACES],
    /// Sum of the front weights of all exposed faces, by face mask.
    total: [f32; 1 << FACES],
}

/// Tables for radius 1 and 2.
static AO_TABLES: [AoTable; 2] = [AoTable::new(1), AoTable::new(2)];

/// `1 / distance` of each neighbour, by [`cube_bit`].
static AO_WEIGHTS: [f32; CUBE_VOXELS] = {
    let mut weights = [0.0; CUBE_VOXELS];
    let mut bit = 0;
    while bit < CUBE_VOXELS {
        weights[bit] = ao_weight(bit);
        bit += 1;
    }
    weights
};

/// `1 / sqrt(d)` for the squared distance `d` of a neighbour. Spelled out
/// because `sqrt` is not `const`; the centre is never sampled.
const fn ao_weight(bit: usize) -> f32 {
    let [dx, dy, dz] = cube_offset(bit);
    match dx * dx + dy * dy + dz * dz {
        0 => 0.0,
        1 => 1.0,
        2 => 0.707_106_77,
        3 => 0.577_350_26,
        4 => 0.5,
        5 => 0.447_213_6,
        6 => 0.408_248_28,
        8 => 0.353_553_38,
        9 => 0.333_333_34,
        12 => 0.288_675_13,
        _ => unreachable!(),
    }
}

impl AoTable {
    const fn new(radius: i32) -> Self {
        let dirs = [
            [-1, 0, 0],
            [1, 0, 0],
            [0, -1, 0],
            [0, 1, 0],
            [0, 0, -1],
            [0, 0, 1],
        ];
        let mut faces = [AoFace {
            neighbour: 0,
            front: 0,
        }; FACES];
        let mut f = 0;
        while f < FACES {
            let [x, y, z] = dirs[f];
            faces[f].neighbour = 1 << cube_bit(x, y, z);
            let mut bit = 0;
            while bit < CUBE_VOXELS {
                let [dx, dy, dz] = cube_offset(bit);
                let in_reach = dx.abs() <= radius && dy.abs() <= radius && dz.abs() <= radius;
                if in_reach && dx * x + dy * y + dz * z > 0 {
                    faces[f].front |= 1 << bit;
                }
                bit += 1;
            }
            f += 1;
        }

        // Add in face order, then bit order: float sums depend on the order.
        let mut total = [0.0; 1 << FACES];
        let mut exposed = 0;
        while exposed < 1 << FACES {
            let mut f = 0;
            while f < FACES {
                let mut front = if (exposed >> f) & 1 != 0 {
                    faces[f].front
                } else {
                    0
                };
                while front != 0 {
                    total[exposed] += ao_weight(front.trailing_zeros() as usize);
                    front &= front - 1;
                }
                f += 1;
            }
            exposed += 1;
        }
        Self { faces, total }
    }
}

/// Per-column solid/air bitset grid covering a 2D bounding region —
/// `(x1 - x0 + 2*RAD) × (y1 - y0 + 2*RAD)` columns. Decoding each
/// column to a bitset once turns the estnorm 5×5×5 neighbourhood query
/// into O(1) bit tests. A 448×448 bake (extending to 452×452 with
/// padding) needs about 6.5 MB.
pub struct EstNormCache {
    /// Per-column bit arrays. `bits[yidx * width + xidx]` is the
    /// solid/air bitset of column `(origin_x + xidx, origin_y + yidx)`.
    bits: Box<[ColumnBits]>,
    /// Top-left of the cache window in world coords (= original
    /// `x0 - RAD`).
    origin_x: i32,
    origin_y: i32,
    /// Cached-region width (= `x1 - x0 + 2 * RAD`).
    width: usize,
    /// Cached-region height (= `y1 - y0 + 2 * RAD`).
    height: usize,
    /// AO cross-chunk z continuity (stacked grids, S4B.6). When
    /// non-empty (a z-aware build via [`Self::build_with_reader_z`]),
    /// these hold the solidity of the `ESTNORMRAD` voxels just outside
    /// the `[0, MAXZDIM)` z-window — read from the chunks stacked above
    /// (`chz-1`, world-z above) and below (`chz+1`, world-z below). Bit
    /// `i` of `z_below[col]` ⇒ the voxel at `z = -1 - i` is solid; bit
    /// `i` of `z_above[col]` ⇒ the voxel at `z = MAXZDIM + i` is solid.
    /// Empty ⇒ single-layer bake, [`Self::solid`] uses the implicit
    /// air-above / bedrock-below boundary (unchanged).
    z_below: Box<[u8]>,
    z_above: Box<[u8]>,
}

impl EstNormCache {
    /// Build the bit-grid cache covering the bounding region
    /// `[x0..x1) × [y0..y1)` extended by `ESTNORMRAD` padding on
    /// each side. Calling [`Self::estnorm`] for any `(x, y)` inside
    /// the original `[x0..x1) × [y0..y1)` box is then a pure read.
    ///
    /// Wraps [`Self::build_with_reader`] with a flat-table closure.
    #[must_use]
    pub fn build(
        world_data: &[u8],
        column_offsets: &[u32],
        vsid: u32,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
    ) -> Self {
        let vsid_i = vsid as i32;
        let reader = |x: i32, y: i32| -> Option<&[u8]> {
            if (x | y) < 0 || x >= vsid_i || y >= vsid_i {
                return None;
            }
            let col_idx = (y as u32) * vsid + (x as u32);
            let off_start = column_offsets[col_idx as usize] as usize;
            // Slice to end-of-buffer; the slab walker self-
            // terminates via nextptr.
            Some(&world_data[off_start..])
        };
        Self::build_with_reader(reader, x0, y0, x1, y1)
    }

    /// Z-aware variant of [`Self::build_with_reader`] for **stacked
    /// grids**. `column_reader(x, y, chz_delta)` returns the slab bytes
    /// of the column at cache-XY `(x, y)` in the chunk `chz_delta`
    /// layers away in z (`0` = the target layer, `-1` = the layer above
    /// in world-z, `+1` = below), or `None` for implicit-air / missing.
    ///
    /// The `chz_delta == 0` reads build the in-plane cache exactly like
    /// [`Self::build_with_reader`]; the `±1` reads populate the
    /// `Self::z_below` / `Self::z_above` overlays so `Self::solid`
    /// — and therefore [`Self::ambient_occlusion`] / [`Self::estnorm`] —
    /// see the neighbouring chunk's voxels across the z-seam instead of
    /// the implicit air-above / bedrock-below boundary. Where a z-
    /// neighbour is absent the overlay falls back to that same boundary
    /// (air above, solid below), so a topmost/bottommost chunk bakes
    /// identically to the single-layer path.
    #[must_use]
    pub fn build_with_reader_z<'r>(
        column_reader: impl Fn(i32, i32, i32) -> Option<&'r [u8]>,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
    ) -> Self {
        let mut cache = Self::build_with_reader(|x, y| column_reader(x, y, 0), x0, y0, x1, y1);

        let n = cache.bits.len();
        let mut z_below = vec![0u8; n].into_boxed_slice();
        let mut z_above = vec![0u8; n].into_boxed_slice();
        // `chz_delta = -1` is the chunk above in world-z; its bottom-most
        // world-z voxels (its z-local `MAXZDIM-1, MAXZDIM-2`) sit at our
        // `z = -1, -2`. `chz_delta = +1` is below; its top voxels (z-local
        // `0, 1`) sit at our `z = MAXZDIM, MAXZDIM+1`.
        let pad = ESTNORMRAD as usize;
        for yi in 0..cache.height {
            let y = cache.origin_y + yi as i32;
            for xi in 0..cache.width {
                let x = cache.origin_x + xi as i32;
                let col = yi * cache.width + xi;

                if let Some(column) = column_reader(x, y, -1) {
                    let mut tmp = [0; COLUMN_WORDS];
                    expandbit256(column, &mut tmp);
                    for i in 0..pad {
                        // world z = -1 - i  ⇐  neighbour z-local MAXZDIM-1-i.
                        if bit256(&tmp, (MAXZDIM as usize) - 1 - i) {
                            z_below[col] |= 1 << i;
                        }
                    }
                }
                // Absent neighbour above ⇒ leave bits clear (air), matching
                // the implicit `z < 0 → air` boundary.

                if let Some(column) = column_reader(x, y, 1) {
                    let mut tmp = [0; COLUMN_WORDS];
                    expandbit256(column, &mut tmp);
                    for i in 0..pad {
                        // world z = MAXZDIM + i  ⇐  neighbour z-local i.
                        if bit256(&tmp, i) {
                            z_above[col] |= 1 << i;
                        }
                    }
                } else {
                    // Absent neighbour below ⇒ solid (bedrock), matching the
                    // implicit `z >= MAXZDIM → solid` boundary.
                    z_above[col] = ((1u32 << pad) - 1) as u8;
                }
            }
        }

        cache.z_below = z_below;
        cache.z_above = z_above;
        cache
    }

    /// S4B.4.b: chunk-aware cache build. The closure
    /// `column_reader(x, y)` returns the slab bytes of the column
    /// at world-or-grid-local position `(x, y)`, or `None` for an
    /// implicit-air / out-of-grid column (matching `build`'s OOB
    /// "treat as full air" semantics).
    ///
    /// No vsid bound — the reader owns OOB handling. Per-chunk
    /// bakes use a closure that resolves `(x, y)` to a neighbour
    /// chunk via `Grid::chunk(IVec3)` so the 2-voxel padding
    /// extends seamlessly across chunk boundaries.
    #[must_use]
    pub fn build_with_reader<'r>(
        column_reader: impl Fn(i32, i32) -> Option<&'r [u8]>,
        x0: i32,
        y0: i32,
        x1: i32,
        y1: i32,
    ) -> Self {
        let rad = ESTNORMRAD;
        let pad_x0 = x0 - rad;
        let pad_y0 = y0 - rad;
        let pad_x1 = x1 + rad;
        let pad_y1 = y1 + rad;
        let width = (pad_x1 - pad_x0) as usize;
        let height = (pad_y1 - pad_y0) as usize;

        let mut bits = vec![[0; COLUMN_WORDS]; width * height].into_boxed_slice();
        for yi in 0..height {
            let y = pad_y0 + yi as i32;
            for xi in 0..width {
                let x = pad_x0 + xi as i32;
                if let Some(column) = column_reader(x, y) {
                    expandbit256(column, &mut bits[yi * width + xi]);
                }
                // None → leave the cache slot zeroed (treat as full
                // air), matching `build`'s OOB behaviour.
            }
        }

        Self {
            bits,
            origin_x: pad_x0,
            origin_y: pad_y0,
            width,
            height,
            z_below: Box::default(),
            z_above: Box::default(),
        }
    }

    /// Whether the voxel at cache-column `(xi, yi)`, depth `z` is solid.
    /// Out of the `[0, MAXZDIM)` z range: by default everything above
    /// the world is air and everything below is solid (bedrock); a
    /// z-aware build ([`Self::build_with_reader_z`]) instead reads the
    /// stacked-neighbour chunk's voxels for the first `ESTNORMRAD`
    /// levels past each boundary (the `z_below` / `z_above` overlays),
    /// so AO is continuous across a chunk z-seam.
    #[inline]
    fn solid(&self, xi: usize, yi: usize, z: i32) -> bool {
        if z < 0 {
            let i = (-1 - z) as usize;
            if !self.z_below.is_empty() && i < ESTNORMRAD as usize {
                return (self.z_below[yi * self.width + xi] >> i) & 1 != 0;
            }
            return false;
        }
        if z >= MAXZDIM {
            let i = (z - MAXZDIM) as usize;
            if !self.z_above.is_empty() && i < ESTNORMRAD as usize {
                return (self.z_above[yi * self.width + xi] >> i) & 1 != 0;
            }
            return true;
        }
        let col = &self.bits[yi * self.width + xi];
        bit256(col, z as usize)
    }

    /// Which voxels within `R` of `(cx, cy, z)` are solid, one bit each
    /// (layout: see [`cube_bit`]). Bits further out are 0.
    #[inline]
    fn solid_cube<const R: i32>(&self, cx: i32, cy: i32, z: i32) -> u128 {
        let mut cube = 0;
        for dy in -R..=R {
            // Collect a 25-bit row first: `u128` shifts are slow.
            let mut row = 0;
            for dx in -R..=R {
                let five = self.five_voxels((cx + dx) as usize, (cy + dy) as usize, z);
                row |= five << (CUBE * (dx + ESTNORMRAD));
            }
            cube |= u128::from(row) << cube_bit(-ESTNORMRAD, dy, -ESTNORMRAD);
        }
        // Each column read covers dz = -2..=2; drop the ends for radius 1.
        if R == 1 { cube & INNER_CUBE } else { cube }
    }

    /// The voxels `z - 2 ..= z + 2` of one column, as the low 5 bits.
    #[inline]
    fn five_voxels(&self, xi: usize, yi: usize, z: i32) -> u32 {
        let first = z - ESTNORMRAD;
        if first < 0 || first + CUBE > MAXZDIM {
            // Reaches past the top or bottom: ask voxel by voxel.
            return (0..CUBE).fold(0, |bits, i| {
                bits | (u32::from(self.solid(xi, yi, first + i)) << i)
            });
        }
        // The 5 bits may span two words, so join them before shifting.
        // For the last word `%` wraps, but then the 5 bits fit in `low`.
        let col = &self.bits[yi * self.width + xi];
        let first = first as usize;
        let word = first / 32;
        let low = u64::from(col[word % COLUMN_WORDS]);
        let high = u64::from(col[(word + 1) % COLUMN_WORDS]);
        ((low | (high << 32)) >> (first % 32)) as u32 & ((1 << CUBE) - 1)
    }

    /// Estimate the surface orientation at solid voxel `(x, y, z)` as
    /// the **occupancy gradient** of its 5×5×5 neighbourhood:
    ///
    /// ```text
    /// n = Σ_{solid neighbours} offset,   normal = n / |n|
    /// ```
    ///
    /// (the sum runs over `offset ∈ [-2, 2]³`). `n` points toward the
    /// denser (solid) side; the lighting formulas in [`update_lighting`]
    /// are calibrated to that orientation. On a flat surface the solid
    /// half-space cancels laterally and leaves `n` along the inward
    /// axis. An all-solid or all-air neighbourhood gives `n = 0` →
    /// `(0, 0, 0)`, which leaves only the base brightness.
    ///
    /// `(x, y)` must lie inside the cache's `[x0..x1) × [y0..y1)` region
    /// (the padded border supplies the ±2 neighbours); `z` is
    /// unconstrained.
    #[must_use]
    pub fn estnorm(&self, x: i32, y: i32, z: i32) -> [f32; 3] {
        let cx = x - self.origin_x;
        let cy = y - self.origin_y;

        let cube = self.solid_cube::<ESTNORMRAD>(cx, cy, z);
        let n = IVec3::new(
            sum_offsets(cube, &X_OFFSET),
            sum_offsets(cube, &Y_OFFSET),
            sum_offsets(cube, &Z_OFFSET),
        );

        let len_sq = n.length_squared();
        if len_sq == 0 {
            return [0.0, 0.0, 0.0];
        }
        let inv = 1.0 / (len_sq as f32).sqrt();
        (n.as_vec3() * inv).to_array()
    }

    /// AO.2 — ambient occlusion at solid voxel `(x, y, z)`. Returns `0.0`
    /// (open, e.g. a flat floor under open sky, or a convex edge) … `1.0`
    /// (fully enclosed).
    ///
    /// **Per-exposed-face**, normal-free: for each of the 6 axis faces whose
    /// immediate neighbour is air (an exposed face), sample the `±AO_RAD`
    /// half-space **in front of that face** (`offset · face_dir > 0`) and
    /// measure how much of it is solid (inverse-distance weighted). This only
    /// fires at **concave** corners — a perpendicular solid sitting in front of
    /// an exposed face. Flat faces and **convex** edges read `0` (the space in
    /// front of every exposed face is air). Crucially it does **not** use the
    /// `estnorm` gradient normal, which tilts near a convex edge and would make
    /// a voxel's own folded-over surface (e.g. a pillar's top above its side
    /// face) count as occlusion — the "pillow" border on every edge.
    /// `radius` is the sampling reach (clamped to `ESTNORMRAD`, the cache's
    /// padding); `1` = a tight 1-voxel concave edge, `2` = a wider contact.
    #[must_use]
    pub fn ambient_occlusion(&self, x: i32, y: i32, z: i32, radius: i32) -> f32 {
        let cx = x - self.origin_x;
        let cy = y - self.origin_y;
        let (cube, table) = if radius <= 1 {
            (self.solid_cube::<1>(cx, cy, z), &AO_TABLES[0])
        } else {
            (self.solid_cube::<2>(cx, cy, z), &AO_TABLES[1])
        };
        let mut occ = 0.0f32;
        let mut exposed = 0usize;
        for (f, face) in table.faces.iter().enumerate() {
            // Only exposed faces (immediate neighbour is air) contribute.
            if cube & face.neighbour != 0 {
                continue;
            }
            exposed |= 1 << f;
            // Visit just the solid voxels in front, lowest bit first.
            let mut solid = cube & face.front;
            while solid != 0 {
                occ += AO_WEIGHTS[solid.trailing_zeros() as usize];
                solid &= solid - 1; // clear the lowest set bit
            }
        }
        let total = table.total[exposed];
        if total <= 0.0 { 0.0 } else { occ / total }
    }
}

/// Bake per-voxel brightness over a 3D bounding box.
///
/// Walks every visible voxel inside `[x0..x1) × [y0..y1) ×
/// [z0..z1)` and rewrites its brightness byte (the high byte of the
/// packed colour) from `lightmode` and `lights`.
///
/// - `lightmode == 0`: no-op (fast return).
/// - `lightmode == 1`: directional sun-style bake — every visible
///   voxel gets `(tp.y * 0.5 + tp.z) * 64 + 103.5` clamped to
///   `[0, 255]` from its surface normal `tp`.
/// - `lightmode == 2`: per-light Lambertian bake — base
///   `(tp.y * 0.5 + tp.z) * 16 + 47.5` minus, for each light in
///   range with surface normal facing it, `g * h * sc` where
///   `g = 1/(d·d²) - 1/(r·r²)` (cube falloff with hard radius
///   cutoff) and `h = tp · light_delta`.
/// - `lightmode == 3` (AO): bake **ambient occlusion** into the byte
///   (the DL ambient/AO channel) — open voxels keep `128`, crevices /
///   inside corners darken (see [`EstNormCache::ambient_occlusion`]).
///   The retro stylized lighting reads this byte as its ambient fill.
/// - [`MODULATE_AO`]: multiply the existing brightness by the AO factor.
///   Start with the original light on every bake, including padded borders.
///
/// The box is grown by `ESTNORMRAD` on each side, because an edit inside
/// it also changes the normals of voxels near it. Lights out of a
/// column's range are skipped.
///
/// Mutates `world_data` in place. Caller is responsible for any
/// `column_offsets` / `vsid` invariants.
pub fn update_lighting(
    world_data: &mut [u8],
    column_offsets: &[u32],
    vsid: u32,
    x0: i32,
    y0: i32,
    z0: i32,
    x1: i32,
    y1: i32,
    z1: i32,
    lightmode: u32,
    lights: &[LightSrc],
) {
    if lightmode == UNLIT {
        return;
    }
    let vsid_i = vsid as i32;
    let x0p = (x0 - ESTNORMRAD).max(0);
    let y0p = (y0 - ESTNORMRAD).max(0);
    let z0p = (z0 - ESTNORMRAD).max(0);
    let x1p = (x1 + ESTNORMRAD).min(vsid_i);
    let y1p = (y1 + ESTNORMRAD).min(vsid_i);
    let z1p = (z1 + ESTNORMRAD).min(MAXZDIM);
    if x0p >= x1p || y0p >= y1p || z0p >= z1p {
        return;
    }

    // Build the cache once for the whole padded bake region.
    let cache = EstNormCache::build(world_data, column_offsets, vsid, x0p, y0p, x1p, y1p);

    // AO (lightmode 3) via this engine entry uses default params.
    apply_lighting_with_cache(
        world_data,
        column_offsets,
        vsid,
        x0p,
        y0p,
        z0p,
        x1p,
        y1p,
        z1p,
        &cache,
        lightmode,
        lights,
        AoParams::default(),
    );
}

/// S4B.4.b: per-chunk variant of [`update_lighting`].
///
/// Writes alpha bytes into one chunk's slab buffer; reads
/// neighbour-chunk voxels through `column_reader` for `estnorm`'s
/// 5×5×5 padding. The reader takes chunk-local `(x, y)` (which can
/// extend `±ESTNORMRAD` past the chunk's `[0, target_vsid)` extent)
/// and returns the column at that position — typically resolved
/// through `Grid::chunk(IVec3)` so the bake gets seamless
/// cross-chunk neighbourhood reads without materialising a stitched
/// combined view (Approach C retirement, S4B.4.b).
///
/// `(x0, y0, z0, x1, y1, z1)` is the bake region in chunk-local
/// coords (typically `(0, 0, 0)..(CHUNK_SIZE_XY, CHUNK_SIZE_XY,
/// CHUNK_SIZE_Z)`). Writes clip to the target chunk's vsid; reads
/// extend into neighbour chunks via the closure.
///
/// `lightmode`, `lights`, and the per-voxel arithmetic match
/// [`update_lighting`]; only the cache build + write-region
/// scoping differ.
pub fn update_lighting_chunk<'r>(
    target_data: &mut [u8],
    target_column_offsets: &[u32],
    target_vsid: u32,
    x0: i32,
    y0: i32,
    z0: i32,
    x1: i32,
    y1: i32,
    z1: i32,
    column_reader: impl Fn(i32, i32) -> Option<&'r [u8]>,
    lightmode: u32,
    lights: &[LightSrc],
) {
    if lightmode == UNLIT {
        return;
    }
    let target_vsid_i = target_vsid as i32;

    // Padded region for the cache (cross-chunk reads via reader).
    // Z clamps to [0, MAXZDIM) because each chunk's slab data is
    // chunk-local in z. This XY-only reader leaves the top/bottom
    // boundary at the implicit air-above / bedrock-below default;
    // callers that bake stacked grids and want AO/estnorm continuous
    // across the z-seam build the cache via
    // [`EstNormCache::build_with_reader_z`] (a `chz`-aware reader) and
    // call [`apply_lighting_with_cache`] directly. X/y intentionally
    // don't clamp — the reader pulls from neighbour chunks via its own
    // coord translation.
    let z0p = (z0 - ESTNORMRAD).max(0);
    let z1p = (z1 + ESTNORMRAD).min(MAXZDIM);
    // Write region clipped to the target chunk's footprint.
    let wx0 = x0.max(0);
    let wy0 = y0.max(0);
    let wx1 = x1.min(target_vsid_i);
    let wy1 = y1.min(target_vsid_i);
    if wx0 >= wx1 || wy0 >= wy1 || z0p >= z1p {
        return;
    }

    let cache = EstNormCache::build_with_reader(column_reader, x0, y0, x1, y1);
    apply_lighting_with_cache(
        target_data,
        target_column_offsets,
        target_vsid,
        wx0,
        wy0,
        z0p,
        wx1,
        wy1,
        z1p,
        &cache,
        lightmode,
        lights,
        AoParams::default(),
    );
}

/// S4B.4.b: write half of [`update_lighting_chunk`], split out so
/// callers can build the [`EstNormCache`] separately (via
/// [`EstNormCache::build_with_reader`]) and pass it in.
///
/// The split matters when the cache build needs an immutable grid
/// borrow (for cross-chunk reads) and the write phase needs a
/// mutable target-chunk borrow — the two can't coexist. The
/// caller builds the cache first while holding the immutable
/// borrow, drops it, then mutably borrows the target chunk and
/// invokes this.
///
/// The `(x0..x1, y0..y1, z0..z1)` region must already be clipped
/// to the target chunk's footprint (this helper does no clipping).
/// `cache` must cover at least `[x0..x1) × [y0..y1)` (a `±ESTNORMRAD`
/// padding is the caller's responsibility — typically built via
/// `build_with_reader(.., x0, y0, x1, y1)` which adds the padding
/// itself).
///
/// # Panics
/// If two columns of the region share bytes of `target_data`, or one reaches
/// past its end.
pub fn apply_lighting_with_cache(
    target_data: &mut [u8],
    target_column_offsets: &[u32],
    target_vsid: u32,
    x0: i32,
    y0: i32,
    z0: i32,
    x1: i32,
    y1: i32,
    z1: i32,
    cache: &EstNormCache,
    lightmode: u32,
    lights: &[LightSrc],
    ao: AoParams,
) {
    if lightmode == UNLIT || x0 >= x1 || y0 >= y1 || z0 >= z1 {
        return;
    }

    // Byte extents of the region's columns. Edited columns are scattered in
    // the slab pool, so `column_offsets[i + 1]` is not where column `i`
    // ends: walk its slab chain.
    let width = (x1 - x0) as usize;
    let mut extents: Vec<_> = (0..width * (y1 - y0) as usize)
        .map(|i| {
            let (x, y) = (x0 + (i % width) as i32, y0 + (i / width) as i32);
            let col_idx = (y as u32) * target_vsid + (x as u32);
            let start = target_column_offsets[col_idx as usize] as usize;
            let len = roxlap_formats::vxl::slng(&target_data[start..]);
            (start, len, x, y)
        })
        .collect();

    // Cut the data into one slice per column, front to back.
    extents.sort_unstable();
    let mut rest = target_data;
    let mut rest_start = 0;
    let mut columns: Vec<_> = extents
        .into_iter()
        .map(|(start, len, x, y)| {
            let gap = start
                .checked_sub(rest_start)
                .expect("columns must not overlap");
            let mut take = |n| rest.split_off_mut(..n).expect("column is in the data");
            take(gap);
            rest_start = start + len;
            let column = take(len);
            (x, y, column)
        })
        .collect();

    // Each light with `1 / r³`, the bias that makes its contribution reach
    // exactly zero at its radius.
    let lights: Vec<(&LightSrc, f32)> = lights
        .iter()
        .map(|l| (l, 1.0 / (l.r2.sqrt() * l.r2)))
        .collect();

    // A column takes well under a microsecond: hand them out in batches, or
    // small edits spend their time on scheduling.
    columns
        .par_iter_mut()
        .with_min_len(8)
        .for_each_init(Vec::new, |nearby, (x, y, column)| {
            if lightmode >= POINT_LIGHTS {
                nearby.clear();
                nearby.extend(lights.iter().filter(|(l, _)| reaches_column(l, *x, *y)));
            }
            shade_column(column, *x, *y, z0, z1, lightmode, nearby, cache, ao);
        });
}

/// Walk one column's slab chain and shade every visible voxel
/// inside `[z_lo, z_hi)`. `lights` pairs each light with its `1 / r³`.
fn shade_column(
    column: &mut [u8],
    x: i32,
    y: i32,
    z_lo: i32,
    z_hi: i32,
    lightmode: u32,
    lights: &[(&LightSrc, f32)],
    cache: &EstNormCache,
    ao: AoParams,
) {
    // Slab header: length in 4-byte units (0 for the last slab), then the
    // first and last z of the floor colours, which follow the header.
    let mut at = 0;
    while let Some(&[len, top, bottom, ..]) = column.get(at..) {
        // A run of voxels, and where the alpha byte of the voxel at z = 0 would
        // be; voxel z has it z records further.
        let [top, bottom] = [top, bottom].map(i32::from);
        let floor = (top..bottom + 1, at as i32 + RECORD + ALPHA - top * RECORD);

        // The slab ends with the ceiling colours of the next one, whose
        // header says (byte 3) at which z that ceiling ends.
        at += (i32::from(len) * RECORD) as usize;
        let ceiling = match column.get(at..) {
            Some(&[_, _, _, end, ..]) if len != 0 => {
                let end = i32::from(end);
                let count = i32::from(len) - (bottom - top + 2);
                Some((end - count..end, at as i32 + ALPHA - end * RECORD))
            }
            _ => None,
        };
        let is_last = ceiling.is_none();

        for (zs, alpha_0) in [floor, ceiling.unwrap_or_default()] {
            for z in zs.start.max(z_lo)..zs.end.min(z_hi) {
                if let Ok(at) = usize::try_from(alpha_0 + z * RECORD)
                    && let Some(alpha) = column.get_mut(at)
                {
                    *alpha = shade_byte(*alpha, [x, y, z], lightmode, lights, cache, ao);
                }
            }
        }
        if is_last {
            break;
        }
    }
}

fn shade_byte(
    paint: u8,
    [x, y, z]: [i32; 3],
    lightmode: u32,
    lights: &[(&LightSrc, f32)],
    cache: &EstNormCache,
    ao: AoParams,
) -> u8 {
    match lightmode {
        AMBIENT_OCCLUSION => ao_byte(cache, x, y, z, ao),
        MODULATE_AO => modulate_ao(paint, ao_byte(cache, x, y, z, ao)),
        _ => compute_brightness(x, y, z, cache.estnorm(x, y, z), lightmode, lights),
    }
}

// The neutral AO byte is 128. Round to the nearest byte, preserving
// highlights above 128 and never brightening even with invalid tuning.
fn modulate_ao(paint: u8, ao: u8) -> u8 {
    ((u16::from(paint) * u16::from(ao.min(128)) + 64) / 128) as u8
}

/// AO.0/AO.2 — map ambient occlusion to the brightness byte (the DL
/// ambient/AO channel). Open voxels keep the neutral `128` (= full ambient,
/// shader `byte/128 == 1.0`); occluded voxels darken by `params.strength`,
/// never below `params.min_floor` of the open ambient.
fn ao_byte(cache: &EstNormCache, x: i32, y: i32, z: i32, params: AoParams) -> u8 {
    let ao = cache.ambient_occlusion(x, y, z, params.radius);
    let factor = (1.0 - params.strength * ao).max(params.min_floor);
    (NEUTRAL as f32 * factor) as u8
}

/// Whether a light can touch any voxel of column `(x, y)`: its horizontal
/// distance alone must be within the radius.
fn reaches_column(light: &LightSrc, x: i32, y: i32) -> bool {
    let to_light = Vec3::from(light.pos).truncate() - IVec2::new(x, y).as_vec2();
    let too_far = to_light.length_squared() >= light.r2;
    // A NaN height makes the brightness NaN, so it can't be skipped.
    !too_far || light.pos[2].is_nan()
}

/// Per-voxel brightness math. Computes the `[0, 255]`
/// alpha byte for one voxel from its surface normal `tp` + the
/// light list.
fn compute_brightness(
    x: i32,
    y: i32,
    z: i32,
    tp: [f32; 3],
    lightmode: u32,
    lights: &[(&LightSrc, f32)],
) -> u8 {
    if lightmode < POINT_LIGHTS {
        // Directional path: the coefficients are a fixed sun direction.
        let f = (tp[1] * 0.5 + tp[2]) * 64.0 + 103.5;
        f as u8 // `as` clamps to 0..=255
    } else {
        // Point-light path. Base brightness
        // 47.5..63.5 + per-light front-face contribution.
        let mut f = (tp[1] * 0.5 + tp[2]) * 16.0 + 47.5;
        let normal = Vec3::from(tp);
        let voxel = IVec3::new(x, y, z).as_vec3();
        for &(light, bias) in lights {
            let to_light = Vec3::from(light.pos) - voxel;
            // tp · light_delta: positive ⇒ surface faces away from
            // light (back-lit, no contribution); negative ⇒ surface
            // faces light (front-lit, lambertian contribution).
            let h = normal.dot(to_light);
            if h >= 0.0 {
                continue;
            }
            let g_sq = to_light.length_squared();
            if g_sq >= light.r2 {
                continue;
            }
            // Cube-law falloff with a hard cutoff at the light radius:
            //   g = 1/d³ - 1/r³   (d = distance, r = radius)
            // so the contribution fades to exactly zero at `r`.
            let g = 1.0 / (g_sq * g_sq.sqrt()) - bias;
            f -= g * h * light.sc;
        }
        f as u8 // `as` clamps to 0..=255
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Column with solid voxels `z1..=z2` stored, solid below them.
    fn column(z1: u8, z2: u8) -> Vec<u8> {
        let mut c = vec![0, z1, z2, 0];
        for _ in z1..=z2 {
            c.extend([0x10, 0x20, 0x30, 0xab]);
        }
        c
    }

    /// `vsid` x `vsid` columns as one block of data and their offsets.
    fn world(vsid: u32, column_at: impl Fn(u32, u32) -> Vec<u8>) -> (Vec<u8>, Vec<u32>) {
        let (mut data, mut offsets) = (vec![], vec![0]);
        for i in 0..vsid * vsid {
            data.extend(column_at(i % vsid, i / vsid));
            offsets.push(data.len() as u32);
        }
        (data, offsets)
    }

    /// Bake `size` x `size` columns with a floor at z = 20..=24 and return the
    /// brightness of each column's top voxel, by x then y.
    fn bake_floor(size: u32, lightmode: u32, lights: &[LightSrc]) -> Vec<Vec<u8>> {
        let (mut data, offsets) = world(size, |_, _| column(20, 24));
        let n = size as i32;
        update_lighting(
            &mut data, &offsets, size, 0, 0, 0, n, n, 30, lightmode, lights,
        );
        let top = |x, y| data[offsets[(y * size + x) as usize] as usize + 7];
        (0..size)
            .map(|x| (0..size).map(|y| top(x, y)).collect())
            .collect()
    }

    /// Lights skipped for a column must not have changed any voxel in it.
    #[test]
    fn skipped_lights_do_not_change_brightness() {
        let normal = [0.6, 0.0, -0.8];
        let (mut skipped, mut kept) = (0, 0);
        for height in [10.0, f32::NAN] {
            for r2 in [0.0, 9.0, 25.0, f32::NAN] {
                let light = LightSrc {
                    pos: [8.0, 8.0, height],
                    r2,
                    sc: 300.0,
                };
                let lights = [(&light, 1.0 / (r2.sqrt() * r2))];
                for (x, y) in (0..17).flat_map(|x| (0..17).map(move |y| (x, y))) {
                    if reaches_column(&light, x, y) {
                        kept += 1;
                        continue;
                    }
                    skipped += 1;
                    for z in 0..20 {
                        assert_eq!(
                            compute_brightness(x, y, z, normal, 2, &lights),
                            compute_brightness(x, y, z, normal, 2, &[]),
                            "({x}, {y}, {z}), r2 = {r2}"
                        );
                    }
                }
            }
        }
        assert!(skipped > 0 && kept > 0);
    }

    /// The bitmask lookups must match a plain voxel-by-voxel scan exactly,
    /// including at the top and bottom of a chunk and across a z-seam.
    #[test]
    fn neighbourhood_masks_match_a_voxel_scan() {
        fn normal(c: &EstNormCache, x: i32, y: i32, z: i32) -> [f32; 3] {
            let mut n = IVec3::ZERO;
            for_offsets(2, |d| {
                if solid_at(c, x + d.x, y + d.y, z + d.z) {
                    n += d;
                }
            });
            if n == IVec3::ZERO {
                return [0.0; 3];
            }
            let inv = 1.0 / (n.length_squared() as f32).sqrt();
            (n.as_vec3() * inv).to_array()
        }
        fn occlusion(c: &EstNormCache, x: i32, y: i32, z: i32, r: i32) -> f32 {
            let (mut occ, mut total) = (0.0f32, 0.0f32);
            for f in [
                IVec3::NEG_X,
                IVec3::X,
                IVec3::NEG_Y,
                IVec3::Y,
                IVec3::NEG_Z,
                IVec3::Z,
            ] {
                if solid_at(c, x + f.x, y + f.y, z + f.z) {
                    continue;
                }
                for_offsets(r, |d| {
                    if d.dot(f) > 0 {
                        let w = 1.0 / (d.length_squared() as f32).sqrt();
                        total += w;
                        if solid_at(c, x + d.x, y + d.y, z + d.z) {
                            occ += w;
                        }
                    }
                });
            }
            if total <= 0.0 { 0.0 } else { occ / total }
        }
        fn for_offsets(r: i32, mut f: impl FnMut(IVec3)) {
            for dy in -r..=r {
                for dx in -r..=r {
                    for dz in -r..=r {
                        f(IVec3::new(dx, dy, dz));
                    }
                }
            }
        }
        fn solid_at(c: &EstNormCache, x: i32, y: i32, z: i32) -> bool {
            c.solid((x - c.origin_x) as usize, (y - c.origin_y) as usize, z)
        }

        const SIZE: i32 = 6;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let columns = ((SIZE + 4) * (SIZE + 4)) as usize;
        let mut cache = EstNormCache::build_with_reader(|_, _| None, 0, 0, SIZE, SIZE);
        // Sparse, half full, dense.
        for density in 0..3 {
            for word in cache.bits.iter_mut().flatten() {
                let (a, b) = (random() as u32, random() as u32);
                *word = [a & b, a, a | b][density];
            }
            for z_aware in [false, true] {
                let overlay = if z_aware { columns } else { 0 };
                cache.z_below = (0..overlay).map(|_| random() as u8 & 3).collect();
                cache.z_above = (0..overlay).map(|_| random() as u8 & 3).collect();
                for y in 0..SIZE {
                    for x in 0..SIZE {
                        for z in -3..MAXZDIM + 3 {
                            let bits = |n: [f32; 3]| n.map(f32::to_bits);
                            assert_eq!(
                                bits(cache.estnorm(x, y, z)),
                                bits(normal(&cache, x, y, z)),
                                "normal at ({x}, {y}, {z})"
                            );
                            for r in 1..=2 {
                                assert_eq!(
                                    cache.ambient_occlusion(x, y, z, r).to_bits(),
                                    occlusion(&cache, x, y, z, r).to_bits(),
                                    "occlusion at ({x}, {y}, {z}), radius {r}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// AO.2 — only **concave** edges occlude: a raised block on a floor has a
    /// **convex** top (flat + edge) that must stay open (AO ≈ 0), while the
    /// floor at its **concave** base darkens.
    #[test]
    fn ao_only_darkens_concave_not_convex() {
        let vsid: u32 = 10;
        // A flat floor with a 3x3 raised block.
        let (data, offsets) = world(vsid, |x, y| {
            let raised = (3..=5).contains(&x) && (3..=5).contains(&y);
            if raised {
                column(15, 15)
            } else {
                column(20, 20)
            }
        });
        let cache = EstNormCache::build(&data, &offsets, vsid, 0, 0, vsid as i32, vsid as i32);

        let ao = |x, y, z| cache.ambient_occlusion(x, y, z, AO_RAD);
        let top_center = ao(4, 4, 15); // convex flat top
        let top_edge = ao(3, 4, 15); // convex top edge
        let base = ao(2, 4, 20); // concave: floor at the block's base
        let flat = ao(0, 0, 20); // open flat floor
        assert!(flat < 0.01, "open flat floor must not occlude: {flat}");
        assert!(
            top_center < 0.01,
            "convex flat top must not occlude: {top_center}"
        );
        assert!(top_edge < 0.01, "convex edge must not occlude: {top_edge}");
        assert!(base > 0.1, "concave base must occlude: {base}");

        // AO.2 — params: strength scales the darkening, min_floor clamps it.
        let p = |strength, min_floor| AoParams {
            strength,
            radius: AO_RAD,
            min_floor,
        };
        let off = ao_byte(&cache, 2, 4, 20, p(0.0, 0.0));
        assert_eq!(off, 128, "strength 0 ⇒ no darkening (full ambient)");
        let full = ao_byte(&cache, 2, 4, 20, p(1.0, 0.0));
        assert!(full < 128, "strength 1 darkens the concave voxel: {full}");
        // A high min_floor clamps the darkening factor up to ~0.8·128.
        let floored = ao_byte(&cache, 2, 4, 20, p(1.0, 0.8));
        assert!(
            floored > full && floored >= 100,
            "min_floor 0.8 clamps darkening to ≥ ~102: floored={floored} full={full}",
        );
    }

    /// AO cross-chunk z-seam continuity (stacked grids). A solid voxel
    /// sitting in the chunk **above** — one level past the target chunk's
    /// top z-boundary — must count as occlusion for a side face at the
    /// boundary. The plain (`build_with_reader`) cache can't see it (the
    /// implicit `z < 0 → air` boundary), so a z-aware build
    /// (`build_with_reader_z`) must occlude **more**.
    #[test]
    fn ao_z_seam_reads_stacked_neighbour() {
        // Target layer (chz_delta 0): (1,1) solid from the top boundary
        // down; (2,1) a pit (air at z=0, solid z≥1) so (1,1)'s +x face is
        // exposed. The chunk above (chz_delta -1) has a solid voxel at its
        // bottom (z-local 255) over (2,1) — i.e. at our z = -1, in front of
        // that +x face. Everything else is implicit air (reader → None).
        let floor = column(0, 0);
        let pit = column(1, 255);
        let above = column(255, 255);
        let reader = |x: i32, y: i32, dz: i32| -> Option<&[u8]> {
            match (x, y, dz) {
                (1, 1, 0) => Some(&floor),
                (2, 1, 0) => Some(&pit),
                (2, 1, -1) => Some(&above),
                _ => None,
            }
        };

        let plain = EstNormCache::build_with_reader(|x, y| reader(x, y, 0), 0, 0, 3, 3);
        let zaware = EstNormCache::build_with_reader_z(reader, 0, 0, 3, 3);

        let ao_plain = plain.ambient_occlusion(1, 1, 0, AO_RAD);
        let ao_z = zaware.ambient_occlusion(1, 1, 0, AO_RAD);
        assert!(
            ao_plain > 0.0,
            "the in-layer pit wall should already occlude a little: {ao_plain}"
        );
        assert!(
            ao_z > ao_plain + 0.01,
            "the solid across the z-seam must add occlusion: z-aware={ao_z} plain={ao_plain}"
        );
    }

    /// AO.0 — a floor voxel beside a wall is more occluded (darker) than an
    /// open floor voxel; an open voxel reads ≈0 occlusion.
    #[test]
    fn ambient_occlusion_darkens_next_to_a_wall() {
        let vsid: u32 = 8;
        // Per-column slab: `[nextptr=0, z1, z2, 0]` + (z2-z1+1) BGRA records.
        let column = |z1: u8, z2: u8| -> Vec<u8> {
            let mut c = vec![0u8, z1, z2, 0];
            for _ in z1..=z2 {
                c.extend([0x20, 0x20, 0x20, 0x80]);
            }
            c
        };
        let floor = column(20, 20); // single floor voxel at z=20
        let wall = column(10, 20); // wall rising from z=10..20 (above the floor)
        let mut data = Vec::new();
        let mut offsets = vec![0u32; (vsid * vsid + 1) as usize];
        for i in 0..(vsid * vsid) {
            offsets[i as usize] = data.len() as u32;
            // Tall wall at column (5, 3); floor everywhere else.
            let col = if i == 3 * vsid + 5 { &wall } else { &floor };
            data.extend_from_slice(col);
        }
        offsets[(vsid * vsid) as usize] = data.len() as u32;

        let cache = EstNormCache::build(&data, &offsets, vsid, 0, 0, vsid as i32, vsid as i32);
        // (4,3) sits next to the wall at (5,3); (2,3) is in the open.
        let near = cache.ambient_occlusion(4, 3, 20, AO_RAD);
        let open = cache.ambient_occlusion(2, 3, 20, AO_RAD);
        assert!(
            open < 0.05,
            "open floor voxel should be ~unoccluded: {open}"
        );
        assert!(
            near > open + 0.1,
            "voxel beside the wall must be more occluded: near={near} open={open}",
        );
    }

    #[test]
    fn incomplete_column_headers_do_not_touch_paint() {
        let cache = EstNormCache::build_with_reader(|_, _| None, 0, 0, 1, 1);
        for len in 0..4 {
            let mut column = [1, 2, 3];
            shade_column(
                &mut column[..len],
                0,
                0,
                0,
                8,
                MODULATE_AO,
                &[],
                &cache,
                AoParams::default(),
            );
            assert_eq!(column, [1, 2, 3]);
        }
    }

    #[test]
    fn contact_shading_rounds_without_clipping_painted_highlights() {
        for paint in 0..=u8::MAX {
            for ao in 0..=u8::MAX {
                let expected = (f32::from(paint) * (f32::from(ao) / 128.).min(1.)).round();
                assert_eq!(modulate_ao(paint, ao), expected as u8);
            }
        }
    }

    /// AO.0 — `lightmode == 3` bakes occlusion into the alpha byte: the
    /// floor voxel beside the wall ends up darker than an open one, which
    /// stays at the neutral 128 (full ambient).
    #[test]
    fn lightmode3_bakes_ambient_occlusion() {
        let vsid: u32 = 8;
        let wall = |x, y| (x, y) == (5, 3);
        let (mut data, offsets) = world(vsid, |x, y| column(if wall(x, y) { 10 } else { 20 }, 20));

        update_lighting(&mut data, &offsets, vsid, 0, 0, 0, 8, 8, 30, 3, &[]);

        // Top floor voxel's alpha is at column offset + 7 (header 4 + BGR 3).
        let alpha = |x: u32, y: u32| data[offsets[(y * vsid + x) as usize] as usize + 7];
        let near = alpha(4, 3);
        let open = alpha(2, 3);
        assert_eq!(open, 128, "open floor voxel keeps full ambient (128)");
        assert!(
            near < open,
            "voxel beside the wall is darker: near={near} open={open}"
        );
    }

    /// xbsflor(0) = -1 (all bits set), xbsflor(32) clamped to 0,
    /// xbsflor(5) = ~31 = 0xffff_ffe0.
    #[test]
    fn xbsflor_xbsceil_known_values() {
        assert_eq!(xbsflor(0), 0xffff_ffff);
        assert_eq!(xbsflor(1), 0xffff_fffe);
        assert_eq!(xbsflor(5), 0xffff_ffe0);
        assert_eq!(xbsflor(31), 0x8000_0000);
        assert_eq!(xbsflor(32), 0);
        assert_eq!(xbsceil(0), 0);
        assert_eq!(xbsceil(5), 0x1f);
        assert_eq!(xbsceil(31), 0x7fff_ffff);
        assert_eq!(xbsceil(32), 0xffff_ffff);
    }

    /// Air above the slab, solid from its top down.
    #[test]
    fn single_slab_is_solid_from_its_top_down() {
        for (z1, z2, first_word) in [(10, 14, 0xffff_fc00), (0, 0, 0xffff_ffff)] {
            let mut bits = [0u32; 8];
            expandbit256(&column(z1, z2), &mut bits);
            assert_eq!(bits[0], first_word, "slab {z1}..={z2}");
            assert_eq!(bits[1..], [0xffff_ffff; 7]);
        }
    }

    /// Normals point into the solid, so flat ground gets `64 + 103.5` by the
    /// directional formula. Only columns near the box are written.
    #[test]
    fn lightmode1_bakes_the_directional_light() {
        let (mut data, offsets) = world(8, |_, _| column(20, 24));
        update_lighting(&mut data, &offsets, 8, 4, 4, 0, 4, 4, 30, 1, &[]);
        let top = |x: usize, y: usize| data[offsets[y * 8 + x] as usize + 7];
        assert_eq!(top(4, 4), 167);
        assert_eq!(top(0, 0), 0xab, "outside the box");
    }

    /// A lamp above the floor lights what is near it and leaves columns
    /// beyond its radius exactly as they are without it.
    #[test]
    fn lightmode2_lights_the_floor_around_a_lamp() {
        let lamp = LightSrc {
            pos: [5.0, 5.0, 16.0],
            r2: 36.0,
            sc: 2000.0,
        };
        let dark = bake_floor(12, 2, &[]);
        let lit = bake_floor(12, 2, &[lamp]);
        assert!(lit[5][5] > lit[7][5] && lit[7][5] > lit[9][5]);
        // Ground at the edge of the world is not flat.
        for x in 2..10 {
            for y in 2..10 {
                let (dx, dy) = (x as i32 - 5, y as i32 - 5);
                let in_reach = dx * dx + dy * dy + 16 < 36;
                assert_eq!(lit[x][y] > dark[x][y], in_reach, "({x}, {y})");
            }
        }
    }
}
