//! `.kv6` voxel-sprite format (Voxlap voxel sprites).
//!
//! Reference: voxlaptest's `loadkv6` in `voxlap/voxlap5.c`. File layout
//! (all multi-byte fields are little-endian):
//!
//! ```text
//! offset  size                            description
//! 0x00    4 bytes                         "Kvxl" magic
//! 0x04    u32                             xsiz
//! 0x08    u32                             ysiz
//! 0x0c    u32                             zsiz
//! 0x10    f32                             xpiv (pivot, voxel units)
//! 0x14    f32                             ypiv
//! 0x18    f32                             zpiv
//! 0x1c    u32                             numvoxs
//! 0x20    numvoxs × Voxel                 voxel records (8 bytes each)
//! ...     u32 × xsiz                      xlen — voxels per x slice
//! ...     u16 × xsiz × ysiz               ylen — voxels per (x, y) column
//! ```
//!
//! Optional trailer (present in files produced by SLAB6 and similar
//! tools; absent if the file ends after `ylen`):
//!
//! ```text
//! ...     4 bytes                         "SPal" magic
//! ...     256 × [r6 g6 b6]                palette (each component 0..=63)
//! ```
//!
//! voxlaptest's loader ignores the trailer (per-voxel `Voxel::col`
//! already carries the rendered colour); we still parse and round-trip
//! it so byte equality holds.

use core::fmt;
use std::collections::HashMap;
use std::sync::OnceLock;

#[cfg(test)]
mod tests;

use crate::Rgb6;
use crate::bytes::{Cursor, OutOfBounds, put_u32_len};
use crate::color::VoxColor;
use crate::kv::{self, PALETTE_LEN};

// Face bits follow the authored KV6 convention, checked against coco.kv6.
const VIS_NEG_X: u8 = 0x01;
const VIS_POS_X: u8 = 0x02;
const VIS_NEG_Y: u8 = 0x04;
const VIS_POS_Y: u8 = 0x08;
const VIS_POS_Z: u8 = 0x20;
const VIS_NEG_Z: u8 = 0x10;

/// An enclosed voxel has no visible faces. Out-of-range positions are air.
fn visible_faces(occ: &impl Fn(i64, i64, i64) -> bool, x: i64, y: i64, z: i64) -> u8 {
    let mut vis = 0u8;
    if !occ(x - 1, y, z) {
        vis |= VIS_NEG_X;
    }
    if !occ(x + 1, y, z) {
        vis |= VIS_POS_X;
    }
    if !occ(x, y - 1, z) {
        vis |= VIS_NEG_Y;
    }
    if !occ(x, y + 1, z) {
        vis |= VIS_POS_Y;
    }
    if !occ(x, y, z - 1) {
        vis |= VIS_NEG_Z;
    }
    if !occ(x, y, z + 1) {
        vis |= VIS_POS_Z;
    }

    vis
}

/// Summing offsets to empty neighbours points away from the solid.
/// Voxel clips also use the normal, without needing a face mask.
pub(crate) fn surface_dir(occ: &impl Fn(i64, i64, i64) -> bool, x: i64, y: i64, z: i64) -> u8 {
    let mut n = [0i64; 3];
    for dz in -1..=1 {
        for dy in -1..=1 {
            for dx in -1..=1 {
                if (dx | dy | dz) != 0 && !occ(x + dx, y + dy, z + dz) {
                    n[0] += dx;
                    n[1] += dy;
                    n[2] += dz;
                }
            }
        }
    }
    gradient_dir(n)
}

fn gradient_dir(n: [i64; 3]) -> u8 {
    // Each axis has nine neighbours on each side. The gradient therefore
    // has just 19 possible values per axis, even across different models.
    const SIDE: usize = 19;
    static DIR: [OnceLock<u8>; SIDE.pow(3)] = [const { OnceLock::new() }; SIDE.pow(3)];
    let [x, y, z] = n.map(|v| (v + 9) as usize);
    *DIR[(x * SIDE + y) * SIDE + z].get_or_init(|| crate::equivec::nearest_dir(n.map(|v| v as f32)))
}

/// One voxel record (`kv6voxtype` in voxlaptest).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Voxel {
    /// Voxlap-style packed colour: `0x80RRGGBB` (alpha is the
    /// brightness flag).
    pub col: u32,
    /// z coordinate in voxel units.
    pub z: u16,
    /// Visibility-flags byte. Bits encode which of the six cube faces
    /// of this voxel are exposed.
    pub vis: u8,
    /// Index into the 256-entry surface-normal lookup table.
    pub dir: u8,
}

impl Voxel {
    pub(crate) fn flat(z: u32, col: u32) -> Self {
        Self {
            col,
            z: z as u16,
            vis: 63,
            dir: 0,
        }
    }

    fn shaded(slices: &[Slice; 3], y: u32, z: u32, col: u32) -> Self {
        // Work in the padded window with one preceding slice, row and word.
        let occ = |x: i64, y: i64, z: i64| {
            let slice = &slices[x as usize];
            let i = y as usize * slice.stride + (z as usize >> 5);
            slice.bits[i] & (1 << (z & 31)) != 0
        };
        let row = i64::from(y) + 1;
        let depth = i64::from(z) + i64::from(u32::BITS);
        Self {
            col,
            z: z as u16,
            vis: visible_faces(&occ, 1, row, depth),
            dir: surface_dir(&occ, 1, row, depth),
        }
    }
}

/// A yz occupancy plane with a border of air, one 32-bit word per 32 z cells.
/// Colours stay in a separate array so empty or enclosed runs can be skipped.
struct Slice {
    bits: Vec<u32>,
    colors: Vec<u32>,
    stride: usize,
}

impl Slice {
    fn new(ny: u32, nz: u32) -> Self {
        let stride = nz.div_ceil(32) as usize + 2;
        Self {
            stride,
            bits: vec![0; (ny as usize + 2) * stride],
            colors: vec![0; ny as usize * nz as usize],
        }
    }

    fn sample(
        &mut self,
        x: u32,
        [nx, _, nz]: [u32; 3],
        fill: &impl Fn(u32, u32, u32) -> Option<VoxColor>,
    ) {
        if x == nx {
            // Air beyond the last slice. The mask hides any old colours.
            self.bits.fill(0);
            return;
        }
        for (y, column) in self.colors.chunks_exact_mut(nz as usize).enumerate() {
            let start = (y + 1) * self.stride + 1;
            for (i, chunk) in column.chunks_mut(32).enumerate() {
                let mut word = 0;
                for (j, color) in chunk.iter_mut().enumerate() {
                    if let Some(col) = fill(x, y as u32, (i * 32 + j) as u32) {
                        word |= 1 << j;
                        *color = col.0;
                    }
                }
                self.bits[start + i] = word;
            }
        }
    }
}

enum Surface<'a> {
    Flat,
    Shaded,
    KeepInterior(&'a dyn Fn(VoxColor) -> bool),
}

/// Bits with all six neighbours occupied. Carry z neighbours across
/// word boundaries. The padding makes these shifts valid at both ends.
fn enclosed([prev, mid, next]: &[Slice; 3], i: usize) -> u32 {
    let col = &mid.bits;
    let neg_z = (col[i] << 1) | (col[i - 1] >> 31);
    let pos_z = (col[i] >> 1) | (col[i + 1] << 31);
    prev.bits[i] & next.bits[i] & col[i - mid.stride] & col[i + mid.stride] & neg_z & pos_z
}

/// Ascending z offsets in a word of KV6 or voxel-clip occupancy.
pub(crate) fn set_bits(mut bits: u32) -> impl Iterator<Item = u32> {
    (0..bits.count_ones()).map(move |_| {
        let bit = bits.trailing_zeros();
        bits &= bits - 1;
        bit
    })
}

impl Surface<'_> {
    fn emitted(&self, solid: u32, interior: u32, colors: &[u32]) -> u32 {
        let mut mask = solid & !interior;
        if let Self::KeepInterior(keep) = self {
            for bit in set_bits(solid & interior) {
                if keep(VoxColor(colors[bit as usize])) {
                    mask |= 1 << bit;
                }
            }
        }
        mask
    }

    fn column(&self, slices: &[Slice; 3], y: u32, nz: u32, out: &mut Vec<Voxel>) {
        let mid = &slices[1];
        let first = (y as usize + 1) * mid.stride + 1;
        let start = y as usize * nz as usize;
        let column = &mid.colors[start..start + nz as usize];
        for (word, colors) in column.chunks(32).enumerate() {
            let i = first + word;
            let solid = mid.bits[i];
            if solid == 0 {
                continue;
            }
            let mask = self.emitted(solid, enclosed(slices, i), colors);
            for bit in set_bits(mask) {
                let z = word as u32 * u32::BITS + bit;
                let col = colors[bit as usize];
                out.push(match self {
                    Self::Shaded => Voxel::shaded(slices, y, z, col),
                    _ => Voxel::flat(z, col),
                });
            }
        }
    }
}

/// Parsed `.kv6` model. Round-trips byte-equally via [`parse`] +
/// [`serialize`].
#[derive(Debug, Clone)]
pub struct Kv6 {
    /// Model extent along x, in voxels (`kv6data.xsiz`).
    pub xsiz: u32,
    /// Model extent along y, in voxels (`kv6data.ysiz`).
    pub ysiz: u32,
    /// Model extent along z, in voxels (`kv6data.zsiz`). Sprites keep
    /// voxlap's z-down convention: z=0 is the model's top.
    pub zsiz: u32,
    /// Pivot x in fractional voxel units from the model's minimum
    /// corner (`kv6data.xpiv`); the point placement/rotation happens
    /// about.
    pub xpiv: f32,
    /// Pivot y, same units/origin as [`xpiv`](Self::xpiv).
    pub ypiv: f32,
    /// Pivot z, same units/origin as [`xpiv`](Self::xpiv).
    pub zpiv: f32,
    /// Voxel records in file order (`numvoxs == voxels.len() as u32`).
    pub voxels: Vec<Voxel>,
    /// `xlen[x]` is the number of voxels in the x-th slice.
    /// `xlen.len() == xsiz`. `xlen.iter().sum() == numvoxs`.
    pub xlen: Vec<u32>,
    /// `ylen[x][y]` is the number of voxels in column (x, y).
    /// Outer length `xsiz`, inner `ysiz`.
    pub ylen: Vec<Vec<u16>>,
    /// Optional trailing 256-entry palette (`"SPal"` section).
    pub palette: Option<[Rgb6; 256]>,
}

/// One column coordinate per stored voxel, in the same order as `Kv6::voxels`.
fn column_positions(ylen: &[Vec<u16>]) -> impl Iterator<Item = (u32, u32)> + '_ {
    ylen.iter().enumerate().flat_map(|(x, row)| {
        row.iter().enumerate().flat_map(move |(y, &count)| {
            std::iter::repeat_n((x as u32, y as u32), usize::from(count))
        })
    })
}

impl Kv6 {
    /// Build a `Kv6` procedurally from a dense occupancy + colour
    /// closure: `fill(x, y, z)` returns `Some(col)` for a solid voxel,
    /// `None` for air. `col` is voxlap-packed `0x80RRGGBB` — the high
    /// byte is **brightness**, not alpha, so `0x00…` renders black; use
    /// `0x80…` for a flat-lit mid value.
    ///
    /// Only **surface** voxels are emitted (a voxel with at least one
    /// of its six neighbours air or out of bounds), matching how a
    /// `.kv6` stores a hull and how [`crate::sprite::Sprite`] expects to
    /// be drawn; fully-enclosed interior voxels are skipped. Emitted
    /// voxels get `vis = 63` (all faces) and `dir = 0`, mirroring
    /// `roxlap_core::meltsphere`'s flat output — adequate for procedural
    /// models that don't need per-face normals. The pivot is the
    /// geometric centre.
    ///
    /// Each coordinate is sampled once, in x-major order, then y, then
    /// ascending z. Construction buffers three adjacent x slices. Output
    /// follows the same order with matching `xlen` and `ylen` run tables.
    #[must_use]
    pub fn from_fn<F: Fn(u32, u32, u32) -> Option<VoxColor>>(
        xsiz: u32,
        ysiz: u32,
        zsiz: u32,
        fill: F,
    ) -> Kv6 {
        Self::build_inner([xsiz, ysiz, zsiz], fill, &Surface::Flat)
    }

    /// Like [`Kv6::from_fn`], but keeps **interior** (fully-enclosed) voxels
    /// whose colour `keep_interior` returns `true` for, instead of culling
    /// them as the surface-only default does.
    ///
    /// `from_fn` stores only voxels with at least one exposed face — correct
    /// for opaque models (you never see an enclosed voxel) and the reason a
    /// solid cube is a hollow shell. But a **`BlendMode::Volumetric`**
    /// (Beer–Lambert) volume needs its interior: the per-cell absorption that
    /// makes a filled cloud read denser at its core than its rim only works if
    /// the ray actually traverses the inner voxels (`crate::material`). This
    /// variant keeps an interior voxel when `keep_interior(colour)` is true —
    /// pass a predicate that matches your translucent/volumetric colours, so
    /// opaque interiors are still dropped (the storage win) while translucent
    /// bodies stay solid through. The kept interiors are flat (`vis = 63`,
    /// `dir = 0`); translucent voxels render flat-lit anyway.
    #[must_use]
    pub fn from_fn_keep_interior<F, G>(
        xsiz: u32,
        ysiz: u32,
        zsiz: u32,
        fill: F,
        keep_interior: G,
    ) -> Kv6
    where
        F: Fn(u32, u32, u32) -> Option<VoxColor>,
        G: Fn(VoxColor) -> bool,
    {
        Self::build_inner(
            [xsiz, ysiz, zsiz],
            fill,
            &Surface::KeepInterior(&keep_interior),
        )
    }

    /// Like [`Kv6::from_fn`], but fills **real** per-voxel surface
    /// normals ([`Voxel::dir`]) and face visibility ([`Voxel::vis`])
    /// instead of the flat `dir = 0`, `vis = 63`. The CPU sprite
    /// rasteriser shades each voxel by `dir` (`kv6colmul[dir]`), so a
    /// `from_fn`-built model shades flat while a `from_fn_shaded` one
    /// gets proper directional gradient shading — the difference an
    /// authored `.kv6` shows.
    ///
    /// `dir` is the nearest voxlap direction
    /// ([`crate::equivec::nearest_dir`]) to the voxel's outward surface
    /// normal, estimated as the occupancy gradient over the 3³
    /// neighbourhood (pointing toward empty space). `vis` is the bitmask
    /// of the six exposed faces.
    #[must_use]
    pub fn from_fn_shaded<F: Fn(u32, u32, u32) -> Option<VoxColor>>(
        xsiz: u32,
        ysiz: u32,
        zsiz: u32,
        fill: F,
    ) -> Kv6 {
        Self::build_inner([xsiz, ysiz, zsiz], fill, &Surface::Shaded)
    }

    fn build_inner(
        dims: [u32; 3],
        fill: impl Fn(u32, u32, u32) -> Option<VoxColor>,
        surface: &Surface,
    ) -> Self {
        let pivot = dims.map(|size| size as f32 * 0.5);
        if dims.contains(&0) {
            return Self::from_columns(dims, pivot, |_, _, _| {});
        }
        let [_, ny, nz] = dims;
        let mut slices: [Slice; 3] = std::array::from_fn(|_| Slice::new(ny, nz));
        // Prime the lookahead. Each rotation brings the next x slice into
        // the centre, with air to the left of the very first slice.
        slices[2].sample(0, dims, &fill);
        Self::from_columns(dims, pivot, |x, y, out| {
            if y == 0 {
                slices.rotate_left(1);
                slices[2].sample(x + 1, dims, &fill);
            }
            surface.column(&slices, y, nz, out);
        })
    }

    /// Append columns in file order and derive both run tables from the
    /// records actually written. Procedural models and clips share this layout.
    pub(crate) fn from_columns(
        [xsiz, ysiz, zsiz]: [u32; 3],
        [xpiv, ypiv, zpiv]: [f32; 3],
        mut append: impl FnMut(u32, u32, &mut Vec<Voxel>),
    ) -> Self {
        let mut voxels = Vec::new();
        let mut xlen = Vec::with_capacity(xsiz as usize);
        let mut ylen = Vec::with_capacity(xsiz as usize);
        for x in 0..xsiz {
            let slice_start = voxels.len();
            let mut counts = Vec::with_capacity(ysiz as usize);
            for y in 0..ysiz {
                let start = voxels.len();
                append(x, y, &mut voxels);
                counts.push((voxels.len() - start) as u16);
            }
            xlen.push((voxels.len() - slice_start) as u32);
            ylen.push(counts);
        }
        Self {
            xsiz,
            ysiz,
            zsiz,
            xpiv,
            ypiv,
            zpiv,
            voxels,
            xlen,
            ylen,
            palette: None,
        }
    }

    /// Recompute every stored voxel's [`Voxel::vis`] + [`Voxel::dir`]
    /// from `occupied` (a predicate over the **full** solid in this
    /// kv6's local coordinates; out-of-range / air ⇒ `false`). Use this
    /// after editing a model's voxels to refresh its shading + face
    /// visibility — the editor counterpart to building with
    /// [`Kv6::from_fn_shaded`]. Geometry (positions, run tables) is left
    /// untouched; only `vis`/`dir` change.
    pub fn recompute_surface(&mut self, occupied: impl Fn(i32, i32, i32) -> bool) {
        let [nx, ny, nz] = [self.xsiz, self.ysiz, self.zsiz].map(i64::from);
        let occ = |x, y, z| {
            (0..nx).contains(&x)
                && (0..ny).contains(&y)
                && (0..nz).contains(&z)
                && occupied(x as i32, y as i32, z as i32)
        };
        for ((x, y), v) in column_positions(&self.ylen).zip(&mut self.voxels) {
            let (x, y, z) = (i64::from(x), i64::from(y), i64::from(v.z));
            v.vis = visible_faces(&occ, x, y, z);
            v.dir = surface_dir(&occ, x, y, z);
        }
    }

    /// Map of every stored surface voxel's local `(x, y, z)` to its
    /// colour, decoded from the run tables. Used by
    /// [`Kv6::carve_sphere_with_colfunc`] to keep surviving surface
    /// voxels at their authored colour while the cut repaints only the
    /// freshly-exposed ones.
    fn surface_color_map(&self) -> HashMap<(u32, u32, u32), u32> {
        let mut map = HashMap::with_capacity(self.voxels.len());
        for ((x, y), v) in column_positions(&self.ylen).zip(&self.voxels) {
            map.insert((x, y, u32::from(v.z)), v.col);
        }
        map
    }

    /// Carve a sphere out of this model and control the colour of the
    /// interior the cut exposes — the sprite counterpart of
    /// [`roxlap_scene::Grid::set_sphere_with_colfunc`] /
    /// [`crate::edit::set_sphere_with_colfunc`].
    ///
    /// **Why a `solid` predicate is required.** A `.kv6` stores only
    /// its *surface* hull — fully-enclosed interior voxels are not
    /// recorded (see [`Kv6::from_fn`]). A carve must therefore know the
    /// model's *full* occupancy to expose meaningful interior walls,
    /// which the data alone can't provide. The caller supplies it via
    /// `solid(x, y, z) -> bool` in kv6-local voxel coords (e.g. the
    /// same predicate used to build the model with
    /// [`Kv6::from_fn_shaded`]). `solid` must report `true` for at
    /// least every stored surface voxel.
    ///
    /// Behaviour:
    /// - Voxels inside the sphere (`dx²+dy²+dz² <= r²`, matching
    ///   [`crate::edit::set_sphere`]) become air.
    /// - Voxels the cut newly exposes get their colour from
    ///   `colfunc(x, y, z)` (kv6-local coords, voxlap-packed
    ///   `0x80RRGGBB`). Pass `|_, _, _| col` for a flat crater colour.
    /// - Voxels that were already on the surface keep their stored
    ///   colour.
    ///
    /// `centre` / `radius` are in kv6-local voxel units. Dimensions,
    /// pivot, and palette are preserved; the model is re-extracted with
    /// real per-voxel normals + face visibility (as
    /// [`Kv6::from_fn_shaded`]).
    ///
    /// [`roxlap_scene::Grid::set_sphere_with_colfunc`]: https://docs.rs/roxlap-scene
    pub fn carve_sphere_with_colfunc<S, C>(
        &mut self,
        centre: [i32; 3],
        radius: u32,
        solid: S,
        colfunc: C,
    ) where
        S: Fn(i32, i32, i32) -> bool,
        C: Fn(i32, i32, i32) -> VoxColor,
    {
        let orig = self.surface_color_map();
        // Preserve identity fields the rebuild would otherwise reset.
        let (xpiv, ypiv, zpiv) = (self.xpiv, self.ypiv, self.zpiv);
        let palette = self.palette;

        // u32 radii and distances squared need 128 bits when summed.
        let r_sq = u128::from(radius).pow(2);
        let inside = |x: i32, y: i32, z: i32| {
            let square = |a: i32, b: i32| u128::from(a.abs_diff(b)).pow(2);
            square(x, centre[0]) + square(y, centre[1]) + square(z, centre[2]) <= r_sq
        };

        let rebuilt = Kv6::from_fn_shaded(self.xsiz, self.ysiz, self.zsiz, |x, y, z| {
            #[allow(clippy::cast_possible_wrap)]
            let (xi, yi, zi) = (x as i32, y as i32, z as i32);
            if inside(xi, yi, zi) || !solid(xi, yi, zi) {
                return None;
            }
            // Surviving surface voxels keep their authored colour;
            // anything else solid here is freshly exposed → colfunc.
            Some(
                orig.get(&(x, y, z))
                    .copied()
                    .map_or_else(|| colfunc(xi, yi, zi), VoxColor),
            )
        });

        self.voxels = rebuilt.voxels;
        self.xlen = rebuilt.xlen;
        self.ylen = rebuilt.ylen;
        self.xpiv = xpiv;
        self.ypiv = ypiv;
        self.zpiv = zpiv;
        self.palette = palette;
    }

    /// A solid axis-aligned box of a single colour (voxlap-packed
    /// `0x80RRGGBB`). Convenience over [`Kv6::from_fn`].
    #[must_use]
    pub fn solid_box(xsiz: u32, ysiz: u32, zsiz: u32, col: VoxColor) -> Kv6 {
        Kv6::from_fn(xsiz, ysiz, zsiz, |_, _, _| Some(col))
    }

    /// A solid `n³` cube of a single colour.
    #[must_use]
    pub fn solid_cube(n: u32, col: VoxColor) -> Kv6 {
        Kv6::solid_box(n, n, n, col)
    }
}

/// Errors returned by [`parse`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    /// File too small to contain even the 32-byte header.
    TooSmall {
        /// Actual file size in bytes.
        got: usize,
    },
    /// First 4 bytes are not the `"Kvxl"` magic.
    BadMagic {
        /// The 4 bytes actually found.
        got: [u8; 4],
    },
    /// A read of `need` bytes at offset `at` would run past the end of
    /// the buffer.
    Truncated {
        /// Byte offset of the failed read.
        at: usize,
        /// Number of bytes the read required.
        need: usize,
    },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TooSmall { got } => write!(
                f,
                "kv6 file too small ({got} bytes; need at least 32 byte header)"
            ),
            Self::BadMagic { got } => write!(
                f,
                "kv6 bad magic: got [{:#04x},{:#04x},{:#04x},{:#04x}], expected b\"Kvxl\"",
                got[0], got[1], got[2], got[3]
            ),
            Self::Truncated { at, need } => {
                write!(f, "kv6 truncated: need {need} bytes at offset {at}")
            }
        }
    }
}

impl std::error::Error for ParseError {}

crate::bytes::impl_truncated!(ParseError);

const HEADER_LEN: usize = 32;
const VOXEL_BYTES: usize = 8;
const MAGIC: &[u8; 4] = b"Kvxl";
const PALETTE_MAGIC: &[u8; 4] = b"SPal";

/// Parse a `.kv6` file's bytes into a [`Kv6`].
///
/// # Errors
///
/// Returns [`ParseError`] if `bytes` is shorter than the 32-byte
/// header, if the `"Kvxl"` magic does not match, or if a sequential
/// read for the voxels or length tables runs past EOF. A partial
/// optional palette is ignored.
///
/// # Examples
///
/// Round-trip a synthetic empty kv6 through [`serialize`] + [`parse`]:
///
/// ```
/// use roxlap_formats::kv6::{self, Kv6};
///
/// let original = Kv6 {
///     xsiz: 1, ysiz: 1, zsiz: 1,
///     xpiv: 0.5, ypiv: 0.5, zpiv: 0.5,
///     voxels: vec![],
///     xlen: vec![0],
///     ylen: vec![vec![0]],
///     palette: None,
/// };
/// let bytes = kv6::serialize(&original);
/// let parsed = kv6::parse(&bytes).unwrap();
/// assert_eq!(parsed.xsiz, original.xsiz);
/// assert_eq!(parsed.voxels.len(), 0);
/// ```
pub fn parse(bytes: &[u8]) -> Result<Kv6, ParseError> {
    if bytes.len() < HEADER_LEN {
        return Err(ParseError::TooSmall { got: bytes.len() });
    }

    let mut cur = Cursor::new(bytes);
    let magic = cur.read_array()?;
    if &magic != MAGIC {
        return Err(ParseError::BadMagic { got: magic });
    }
    let [xsiz, ysiz, zsiz] = cur.read_u32x3()?;
    let [xpiv, ypiv, zpiv] = cur.read_f32x3()?;
    let voxels = read_voxels(&mut cur)?;
    let xlen = cur.read_vec(xsiz as usize, 4, Cursor::read_u32)?;
    let ylen = cur.read_rows(xlen.len(), ysiz as usize, 2, Cursor::read_u16)?;

    // Incomplete or unrecognised trailers were ignored by the original loader.
    let palette = cur
        .rest()
        .strip_prefix(PALETTE_MAGIC)
        .and_then(<[u8]>::first_chunk)
        .map(kv::palette);

    Ok(Kv6 {
        xsiz,
        ysiz,
        zsiz,
        xpiv,
        ypiv,
        zpiv,
        voxels,
        xlen,
        ylen,
        palette,
    })
}

fn read_voxels(cur: &mut Cursor<'_>) -> Result<Vec<Voxel>, OutOfBounds> {
    let count = cur.read_u32()? as usize;
    cur.read_vec(count, VOXEL_BYTES, |cur| {
        Ok(Voxel {
            col: cur.read_u32()?,
            z: cur.read_u16()?,
            vis: cur.read_u8()?,
            dir: cur.read_u8()?,
        })
    })
}

/// Serialise a [`Kv6`] back to bytes. The output round-trips byte-
/// equally with the input that produced this `Kv6` via [`parse`],
/// including the optional `"SPal"` palette trailer.
///
/// # Panics
///
/// Panics if `kv6.voxels.len()` does not fit in a `u32` (the on-disk
/// `numvoxs` field is a `u32`). `Kv6` values produced by [`parse`]
/// always satisfy this.
#[must_use]
pub fn serialize(kv6: &Kv6) -> Vec<u8> {
    let pal_bytes = if kv6.palette.is_some() {
        PALETTE_MAGIC.len() + PALETTE_LEN
    } else {
        0
    };
    let body_bytes = kv6.voxels.len() * VOXEL_BYTES + kv::table_bytes(&kv6.xlen, &kv6.ylen);
    let file_len = HEADER_LEN + body_bytes + pal_bytes;
    let mut out = Vec::with_capacity(file_len);

    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&kv6.xsiz.to_le_bytes());
    out.extend_from_slice(&kv6.ysiz.to_le_bytes());
    out.extend_from_slice(&kv6.zsiz.to_le_bytes());
    out.extend_from_slice(&kv6.xpiv.to_le_bytes());
    out.extend_from_slice(&kv6.ypiv.to_le_bytes());
    out.extend_from_slice(&kv6.zpiv.to_le_bytes());
    put_u32_len(&mut out, kv6.voxels.len());

    for v in &kv6.voxels {
        out.extend_from_slice(&v.col.to_le_bytes());
        out.extend_from_slice(&v.z.to_le_bytes());
        out.push(v.vis);
        out.push(v.dir);
    }
    kv::write_tables(&mut out, &kv6.xlen, &kv6.ylen);
    if let Some(pal) = &kv6.palette {
        out.extend_from_slice(PALETTE_MAGIC);
        kv::write_palette(&mut out, pal);
    }
    debug_assert_eq!(out.len(), file_len);
    out
}
