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

use crate::Rgb6;
use crate::bytes::{Cursor, OutOfBounds};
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
    let numvoxs =
        u32::try_from(kv6.voxels.len()).expect("kv6 numvoxs must fit in u32 (file format limit)");
    out.extend_from_slice(&numvoxs.to_le_bytes());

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

// --- tests --------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// `assets/coco.kv6`, produced from `coco.kvx` via SLAB6.
    const COCO_KV6: &[u8] = include_bytes!("../../../assets/coco.kv6");

    #[test]
    fn procedural_builders_sample_each_coordinate_once_in_file_order() {
        use std::cell::Cell;

        for mode in 0..3 {
            let calls = Cell::new(0);
            let fill = |x, y, z| {
                let i = calls.get();
                assert_eq!((x, y, z), (i / 12, i / 4 % 3, i % 4));
                calls.set(i + 1);
                (x != 2).then_some(VoxColor(i))
            };
            let model = match mode {
                0 => Kv6::from_fn(5, 3, 4, fill),
                1 => Kv6::from_fn_shaded(5, 3, 4, fill),
                _ => Kv6::from_fn_keep_interior(5, 3, 4, fill, |_| true),
            };
            assert_eq!(calls.get(), 60);
            assert_eq!(model.xlen, [12, 12, 0, 12, 12]);
            assert_eq!(model.ylen[2], [0, 0, 0]);
            assert_eq!(
                model.voxels[0].col, 0,
                "black with zero brightness is solid"
            );
            assert_eq!(model.voxels[24].col, 36);
            assert_eq!([model.xpiv, model.ypiv, model.zpiv], [2.5, 1.5, 2.0]);
        }
    }

    #[test]
    fn shaded_faces_and_normals_follow_a_cavity_across_slices() {
        let model = Kv6::from_fn_shaded(5, 5, 5, |x, y, z| {
            ([x, y, z] != [2, 2, 2]).then_some(VoxColor(x * 100 + y * 10 + z))
        });
        for (col, face, normal) in [
            (122, 2, [1., 0., 0.]),
            (322, 1, [-1., 0., 0.]),
            (212, 8, [0., 1., 0.]),
            (232, 4, [0., -1., 0.]),
            (221, 32, [0., 0., 1.]),
            (223, 16, [0., 0., -1.]),
        ] {
            let voxel = model
                .voxels
                .iter()
                .find(|v| v.col == col)
                .expect("cavity wall");
            assert_eq!(voxel.vis, face);
            assert_eq!(voxel.dir, crate::equivec::nearest_dir(normal));
        }
        assert_eq!(model.xlen, [25, 17, 20, 17, 25]);
        assert_eq!(model.ylen[2], [5, 3, 4, 3, 5]);
    }

    #[test]
    fn interiors_cross_word_boundaries_in_both_directions() {
        let fill = |x: u32, y: u32, z: u32| Some(VoxColor((x * 3 + y) * 65 + z));
        let shaded = Kv6::from_fn_shaded(3, 3, 65, fill);
        assert_eq!(shaded.ylen[1], [65, 2, 65]);
        assert_eq!(color_at(&shaded, 1, 1, 31), None);
        assert_eq!(color_at(&shaded, 1, 1, 32), None);
        assert_eq!(color_at(&shaded, 1, 1, 64), fill(1, 1, 64));

        // A missing bit at the start of the next word exposes the last
        // cell in this one, even though bit zero of this word is solid.
        let gap = Kv6::from_fn(
            3,
            3,
            65,
            |x, y, z| {
                if z == 32 { None } else { fill(x, y, z) }
            },
        );
        assert_eq!(color_at(&gap, 1, 1, 31), fill(1, 1, 31));
        assert_eq!(color_at(&gap, 1, 1, 33), fill(1, 1, 33));

        let kept = Kv6::from_fn_keep_interior(3, 3, 65, fill, |col| {
            assert_eq!(col.0 / 65, 4, "only the central column can be enclosed");
            let z = col.0 % 65;
            assert!((1..64).contains(&z));
            z == 32
        });
        assert_eq!(kept.ylen[1], [65, 3, 65]);
        assert_eq!(color_at(&kept, 1, 1, 32), fill(1, 1, 32));
        assert_eq!(color_at(&kept, 1, 1, 31), None);
    }

    #[test]
    fn cached_gradients_match_the_direction_table() {
        for x in -9..=9 {
            for y in -9..=9 {
                for z in -9..=9 {
                    let n = [x, y, z];
                    assert_eq!(
                        gradient_dir(n),
                        crate::equivec::nearest_dir(n.map(|v| v as f32)),
                        "{n:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn empty_axes_leave_the_other_run_tables_intact() {
        for [nx, ny, nz] in [[0, 2, 3], [3, 0, 2], [2, 3, 0]] {
            let model = Kv6::from_fn_shaded(nx, ny, nz, |_, _, _| panic!("empty model"));
            assert!(model.voxels.is_empty());
            assert_eq!(model.xlen, vec![0; nx as usize]);
            assert_eq!(model.ylen, vec![vec![0; ny as usize]; nx as usize]);
        }
    }

    #[test]
    fn solid_cube_builder_is_surface_only_and_consistent() {
        let cube = Kv6::solid_cube(4, VoxColor(0x8012_3456));
        assert_eq!((cube.xsiz, cube.ysiz, cube.zsiz), (4, 4, 4));
        // Pivot at the geometric centre.
        assert!((cube.xpiv - 2.0).abs() < f32::EPSILON);

        // Surface-only: a solid 4³ has 64 voxels, minus the 2³ interior
        // shell core (all six neighbours occupied) = 56 emitted.
        assert_eq!(cube.voxels.len(), 64 - 8);
        assert!(
            cube.voxels
                .iter()
                .all(|v| v.vis == 63 && v.col == 0x8012_3456)
        );

        // Run tables match the format contract.
        assert_eq!(cube.xlen.len(), 4);
        assert_eq!(cube.ylen.len(), 4);
        assert!(cube.ylen.iter().all(|row| row.len() == 4));
        let xlen_sum: usize = cube.xlen.iter().map(|&n| n as usize).sum();
        let ylen_sum: usize = cube
            .ylen
            .iter()
            .flat_map(|r| r.iter())
            .map(|&n| n as usize)
            .sum();
        assert_eq!(xlen_sum, cube.voxels.len());
        assert_eq!(ylen_sum, cube.voxels.len());
    }

    /// `from_fn_keep_interior` retains enclosed voxels whose colour the
    /// predicate accepts — the storage policy for `BlendMode::Volumetric`
    /// bodies (keep translucent interiors, still cull opaque ones).
    #[test]
    fn from_fn_keep_interior_retains_matching_interiors() {
        let col = VoxColor(0x8012_3456);
        // All-solid 4³: from_fn culls the 2³ interior (56 voxels); keeping the
        // interior gives the full 64.
        let shell = Kv6::from_fn(4, 4, 4, |_, _, _| Some(col));
        assert_eq!(shell.voxels.len(), 64 - 8, "from_fn is surface-only");

        let filled = Kv6::from_fn_keep_interior(4, 4, 4, |_, _, _| Some(col), |c| c == col);
        assert_eq!(filled.voxels.len(), 64, "keep_interior retains all 64");
        // The dead-centre voxel (1,1,1) is fully enclosed — absent in the
        // shell, present when kept.
        assert_eq!(color_at(&shell, 1, 1, 1), None);
        assert_eq!(color_at(&filled, 1, 1, 1), Some(col));

        // A predicate that rejects the colour culls interiors as usual.
        let culled = Kv6::from_fn_keep_interior(4, 4, 4, |_, _, _| Some(col), |_| false);
        assert_eq!(
            culled.voxels.len(),
            64 - 8,
            "predicate=false ⇒ surface-only"
        );
    }

    /// Decode the colour stored at local `(tx, ty, tz)`, or `None` if
    /// no surface voxel sits there.
    fn color_at(kv6: &Kv6, tx: u32, ty: u32, tz: u32) -> Option<VoxColor> {
        let mut vi = 0usize;
        for x in 0..kv6.xsiz {
            for y in 0..kv6.ysiz {
                let len = kv6.ylen[x as usize][y as usize] as usize;
                for _ in 0..len {
                    let v = kv6.voxels[vi];
                    if x == tx && y == ty && u32::from(v.z) == tz {
                        return Some(VoxColor(v.col));
                    }
                    vi += 1;
                }
            }
        }
        None
    }

    #[test]
    fn carve_sphere_exposes_interior_with_colfunc() {
        const BASE: VoxColor = VoxColor(0x8011_2233);
        // A full solid 16³ cube — its occupancy predicate is "all".
        let mut cube = Kv6::from_fn_shaded(16, 16, 16, |_, _, _| Some(BASE));
        // Custom pivot to verify carve preserves it.
        cube.xpiv = 1.0;
        cube.ypiv = 2.0;
        cube.zpiv = 3.0;

        // colfunc encodes kv6-local coords into the low 24 bits so we
        // can assert the closure sees local (not some shifted) coords.
        let encode = |x: i32, y: i32, z: i32| VoxColor(((x << 16) | (y << 8) | z) as u32);
        cube.carve_sphere_with_colfunc([8, 8, 8], 4, |_, _, _| true, encode);

        // Sphere centre removed.
        assert_eq!(color_at(&cube, 8, 8, 8), None);
        // (8,8,3) sits just below the carved range (its +z neighbour
        // (8,8,4) is carved): solid, freshly exposed → colfunc colour
        // at its LOCAL coords.
        assert_eq!(color_at(&cube, 8, 8, 3), Some(encode(8, 8, 3)));
        // An original face voxel far from the cut keeps its colour.
        assert_eq!(color_at(&cube, 0, 8, 8), Some(BASE));

        // Pivot preserved across the rebuild.
        assert!((cube.xpiv - 1.0).abs() < f32::EPSILON);
        assert!((cube.ypiv - 2.0).abs() < f32::EPSILON);
        assert!((cube.zpiv - 3.0).abs() < f32::EPSILON);

        // Run tables stay consistent with the voxel list.
        let xlen_sum: usize = cube.xlen.iter().map(|&n| n as usize).sum();
        assert_eq!(xlen_sum, cube.voxels.len());
    }

    #[test]
    fn carve_sphere_respects_caller_solid_predicate() {
        const BASE: VoxColor = VoxColor(0x80AA_BBCC);
        // Build from a half-solid predicate (only x < 8 solid), and
        // pass the SAME predicate as `solid`. A carve centred in the
        // solid half must not resurrect the air half.
        let solid = |x: i32, _y: i32, _z: i32| (0..8).contains(&x);
        #[allow(clippy::cast_sign_loss)]
        let mut m =
            Kv6::from_fn_shaded(16, 16, 16, |x, _, _| solid(x as i32, 0, 0).then_some(BASE));
        m.carve_sphere_with_colfunc([4, 8, 8], 3, solid, |_, _, _| VoxColor(0x8000_FF00));
        // Air half stays air (never solid → never emitted).
        assert_eq!(color_at(&m, 12, 8, 8), None);
        // Carved centre gone.
        assert_eq!(color_at(&m, 4, 8, 8), None);
    }

    #[test]
    fn built_cube_round_trips_through_serialize_parse() {
        let cube = Kv6::solid_cube(5, VoxColor(0x80AB_CDEF));
        let bytes = serialize(&cube);
        let back = parse(&bytes).expect("parse built cube");
        assert_eq!(back.xsiz, cube.xsiz);
        assert_eq!(back.voxels.len(), cube.voxels.len());
        assert_eq!(
            serialize(&back),
            bytes,
            "serialize is stable across round-trip"
        );
    }

    #[test]
    fn from_fn_skips_air_and_keeps_z_order() {
        // A single occupied column at (0,0,*): two voxels (z=0,1), both
        // surface; ordered ascending z.
        let kv6 = Kv6::from_fn(1, 1, 2, |_, _, _| Some(VoxColor(0x8000_FF00)));
        assert_eq!(kv6.voxels.len(), 2);
        assert_eq!(kv6.voxels[0].z, 0);
        assert_eq!(kv6.voxels[1].z, 1);
        assert_eq!(kv6.xlen, vec![2]);
        assert_eq!(kv6.ylen, vec![vec![2]]);
    }

    #[test]
    fn parse_coco_header() {
        let kv6 = parse(COCO_KV6).expect("parse coco.kv6");
        assert_eq!(kv6.xsiz, 9);
        assert_eq!(kv6.ysiz, 11);
        assert_eq!(kv6.zsiz, 9);
        // Pivots are stored as f32 in kv6 (vs 8.8 fixed in kvx).
        assert!((kv6.xpiv - 2.0).abs() < f32::EPSILON);
        assert!((kv6.ypiv - 3.0).abs() < f32::EPSILON);
        assert!((kv6.zpiv - 9.0).abs() < f32::EPSILON);
        assert_eq!(kv6.voxels.len(), 148);
    }

    #[test]
    fn coco_voxel_counts_consistent() {
        let kv6 = parse(COCO_KV6).expect("parse coco.kv6");
        assert_eq!(kv6.xlen.len(), kv6.xsiz as usize);
        assert_eq!(kv6.ylen.len(), kv6.xsiz as usize);
        for row in &kv6.ylen {
            assert_eq!(row.len(), kv6.ysiz as usize);
        }
        let xlen_sum: u64 = kv6.xlen.iter().map(|&n| u64::from(n)).sum();
        let ylen_sum: u64 = kv6
            .ylen
            .iter()
            .flat_map(|row| row.iter().map(|&n| u64::from(n)))
            .sum();
        let nv = kv6.voxels.len() as u64;
        assert_eq!(xlen_sum, nv);
        assert_eq!(ylen_sum, nv);
    }

    #[test]
    fn from_fn_shaded_keeps_from_fn_geometry() {
        // Shading must not change which voxels are emitted or the run
        // tables — only vis/dir. (A hollow shell: surface of a 5³ cube.)
        let fill = |x: u32, y: u32, z: u32| {
            let on_face = x == 0 || x == 4 || y == 0 || y == 4 || z == 0 || z == 4;
            on_face.then_some(VoxColor(0x80_44_55_66))
        };
        let flat = Kv6::from_fn(5, 5, 5, fill);
        let shaded = Kv6::from_fn_shaded(5, 5, 5, fill);
        assert_eq!(flat.voxels.len(), shaded.voxels.len());
        assert_eq!(flat.xlen, shaded.xlen);
        assert_eq!(flat.ylen, shaded.ylen);
        for (f, s) in flat.voxels.iter().zip(&shaded.voxels) {
            assert_eq!((f.col, f.z), (s.col, s.z));
        }
        // And shading actually varied dir (not all 0 like from_fn).
        assert!(
            shaded.voxels.iter().any(|v| v.dir != 0),
            "from_fn_shaded left every dir flat"
        );
        assert!(flat.voxels.iter().all(|v| v.dir == 0 && v.vis == 63));
    }

    #[test]
    fn from_fn_shaded_column_z_faces() {
        // A 1×1×2 stack: lower voxel's +z face and upper's -z face are
        // internal (the two touch); the four side faces + the outer z
        // face are exposed. Validates the VIS_*_Z constants' internal
        // consistency against the neighbour checks.
        let kv = Kv6::from_fn_shaded(1, 1, 2, |_, _, _| Some(VoxColor(0x80_80_80_80)));
        assert_eq!(kv.voxels.len(), 2);
        let (lower, upper) = (&kv.voxels[0], &kv.voxels[1]); // ascending z
        assert_eq!(lower.z, 0);
        assert_eq!(upper.z, 1);
        assert_eq!(lower.vis & VIS_POS_Z, 0, "lower +z should be internal");
        assert_eq!(lower.vis & VIS_NEG_Z, VIS_NEG_Z, "lower -z exposed");
        assert_eq!(upper.vis & VIS_NEG_Z, 0, "upper -z should be internal");
        assert_eq!(upper.vis & VIS_POS_Z, VIS_POS_Z, "upper +z exposed");
        // All four side faces exposed on both.
        let sides = VIS_NEG_X | VIS_POS_X | VIS_NEG_Y | VIS_POS_Y;
        assert_eq!(lower.vis & sides, sides);
        assert_eq!(upper.vis & sides, sides);
    }

    /// CALIBRATION: confirm every `vis` face bit matches voxlap's
    /// authored convention, against `coco.kv6`. When two voxels are
    /// stored adjacent along an axis, the face between them is internal,
    /// so the corresponding bit must be clear in the authored `vis` —
    /// interior-independent (the shared face is internal regardless of
    /// any unstored solid), so it pins all six bits without needing
    /// coco's full solid. (We don't assert the converse: a missing
    /// stored neighbour may still be solid interior, leaving the bit
    /// legitimately clear.)
    #[test]
    fn coco_vis_matches_authored_all_faces() {
        use std::collections::HashMap;
        let kv6 = parse(COCO_KV6).expect("parse coco.kv6");
        let mut pos: HashMap<(u32, u32, u32), u8> = HashMap::new();
        let mut vi = 0usize;
        for x in 0..kv6.xsiz {
            for y in 0..kv6.ysiz {
                let len = kv6.ylen[x as usize][y as usize] as usize;
                for _ in 0..len {
                    pos.insert((x, y, u32::from(kv6.voxels[vi].z)), kv6.voxels[vi].vis);
                    vi += 1;
                }
            }
        }
        let mut checked = 0u32;
        for (&(x, y, z), &vis) in &pos {
            let mut chk = |present: bool, bit: u8, face: &str| {
                if present {
                    assert_eq!(
                        vis & bit,
                        0,
                        "coco ({x},{y},{z}): {face} internal but bit set"
                    );
                    checked += 1;
                }
            };
            chk(pos.contains_key(&(x + 1, y, z)), VIS_POS_X, "+x");
            chk(x > 0 && pos.contains_key(&(x - 1, y, z)), VIS_NEG_X, "-x");
            chk(pos.contains_key(&(x, y + 1, z)), VIS_POS_Y, "+y");
            chk(y > 0 && pos.contains_key(&(x, y - 1, z)), VIS_NEG_Y, "-y");
            chk(pos.contains_key(&(x, y, z + 1)), VIS_POS_Z, "+z");
            chk(z > 0 && pos.contains_key(&(x, y, z - 1)), VIS_NEG_Z, "-z");
        }
        assert!(
            checked > 100,
            "expected many adjacent faces in coco, got {checked}"
        );
    }

    #[test]
    fn recompute_surface_matches_from_fn_shaded() {
        // recompute_surface on a flat-built model must reproduce exactly
        // what from_fn_shaded would have emitted (same vis + dir).
        let fill = |x: u32, y: u32, z: u32| {
            let cx = x as f32 - 4.0;
            let cy = y as f32 - 4.0;
            let cz = z as f32 - 4.0;
            (cx * cx + cy * cy + cz * cz <= 16.0).then_some(VoxColor(0x80_30_60_90))
        };
        let shaded = Kv6::from_fn_shaded(9, 9, 9, fill);
        let mut edited = Kv6::from_fn(9, 9, 9, fill); // flat vis/dir
        edited.recompute_surface(|x, y, z| {
            x >= 0 && y >= 0 && z >= 0 && fill(x as u32, y as u32, z as u32).is_some()
        });
        assert_eq!(edited.voxels.len(), shaded.voxels.len());
        for (e, s) in edited.voxels.iter().zip(&shaded.voxels) {
            assert_eq!((e.vis, e.dir), (s.vis, s.dir), "voxel z={}", e.z);
        }
    }

    #[test]
    fn from_fn_shaded_slab_top_normal_points_up() {
        use crate::equivec::univec;
        // A solid slab filling z in [2,9]; the z=2 surface (smallest z =
        // "up" in voxlap z-down) faces empty above, so its outward normal
        // points toward -z. Check an interior-of-face voxel.
        let kv = Kv6::from_fn_shaded(8, 8, 12, |_, _, z| {
            (2..=9).contains(&z).then_some(VoxColor(0x80_aa_aa_aa))
        });
        let v = kv
            .voxels
            .iter()
            .enumerate()
            .find_map(|(i, v)| {
                // recover (x,y) for voxel i
                let mut acc = 0usize;
                for x in 0..kv.xsiz as usize {
                    for (y, &len) in kv.ylen[x].iter().enumerate().take(kv.ysiz as usize) {
                        let len = len as usize;
                        if i < acc + len {
                            return (x == 4 && y == 4 && v.z == 2).then_some(*v);
                        }
                        acc += len;
                    }
                }
                None
            })
            .expect("centre top-face voxel present");
        let n = univec()[v.dir as usize];
        assert!(
            n[2] < -0.5,
            "top-face normal should point -z (up), got {n:?}"
        );
    }

    #[test]
    fn coco_palette_present_and_matches_kvx() {
        let kv6 = parse(COCO_KV6).expect("parse coco.kv6");
        let pal = kv6.palette.as_ref().expect("SPal trailer present");
        // First palette entry from the hex dump matches coco.kvx's first.
        assert_eq!((pal[0].r, pal[0].g, pal[0].b), (0x3f, 0x19, 0x19));
    }

    #[test]
    fn coco_first_voxel_packed_colour() {
        let kv6 = parse(COCO_KV6).expect("parse coco.kv6");
        // From the hex dump: 60 a4 fc 80 → little-endian u32 0x80fca460.
        // High bit 0x80000000 is the brightness flag the engine sets on
        // every coloured voxel.
        let v0 = kv6.voxels[0];
        assert_eq!(v0.col, 0x80fc_a460);
        assert_eq!(v0.col & 0x8000_0000, 0x8000_0000);
    }

    #[test]
    fn coco_roundtrips_byte_equal() {
        let kv6 = parse(COCO_KV6).expect("parse coco.kv6");
        let out = serialize(&kv6);
        assert_eq!(out.len(), COCO_KV6.len(), "length differs");
        assert_eq!(out.as_slice(), COCO_KV6, "byte content differs");
    }

    #[test]
    fn only_a_complete_spal_trailer_supplies_a_palette() {
        let body = COCO_KV6.len() - 772;
        for end in [body, body + 3, body + 4, COCO_KV6.len() - 1] {
            let model = parse(&COCO_KV6[..end]).unwrap();
            assert!(model.palette.is_none());
            assert_eq!(serialize(&model), COCO_KV6[..body]);
        }
        let mut bytes = COCO_KV6.to_vec();
        bytes[body] = b'X';
        assert!(parse(&bytes).unwrap().palette.is_none());
        bytes[body] = b'S';
        bytes.push(0xff);
        assert_eq!(serialize(&parse(&bytes).unwrap()), COCO_KV6);
    }

    #[test]
    fn truncation_reports_the_first_incomplete_field() {
        let model = Kv6::solid_box(1, 2, 1, VoxColor::rgb(10, 20, 30));
        let bytes = serialize(&model);
        // Two voxel records, one x count and two y counts.
        let mut at = 32;
        for need in [4, 2, 1, 1, 4, 2, 1, 1, 4, 2, 2] {
            for end in at..at + need {
                assert_eq!(
                    parse(&bytes[..end]).unwrap_err(),
                    ParseError::Truncated { at, need }
                );
            }
            at += need;
        }
        assert_eq!(at, bytes.len());
        assert_eq!(serialize(&parse(&bytes).unwrap()), bytes);
    }

    #[test]
    fn parse_truncated_header_fails() {
        let err = parse(&[0u8; 16]).unwrap_err();
        assert_eq!(err, ParseError::TooSmall { got: 16 });
        assert!(err.to_string().contains("16 bytes"));
    }

    #[test]
    fn parse_bad_magic_fails() {
        let mut bad = COCO_KV6.to_vec();
        bad[0] = b'X';
        let err = parse(&bad).unwrap_err();
        assert_eq!(err, ParseError::BadMagic { got: *b"Xvxl" });
        assert!(err.to_string().contains("0x58,0x76,0x78,0x6c"));
    }

    /// QE.6b — a 36-byte file claiming `u32::MAX` voxels (≈32 GiB of
    /// records) must fail as `Truncated`, not allocation-bomb the
    /// process on `Vec::with_capacity` first.
    #[test]
    fn parse_survives_absurd_numvoxs_without_alloc_bomb() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"Kvxl");
        for dim in [1u32, 1, 1] {
            bytes.extend_from_slice(&dim.to_le_bytes());
        }
        for piv in [0f32, 0.0, 0.0] {
            bytes.extend_from_slice(&piv.to_le_bytes());
        }
        bytes.extend_from_slice(&u32::MAX.to_le_bytes()); // numvoxs
        let err = parse(&bytes).unwrap_err();
        assert!(matches!(err, ParseError::Truncated { .. }));
        assert!(err.to_string().contains("offset 32"));
    }

    #[test]
    fn carving_with_a_huge_radius_empties_the_model() {
        for radius in [50_000, u32::MAX] {
            let mut kv6 = Kv6::solid_cube(3, VoxColor(0x8012_3456));
            kv6.carve_sphere_with_colfunc([1; 3], radius, |_, _, _| true, |_, _, _| VoxColor(0));
            assert!(kv6.voxels.is_empty(), "radius {radius}");
        }
    }
}
