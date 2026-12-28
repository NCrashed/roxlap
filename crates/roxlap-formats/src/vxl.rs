//! `.vxl` voxel-map format (Voxlap world / heightmap + slab columns).
//!
//! Reference: voxlaptest's `loadvxl` / `savevxl` and its `vbuf` slab
//! layout comment. File layout (all multi-byte fields are little-
//! endian):
//!
//! ```text
//! offset  size                            description
//! 0x00    u32                             magic = 0x09072000
//! 0x04    u32                             xdim (must equal ydim — VSID)
//! 0x08    u32                             ydim
//! 0x0c    24 bytes                        ipo: starting position (3 × f64)
//! 0x24    24 bytes                        ist: right vector       (3 × f64)
//! 0x3c    24 bytes                        ihe: down vector        (3 × f64)
//! 0x54    24 bytes                        ifo: forward vector     (3 × f64)
//! 0x6c    variable                        column slab data (`vsid * vsid` columns)
//! ```
//!
//! Each column's slab data is a chain of slabs:
//!
//! ```text
//! slab header (4 bytes):
//!     byte 0  nextptr  — offset to next slab in dwords (== 0 for last slab)
//!     byte 1  z1       — top z of floor-colour list
//!     byte 2  z1c      — bottom z of floor-colour list MINUS 1
//!     byte 3  z0       — ceiling z (additional slabs); dummy in the first
//! followed by (per-voxel) 4-byte BGRA colour records.
//! ```
//!
//! Walker semantics, copied from `loadvxl`:
//!
//! - Non-last slab: total bytes = `nextptr * 4`. Advance by `nextptr * 4`.
//! - Last slab (`nextptr == 0`): total bytes = `4 + max(0, z1c - z1 + 1) * 4`
//!   (header + floor colours; no ceiling colours).
//!
//! ## The empty-column sentinel (CT — carve-through-floor)
//!
//! Voxlap itself cannot express a column with NO solid voxels (or air
//! below its last run): every walker seeds the terminal run as
//! `[z1, 256)` and `delslab` clamps carves to `z <= 254`, so
//! chunk-local z = 255 was historically uncarvable (the "bedrock
//! floor"). roxlap extends the format with an **air-terminal slab**:
//! a terminal slab with an OVER-empty floor-colour list —
//! `z1c ≤ z1 − 2` (`n_floor = max(0, z1c − z1 + 1) = 0`). As a
//! column's only slab it is the **empty-column sentinel**
//! ([`EMPTY_COLUMN_SLAB`]` = [nextptr=0, z1=255, z1c=253, z0=0]`,
//! 4 bytes, predicate [`slab_is_empty_column`]) — air over the whole
//! `z ∈ [0, 256)`, no implicit bedrock. As a chain TAIL (after real
//! slabs, `z0` closing the ceiling list) it means "air below the
//! last run".
//!
//! `z1c = z1 − 1` (EXACTLY empty) is NOT the sentinel: voxlap's
//! `compilerle` legitimately emits that terminal for a buried column
//! bottom (solid to bedrock, zero textured records) and walkers merge
//! it into the previous run. `z1c ≤ z1 − 2` is unreachable by any
//! voxlap-era writer (floor lists close at exactly `p_z − 1`), so the
//! reinterpretation is safe; `parse`, [`slng`] and [`serialize`]
//! already handle `n_floor = 0` terminals.
//!
//! This module preserves column slab bytes verbatim in [`Vxl::data`] and
//! exposes a per-column byte-offset table in [`Vxl::column_offset`].
//! Iterating individual slabs (interpreting ceiling vs floor colour
//! lists) is left for a follow-up — the world fixture is large enough
//! that the test workload favours a flat byte representation, and the
//! engine port (R4) walks the bytes directly anyway.

mod mip;
#[cfg(test)]
mod parse_tests;
mod pool;
#[cfg(test)]
mod tests;

use core::fmt;
use core::ops::Range;

use mip::build_mip_level;

use crate::bytes::{Cursor, OutOfBounds};
use crate::color::VoxColor;
use crate::edit::{SpanOp, Vspan, set_spans_with_colfunc};

const MAGIC: u32 = 0x0907_2000;
const HEADER_LEN: usize = 4 + 4 + 4 + 4 * 24;

/// Parsed `.vxl` map. [`parse`] and [`serialize`] preserve the header and
/// the declared column bytes exactly.
#[derive(Debug, Clone)]
pub struct Vxl {
    /// Square map dimension. xdim and ydim are both equal to this in
    /// the file format (the loader rejects non-square maps).
    pub vsid: u32,
    /// Starting camera position (`dpoint3d`).
    pub ipo: [f64; 3],
    /// Right vector (`dpoint3d`).
    pub ist: [f64; 3],
    /// Down vector (`dpoint3d`).
    pub ihe: [f64; 3],
    /// Forward vector (`dpoint3d`).
    pub ifo: [f64; 3],
    /// Concatenated raw slab data for all columns across every built
    /// mip level. `parse` returns mip-0 data only; [`Vxl::generate_mips`]
    /// appends mip-1..mip-N onto the tail.
    pub data: Box<[u8]>,
    /// Per-column byte offsets into [`Vxl::data`], concatenated across
    /// every built mip level. Mip-N's sub-table lives at indices
    /// `mip_base_offsets[N]..mip_base_offsets[N + 1]` and contains
    /// `(vsid >> N)² + 1` entries — the trailing sentinel equals the
    /// byte offset where mip-(N+1)'s data starts (or `data.len()`
    /// for the topmost mip). After `parse`, the table is just mip-0
    /// (`vsid² + 1` entries) and the layout matches the historical
    /// single-mip shape, so callers passing `&vxl.column_offset`
    /// straight into the rasterizer keep working.
    pub column_offset: Box<[u32]>,
    /// `mip_base_offsets[mip]` is the index in [`Vxl::column_offset`]
    /// where mip-`mip`'s sub-table begins. `len() == mip_count + 1`;
    /// the trailing sentinel equals `column_offset.len()`. Initial
    /// state after `parse`: `[0, vsid² + 1]` (one mip).
    pub mip_base_offsets: Box<[usize]>,
    /// Slab-pool allocation bitmap — 1 bit per dword in [`Vxl::data`].
    /// A set bit marks the dword as belonging to an allocated column
    /// or mip-segment; clear bits are free space available to
    /// [`Vxl::voxalloc`]. Voxlap's `vbit`.
    ///
    /// Empty after [`parse`] — read-only Vxls have no allocator
    /// state. Call [`Vxl::reserve_edit_capacity`] to upgrade to a
    /// mutation-ready slab pool.
    pub vbit: Box<[u32]>,
    /// Roving allocator index, in dwords. Voxlap's `vbiti`
    /// Advances past each successful
    /// [`Vxl::voxalloc`] to amortise the search.
    pub vbiti: u32,
}

impl Vxl {
    /// Build an **all-air** `Vxl` of side `vsid` (every `vsid × vsid`
    /// column empty over `z ∈ [0, 256)`). Ready for the
    /// [`crate::edit`] primitives (`set_cube`, `set_spans`,
    /// `set_sphere`, …); call [`Vxl::reserve_edit_capacity`] for more
    /// headroom before a heavy edit batch.
    ///
    /// Coordinates: `x, y ∈ [0, vsid)`, `z ∈ [0, 256)` with voxlap's
    /// **z-down** convention (`z = 0` is the top / sky, `z = 255` the
    /// bottom). Serialise with [`serialize`].
    #[must_use]
    pub fn empty(vsid: u32) -> Vxl {
        let n_cols = vsid as usize * vsid as usize;
        let columns = std::iter::repeat_n(&EMPTY_COLUMN_SLAB[..], n_cols);
        let mut vxl = Self::from_columns(vsid, columns);
        // More than a 32-bit `usize` on the web for large maps.
        let headroom = n_cols.saturating_mul(DEFAULT_EDIT_HEADROOM_PER_COLUMN);
        vxl.reserve_edit_capacity(headroom.min(MAX_DEFAULT_HEADROOM));
        vxl
    }

    /// Build a `Vxl` from a dense voxel model: `occupied(x, y, z)`
    /// returns `Some(colour)` for a solid voxel, `None` for air.
    /// `colour` is voxlap-packed `0x80RRGGBB` (the high byte is the
    /// brightness flag, **not** alpha — the same packing
    /// [`crate::kv6`] uses); it round-trips through
    /// [`Vxl::voxel_color`].
    ///
    /// Coordinates match [`Vxl::empty`]: `x, y ∈ [0, vsid)`,
    /// `z ∈ [0, 256)`, **z-down** (`z = 0` = top). A model that doesn't
    /// fill the bottom is left floating (the column simply has air
    /// below it) — there's no implicit ground. Then [`serialize`] to a
    /// `.vxl`.
    ///
    /// This is the one-call "dense model → `.vxl`" path: no slab-format
    /// reimplementation. Internally an [`Vxl::empty`] world with each
    /// column's solid runs inserted via the colour-callback edit path.
    /// The pool grows for models that need more than the default headroom.
    #[must_use]
    pub fn from_dense<F: Fn(u32, u32, u32) -> Option<VoxColor>>(vsid: u32, occupied: F) -> Vxl {
        let mut vxl = Self::empty(vsid);
        // Solid runs per column, in (y, x) ascending then ascending-z
        // order — `set_spans`' sort contract.
        let mut spans: Vec<Vspan> = Vec::new();
        for y in 0..vsid {
            for x in 0..vsid {
                let mut z = 0u32;
                while z < MAXZDIM as u32 {
                    if occupied(x, y, z).is_some() {
                        let z0 = z;
                        while z < MAXZDIM as u32 && occupied(x, y, z).is_some() {
                            z += 1;
                        }
                        #[allow(clippy::cast_possible_truncation)]
                        spans.push(Vspan {
                            x,
                            y,
                            z0: z0 as u8,
                            z1: (z - 1) as u8, // inclusive (voxlap vspans)
                        });
                    } else {
                        z += 1;
                    }
                }
            }
        }
        if !spans.is_empty() {
            set_spans_with_colfunc(&mut vxl, &spans, SpanOp::Insert, |x, y, z| {
                #[allow(clippy::cast_sign_loss, clippy::cast_possible_wrap)]
                {
                    occupied(x as u32, y as u32, z as u32).unwrap_or(VoxColor(0))
                }
            });
        }
        vxl
    }

    /// Lay out one slab chain per column back to back, without edit
    /// capacity or mips. The camera sits at the origin, looking along +y.
    fn from_columns<'a>(vsid: u32, columns: impl ExactSizeIterator<Item = &'a [u8]>) -> Vxl {
        let mut data = Vec::with_capacity(columns.len() * 8);
        let mut column_offset = Vec::with_capacity(columns.len() + 1);
        let offset = |len| u32::try_from(len).expect("offset fits in u32");
        for column in columns {
            column_offset.push(offset(data.len()));
            data.extend_from_slice(column);
        }
        column_offset.push(offset(data.len()));
        Vxl {
            vsid,
            ipo: [0.0; 3],
            ist: [1.0, 0.0, 0.0],
            ihe: [0.0, 0.0, 1.0],
            ifo: [0.0, 1.0, 0.0],
            data: data.into_boxed_slice(),
            mip_base_offsets: Box::new([0, column_offset.len()]),
            column_offset: column_offset.into_boxed_slice(),
            vbit: Box::new([]),
            vbiti: 0,
        }
    }

    fn column_count(&self) -> usize {
        self.vsid as usize * self.vsid as usize
    }

    /// Raw slab bytes for mip-0 column `idx` (`idx < vsid * vsid`).
    /// Equivalent to `column_data_for_mip(0, idx)` — kept for the
    /// pre-multi-mip call sites.
    ///
    /// Length is recovered by walking the slab chain via [`slng`].
    /// This works both pre-edit (when columns are contiguous and
    /// `column_offset[idx + 1]` would also bound the column) and
    /// post-edit (when [`Vxl::voxalloc`] has scattered columns
    /// across the vbuf pool).
    #[must_use]
    pub fn column_data(&self, idx: usize) -> &[u8] {
        let start = self.column_offset[idx] as usize;
        let end = start + slng(&self.data[start..]);
        &self.data[start..end]
    }

    /// CT.0 — does mip-0 column `idx` hold the empty-column sentinel
    /// (air over all of `z ∈ [0, 256)`, no implicit bedrock)? See
    /// [`slab_is_empty_column`] and the module doc.
    #[must_use]
    pub fn column_is_empty(&self, idx: usize) -> bool {
        slab_is_empty_column(self.column_data(idx))
    }

    /// Packed BGRA colour of the **textured** voxel at `(x, y, z)`, or
    /// `None` if that voxel is air or an untextured (bedrock / interior
    /// / placeholder) cell. Walks the column's slab chain — both the
    /// floor colour list (`[z1, z1c]`) of each slab and the ceiling
    /// colour list stored in the previous slab's tail — mirroring
    /// voxlap's `vbuf` layout. Short-circuits on the first range that
    /// covers `z`, so it's an O(slabs) read with no decompression.
    ///
    /// The returned `u32` is the same packed colour the renderer reads
    /// (`B | G<<8 | R<<16 | A<<24`, with `A` carrying voxlap brightness);
    /// a zero-RGB cell (the `empty_chunk` placeholder) reads as `None`.
    /// Surface voxels — what a from-air raycast or click hits — are
    /// textured, so this returns their colour. Use [`column_data`] +
    /// the bitmap path for full interior/solidity semantics.
    ///
    /// [`column_data`]: Self::column_data
    #[must_use]
    pub fn voxel_color(&self, x: u32, y: u32, z: u32) -> Option<VoxColor> {
        if x >= self.vsid || y >= self.vsid || z >= MAXZDIM as u32 {
            return None;
        }
        let zi = z as i32;
        let slab = self.column_data((y * self.vsid + x) as usize);
        let texel = |b: &[u8]| -> Option<VoxColor> {
            let rgb = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            // Zero RGB = empty_chunk placeholder → treat as untextured.
            (rgb & 0x00ff_ffff != 0).then_some(VoxColor(rgb))
        };
        let mut v = 0usize;
        loop {
            // Floor colour list of the current slab: z ∈ [z1, z1c].
            let z_start = i32::from(slab[v + 1]);
            let z1c = i32::from(slab[v + 2]);
            if zi >= z_start && zi <= z1c {
                let off = v + 4 + ((zi - z_start) as usize) * 4;
                return texel(&slab[off..off + 4]);
            }
            let nextptr = slab[v];
            if nextptr == 0 {
                return None; // last slab, z not in its floor list
            }
            let (prev_z1, prev_z1c, prev_nextptr) = (z_start, z1c, i32::from(nextptr));
            v += usize::from(nextptr) * 4;
            // Ceiling colour list for the NEW slab — stored in the tail
            // of the previous slab's bytes (voxlap `vbuf` convention).
            let ze = i32::from(slab[v + 3]);
            let ceil_z_start = ze + prev_z1c - prev_z1 - prev_nextptr + 2;
            if zi >= ceil_z_start && zi < ze {
                let ceil_n = (ze - ceil_z_start) as usize;
                let ceil_start = v - ceil_n * 4;
                let off = ceil_start + ((zi - ceil_z_start) as usize) * 4;
                return texel(&slab[off..off + 4]);
            }
        }
    }

    /// How many mip levels are currently built. Always `>= 1`
    /// (mip-0 is the parsed file). [`Vxl::generate_mips`] grows this
    /// up to its `max_mips` argument (capped by the world's
    /// `vsid` halving).
    ///
    /// # Panics
    ///
    /// Cannot panic in practice — `mip_base_offsets.len() - 1`
    /// fits in `u32` for any realistic `vsid`.
    #[must_use]
    pub fn mip_count(&self) -> u32 {
        u32::try_from(self.mip_base_offsets.len() - 1).expect("mip count fits in u32")
    }

    /// Per-column byte-offset sub-table for mip `mip`. Length
    /// `(vsid >> mip)² + 1`; the trailing sentinel is the byte
    /// offset where this mip's data ends inside [`Vxl::data`].
    ///
    /// # Panics
    ///
    /// Panics if `mip >= mip_count()`.
    #[must_use]
    pub fn column_offset_for_mip(&self, mip: u32) -> &[u32] {
        let mip_idx = mip as usize;
        let lo = self.mip_base_offsets[mip_idx];
        let hi = self.mip_base_offsets[mip_idx + 1];
        &self.column_offset[lo..hi]
    }

    /// Raw slab bytes for column `idx` at mip `mip`. `idx` must be
    /// `< (vsid >> mip)²`. Length recovered via [`slng`] (works
    /// both pre-edit and after [`Vxl::voxalloc`]-driven scatter).
    ///
    /// # Panics
    ///
    /// Panics if `mip >= mip_count()` or `idx` is past this mip's
    /// column count.
    #[must_use]
    pub fn column_data_for_mip(&self, mip: u32, idx: usize) -> &[u8] {
        let table = self.column_offset_for_mip(mip);
        let start = table[idx] as usize;
        let end = start + slng(&self.data[start..]);
        &self.data[start..end]
    }

    /// Pack live mip-zero columns in index order without the edit arena or
    /// derived levels. Post-edit column offsets need not be consecutive.
    /// Call [`Self::reserve_edit_capacity`] before modifying the copy.
    #[must_use]
    pub fn packed_base(&self) -> Self {
        let columns = (0..self.column_count()).map(|i| self.column_data(i));
        Vxl {
            ipo: self.ipo,
            ist: self.ist,
            ihe: self.ihe,
            ifo: self.ifo,
            ..Self::from_columns(self.vsid, columns)
        }
    }

    /// Drop any built mip-1+ data, returning the Vxl to its
    /// post-`parse` single-mip shape. Cheap when already single-mip.
    ///
    /// **Stale-sentinel handling.** `column_offset[n_cols]` is set
    /// at chunk creation to the initial seed-data length and is
    /// **not** bumped when [`Vxl::voxalloc`] scatters columns into
    /// the edit pool past it. On a second `generate_mips` call
    /// against a post-edit chunk, trusting the stored sentinel
    /// would slice `self.data` back to its pre-edit-pool footprint
    /// and destroy every voxalloc'd column. Recover the real
    /// end-of-mip-0 by walking columns + summing [`slng`] lengths
    /// before slicing, and bump the sentinel to the recomputed
    /// value so downstream reads see a consistent view.
    fn reset_to_single_mip(&mut self) {
        if self.mip_base_offsets.len() <= 2 {
            return;
        }
        let n_cols = self.column_count();
        let mip0_end_in_data: usize = (0..n_cols)
            .map(|i| {
                let start = self.column_offset[i] as usize;
                start + slng(&self.data[start..])
            })
            .max()
            .unwrap_or(0);
        self.data = self.data[..mip0_end_in_data].into();
        self.column_offset = self.column_offset[..=n_cols].into();
        self.column_offset[n_cols] =
            u32::try_from(mip0_end_in_data).expect("mip-0 end fits in u32");
        self.mip_base_offsets = Box::new([0, n_cols + 1]);
    }

    /// Build mip-1..mip-`max_mips` column data in place, mirroring
    /// voxlap's `genmipvxl`. Mip-0 is preserved.
    /// The loop halves dims each level and stops early when either
    /// dim drops to 1 or `max_mips` is reached.
    ///
    /// Calling this method more than once recomputes mips from
    /// scratch (matches voxlap's idempotent semantics — `genmipvxl`
    /// is invoked anywhere setcolumn-style mutations happen, and it
    /// always rebuilds against the current mip-0).
    pub fn generate_mips(&mut self, max_mips: u32) {
        self.rebuild_mips(max_mips, &[], None);
    }

    /// PF.12 — incremental re-mip: byte-identical to
    /// [`Self::generate_mips`]`(max_mips)` when every edit since the mips
    /// were last built lies inside the **inclusive** mip-0 voxel bbox
    /// `[x0..=x1] × [y0..=y1]` (z never affects column boundaries — a
    /// column is re-derived wholesale). Columns outside the bbox reuse
    /// their previous mip bytes verbatim (a memcpy) instead of re-running
    /// the 2×2 downsampler, which is where `generate_mips`' cost lives —
    /// a bullet-sized edit re-mips in microseconds instead of tens of
    /// milliseconds.
    ///
    /// Falls back to the full rebuild when no ladder exists yet. The
    /// caller passes the **geometric** edit extent; the dirty column set
    /// is padded by one column internally, because an edit exposes /
    /// hides faces of its ADJACENT columns too (their slab colour
    /// records change — e.g. a carve adds wall-surface records to the
    /// ring around it). Brightness-byte rewrites from a lighting re-bake
    /// must still be inside the bbox the caller reports — an
    /// under-reported bbox leaves stale mip data for the missed columns.
    pub fn remip_bbox(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, max_mips: u32) {
        self.rebuild_mips(max_mips, &self.old_mips(), Some([x0, y0, x1, y1]));
    }

    /// Build a compact read-only snapshot after a local edit. Reuse clean
    /// columns from the previous snapshot, leaving the live allocator alone.
    /// The inclusive mip-zero rectangle must cover every edit since `previous`.
    #[must_use]
    pub fn packed_remip(&self, previous: &Self, rect: [i32; 4], max_mips: u32) -> Self {
        let mut packed = self.packed_base();
        if previous.vsid == self.vsid {
            packed.rebuild_mips(max_mips, &previous.old_mips(), Some(rect));
        } else {
            packed.generate_mips(max_mips);
        }
        packed
    }

    fn old_mips(&self) -> Vec<OldMipLevel> {
        // Snapshot the old levels (offsets + data segments) before the
        // rebuild resets the pool. Level offsets are tight + monotonic
        // (always built by `build_mip_level`), so a level's bytes span
        // `[offsets[0] .. offsets[last]]`.
        (1..self.mip_count())
            .map(|l| {
                let lo = self.mip_base_offsets[l as usize];
                let hi = self.mip_base_offsets[(l + 1) as usize];
                let offsets = self.column_offset[lo..hi].to_vec();
                let d0 = offsets[0] as usize;
                let d1 = *offsets.last().expect("level has a sentinel") as usize;
                OldMipLevel {
                    offsets,
                    data: self.data[d0..d1].to_vec(),
                }
            })
            .collect()
    }

    /// Shared driver of [`Self::generate_mips`] / [`Self::remip_bbox`]:
    /// reset to mip-0, then rebuild levels 1.. — recomputing a column via
    /// the 2×2 downsampler when it's dirty (or no old level exists) and
    /// memcpy-ing its old bytes otherwise.
    fn rebuild_mips(&mut self, max_mips: u32, old_levels: &[OldMipLevel], bbox: Option<[i32; 4]>) {
        self.reset_to_single_mip();
        if max_mips <= 1 {
            return;
        }

        // Take the tables out of their boxes, so that all levels can be
        // appended without copying the ones before.
        let mut data = std::mem::take(&mut self.data).into_vec();
        let mut offsets = std::mem::take(&mut self.column_offset).into_vec();
        let mut bases = std::mem::take(&mut self.mip_base_offsets).into_vec();

        // While dims still halve
        // and we haven't reached `mipmax`, build mip-(mipnum) from
        // mip-(mipnum-1).
        let mut mipnum: u32 = 1;
        let mut src_vsid: u32 = self.vsid;
        let mut src_z_bound: i32 = MAXZDIM;
        while src_vsid > 1 && src_z_bound > 1 && mipnum < max_mips {
            let dst_vsid = src_vsid >> 1;
            let dst_z_bound = src_z_bound >> 1;

            // The source level is the last one built.
            let src_offsets = &offsets[bases[(mipnum - 1) as usize]..];

            // PF.12 — reuse the old level's bytes for clean columns. The
            // dirty rect at level N is the mip-0 bbox halved N times
            // (inclusive); every dst column with ≥1 dirty source column
            // lands inside it.
            let reuse_store;
            let reuse = match (bbox, old_levels.get((mipnum - 1) as usize)) {
                (Some(b), Some(old)) => {
                    #[allow(clippy::cast_possible_wrap)]
                    let hi = dst_vsid as i32 - 1;
                    // ±1 column pad: an edit rewrites the slab records of
                    // its adjacent columns too (exposed/hidden faces).
                    reuse_store = MipReuse {
                        offsets: &old.offsets,
                        data: &old.data,
                        dirty: [
                            ((b[0] - 1) >> mipnum).clamp(0, hi),
                            ((b[1] - 1) >> mipnum).clamp(0, hi),
                            ((b[2] + 1) >> mipnum).clamp(0, hi),
                            ((b[3] + 1) >> mipnum).clamp(0, hi),
                        ],
                    };
                    Some(&reuse_store)
                }
                _ => None,
            };

            // The new offsets are absolute: the level goes right behind.
            let (level, level_offsets) =
                build_mip_level(&data, src_offsets, src_vsid, dst_vsid, reuse);
            data.extend_from_slice(&level);
            offsets.extend_from_slice(&level_offsets);
            bases.push(offsets.len());

            mipnum += 1;
            src_vsid = dst_vsid;
            src_z_bound = dst_z_bound;
        }
        self.data = data.into_boxed_slice();
        self.column_offset = offsets.into_boxed_slice();
        self.mip_base_offsets = bases.into_boxed_slice();

        // PF.12 — re-sync the edit-pool allocator bitmap to the rebuilt
        // layout. The reset truncated the pool and the loop appended
        // fresh level segments; a stale `vbit` would mark those level
        // bytes as FREE, and the next `voxalloc` edit would silently
        // clobber them (a latent pre-remip landmine: `generate_mips`
        // self-healed by rebuilding levels from mip-0 every time, but
        // renders between the clobber and the next full re-mip read
        // corrupt mip data — and the incremental `remip_bbox` trusts old
        // level bytes outright). No-op for read-only pools (empty vbit).
        if !self.vbit.is_empty() {
            self.resync_vbit();
        }
    }
}

/// Slab-chain length helper. Voxlap's `slng`. Walks
/// the next-slab pointer chain rooted at `slab[0]` until the
/// terminator (`v[0] == 0`), then adds the last slab's floor-colour
/// bytes (`max(0, z1c - z1 + 1) * 4`) plus the terminating slab's 4-byte
/// header. Returns total bytes used by the column.
///
/// # Panics
///
/// Panics on a malformed slab where the chain walk runs past the end
/// of `slab`, or where the last-slab header reaches outside the
/// slice. Both are caller errors — `slab` must be a valid voxlap slab
/// chain originating at `slab[0]`.
#[must_use]
pub fn slng(slab: &[u8]) -> usize {
    let (words, _) = slab.as_chunks::<4>();
    terminal_slab(words, 0).expect("missing slab header").end * 4
}

/// Walk in dwords, the unit of a slab's next pointer. Return the range
/// declared by the terminal slab, or the index of a missing header.
/// Only the file parser needs to check that the final colours are present.
fn terminal_slab(words: &[[u8; 4]], mut at: usize) -> Result<Range<usize>, usize> {
    loop {
        let &[next, first, last, _] = words.get(at).ok_or(at)?;
        if next == 0 {
            // Both a buried floor and an air terminal can have no colours.
            let colours = (usize::from(last) + 1).saturating_sub(usize::from(first));
            return Ok(at..at + 1 + colours);
        }
        at += usize::from(next);
    }
}

/// CT.0/CT.1 — canonical slab bytes of a column with **no solid
/// voxels**: a single terminal slab with an OVER-empty floor-colour
/// list (`z1c = z1 − 2`, `n_floor = max(0, z1c − z1 + 1) = 0`). See
/// the module doc's "empty-column sentinel" section.
///
/// Why `z1c = z1 − 2` and not `z1 − 1`: voxlap's own `compilerle`
/// routinely emits a terminal slab with `z1c = z1 − 1` (an EXACTLY
/// empty floor list) for a column whose bottom region is buried —
/// the `dacnt` sub-slab opened as `[p_z, p_z − 1, p_z]` becomes the
/// terminal when the walk exits at the world bottom, and walkers
/// merge it into the previous run as "solid to bedrock". The air
/// sentinel must therefore be a shape no legitimate writer produces:
/// `z1c ≤ z1 − 2` is that shape (`compilerle` closes floor lists at
/// exactly `p_z − 1`, never lower).
pub const EMPTY_COLUMN_SLAB: [u8; 4] = [0, 255, 253, 0];

/// CT.0/CT.1 — is `slab` (a column's slab chain, as returned by
/// [`Vxl::column_data`]) the empty-column sentinel? True when the
/// FIRST slab is terminal (`nextptr == 0`) with an over-empty
/// floor-colour list (`z1c + 1 < z1` — see [`EMPTY_COLUMN_SLAB`] for
/// why `z1c == z1 − 1` does NOT qualify: that is voxlap's legitimate
/// buried-bottom terminal). An empty column is air over all of
/// `z ∈ [0, 256)`: walkers must emit **no** runs for it (there is no
/// implicit bedrock). The same over-empty shape as a chain TAIL
/// (`nextptr == 0` mid-file after real slabs) means "air below the
/// last run" — the [`crate::edit::expandrle`] side of CT.1.
#[must_use]
pub fn slab_is_empty_column(slab: &[u8]) -> bool {
    slab.len() >= 4 && slab[0] == 0 && i32::from(slab[2]) + 1 < i32::from(slab[1])
}

/// Maximum source column height. Each mip level halves this bound.
const MAXZDIM: i32 = 256;

/// Default per-column edit-pool headroom reserved by [`Vxl::empty`] /
/// [`Vxl::from_dense`] — enough slab/colour bytes for a typical column
/// plus runtime edits. Callers expecting heavier edits can
/// [`Vxl::reserve_edit_capacity`] more.
const DEFAULT_EDIT_HEADROOM_PER_COLUMN: usize = 256;
/// Larger maps start with less per column, and their pool grows on demand.
const MAX_DEFAULT_HEADROOM: usize = 256 << 20;

/// PF.12 — one old mip level snapshotted for [`Vxl::remip_bbox`]'s
/// clean-column reuse: the level's (absolute, tight, sentinel-terminated)
/// offsets plus its data bytes copied out before the rebuild reset them.
struct OldMipLevel {
    offsets: Vec<u32>,
    data: Vec<u8>,
}

/// PF.12 — clean-column reuse view for [`build_mip_level`]: `dirty` is
/// the inclusive dst-column rect that must be recomputed; everything
/// outside copies its old bytes (`offsets[i] - offsets[0]` indexes
/// `data`).
struct MipReuse<'a> {
    offsets: &'a [u32],
    data: &'a [u8],
    dirty: [i32; 4],
}

/// Errors returned by [`parse`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    /// File too small to even contain the 108-byte header.
    TooSmall {
        /// Actual file size in bytes.
        got: usize,
    },
    /// Magic bytes are not `0x09072000`.
    BadMagic {
        /// The u32 actually found.
        got: u32,
    },
    /// xdim and ydim disagree (file format requires square maps).
    NonSquareVsid {
        /// Declared x dimension, in voxels.
        x: u32,
        /// Declared y dimension, in voxels.
        y: u32,
    },
    /// A read of `need` bytes at offset `at` would run past EOF.
    Truncated {
        /// Byte offset of the failed read.
        at: usize,
        /// Number of bytes the read required.
        need: usize,
    },
    /// While walking column `idx`'s slab chain, the cursor at offset
    /// `at` would have run past the end of the column data region.
    BadColumn {
        /// Column index (`x + y * vsid`).
        idx: u32,
        /// Byte offset (within the column data region) that overran.
        at: usize,
    },
    /// File total size > `u32::MAX`. The internal `column_offset`
    /// table uses `u32` because realistic maps fit comfortably.
    FileTooLarge {
        /// Actual file size in bytes.
        got: usize,
    },
    /// A `vsid` whose column table cannot fit the file: every column
    /// needs at least a 4-byte slab header, so `vsid²` is bounded by
    /// the column-data size. Also rejects `vsid == 0` and a `vsid²`
    /// that overflows `usize` (32-bit targets). Fuzz finding — a
    /// crafted vsid previously allocation-bombed the offset table
    /// (`vsid²` u32s reserved before any data validation).
    BadVsid {
        /// The declared map side length, in voxels.
        vsid: u32,
        /// Size of the column-data region actually present, in bytes.
        data_len: usize,
    },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TooSmall { got } => write!(
                f,
                "vxl file too small ({got} bytes; need at least 108 byte header)"
            ),
            Self::BadMagic { got } => {
                write!(f, "vxl bad magic: got {got:#010x}, expected 0x09072000")
            }
            Self::NonSquareVsid { x, y } => write!(
                f,
                "vxl non-square dimensions: xdim={x}, ydim={y} (must be equal)"
            ),
            Self::Truncated { at, need } => {
                write!(f, "vxl truncated: need {need} bytes at offset {at}")
            }
            Self::BadColumn { idx, at } => write!(
                f,
                "vxl column {idx}: slab walker overran data region at offset {at}"
            ),
            Self::FileTooLarge { got } => write!(
                f,
                "vxl file size {got} exceeds {} bytes that this parser handles",
                u32::MAX
            ),
            Self::BadVsid { vsid, data_len } => write!(
                f,
                "vxl vsid {vsid} is impossible for {data_len} bytes of column data"
            ),
        }
    }
}

impl std::error::Error for ParseError {}

crate::bytes::impl_truncated!(ParseError);

fn check_file_size(len: usize) -> Result<(), ParseError> {
    if len < HEADER_LEN {
        return Err(ParseError::TooSmall { got: len });
    }
    if u32::try_from(len).is_err() {
        return Err(ParseError::FileTooLarge { got: len });
    }
    Ok(())
}

fn read_vsid(cur: &mut Cursor<'_>) -> Result<u32, ParseError> {
    let magic = cur.read_u32()?;
    if magic != MAGIC {
        return Err(ParseError::BadMagic { got: magic });
    }
    let x = cur.read_u32()?;
    let y = cur.read_u32()?;
    if x != y {
        return Err(ParseError::NonSquareVsid { x, y });
    }
    Ok(x)
}

fn column_offsets(vsid: u32, data: &[u8]) -> Result<Box<[u32]>, ParseError> {
    let (words, _) = data.as_chunks::<4>();
    // Every column needs at least one header. Bound the allocation before
    // trusting the declared side, even when its square overflows.
    let count = vsid
        .checked_mul(vsid)
        .filter(|&n| n != 0 && n as usize <= words.len())
        .ok_or(ParseError::BadVsid {
            vsid,
            data_len: data.len(),
        })?;

    let mut offsets = Vec::with_capacity(count as usize + 1);
    offsets.push(0);
    let mut at = 0;
    for idx in 0..count {
        let bad_column = |word| ParseError::BadColumn { idx, at: word * 4 };
        let last = terminal_slab(words, at).map_err(bad_column)?;
        if last.end > words.len() {
            return Err(bad_column(last.start));
        }
        at = last.end;
        offsets.push(u32::try_from(at * 4).expect("file size checked before indexing"));
    }
    Ok(offsets.into_boxed_slice())
}

/// Parse a `.vxl` file's bytes into a [`Vxl`].
///
/// Unused trailing bytes remain in [`Vxl::data`]. [`serialize`] writes
/// only the declared columns.
///
/// # Errors
///
/// Returns [`ParseError`] for an incomplete header, a bad magic number,
/// invalid dimensions, a file larger than `u32::MAX` bytes or a slab chain
/// that runs past the end of the data.
///
/// # Examples
///
/// ```no_run
/// use roxlap_formats::vxl;
///
/// let bytes = std::fs::read("oracle.vxl")?;
/// let world = vxl::parse(&bytes)?;
/// println!(
///     "{}×{} VSID, {} mip levels, camera at {:?}",
///     world.vsid,
///     world.vsid,
///     world.mip_base_offsets.len() - 1,
///     world.ipo,
/// );
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn parse(bytes: &[u8]) -> Result<Vxl, ParseError> {
    check_file_size(bytes.len())?;
    let mut cur = Cursor::new(bytes);
    let vsid = read_vsid(&mut cur)?;
    let ipo = read_dpoint3d(&mut cur)?;
    let ist = read_dpoint3d(&mut cur)?;
    let ihe = read_dpoint3d(&mut cur)?;
    let ifo = read_dpoint3d(&mut cur)?;

    // Index the borrowed input before copying the potentially large map.
    let data = cur.rest();
    let column_offset = column_offsets(vsid, data)?;
    Ok(Vxl {
        vsid,
        ipo,
        ist,
        ihe,
        ifo,
        data: data.into(),
        mip_base_offsets: Box::new([0, column_offset.len()]),
        column_offset,
        vbit: Box::new([]),
        vbiti: 0,
    })
}

/// Serialise the header and mip-0 columns in file order.
#[must_use]
pub fn serialize(vxl: &Vxl) -> Vec<u8> {
    let n_cols = (vxl.vsid as usize) * (vxl.vsid as usize);
    let mut out = Vec::with_capacity(HEADER_LEN + vxl.data.len());
    out.extend_from_slice(&MAGIC.to_le_bytes());
    out.extend_from_slice(&vxl.vsid.to_le_bytes());
    out.extend_from_slice(&vxl.vsid.to_le_bytes());
    for vector in [vxl.ipo, vxl.ist, vxl.ihe, vxl.ifo] {
        for value in vector {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    // Emit each column's slab bytes in column-index order. For a
    // freshly-parsed world the columns are already contiguous and
    // in order, so this is byte-identical to dumping `data`. For a
    // POST-EDIT world (columns scattered across the `voxalloc` pool,
    // interleaved with reserved headroom) it rebuilds a valid
    // contiguous `.vxl` — so `Vxl::from_dense(..)` / runtime edits
    // serialise correctly without a separate compaction pass.
    for i in 0..n_cols {
        out.extend_from_slice(vxl.column_data(i));
    }
    out
}

fn read_dpoint3d(cur: &mut Cursor<'_>) -> Result<[f64; 3], OutOfBounds> {
    let mut out = [0.0f64; 3];
    for v in &mut out {
        *v = f64::from_le_bytes(cur.read_array()?);
    }
    Ok(out)
}
