//! The column-edit batch context.
//!
//! Acquires a `&mut Vxl` for the duration of an edit batch, manages
//! the rolling 3-row spans buffer cache (`row_cache`), and re-encodes each
//! finished y-row through `compilerle` + `voxalloc`/`voxdealloc` /
//! `column_offset` updates.
//!
//! User flow (set_spans / set_sphere / set_cube):
//!
//! ```text
//! vxl.reserve_edit_capacity(headroom);
//! let mut ctx = ScumCtx::new(&mut vxl);
//! ctx.set_colfunc(|x, y, z| VoxColor(0x8080_8080));
//! for span in spans {
//!     let spans = ctx.scum2(span.x, span.y).unwrap();
//!     insslab(spans, span.z0, span.z1);
//! }
//! ctx.finish();
//! ```
//!
//! Edits are accumulated per-column, then flushed when the y row
//! advances (so the 3-row neighborhood is stable). `finish` drains
//! the last 2 rows.

use super::encode::compilerle;
use super::{MAXZDIM, SpanOp, delslab, expandrle, insslab};
use crate::color::VoxColor;
use crate::vxl::Vxl;

/// Per-column, per-row stride
/// (in i32 units) inside the row_cache buffer. spans buffer for column X
/// in a row whose base offset in row_cache is R lives at
/// `row_cache[R + X * SPAN_STRIDE * 3 .. R + X * SPAN_STRIDE * 3 + SPAN_STRIDE]`.
/// An alternating solid/air column needs one pair for every two
/// heights plus a separate terminator when the bottom is air.
pub(crate) const SPAN_STRIDE: usize = MAXZDIM as usize + 2;

/// Maximum bytes a single
/// column can occupy after re-encoding through [`compilerle`].
/// Voxlap's 1028 (257 dwords: 256 records + header) plus CT headroom:
/// the oversized-slab split and the air-terminal add up to a few
/// extra 4-byte headers per column.
pub(crate) const MAXCSIZ: usize = 1088;

/// Sentinel "no row started yet". Encoded as
/// `0x80000000` = `i32::MIN`.
const SCOY_NONE: i32 = i32::MIN;

/// Initial row_cache offset for `cur_row_base` (`SPAN_STRIDE*6`).
const ROW_BASE_INITIAL: usize = SPAN_STRIDE * 6;

/// When `cur_row_base` reaches this offset, wrap back to
/// `ROW_BASE_INITIAL` (wrap at `SPAN_STRIDE*9`).
const ROW_BASE_WRAP: usize = SPAN_STRIDE * 9;

/// Column-edit batch context. Construct via [`ScumCtx::new`] after
/// calling [`Vxl::reserve_edit_capacity`] on the world.
///
/// Holds a `&mut Vxl` borrow plus the rolling 3-row spans buffer cache.
/// Mutate columns via [`ScumCtx::scum2`] — it returns the spans buffer
/// for the requested column; mutate via [`delslab`] / [`insslab`].
/// Edits are committed when the y row advances (or when
/// [`ScumCtx::finish`] drains the last 2 rows).
///
/// Caller MUST invoke [`ScumCtx::finish`] explicitly. Drop without
/// finish leaks the trailing 2 rows of edits — by contract.
pub struct ScumCtx<'v> {
    vxl: &'v mut Vxl,
    /// Rolling spans buffer cache. Sized `(vsid + 4) * 3 * SPAN_STRIDE` ints.
    row_cache: Vec<i32>,
    /// `compilerle` output scratch.
    cbuf: Vec<u8>,
    /// Color callback (= the colour callback). Called by
    /// `compilerle` for each newly-exposed voxel.
    colfunc: Box<dyn FnMut(i32, i32, i32) -> i32 + 'v>,

    // ---- rolling state ----------------------------------------------
    scoy: i32,
    cur_row_base: usize,
    scx0: i32,
    scx1: i32,
    scox0: i32,
    scox1: i32,
    scoox0: i32,
    scoox1: i32,
    scex0: i32,
    scex1: i32,
    sceox0: i32,
    sceox1: i32,

    /// `(x, y)` of the most-recent successful [`ScumCtx::scum2`] call,
    /// or `None` if no column has been loaded since the last row
    /// advance / context creation. Used by [`ScumCtx::with_column`]
    /// to skip the redundant `expandrle` when successive edits hit
    /// the same column — the per-column edit contract:
    /// re-loading from `sptr` would wipe pending in-row_cache edits.
    last_scum2: Option<(i32, i32)>,
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::similar_names
)]
impl<'v> ScumCtx<'v> {
    /// Open a new column-edit batch on a Vxl. The Vxl MUST have been
    /// upgraded with [`Vxl::reserve_edit_capacity`] beforehand (the
    /// slab allocator must be initialised).
    ///
    /// # Panics
    ///
    /// Panics if `vxl.vbit` is empty (no edit capacity reserved).
    pub fn new(vxl: &'v mut Vxl) -> Self {
        assert!(
            !vxl.vbit.is_empty(),
            "ScumCtx::new requires Vxl::reserve_edit_capacity to be called first"
        );
        let radar_size = (vxl.vsid as usize + 4) * 3 * SPAN_STRIDE;
        Self {
            vxl,
            row_cache: vec![0i32; radar_size],
            cbuf: vec![0u8; MAXCSIZ],
            colfunc: Box::new(|_, _, _| 0),
            scoy: SCOY_NONE,
            cur_row_base: ROW_BASE_INITIAL,
            scx0: 0,
            scx1: 0,
            scox0: 0,
            scox1: 0,
            scoox0: 0,
            scoox1: 0,
            scex0: 0,
            scex1: 0,
            sceox0: 0,
            sceox1: 0,
            last_scum2: None,
        }
    }

    /// Install the colour callback. Called
    /// for each newly-exposed voxel produced by edits. The internal
    /// wire stays voxlap's `i32`; the public boundary is [`VoxColor`].
    pub fn set_colfunc<F>(&mut self, mut f: F)
    where
        F: FnMut(i32, i32, i32) -> VoxColor + 'v,
    {
        #[allow(clippy::cast_possible_wrap)]
        {
            self.colfunc = Box::new(move |x, y, z| f(x, y, z).0 as i32);
        }
    }

    /// Open column `(x, y)` for editing; returns its spans buffer.
    /// Caller mutates via [`delslab`] / [`insslab`].
    ///
    /// Auto-flushes any prior y row that's no longer in the rolling
    /// window. Returns `None` if `(x, y)` is out of world bounds.
    pub fn scum2(&mut self, x: i32, y: i32) -> Option<&mut [i32]> {
        let vsid = self.vxl.vsid as i32;
        if x < 0 || x >= vsid || y < 0 || y >= vsid {
            return None;
        }

        if y != self.scoy {
            if self.scoy != SCOY_NONE {
                self.scum2_line();
                while self.scoy < y - 1 {
                    self.scx0 = i32::MAX;
                    self.scx1 = i32::MIN;
                    self.advance_row();
                    self.scum2_line();
                }
                self.advance_row();
            } else {
                self.scoox0 = i32::MAX;
                self.scox0 = i32::MAX;
                self.sceox0 = x + 1;
                self.scex0 = x + 1;
                self.sceox1 = x;
                self.scex1 = x;
                self.scoy = y;
                self.cur_row_base = ROW_BASE_INITIAL;
            }
            self.scx0 = x;
        } else {
            // Same y row as previous call: fill any skipped columns
            // between scx1 and x so the 3-row window stays continuous.
            while self.scx1 < x - 1 {
                self.scx1 += 1;
                let scx1 = self.scx1;
                self.expand_column_into_row(scx1, y, self.cur_row_base);
            }
        }

        let radar_idx = self.cur_row_base + (x as usize) * SPAN_STRIDE * 3;
        self.scx1 = x;
        self.expand_column_into_row(x, y, self.cur_row_base);
        self.last_scum2 = Some((x, y));
        Some(&mut self.row_cache[radar_idx..radar_idx + SPAN_STRIDE])
    }

    /// Edit one column with closure-based access. If `(x, y)` matches
    /// the immediately-previous successful [`ScumCtx::scum2`] /
    /// `with_column` call, reuses the cached spans buffer in row_cache
    /// (skipping the redundant `expandrle` that would wipe pending
    /// edits). Otherwise calls `scum2` to load the column.
    ///
    /// This is the primary edit API for span-style batch operations
    /// where multiple z ranges land on the same column —
    /// [`set_spans`](super::set_spans) is a thin wrapper. Returns `false` and skips
    /// the closure if `(x, y)` is out of world bounds.
    pub fn with_column<F>(&mut self, x: i32, y: i32, f: F) -> bool
    where
        F: FnOnce(&mut [i32]),
    {
        if self.last_scum2 != Some((x, y)) && self.scum2(x, y).is_none() {
            return false;
        }
        // At this point either the cache hit or scum2 succeeded —
        // both leave the column's spans at cur_row_base + x * SPAN_STRIDE * 3.
        let radar_idx = self.cur_row_base + (x as usize) * SPAN_STRIDE * 3;
        let spans = &mut self.row_cache[radar_idx..radar_idx + SPAN_STRIDE];
        f(spans);
        true
    }

    /// The public shapes use inclusive heights. Span edits take a half-open range.
    pub(super) fn edit_span(&mut self, x: i32, y: i32, z0: i32, z1: i32, op: SpanOp) {
        let end = z1 + 1;
        self.with_column(x, y, |spans| match op {
            SpanOp::Insert => insslab(spans, z0, end),
            SpanOp::Carve => delslab(spans, z0, end),
        });
    }

    /// Drain the last 2 rows and consume the context. MUST be called
    /// — Drop does not auto-finish (by contract).
    pub fn finish(mut self) {
        if self.scoy == SCOY_NONE {
            return;
        }
        for _ in 0..2 {
            self.scum2_line();
            self.scx0 = i32::MAX;
            self.scx1 = i32::MIN;
            self.advance_row();
        }
        self.scum2_line();
        self.scoy = SCOY_NONE;
    }

    /// Bump scoy by 1 and advance cur_row_base in the row_cache ring.
    /// Invalidates the [`ScumCtx::with_column`] cache: the prior
    /// row's column slots are still in the row_cache but their relative
    /// offset to the new `cur_row_base` has shifted, so re-using the
    /// cached `(x, y)` would index the wrong slot.
    fn advance_row(&mut self) {
        self.scoy += 1;
        self.cur_row_base += SPAN_STRIDE;
        if self.cur_row_base == ROW_BASE_WRAP {
            self.cur_row_base = ROW_BASE_INITIAL;
        }
        self.last_scum2 = None;
    }

    /// Load column `(x, y)` from the slab pool into the row_cache slot
    /// at `row_base + x * SPAN_STRIDE * 3`. Out-of-world columns get the
    /// all-solid sentinel `[0, MAXZDIM]` (matches the slab decode
    /// out-of-bounds behaviour).
    fn expand_column_into_row(&mut self, x: i32, y: i32, row_base: usize) {
        let vsid = self.vxl.vsid as i32;
        // Radar offset; the algorithm relies on the prefix slack for x = -1.
        let radar_idx_signed = (row_base as isize) + (x as isize) * (SPAN_STRIDE as isize) * 3;
        if radar_idx_signed < 0 {
            return;
        }
        #[allow(clippy::cast_sign_loss)]
        let radar_idx = radar_idx_signed as usize;
        if radar_idx + SPAN_STRIDE > self.row_cache.len() {
            return;
        }
        if x < 0 || x >= vsid || y < 0 || y >= vsid {
            self.row_cache[radar_idx] = 0;
            self.row_cache[radar_idx + 1] = MAXZDIM;
            return;
        }
        let idx = (y as usize) * (vsid as usize) + (x as usize);
        let slab = self.vxl.column_data(idx);
        expandrle(
            slab,
            &mut self.row_cache[radar_idx..radar_idx + SPAN_STRIDE],
        );
    }

    /// Fill the missing columns without overwriting pending edits in the cache.
    fn load_missing(
        &mut self,
        y: i32,
        row_base: usize,
        (first, last): (i32, i32),
        (lo, hi): (i32, i32),
    ) {
        let load = |x| self.expand_column_into_row(x, y, row_base);
        let (lo, hi) = (lo.max(first), hi.min(last));
        if lo > hi {
            (first..=last).for_each(load);
        } else {
            (first..lo).chain(hi + 1..=last).for_each(load);
        }
    }

    /// Flush row `scoy - 1` (the middle of the rolling 3-row window).
    fn scum2_line(&mut self) {
        let vsid = self.vxl.vsid as i32;

        // x0 = min(scox0-1, min(scx0, scoox0)); x1 = max(scox1+1, max(scx1, scoox1))
        let x0 = (self.scox0 - 1).min(self.scx0).min(self.scoox0);
        self.scoox0 = self.scox0;
        self.scox0 = self.scx0;
        let x1 = (self.scox1 + 1).max(self.scx1).max(self.scoox1);
        self.scoox1 = self.scox1;
        self.scox1 = self.scx1;

        let uptr = wrap_radar(self.cur_row_base + SPAN_STRIDE);
        let mptr = wrap_radar(uptr + SPAN_STRIDE);

        let target = (x0, x1);
        self.load_missing(self.scoy - 2, uptr, target, (self.sceox0, self.sceox1));

        // The middle row also needs the left and right neighbours. Fill
        // any gap so the next flush can reuse one continuous cached range.
        let middle = ((x0 - 1).min(self.scex0), (x1 + 1).max(self.scex1));
        self.load_missing(self.scoy - 1, mptr, middle, (self.scex0, self.scex1));
        (self.sceox0, self.sceox1) = middle;

        self.load_missing(self.scoy, self.cur_row_base, target, (self.scx0, self.scx1));
        (self.scex0, self.scex1) = target;

        let y = self.scoy - 1;
        if !(0..vsid).contains(&y) {
            return;
        }
        let x0_clamped = x0.max(0);
        let x1_clamped = x1.min(vsid - 1);

        for x in x0_clamped..=x1_clamped {
            self.flush_column(x, y, mptr, uptr);
        }
    }

    /// Re-encode column (x, y) using its spans buffer in `mptr` and
    /// neighbor b2s in mptr (left/right) + uptr (above) + cur_row_base
    /// (below). Commits the new bytes to the slab pool.
    #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
    fn flush_column(&mut self, x: i32, y: i32, mptr: usize, uptr: usize) {
        let vsid = self.vxl.vsid as usize;
        let stride = SPAN_STRIDE * 3;
        let offset = x as usize * stride;
        // ROW_BASE_INITIAL reserves two columns to the left of x = 0.
        let pos = mptr + offset;
        let neighbours = [
            pos - stride,
            pos + stride,
            uptr + offset,
            self.cur_row_base + offset,
        ];

        let idx = (y as usize) * vsid + (x as usize);

        // The output scratch is separate from the slab pool, so the old
        // bytes can be borrowed until encoding finishes.
        let column = |pos| &self.row_cache[pos..pos + SPAN_STRIDE];
        let old = self.vxl.column_data(idx);
        let old_len = old.len();
        let written = compilerle(
            column(pos),
            neighbours.map(column),
            &mut self.cbuf,
            old,
            [x, y],
            &mut *self.colfunc,
        );

        // The allocator walks the chain on deallocation. A shorter
        // self-described length would leak the remaining words.
        debug_assert_eq!(
            crate::vxl::slng(&self.cbuf[..written]),
            written,
            "compilerle chain length disagrees with slng at ({x}, {y})"
        );
        let mut offset = self.vxl.column_offset[idx];
        if written != old_len {
            self.vxl.voxdealloc(offset);
            offset = self.vxl.voxalloc(written as u32);
            self.vxl.column_offset[idx] = offset;
        }
        let start = offset as usize;
        self.vxl.data[start..start + written].copy_from_slice(&self.cbuf[..written]);
    }
}

/// Wrap a row_cache offset back into the rolling-window range
/// `[ROW_BASE_INITIAL, ROW_BASE_WRAP)`.
fn wrap_radar(off: usize) -> usize {
    if off == ROW_BASE_WRAP {
        ROW_BASE_INITIAL
    } else {
        off
    }
}
