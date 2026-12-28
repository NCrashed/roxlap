//! Voxel-edit primitives: column z-range buffer manipulation.
//!
//! While editing, each `.vxl` column is held as a flat `[i32]` list of
//! solid z-runs (`spans`):
//!
//! ```text
//! [top0, bot0, top1, bot1, ..., top_sentinel, bot_sentinel]
//! ```
//!
//! Each `(top_k, bot_k)` pair is a contiguous SOLID region
//! `[top_k, bot_k)`. The `.vxl` z-axis grows downward (z=0 is sky), so
//! `top_k < bot_k` and `bot_k` is exclusive. The list ends in a
//! sentinel pair whose `bot` is `>= MAXZDIM`; air gaps live between
//! adjacent runs (`bot_k..top_{k+1}`).
//!
//! CT.1 — the sentinel pair doubles as the column's LAST solid run
//! (`[top_s, 256)`) **when `top_s < MAXZDIM`**. A `top_s == MAXZDIM`
//! pair is the PURE TERMINATOR: a zero-length run meaning the column
//! has no solid below the previous runs — the spans image of the
//! empty-column sentinel ([`crate::vxl::EMPTY_COLUMN_SLAB`]). A
//! bottom-reaching [`delslab`] produces it; [`insslab`] inserts in
//! front of it unchanged.
//!
//! The buffer is owned by the caller; the helpers run in place and
//! assume it was sized with enough tail capacity for the worst-case
//! growth. Either a split or an insertion into air can add one pair.
//! [`ScumCtx`] reserves space for 128 runs and a final terminator.

mod batch;
mod encode;
mod shapes;
mod spans;

pub use batch::ScumCtx;
pub use shapes::*;
pub use spans::{delslab, insslab};

#[cfg(test)]
use crate::color::VoxColor;
#[cfg(test)]
use crate::vxl::Vxl;
#[cfg(test)]
use batch::MAXCSIZ;
#[cfg(test)]
pub(crate) use batch::SPAN_STRIDE;
#[cfg(test)]
use encode::compilerle;

#[cfg(test)]
mod encode_tests;
#[cfg(test)]
mod span_tests;
#[cfg(test)]
mod tests;

/// World z is one byte → at most 256 voxels tall.
pub const MAXZDIM: i32 = 256;

/// Decode a column's slab bytes into the `spans` z-range buffer.
///
/// Decode a `.vxl` slab column into a per-z solid-run list. Walks the slab chain, writes
/// `[top0, bot0, top1, bot1, ..., MAXZDIM_sentinel]` into `uind`.
/// `uind` MUST be sized to hold every solid run plus the sentinel pair
/// — at most 128 alternating solid runs and a terminator (258 slots).
///
/// The `if (v[3] >= v[1]) continue` branch handles a degenerate slab
/// where ceiling-z is at or below floor-z (no air gap above this
/// slab); it merges implicitly into the previous solid run by
/// skipping the slab in `uind`.
pub fn expandrle(slab: &[u8], uind: &mut [i32]) {
    // CT.1 — the empty-column sentinel decodes to the PURE TERMINATOR
    // (zero-length run `[MAXZDIM, MAXZDIM)`): no solid runs, no
    // implicit bedrock.
    if crate::vxl::slab_is_empty_column(slab) {
        uind[0] = MAXZDIM;
        uind[1] = MAXZDIM;
        return;
    }
    uind[0] = i32::from(slab[1]);
    let mut i = 2usize;
    let mut v = 0usize;
    while slab[v] != 0 {
        v += usize::from(slab[v]) * 4;
        // CT.1 — air-terminal slab (`z1c + 1 < z1`, the chain-tail
        // form of the empty sentinel): the column ends in AIR. Close
        // the previous run at `z0` and stamp the pure terminator
        // instead of a bottom-reaching run. NB `z1c == z1 - 1` is
        // voxlap's legitimate buried-bottom terminal (solid to
        // bedrock) — it must fall through to the degenerate-merge
        // `continue` below (see `EMPTY_COLUMN_SLAB`).
        if slab[v] == 0 && i32::from(slab[v + 2]) + 1 < i32::from(slab[v + 1]) {
            uind[i - 1] = i32::from(slab[v + 3]);
            uind[i] = MAXZDIM;
            uind[i + 1] = MAXZDIM;
            return;
        }
        if slab[v + 3] >= slab[v + 1] {
            continue;
        }
        uind[i - 1] = i32::from(slab[v + 3]);
        uind[i] = i32::from(slab[v + 1]);
        i += 2;
    }
    uind[i - 1] = MAXZDIM;
}

/// One color-lookup record: original column's color for `z` in
/// `[z_start, z_end)`. Built from a column's slab bytes by
/// [`build_color_table`].
#[derive(Debug)]
struct ColorRange<'s> {
    z_start: i32,
    z_end: i32,
    /// Colors for `[z_start, z_end)`, BGRA, 4 bytes per voxel,
    /// ordered by `z`. Length `(z_end - z_start) * 4`.
    colors: &'s [u8],
}

/// Build the colour-lookup table for a column, like the first loop of
/// Voxlap's `compilerle`. For each slab
/// emits a floor-color range and (for non-first slabs) a ceiling-
/// color range. Sentinel-terminated by a record at `z_start = MAXZDIM`.
fn build_color_table(slab: &[u8]) -> Vec<ColorRange<'_>> {
    let mut ranges = Vec::new();
    let mut v = 0usize;
    loop {
        let z_start = i32::from(slab[v + 1]);
        let z1c = i32::from(slab[v + 2]);
        let z_end = z1c + 1;
        let n_voxels = (z_end - z_start).max(0) as usize;
        let off = v + 4;
        ranges.push(ColorRange {
            z_start,
            z_end,
            colors: &slab[off..off + n_voxels * 4],
        });

        let nextptr = slab[v];
        if nextptr == 0 {
            break;
        }
        let prev_v = v;
        v += usize::from(nextptr) * 4;
        let ze = i32::from(slab[v + 3]);
        // Ceiling color list of new slab. The format stores these in the
        // tail of the *previous* slab's bytes — between its floor
        // colors and the new slab's header.
        //
        // C: ic[0] = ze + p.z - ia - i + 2, ic[1] = ze, ic[2] = v - ze*4
        // where p.z = z1c_prev, ia = z1_prev, i = nextptr_prev.
        let prev_z1 = i32::from(slab[prev_v + 1]);
        let prev_z1c = i32::from(slab[prev_v + 2]);
        let prev_nextptr = i32::from(slab[prev_v]);
        let ceil_z_start = ze + prev_z1c - prev_z1 - prev_nextptr + 2;
        let ceil_z_end = ze;
        let ceil_n = (ceil_z_end - ceil_z_start).max(0) as usize;
        // Colors live at slab[v - ceil_n*4 .. v].
        let ceil_start = v - ceil_n * 4;
        ranges.push(ColorRange {
            z_start: ceil_z_start,
            z_end: ceil_z_end,
            colors: &slab[ceil_start..v],
        });
    }
    ranges.push(ColorRange {
        z_start: MAXZDIM,
        z_end: MAXZDIM,
        colors: &[],
    });
    ranges
}

/// CT.6 — nearest non-zero colour record to `z` in the ORIGINAL
/// column's colour table (floor + ceiling lists, z-ascending). Drives
/// the carve default: a newly-exposed voxel inherits the closest
/// original material colour instead of the untextured-black `0` (which
/// both marchers read as a hole — the CPU fall-through bug). `None`
/// when the column has no usable record at all (e.g. the bedrock
/// placeholder) — the caller keeps the sentinel `0` then.
fn nearest_original_color(ranges: &[ColorRange<'_>], z: i32) -> Option<i32> {
    ranges
        .iter()
        .flat_map(|r| (r.z_start..).zip(r.colors.as_chunks::<4>().0))
        .map(|(at, &bgra)| ((at - z).abs(), i32::from_le_bytes(bgra)))
        .filter(|(_, colour)| colour & 0x00ff_ffff != 0)
        .min_by_key(|&(distance, _)| distance)
        .map(|(_, colour)| colour)
}
