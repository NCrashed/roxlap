//! Edits of spans, voxels, boxes and spheres, on top of [`ScumCtx`].

use super::{MAXZDIM, ScumCtx};
#[cfg(doc)]
use super::{delslab, insslab};
use crate::color::VoxColor;
use crate::vxl::Vxl;

/// One vertical span on a column: `(x, y, z0..=z1)` solid voxels.
///
/// `z1` is INCLUSIVE per the `.vxl` span convention — the actual
/// edited range is the half-open `[z0, z1 + 1)`. Same convention
/// makes a `Vspan { z0: 100, z1: 100 }` carve / fill exactly one
/// voxel at z=100.
///
/// `x` / `y` are full-world `u32` coordinates (no patch-relative +
/// offset machinery — not needed here).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Vspan {
    /// Full-world column x coordinate, in voxels (`0..vsid`;
    /// out-of-bounds spans are skipped by [`set_spans`]).
    pub x: u32,
    /// Full-world column y coordinate, in voxels (`0..vsid`).
    pub y: u32,
    /// Top of the span (+z points down, so `z0` is the *highest* voxel;
    /// `z0 <= z1`).
    pub z0: u8,
    /// Bottom of the span, INCLUSIVE — the edited range is
    /// `[z0, z1 + 1)`.
    pub z1: u8,
}

/// Operation for span-style edits.
///
/// `Carve` flips the listed voxels to air (per-span [`delslab`]) —
/// the colfunc is consulted by the internal RLE re-compile step for
/// newly-exposed voxels just outside the carved range (above and
/// below) which weren't previously in the column's color list.
///
/// `Insert` flips the listed voxels to solid (per-span [`insslab`])
/// — the colfunc is consulted for the inserted voxels themselves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpanOp {
    /// Flip the listed voxels to air (dig / destroy).
    Carve,
    /// Flip the listed voxels to solid (build / fill).
    Insert,
}

fn constant_edit(color: Option<VoxColor>) -> (SpanOp, impl Fn(i32, i32, i32) -> VoxColor) {
    let (op, fill) = match color {
        Some(c) => (SpanOp::Insert, c),
        None => (SpanOp::Carve, VoxColor(0)),
    };
    (op, move |_, _, _| fill)
}

/// Apply a list of column-aligned vertical spans with a custom colour
/// callback — the closure can capture arbitrary state to implement
/// flat, jittered, textured, or otherwise procedural colour patterns.
///
/// `colfunc(x, y, z) -> VoxColor` returns the colour for any voxel
/// that needs one: the inserted voxels (Insert op) or the newly-
/// exposed voxels just outside the carved range (Carve op).
///
/// **Contract**: `spans` MUST be sorted ascending by `(y, x)` and,
/// within each `(x, y)` group, ascending by `z0`. The driver relies on
/// this for correct row-flush ordering and for `with_column`'s
/// caching invariant. Out-of-bounds spans (x or y >= vsid) are
/// silently skipped.
///
/// Empty input is a no-op (no `ScumCtx` is created).
///
/// # Panics
///
/// Panics if `world.vbit` is empty — call
/// [`Vxl::reserve_edit_capacity`] first.
#[allow(clippy::cast_possible_wrap)]
pub fn set_spans_with_colfunc<F>(world: &mut Vxl, spans: &[Vspan], op: SpanOp, colfunc: F)
where
    F: FnMut(i32, i32, i32) -> VoxColor,
{
    if spans.is_empty() {
        return;
    }
    let mut ctx = ScumCtx::new(world);
    ctx.set_colfunc(colfunc);
    for span in spans {
        let x = span.x as i32;
        let y = span.y as i32;
        ctx.edit_span(x, y, i32::from(span.z0), i32::from(span.z1), op);
    }
    ctx.finish();
}

/// Apply a list of column-aligned vertical spans with a constant
/// colour. Convenience wrapper over [`set_spans_with_colfunc`] for
/// the common cases:
///
/// - `color = None` → carve. Newly-exposed voxels inherit the nearest
///   original colour record of their column (CT.6); a column with no
///   usable record keeps the untextured sentinel `0`.
/// - `color = Some(c)` → insert. Inserted voxels get colour `c`.
///
/// For non-constant colours (jitter, texture-mapped, position-
/// dependent, gradient by depth), use [`set_spans_with_colfunc`]
/// directly with a closure capturing the relevant state.
///
/// See [`set_spans_with_colfunc`] for the sort-order contract and
/// panic semantics.
pub fn set_spans(world: &mut Vxl, spans: &[Vspan], color: Option<VoxColor>) {
    let (op, paint) = constant_edit(color);
    set_spans_with_colfunc(world, spans, op, paint);
}

/// Edit a single voxel at `(x, y, z)`. (`setcube`).
///
/// `color = None` carves to air; `Some(c)` inserts solid coloured
/// `c`. Out-of-bounds coordinates are silently skipped.
///
/// **Note**: this skips the "exposed-solid in-place
/// colour overwrite" optimization — every call goes through the
/// scum2 + delslab/insslab + compilerle pipeline. Per-voxel edits
/// are rare in the cave-demo workload; the optimization can land
/// later if needed.
///
/// # Panics
///
/// Panics if `world.vbit` is empty — call
/// [`Vxl::reserve_edit_capacity`] first.
pub fn set_cube(world: &mut Vxl, x: i32, y: i32, z: i32, color: Option<VoxColor>) {
    let (op, paint) = constant_edit(color);
    set_cube_with_colfunc(world, x, y, z, op, paint);
}

/// [`set_cube`] with a custom colour callback.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
pub fn set_cube_with_colfunc<F>(world: &mut Vxl, x: i32, y: i32, z: i32, op: SpanOp, colfunc: F)
where
    F: FnMut(i32, i32, i32) -> VoxColor,
{
    let vsid = world.vsid as i32;
    if x < 0 || x >= vsid || y < 0 || y >= vsid || !(0..MAXZDIM).contains(&z) {
        return;
    }
    let span = Vspan {
        x: x as u32,
        y: y as u32,
        z0: z as u8,
        z1: z as u8,
    };
    set_spans_with_colfunc(world, &[span], op, colfunc);
}

/// Edit an axis-aligned box `[lo, hi]` (inclusive on both ends in
/// every axis). (`setrect`).
///
/// `color = None` carves to air; `Some(c)` inserts solid coloured
/// `c`. The box is sorted and clamped to world bounds before
/// iteration; an empty box (any axis where lo > hi after clamp) is
/// a no-op.
///
/// # Panics
///
/// Panics if `world.vbit` is empty — call
/// [`Vxl::reserve_edit_capacity`] first.
pub fn set_rect(world: &mut Vxl, lo: [i32; 3], hi: [i32; 3], color: Option<VoxColor>) {
    let (op, paint) = constant_edit(color);
    set_rect_with_colfunc(world, lo, hi, op, paint);
}

/// [`set_rect`] with a custom colour callback.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
pub fn set_rect_with_colfunc<F>(world: &mut Vxl, lo: [i32; 3], hi: [i32; 3], op: SpanOp, colfunc: F)
where
    F: FnMut(i32, i32, i32) -> VoxColor,
{
    let vsid = world.vsid as i32;
    let xs = lo[0].min(hi[0]).max(0);
    let xe = lo[0].max(hi[0]).min(vsid - 1);
    let ys = lo[1].min(hi[1]).max(0);
    let ye = lo[1].max(hi[1]).min(vsid - 1);
    let zs = lo[2].min(hi[2]).max(0);
    let ze = lo[2].max(hi[2]).min(MAXZDIM - 1);
    if xs > xe || ys > ye || zs > ze {
        return;
    }
    let mut ctx = ScumCtx::new(world);
    ctx.set_colfunc(colfunc);
    for y in ys..=ye {
        for x in xs..=xe {
            ctx.edit_span(x, y, zs, ze, op);
        }
    }
    ctx.finish();
}

/// Edit a sphere of voxels centred at `center` with the given
/// `radius`. (`setsphere`).
///
/// Uses Euclidean distance (the
/// round-sphere case). For non-Euclidean shapes (octahedron at
/// `curpow = 1.0`, etc.) the user can drop down to [`ScumCtx`] and
/// roll their own iteration; the cave-demo's spherical bullet
/// impacts only need the Euclidean case.
///
/// `color = None` carves to air; `Some(c)` inserts solid coloured
/// `c`. The bounding box is clamped to world bounds; a sphere fully
/// outside the world is a no-op.
///
/// # Panics
///
/// Panics if `world.vbit` is empty — call
/// [`Vxl::reserve_edit_capacity`] first.
pub fn set_sphere(world: &mut Vxl, center: [i32; 3], radius: u32, color: Option<VoxColor>) {
    let (op, paint) = constant_edit(color);
    set_sphere_with_colfunc(world, center, radius, op, paint);
}

/// [`set_sphere`] with a custom colour callback.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::similar_names
)]
pub fn set_sphere_with_colfunc<F>(
    world: &mut Vxl,
    center: [i32; 3],
    radius: u32,
    op: SpanOp,
    colfunc: F,
) where
    F: FnMut(i32, i32, i32) -> VoxColor,
{
    let vsid = world.vsid as i32;
    let cx = center[0];
    let cy = center[1];
    let cz = center[2];
    // Squares of large radii and distant centres need 64 bits. The cap
    // keeps them in range and still reaches across any world.
    let r = i64::from(radius).min(i64::from(i32::MAX));
    let clip = |c: i32, size: i32| {
        let (c, last) = (i64::from(c), i64::from(size) - 1);
        (
            (c - r).clamp(0, last + 1) as i32,
            (c + r).clamp(-1, last) as i32,
        )
    };
    let (xs, xe) = clip(cx, vsid);
    let (ys, ye) = clip(cy, vsid);
    let (zs, ze) = clip(cz, MAXZDIM);
    if xs > xe || ys > ye || zs > ze {
        return;
    }
    let r_sq = r * r;
    let mut ctx = ScumCtx::new(world);
    ctx.set_colfunc(colfunc);
    for y in ys..=ye {
        let dy = i64::from(y) - i64::from(cy);
        let dy_sq = dy * dy;
        if dy_sq > r_sq {
            continue;
        }
        for x in xs..=xe {
            let dx = i64::from(x) - i64::from(cx);
            let Some(dz_max_sq) = (r_sq - dy_sq).checked_sub(dx * dx).filter(|&d| d >= 0) else {
                continue;
            };
            // dz_max satisfies dx² + dy² + dz² <= r²; voxel range is
            // z = cz - dz_max ..= cz + dz_max.
            let dz_max = dz_max_sq.isqrt();
            let z_lo = (i64::from(cz) - dz_max).max(i64::from(zs)) as i32;
            let z_hi = (i64::from(cz) + dz_max).min(i64::from(ze)) as i32;
            if z_lo > z_hi {
                continue;
            }
            ctx.edit_span(x, y, z_lo, z_hi, op);
        }
    }
    ctx.finish();
}
