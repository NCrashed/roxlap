//! Merging the frames of single grids into one, within the part of the
//! screen each grid covers.

use std::ops::Range;

use glam::{BVec3, DVec2, DVec3, UVec2};
use rayon::prelude::*;
use roxlap_core::Camera;
use roxlap_core::opticast::OpticastSettings;

#[cfg(doc)]
use super::local::world_camera_to_grid_local;
#[cfg(doc)]
use super::render_scene_composed;
use crate::GridTransform;

/// Sentinel colour stamped into a `render_sky = false` grid's
/// temporary framebuffer wherever no voxel was hit. After the ray march,
/// `mask_sky` gives those pixels infinite depth, so they always lose the
/// min-z merge and another grid's sky or voxels show instead.
///
/// Alpha byte is `0x00`. Voxlap voxel slabs carry an alpha-encoded
/// shade in `[0x00, 0x80]`, but a `0x00` alpha **with this exact
/// RGB pattern** is exceedingly unlikely to occur on a real hit
/// (the lit-voxel path produces alpha ≥ 0x40 in practice). Bit
/// pattern is also visually distinct (cyan-ish neon) if anything
/// ever leaks through to the screen, making the bug obvious.
pub(super) const SKY_MASK_SENTINEL: u32 = 0x00_DE_AD_BE;

/// SC — scale a rendered grid's depth buffer back to WORLD units so the
/// cross-grid min-z compose ([`compose_into`] / [`compose_rect`]) stays
/// world-comparable across grids of different scale.
///
/// The factor is **`voxel_world_size²`**, not `vws`. The ray march writes
/// `depth = t · (dir·forward)` (`dda.rs`, perpendicular depth). With a
/// `world_camera_to_grid_local` camera whose whole pinhole basis is
/// divided by `vws`, the ray parameter `t` stays the world value, but
/// `dir·forward` shrinks by `vws²` (both `dir` and `forward` are
/// `/vws`) — so the written depth is `world / vws²`. Multiplying by
/// `vws²` recovers world. `INFINITY` (a miss / sky sentinel) stays
/// `INFINITY`. Only the grid's screen rect is touched. No-op — and
/// skipped entirely — at `vws == 1.0`.
pub(super) fn scale_depth_rect(
    zb: &mut [f32],
    pitch_pixels: usize,
    rect: ScreenRect,
    voxel_world_size: f64,
) {
    if (voxel_world_size - 1.0).abs() <= f64::EPSILON {
        return;
    }
    let vws2 = (voxel_world_size * voxel_world_size) as f32;
    for row in rect.rows(pitch_pixels) {
        for d in &mut zb[row] {
            // INFINITY · vws² == INFINITY (vws > 0), so misses stay misses.
            *d *= vws2;
        }
    }
}

/// Per-pixel "min-z wins" merge of `(temp_fb, temp_zb)` into
/// `(shared_fb, shared_zb)`.
///
/// Voxlap's z-buffer convention: `z` = perpendicular distance from
/// camera; **smaller `z` = closer to camera**. This helper picks
/// the closer pixel per slot. Sky pixels emerge with a large `z`
/// (`scratch.skycast.dist`, set to `gxmax` or `i32::MAX` per
/// `phase_startsky`) so they always lose to any hit's finite
/// distance.
///
/// `temp_fb` / `temp_zb` are read-only inputs; both must have the
/// same length as `shared_fb` / `shared_zb` (debug-asserted).
pub fn compose_into(
    shared_fb: &mut [u32],
    shared_zb: &mut [f32],
    temp_fb: &[u32],
    temp_zb: &[f32],
) {
    debug_assert_eq!(shared_fb.len(), shared_zb.len());
    debug_assert_eq!(shared_fb.len(), temp_fb.len());
    debug_assert_eq!(shared_fb.len(), temp_zb.len());
    compose_pixels(shared_fb, shared_zb, temp_fb, temp_zb);
}

/// Half-open screen rectangle `[x0, x1) × [y0, y1)` a grid's
/// projection is confined to — the scissor [`render_scene_composed`]
/// uses to render and compose each grid only within its screen
/// footprint instead of over the whole frame.
#[derive(Clone, Copy, Debug)]
pub(super) struct ScreenRect {
    pub(super) x0: u32,
    pub(super) x1: u32,
    pub(super) y0: u32,
    pub(super) y1: u32,
}

impl ScreenRect {
    pub(super) fn full(width: u32, height: u32) -> Self {
        Self {
            x0: 0,
            x1: width,
            y0: 0,
            y1: height,
        }
    }

    /// Index range of each row in a buffer with row stride `pitch`.
    pub(super) fn rows(self, pitch: usize) -> impl Iterator<Item = Range<usize>> {
        (self.y0 as usize..self.y1 as usize)
            .map(move |y| y * pitch + self.x0 as usize..y * pitch + self.x1 as usize)
    }

    pub(super) fn is_empty(self) -> bool {
        self.x0 >= self.x1 || self.y0 >= self.y1
    }
}

/// The screen rectangle that can show a grid whose chunks fill the
/// grid-local voxel box `lo..hi`, clamped to the viewport. It may be empty.
/// `None` if the box reaches behind the camera or close to it, where it has
/// no finite projection: the caller must render the grid full-frame.
///
/// The projection is the pinhole the rays use: focal `hz`, principal point
/// `(hx, hy)`. Padded by `anginc + 1` pixels, so it never clips a pixel the
/// full render would touch.
pub(super) fn project_box_to_screen(
    camera: &Camera,
    transform: &GridTransform,
    (lo, hi): (DVec3, DVec3),
    settings: &OpticastSettings,
) -> Option<ScreenRect> {
    let [pos, right, down, forward] =
        [camera.pos, camera.right, camera.down, camera.forward].map(DVec3::from_array);
    let principal = DVec2::new(settings.hx.into(), settings.hy.into());
    let (mut min, mut max) = (DVec2::INFINITY, DVec2::NEG_INFINITY);
    for corner in 0..8 {
        let upper = BVec3::new(corner & 1 != 0, corner & 2 != 0, corner & 4 != 0);
        let local = DVec3::select(upper, hi, lo) * transform.voxel_world_size;
        let d = transform.origin + transform.rotation * local - pos;
        let depth = d.dot(forward);
        if depth < 1.0 {
            return None;
        }
        let at = DVec2::new(d.dot(right), d.dot(down)) * f64::from(settings.hz) / depth;
        min = min.min(principal + at);
        max = max.max(principal + at);
    }
    let pad = f64::from(settings.anginc) + 1.0;
    let size = UVec2::new(settings.xres, settings.yres).as_dvec2();
    let min = (min - pad).floor().clamp(DVec2::ZERO, size).as_uvec2();
    let max = (max + pad).ceil().clamp(DVec2::ZERO, size).as_uvec2();
    Some(ScreenRect {
        x0: min.x,
        x1: max.x,
        y0: min.y,
        y1: max.y,
    })
}

/// Fill each `rect` row of a buffer (row stride `pitch`) with `val` — the
/// scissored analogue of `slice.fill(val)`.
pub(super) fn fill_rect<T: Copy>(buf: &mut [T], pitch: usize, rect: ScreenRect, val: T) {
    for row in rect.rows(pitch) {
        buf[row].fill(val);
    }
}

/// Give every [`SKY_MASK_SENTINEL`] pixel in `rect` infinite depth, so the
/// compose drops it.
pub(super) fn mask_sky(fb: &[u32], zb: &mut [f32], pitch: usize, rect: ScreenRect) {
    for row in rect.rows(pitch) {
        for (&px, z) in fb[row.clone()].iter().zip(&mut zb[row]) {
            let sky = bit_mask(px == SKY_MASK_SENTINEL);
            *z = f32::from_bits(select(sky, f32::INFINITY.to_bits(), z.to_bits()));
        }
    }
}

/// Min-z compose `temp_*` into `fb`/`zb` over `rect` only — the
/// scissored analogue of [`compose_into`]. A `temp` pixel wins where its
/// `z` is strictly smaller than the destination's.
///
/// PF.7 (C6) — rayon rows: a memory-bandwidth loop repeated per grid per
/// frame; rows are disjoint (`par_chunks_mut` of both destinations),
/// sources read-only. Bit-identical.
pub(super) fn compose_rect(
    fb: &mut [u32],
    zb: &mut [f32],
    temp_fb: &[u32],
    temp_zb: &[f32],
    pitch: usize,
    rect: ScreenRect,
) {
    if rect.is_empty() {
        return;
    }
    let cols = rect.x0 as usize..rect.x1 as usize;
    // The last row may be short of a full `pitch` when the buffer is
    // exactly `width*height` — clamp the slice end.
    let rows = rect.y0 as usize * pitch..(rect.y1 as usize * pitch).min(fb.len());
    let temp = temp_fb[rows.clone()]
        .par_chunks(pitch)
        .zip(temp_zb[rows.clone()].par_chunks(pitch));
    fb[rows.clone()]
        .par_chunks_mut(pitch)
        .zip(zb[rows].par_chunks_mut(pitch))
        .zip(temp)
        .with_min_len(COMPOSE_MIN_PIXELS.div_ceil(cols.len()))
        .for_each(|((fb, zb), (temp_fb, temp_zb))| {
            compose_pixels(
                &mut fb[cols.clone()],
                &mut zb[cols.clone()],
                &temp_fb[cols.clone()],
                &temp_zb[cols.clone()],
            );
        });
}

/// Fewest pixels worth handing to another thread in [`compose_rect`].
const COMPOSE_MIN_PIXELS: usize = 16 * 1024;

/// Take each `temp` pixel that is strictly closer. Written with bit masks
/// so that it vectorises on plain SSE2, where a conditional store or a
/// float select does not.
fn compose_pixels(fb: &mut [u32], zb: &mut [f32], temp_fb: &[u32], temp_zb: &[f32]) {
    for (((px, z), &temp_px), &temp_z) in fb.iter_mut().zip(zb).zip(temp_fb).zip(temp_zb) {
        let closer = bit_mask(temp_z < *z);
        *px = select(closer, temp_px, *px);
        *z = f32::from_bits(select(closer, temp_z.to_bits(), z.to_bits()));
    }
}

/// All ones for `true`, zero for `false`.
fn bit_mask(condition: bool) -> u32 {
    u32::from(condition).wrapping_neg()
}

/// `a` where the mask bits are set, `b` elsewhere.
fn select(mask: u32, a: u32, b: u32) -> u32 {
    (a & mask) | (b & !mask)
}
