//! Per-pixel 3D-DDA + brickmap CPU renderer (Substage DDA).
//!
//! This is the clean-room replacement for the voxlap-derived
//! column-coherent opticast pipeline (`opticast` + `grouscan` +
//! `scan_loops`). Every pixel casts one independent ray, so none of
//! the column/row-coherence stitching artifacts of the 2.5D voxlap
//! renderer can occur (silhouette notch, floor hairlines, axis-aligned
//! mip beams, cross-chunk virtual-column complexity). See
//! `PORTING-DDA.md` for the full stage plan.
//!
//! Each pixel casts one ray over the grid's full voxel
//! box ([`GridView::voxel_bounds`], spanning every chunk in XY **and**
//! Z) via a 3D-DDA (Amanatides–Woo). A uniform render mip (chosen per
//! grid by LOD distance, clamped by [`effective_mip`] to a level every
//! chunk has built) coarsens the cell size to `2^mip` mip-0 voxels and
//! samples mip-`mip` data — the ray stays in mip-0 units so depth and
//! fog are exact. A [`BrickCache`] keeps one occupancy map per populated
//! chunk and mip, rebuilt only when the chunk changes; a `Cursor`
//! resolves each cell to its chunk and brick-gates the
//! [`GridView::surface_color_mip`] slab walk, caching the current chunk
//! so air costs an O(1) bit test. [`render_dda_parallel`] splits the
//! frame into disjoint rayon bands — bit-identical to sequential since
//! pixels are independent. Hits are shaded by baked brightness
//! (`shade`) + [`DdaEnv::side_shades`] face tint, fogged toward
//! [`DdaEnv::fog_color`] (`apply_fog`); misses sample the
//! [`DdaEnv::sky`] panorama (`sample_sky`) or keep the solid pre-fill.
//!
//! Buffer conventions match the rest of the engine:
//! colour is packed `0x80RRGGBB`; depth is perpendicular distance from
//! the camera with **smaller = closer** (so the scene compositor's
//! min-z merge works directly on the z-buffer this writes).

use glam::Vec3;
use rayon::prelude::*;

use crate::Camera;
use crate::camera_math::CameraState;
use crate::grid_view::GridView;
use crate::grid_walk::PARALLEL;
use crate::opticast::OpticastSettings;

mod bricks;
mod cutout;
mod env;
mod fow;
mod sampler;
mod shade;
mod shadow;
mod sky;
mod terrain;
#[cfg(test)]
mod tests;

pub use bricks::{BrickCache, BrickMap, effective_mip};
pub use cutout::CpuCutout;
pub use env::{CpuLights, CpuPointLight, DdaEnv};
pub use fow::{FowStyler, FowVerdict, fow_style};
pub(crate) use shade::{emissive_shade, shade, shade_dynamic};
pub use shadow::{CompositeOccluder, WorldOccluder, WorldShadowCtx};
pub(crate) use shadow::{ShadowTester, WorldShadow};
pub use sky::render_sky_fill;

use bricks::local_cache;
use sampler::Sampler;
use terrain::TerrainPass;

/// Per-pixel output target for the DDA renderer.
///
/// Abstracts "where does a ray hit go" so the traversal core stays
/// free of framebuffer mechanics. The production impl is
/// [`RasterSink`] (raw fb/zb pointers); tests use a recording sink.
/// Only *hits* are reported — misses (sky) leave the destination
/// untouched, matching the caller-pre-fills-sky convention.
pub trait PixelSink {
    /// Record a ray hit at framebuffer index `idx` (`py * pitch + px`)
    /// with packed ARGB `color` and perpendicular `dist` (smaller =
    /// closer).
    fn put(&mut self, idx: usize, color: u32, dist: f32);
}

/// [`PixelSink`] over a borrowed `(framebuffer, zbuffer)` pair.
///
/// Pixels outside the buffers are ignored.
pub struct RasterSink<'a> {
    framebuffer: &'a mut [u32],
    zbuffer: &'a mut [f32],
}

impl<'a> RasterSink<'a> {
    /// Build a sink from exclusive framebuffer + zbuffer borrows.
    /// Both slices must have the same length (the pixel count).
    #[must_use]
    pub fn new(framebuffer: &'a mut [u32], zbuffer: &'a mut [f32]) -> Self {
        debug_assert_eq!(framebuffer.len(), zbuffer.len());
        Self {
            framebuffer,
            zbuffer,
        }
    }
}

impl PixelSink for RasterSink<'_> {
    fn put(&mut self, idx: usize, color: u32, dist: f32) {
        if let (Some(c), Some(z)) = (self.framebuffer.get_mut(idx), self.zbuffer.get_mut(idx)) {
            *c = color;
            *z = dist;
        }
    }
}

/// A resolved ray hit: surface colour + perpendicular distance.
#[derive(Debug, Clone, Copy)]
struct Hit {
    color: u32,
    dist: f32,
}

/// World-space ray for screen pixel `(px, py)` under opticast's
/// pinhole: origin is the camera position, direction is
/// `(px - hx)·right + (py - hy)·down + hz·forward`.
///
/// This is the exact ray `camera_math::derive` bakes into its corner
/// vectors (`corn[0]` is `pixel (0, 0)`'s direction). The direction is
/// **not** normalised: the renderer gets perpendicular depth from the ray
/// parameter and `dir · forward`. Callers that need a unit ray normalise it
/// themselves.
#[must_use]
pub fn pixel_ray(
    cs: &CameraState,
    settings: &OpticastSettings,
    px: u32,
    py: u32,
) -> ([f32; 3], [f32; 3]) {
    // u32 → f32 is exact for any realistic screen coordinate.
    let sx = px as f32 - settings.hx;
    let sy = py as f32 - settings.hy;
    let [right, down, forward] = [cs.right, cs.down, cs.forward].map(Vec3::from);
    let dir = sx * right + sy * down + settings.hz * forward;
    (cs.pos, dir.to_array())
}

/// Ray ↔ axis-aligned box `[lo, hi)` slab test. Returns the
/// `(t_enter, t_exit)` parameter interval along `dir` (already clamped
/// so `t_enter >= 0`, i.e. a camera inside the box starts at `t = 0`),
/// or `None` if the ray misses the box. `dir` need not be normalised —
/// `t` is in units of `|dir|`.
pub(crate) fn intersect_aabb(
    o: [f32; 3],
    dir: [f32; 3],
    lo: [f32; 3],
    hi: [f32; 3],
) -> Option<(f32, f32)> {
    let mut t0 = 0.0f32;
    let mut t1 = f32::INFINITY;
    for a in 0..3 {
        if dir[a].abs() < PARALLEL {
            // Ray parallel to this slab — must already be inside it.
            if o[a] < lo[a] || o[a] >= hi[a] {
                return None;
            }
        } else {
            let inv = 1.0 / dir[a];
            let ta = (lo[a] - o[a]) * inv;
            let tb = (hi[a] - o[a]) * inv;
            let (near, far) = if ta > tb { (tb, ta) } else { (ta, tb) };
            t0 = t0.max(near);
            t1 = t1.min(far);
            if t0 > t1 {
                return None;
            }
        }
    }
    Some((t0, t1))
}

/// Render one grid into `sink` with per-pixel 3D-DDA.
///
/// `camera` is the grid-local pose, `settings`
/// ([`OpticastSettings`]) carries the projection + viewport (including
/// the `y_start..y_end` strip bound), and `grid` is the per-frame
/// [`GridView`] borrow. `pitch_pixels` is the framebuffer
/// row stride in pixels (matches `ScalarRasterizer::new`'s argument).
///
/// On a miss, a textured sky ([`DdaEnv::sky`]) is sampled per ray
/// direction and written at `+inf` depth; with no textured sky the miss
/// writes nothing, so the caller's solid sky pre-fill shows (the
/// `render_scene_composed` path pre-fills it).
pub fn render_dda(
    camera: &Camera,
    settings: &OpticastSettings,
    grid: GridView<'_>,
    pitch_pixels: usize,
    env: &DdaEnv<'_>,
    mip: u32,
    sink: &mut impl PixelSink,
) {
    // The sequential path builds a throwaway cache. The parallel path
    // reuses the caller's brick maps across frames.
    let (cache, mip) = local_cache(&grid, mip);
    let sampler = Sampler::new(&grid, &cache, mip, env.z_clip);
    let pass = TerrainPass::new(camera, settings, env, sampler);
    let mut worker = pass.worker();

    for py in settings.y_start..settings.y_end {
        let row = py as usize * pitch_pixels;
        for px in settings.x_start..settings.x_end {
            if let Some(hit) = worker.pixel(px, py) {
                sink.put(row + px as usize, hit.color, hit.dist);
            }
        }
    }
}

/// Row-parallel [`render_dda`] writing straight into `(fb, zb)`.
///
/// DDA pixels are independent, so the framebuffer splits into disjoint
/// rows rendered concurrently (rayon) — **bit-identical** to the
/// sequential render regardless of thread count, unlike voxlap's
/// per-strip discretisation.
///
/// `cache` must already hold current brick maps for every chunk at
/// `mip` (populate via [`BrickCache::ensure`]); `mip` is the effective
/// render mip ([`effective_mip`]). `(fb, zb)` use the standard
/// conventions (`0x80RRGGBB`; z = perp distance, smaller = closer); a
/// miss writes nothing unless [`DdaEnv::sky`] is set. `pitch_pixels` is
/// the row stride.
///
/// # Panics
/// If the pixels `settings` asks for don't fit in `fb`, `zb` and
/// `pitch_pixels`.
pub fn render_dda_parallel(
    camera: &Camera,
    settings: &OpticastSettings,
    grid: GridView<'_>,
    fb: &mut [u32],
    zb: &mut [f32],
    pitch_pixels: usize,
    env: &DdaEnv<'_>,
    cache: &BrickCache,
    mip: u32,
) {
    debug_assert_eq!(fb.len(), zb.len());
    let (y0, y1) = (settings.y_start, settings.y_end);
    if y1 <= y0 {
        return;
    }
    let sampler = Sampler::new(&grid, cache, mip, env.z_clip);
    let pass = TerrainPass::new(camera, settings, env, sampler);
    let rows = y0 as usize * pitch_pixels..y1 as usize * pitch_pixels;
    // The last row may stop at its last pixel instead of the full pitch.
    let rows = rows.start..rows.end.min(fb.len());

    // One row per task: rows of sky finish instantly while the horizon takes
    // long, so bigger tasks leave threads idle at the end of the frame.
    fb[rows.clone()]
        .par_chunks_mut(pitch_pixels)
        .zip(zb[rows].par_chunks_mut(pitch_pixels))
        .zip(y0..y1)
        .for_each_init(
            || pass.worker(),
            |worker, ((fb, zb), py)| {
                for px in settings.x_start..settings.x_end {
                    if let Some(hit) = worker.pixel(px, py) {
                        fb[px as usize] = hit.color;
                        zb[px as usize] = hit.dist;
                    }
                }
            },
        );
}
