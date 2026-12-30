//! Clean-room KV6 sprite raycaster for the DDA backend (Substage
//! DDA.8).
//!
//! Renders KV6 sprites by **per-pixel ray casting**: for every screen
//! pixel the sprite covers, transform the camera ray into the sprite's
//! local voxel space, 3D-DDA through the KV6, and depth-composite the
//! first solid voxel against the shared z-buffer. Clean-room (no voxlap
//! code), the sprite counterpart to the terrain renderer in
//! [`crate::dda`].
//!
//! **Depth parity.** Transforming the ray by the inverse sprite basis
//! leaves the ray parameter unchanged in world units — a hit at local
//! parameter `t` is at world point `cam.pos + dir·t` — so the
//! perpendicular depth is `t · (dir·forward)`, exactly the convention
//! [`crate::dda`] writes for terrain. Sprites therefore occlude and are
//! occluded by DDA terrain correctly.
//!
//! Shading reads the KV6 voxel's baked brightness byte (high byte of
//! the packed colour) via `crate::dda::shade` — the clean-room
//! brightness model, not voxlap's `dir`-LUT reflection shading.

use glam::{Mat3, Vec3};
use rayon::prelude::*;
use roxlap_formats::sprite::{SPRITE_FLAG_INVISIBLE, SPRITE_FLAG_NO_Z, Sprite};

use crate::camera_math::CameraState;
use crate::opticast::OpticastSettings;

mod batch;
mod dense;
mod flipbook;
mod occluder;
#[cfg(target_arch = "x86_64")]
mod packet_avx2;
#[cfg(not(target_arch = "x86_64"))]
mod packet_none;
mod raster;
mod ray;
mod shade;
#[cfg(test)]
mod tests;

pub use batch::draw_sprite_batch;
pub use dense::SpriteDense;
pub use flipbook::ClipFlipbook;
pub use occluder::SpriteOccluder;
#[cfg(target_arch = "x86_64")]
use packet_avx2 as packet;
#[cfg(not(target_arch = "x86_64"))]
use packet_none as packet;
use raster::{SpriteDraw, Surface, project_screen_rect};
use shade::{SpriteFaces, VoxelShader};
pub use shade::{SpriteLightMode, SpriteShade};

/// Draw one KV6 [`Sprite`] into `(fb, zb)` by per-pixel ray casting,
/// depth-compositing against whatever the terrain pass already wrote.
/// Returns the number of pixels written.
///
/// `cam` / `settings` are the **same** per-frame projection the DDA
/// terrain pass used (build via [`crate::camera_math::derive`]), so
/// sprite and terrain share one pinhole and z convention. `pitch_pixels`
/// is the framebuffer row stride. Honours `SPRITE_FLAG_INVISIBLE`
/// (skip) and `SPRITE_FLAG_NO_Z` (write without the depth test).
#[must_use]
pub fn draw_sprite_dda(
    fb: &mut [u32],
    zb: &mut [f32],
    pitch_pixels: usize,
    width: u32,
    height: u32,
    cam: &CameraState,
    settings: &OpticastSettings,
    sprite: &Sprite,
) -> u32 {
    draw_sprite_dda_shaded(
        fb,
        zb,
        pitch_pixels,
        width,
        height,
        cam,
        settings,
        sprite,
        None,
    )
}

/// Draw one KV6 [`Sprite`], optionally with a translucent material (TV
/// stage) — the [`draw_sprite_dense_shaded`] counterpart of
/// [`draw_sprite_dda`]. `shade_ctx == None` (or an opaque effective
/// material) renders the sprite opaque, byte-for-byte unchanged.
#[must_use]
pub fn draw_sprite_dda_shaded(
    fb: &mut [u32],
    zb: &mut [f32],
    pitch_pixels: usize,
    width: u32,
    height: u32,
    cam: &CameraState,
    settings: &OpticastSettings,
    sprite: &Sprite,
    shade_ctx: Option<SpriteShade>,
) -> u32 {
    if sprite.flags & SPRITE_FLAG_INVISIBLE != 0 {
        return 0;
    }
    // Decodes the KV6 to a dense grid each call (the per-frame cost an
    // animated clip avoids via [`ClipFlipbook`]'s cached grids). A non-empty
    // `material_map` classifies voxels into per-voxel materials (TV.3 mixed
    // models); an empty one is the plain uniform-material decode.
    let dense = if sprite.material_map.is_empty() {
        SpriteDense::from_kv6(&sprite.kv6)
    } else {
        SpriteDense::from_kv6_with_materials(&sprite.kv6, &sprite.material_map)
    };
    draw_sprite_dense_shaded(
        fb,
        zb,
        pitch_pixels,
        width,
        height,
        cam,
        settings,
        &dense,
        sprite.p,
        sprite.s,
        sprite.h,
        sprite.f,
        sprite.flags,
        shade_ctx,
    )
}

/// Draw a pre-decoded [`SpriteDense`] at a world pose — the generalised
/// core of [`draw_sprite_dda`], shared by the KV6 path and animated
/// [`ClipFlipbook`] frames. `pos` is the world pivot; `s`/`h`/`f` are the
/// model→world basis columns (local +x/+y/+z); `flags` honours
/// [`SPRITE_FLAG_INVISIBLE`] / [`SPRITE_FLAG_NO_Z`]. Returns pixels written.
///
/// Fully opaque (the existing first-hit path). For translucent sprites use
/// [`draw_sprite_dense_shaded`].
#[must_use]
pub fn draw_sprite_dense(
    fb: &mut [u32],
    zb: &mut [f32],
    pitch_pixels: usize,
    width: u32,
    height: u32,
    cam: &CameraState,
    settings: &OpticastSettings,
    dense: &SpriteDense,
    pos: [f32; 3],
    s: [f32; 3],
    h: [f32; 3],
    f: [f32; 3],
    flags: u32,
) -> u32 {
    draw_sprite_dense_shaded(
        fb,
        zb,
        pitch_pixels,
        width,
        height,
        cam,
        settings,
        dense,
        pos,
        s,
        h,
        f,
        flags,
        None,
    )
}

/// Draw a pre-decoded [`SpriteDense`] at a world pose, optionally with a
/// translucent material (TV stage). `shade_ctx`:
/// - `None`, or a `Some` whose effective material is opaque ⇒ the existing
///   first-hit, depth-tested opaque path, **byte-for-byte unchanged**.
/// - `Some` with a translucent uniform material (or a non-empty per-voxel
///   `mat` array) ⇒ front-to-back accumulate-and-continue: each ray marches
///   through the sprite compositing `AlphaBlend`/`Additive` layers over what
///   lies behind (terrain/sky already in the framebuffer, or an opaque voxel
///   of the model). Opaque voxels write the model surface depth; purely
///   translucent pixels composite over the framebuffer without touching the
///   z-buffer (they do not occlude).
///
/// This call resolves immediately. Use [`draw_sprite_batch`] when translucent
/// sprites may overlap other sprites.
#[must_use]
pub fn draw_sprite_dense_shaded(
    fb: &mut [u32],
    zb: &mut [f32],
    pitch_pixels: usize,
    width: u32,
    height: u32,
    cam: &CameraState,
    settings: &OpticastSettings,
    dense: &SpriteDense,
    pos: [f32; 3],
    s: [f32; 3],
    h: [f32; 3],
    f: [f32; 3],
    flags: u32,
    shade_ctx: Option<SpriteShade>,
) -> u32 {
    let Some(projected) = project(
        cam,
        settings,
        width,
        height,
        dense,
        pos,
        s,
        h,
        f,
        flags,
        shade_ctx.as_ref(),
    ) else {
        return 0;
    };
    let packets = projected.packets();
    let Projected {
        draw,
        xs,
        ys,
        cache,
    } = projected;
    debug_assert_eq!(fb.len(), zb.len());
    let draw_row = |faces: &mut SpriteFaces, (py, (fb, zb)): (usize, (&mut [u32], &mut [f32]))| {
        draw.draw_row(faces, packets.as_ref(), xs.clone(), py as u32, fb, zb, None)
    };
    let rows = ys.len();
    let cols = xs.len();
    let new_cache = || SpriteFaces::new(cache);

    // PF.8 — the sprite pass was entirely single-threaded after the
    // rayon-parallel terrain; large footprints (a close-up character,
    // a big translucent volume) now use the same worker pool. Small
    // rects stay serial — per-sprite rayon overhead would dominate.
    const SPRITE_PAR_MIN_PIXELS: usize = 32 * 32;
    if rows >= 2 && rows * cols >= SPRITE_PAR_MIN_PIXELS {
        fb.par_chunks_mut(pitch_pixels)
            .zip(zb.par_chunks_mut(pitch_pixels))
            .enumerate()
            .skip(ys.start as usize)
            .take(rows)
            .map_init(new_cache, draw_row)
            .sum()
    } else {
        let mut faces = new_cache();
        fb.chunks_mut(pitch_pixels)
            .zip(zb.chunks_mut(pitch_pixels))
            .enumerate()
            .skip(ys.start as usize)
            .take(rows)
            .map(|row| draw_row(&mut faces, row))
            .sum()
    }
}

struct Projected<'a> {
    draw: SpriteDraw<'a>,
    xs: std::ops::Range<u32>,
    ys: std::ops::Range<u32>,
    cache: bool,
}

impl<'a> Projected<'a> {
    fn packets(&self) -> Option<packet::Packets<'a>> {
        let d = &self.draw;
        packet::Packets::new(
            d.shader.dense,
            d.cam,
            d.settings,
            d.shader.minv,
            d.origin.into(),
        )
    }
}

fn project<'a>(
    cam: &'a CameraState,
    settings: &'a OpticastSettings,
    width: u32,
    height: u32,
    dense: &'a SpriteDense,
    pos: [f32; 3],
    s: [f32; 3],
    h: [f32; 3],
    f: [f32; 3],
    flags: u32,
    shade_ctx: Option<&'a SpriteShade<'a>>,
) -> Option<Projected<'a>> {
    if flags & SPRITE_FLAG_INVISIBLE != 0 || dense.occ.is_empty() {
        return None;
    }
    // Clip render scale: `basis · ((v − pivot) · vws)` ≡
    // `(basis · vws) · (v − pivot)`, so scaling the basis once here
    // reproduces the GPU shader's per-voxel `* voxel_world_size`
    // without touching any transform below. Exact no-op at 1.0.
    let sc = dense.voxel_world_size;
    let basis = Mat3::from_cols_array_2d(&[s, h, f]) * sc;
    let minv = ray::invert_basis(basis)?;
    let pos = Vec3::from(pos);

    // Screen bounding box from the 8 corners of the local voxel box.
    let (xs, ys) = project_screen_rect(dense, pos, basis, cam, settings, width, height)?;

    let origin = minv * (Vec3::from(cam.pos) - pos) + Vec3::from(dense.pivot);
    let draw = SpriteDraw {
        cam,
        settings,
        origin: origin.to_array(),
        shader: VoxelShader {
            dense,
            basis,
            minv,
            pos,
            light_mode: SpriteLightMode::from_flags(flags),
            ctx: shade_ctx,
        },
        surface: Surface::new(dense, shade_ctx),
        no_z: flags & SPRITE_FLAG_NO_Z != 0,
        world_volume: flags & roxlap_formats::sprite::SPRITE_FLAG_VOLUME_WORLD != 0,
    };
    let rows = ys.len();
    let cols = xs.len();
    // Lit colours only repeat when a voxel covers a few pixels: compare the
    // screen rect with the sprite's largest side.
    let [dx, dy, dz] = dense.dims.map(|d| d as usize);
    let largest_side = (dx * dy).max(dy * dz).max(dx * dz);
    let lit = shade_ctx.is_some_and(|s| s.lights.enabled);
    Some(Projected {
        draw,
        xs,
        ys,
        cache: lit && rows * cols >= 4 * largest_side,
    })
}
