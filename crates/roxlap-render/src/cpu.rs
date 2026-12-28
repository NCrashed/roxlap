//! CPU backend — the `roxlap-core` per-pixel DDA renderer presented
//! via `softbuffer` (native) / a WebGL2 blit (wasm).
//!
//! Owns the software surface, the framebuffer + z-buffer, and the
//! multi-grid compositor ([`render_scene_composed`]), plus the CPU
//! sides of sprites, clips, billboards, materials, dynamic lighting
//! and the post pipeline.

mod frame;
mod overlay;
pub(crate) mod raster;

#[cfg(not(target_arch = "wasm32"))]
use std::num::NonZeroU32;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

use glam::DVec3;
use roxlap_core::Camera;
use roxlap_core::dda_sprite::{ClipFlipbook, SpriteDense};
use roxlap_core::kfa_draw::solve_kfa_limbs;
use roxlap_formats::kv6::Kv6;

use roxlap_formats::sprite::Sprite;
use roxlap_formats::voxel_clip::{DecodedClip, VoxelFrame};
use roxlap_scene::render::SceneRenderScratch;

#[cfg(not(target_arch = "wasm32"))]
use crate::{DynDisplay, DynWindow, HasDisplayHandle, HasWindowHandle};
use crate::{DynSpriteTransform, KfaSprite, RenderOptions, Rgb, SpriteSet};

/// An empty (zero-voxel) KV6 — the placeholder a removed CPU model
/// template holds so its slot stays put while its geometry is freed.
pub(crate) fn empty_kv6() -> Kv6 {
    Kv6 {
        xsiz: 0,
        ysiz: 0,
        zsiz: 0,
        xpiv: 0.0,
        ypiv: 0.0,
        zpiv: 0.0,
        voxels: Vec::new(),
        xlen: Vec::new(),
        ylen: Vec::new(),
        palette: None,
    }
}

/// Alpha-blend `rgb` (`0x__RRGGBB`) over `dst` (`0x00RRGGBB`) by `alpha`
/// (`0..=255`). Returns `0x00RRGGBB`, matching the framebuffer packing.
fn blend_rgb(dst: u32, rgb: u32, alpha: u32) -> u32 {
    if alpha >= 255 {
        return rgb & 0x00ff_ffff;
    }
    let ia = 255 - alpha;
    let r = (((rgb >> 16) & 0xff) * alpha + ((dst >> 16) & 0xff) * ia) / 255;
    let g = (((rgb >> 8) & 0xff) * alpha + ((dst >> 8) & 0xff) * ia) / 255;
    let b = ((rgb & 0xff) * alpha + (dst & 0xff) * ia) / 255;
    (r << 16) | (g << 8) | b
}

/// A retained RGBA8 image-sprite texture (straight alpha, row-major).
/// Sampled nearest-neighbour by [`CpuBackend::draw_images`].
struct CpuImage {
    rgba: Vec<u8>,
    width: u32,
    height: u32,
}

impl CpuImage {
    /// Nearest-neighbour fetch at normalised `(u, v)` (clamped to the
    /// edge) → `(r, g, b, a)` bytes.
    fn sample(&self, u: f32, v: f32) -> (u32, u32, u32, u32) {
        let w = self.width.max(1);
        let h = self.height.max(1);
        // `as i32` truncates toward zero; clamp keeps us in-bounds for
        // UVs that drift just outside [0, 1] at a quad edge.
        let tx = ((u * w as f32) as i32).clamp(0, w as i32 - 1) as u32;
        let ty = ((v * h as f32) as i32).clamp(0, h as i32 - 1) as u32;
        let idx = ((ty * w + tx) * 4) as usize;
        (
            u32::from(self.rgba[idx]),
            u32::from(self.rgba[idx + 1]),
            u32::from(self.rgba[idx + 2]),
            u32::from(self.rgba[idx + 3]),
        )
    }
}

/// Shows finished frames. A window surface on native, a WebGL2 canvas in
/// the browser, and plain memory in the tests.
pub(crate) trait Present {
    /// Allocate for a new size ahead of the next frame, where needed.
    fn resize(&mut self, _width: u32, _height: u32) {}
    /// Show `width * height` pixels packed as `0x00RRGGBB`.
    fn present(&mut self, pixels: &[u32], width: u32, height: u32);
}

#[cfg(not(target_arch = "wasm32"))]
type Presenter = Box<dyn Present + Send>;
#[cfg(target_arch = "wasm32")]
type Presenter = Box<dyn Present>;

#[cfg(not(target_arch = "wasm32"))]
impl Present for softbuffer::Surface<Arc<DynDisplay>, Arc<DynWindow>> {
    fn present(&mut self, pixels: &[u32], width: u32, height: u32) {
        let (Some(w), Some(h)) = (NonZeroU32::new(width), NonZeroU32::new(height)) else {
            return;
        };
        softbuffer::Surface::resize(self, w, h).expect("softbuffer: resize");
        let mut buffer = self.buffer_mut().expect("softbuffer: buffer_mut");
        buffer[..pixels.len()].copy_from_slice(pixels);
        buffer.present().expect("softbuffer: present");
    }
}

#[cfg(target_arch = "wasm32")]
impl Present for crate::cpu_blit::WebGlBlit {
    fn resize(&mut self, width: u32, height: u32) {
        crate::cpu_blit::WebGlBlit::resize(self, width, height);
    }

    fn present(&mut self, pixels: &[u32], width: u32, height: u32) {
        crate::cpu_blit::WebGlBlit::resize(self, width, height);
        crate::cpu_blit::WebGlBlit::present(self, pixels);
    }
}

/// World-space view-ray direction (un-normalised) for window pixel
/// `(x, y)` under the CPU opticast projection (voxlap `setcamera`):
/// `(x − hx)·right + (y − hy)·down + hz·forward` — `camera_math`'s
/// `corn[0]` plus the per-pixel `right`/`down` steps. Standalone so
/// it's unit-testable without a window.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub(crate) fn setcamera_pixel_ray(
    right: [f64; 3],
    down: [f64; 3],
    forward: [f64; 3],
    x: f64,
    y: f64,
    hx: f32,
    hy: f32,
    hz: f32,
) -> [f64; 3] {
    let (a, b, c) = (x - f64::from(hx), y - f64::from(hy), f64::from(hz));
    (a * DVec3::from_array(right) + b * DVec3::from_array(down) + c * DVec3::from_array(forward))
        .to_array()
}

/// RP.1 — box-average one `s × s` march block into a single logical pixel.
/// `fb` is the march framebuffer (`0x00RRGGBB`, row stride `march_w`); the
/// block's top-left is `(lx·s, ly·s)`. Per-channel round-to-nearest via integer
/// `(sum + n/2) / n` (matches round-half-away-from-zero). `s == 1` is the
/// identity (returns the source pixel unchanged).
fn downfilter_pixel(fb: &[u32], march_w: usize, lx: usize, ly: usize, s: usize) -> u32 {
    let (mut ar, mut ag, mut ab) = (0u32, 0u32, 0u32);
    for j in 0..s {
        let row = (ly * s + j) * march_w;
        for i in 0..s {
            let px = fb[row + lx * s + i];
            ar += (px >> 16) & 0xff;
            ag += (px >> 8) & 0xff;
            ab += px & 0xff;
        }
    }
    let n = (s * s) as u32;
    let half = n / 2;
    (((ar + half) / n) << 16) | (((ag + half) / n) << 8) | ((ab + half) / n)
}

/// RP.2 — dither threshold in `[0, 1)` for the logical pixel `(x, y)`.
/// [`DitherMode::None`] returns `0.5` so `floor(scaled + 0.5)` is a plain
/// round-to-nearest. Bayer is the classic `4×4` ordered matrix; `BlueNoise`
/// is interleaved-gradient noise (texture-free, non-repeating).
fn dither_offset(mode: crate::DitherMode, x: usize, y: usize) -> f32 {
    match mode {
        crate::DitherMode::None => 0.5,
        crate::DitherMode::Bayer4x4 => {
            const B: [u8; 16] = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
            (f32::from(B[(y % 4) * 4 + (x % 4)]) + 0.5) / 16.0
        }
        crate::DitherMode::BlueNoise => {
            // Jimenez interleaved-gradient noise.
            #[allow(clippy::cast_precision_loss)]
            let f = (x as f32) * 0.067_110_56 + (y as f32) * 0.005_837_15;
            (52.982_918 * f.fract()).fract()
        }
    }
}

/// RP.2 — quantize one `0..=255` channel to `levels` evenly-spaced steps with
/// the given dither `offset` (`[0, 1)`). `levels <= 1` leaves it untouched.
fn quantize_channel(c: u32, levels: u8, offset: f32) -> u32 {
    if levels <= 1 {
        return c;
    }
    let m = f32::from(levels - 1);
    #[allow(clippy::cast_precision_loss)]
    let scaled = (c as f32 / 255.0) * m;
    let q = (scaled + offset).floor().clamp(0.0, m);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let out = (q / m * 255.0).round() as u32;
    out
}

/// WT.2 — one channel of the tint blend, INTEGER on purpose:
/// `(c·(255−s₈) + t·s₈ + 127) / 255`. The GPU resolve runs this same
/// integer expression (`scene_resolve.wgsl`), so tinted frames are
/// bit-exact across backends regardless of driver float contraction —
/// an f32 lerp + round pair provably drifts ±1 from WGSL `mix` +
/// `pack4x8unorm` on ~2.5% of byte pairs. NB the workspace has two
/// OTHER rgb lerps with different rounding (`particles::lerp_tint`
/// truncates, cavegen's rounds via f32) — do not substitute either.
fn tint_channel(c: u32, t: u32, s8: u32) -> u32 {
    (c * (255 - s8) + t * s8 + 127) / 255
}

/// WT.2 — [`tint_channel`] over a packed `0x00RRGGBB` pixel. The
/// resolve loop uses per-channel LUTs built from the same function;
/// this scalar form is the reference (and the test surface).
#[cfg(test)]
fn tint_pixel(rgb: u32, tint: u32, s8: u32) -> u32 {
    let mut out = 0u32;
    for shift in [16, 8, 0] {
        out |= tint_channel((rgb >> shift) & 0xff, (tint >> shift) & 0xff, s8) << shift;
    }
    out
}

/// RP.2 — posterize one `0x00RRGGBB` logical pixel: per-channel quantization
/// with a per-pixel dither threshold (so banding becomes a stable pattern).
fn posterize_pixel(rgb: u32, x: usize, y: usize, cfg: crate::PosterizeConfig) -> u32 {
    let off = dither_offset(cfg.dither, x, y);
    let r = quantize_channel((rgb >> 16) & 0xff, cfg.levels_r, off);
    let g = quantize_channel((rgb >> 8) & 0xff, cfg.levels_g, off);
    let b = quantize_channel(rgb & 0xff, cfg.levels_b, off);
    (r << 16) | (g << 8) | b
}

/// RP.1 — which owned buffer a present/upscale step reads from. `Frame` is the
/// march-or-logical scene framebuffer, `Resolve` the box-downfiltered logical
/// buffer (`ssaa > 1`), `Output` the native-size composited buffer.
#[derive(Clone, Copy, PartialEq)]
enum CpuSrc {
    Frame,
    Resolve,
    Output,
}

/// PF.8 — one cached dense decode plus the shape key of the kv6 it was
/// decoded from. The key (`dims + voxel count`) backstops the explicit
/// invalidations: a lingering instance whose kv6 no longer matches the
/// template (e.g. spawned before a `remove_model` tombstone) misses the
/// cache and falls back to its own inline decode instead of drawing the
/// wrong volume.
struct DenseCacheEntry {
    key: (u32, u32, u32, usize),
    dense: std::sync::Arc<SpriteDense>,
}

/// Shape key of a kv6 for [`DenseCacheEntry`] staleness checks.
fn kv6_key(k: &Kv6) -> (u32, u32, u32, usize) {
    (k.xsiz, k.ysiz, k.zsiz, k.voxels.len())
}

/// Decode a sprite's kv6 (with its material map when present) — the
/// single decode the PF.8 caches hold.
fn decode_dense(s: &Sprite) -> SpriteDense {
    if s.material_map.is_empty() {
        SpriteDense::from_kv6(&s.kv6)
    } else {
        SpriteDense::from_kv6_with_materials(&s.kv6, &s.material_map)
    }
}

/// Fetch the cached dense for model/limb slot `m` when its key matches
/// `sprite`'s kv6, else decode inline (the pre-PF.8 per-draw behaviour).
fn dense_or_decode(
    cache: &[Option<DenseCacheEntry>],
    m: usize,
    sprite: &Sprite,
) -> std::sync::Arc<SpriteDense> {
    if let Some(Some(e)) = cache.get(m)
        && e.key == kv6_key(&sprite.kv6)
    {
        return e.dense.clone();
    }
    std::sync::Arc::new(decode_dense(sprite))
}

pub(crate) struct CpuBackend {
    /// Framebuffer presenter — native `softbuffer` window surface, or
    /// the wasm WebGL2 canvas blitter (see [`Presenter`]). On native,
    /// `softbuffer::Context` is dropped after surface creation; the
    /// surface keeps its own clone of the type-erased `Arc<dyn …>`
    /// display/window handles so the backend stays generic-free over
    /// the host's windowing library.
    present_target: Presenter,
    /// Current **window** (native) size in physical pixels. Seeded at
    /// construction, updated by [`Self::resize`] — replaces the old
    /// per-frame `window.inner_size()` poll so the backend never
    /// touches a concrete window type. The scene marches at
    /// [`Self::logical_dims`] (≤ this under a fixed [`RenderResolution`])
    /// and is nearest-upscaled to this size at present (RP.0).
    current_dims: (u32, u32),
    /// RP.0 — logical render resolution policy. `Native` ⇒ logical == window
    /// (byte-identical to pre-RP). A `Fixed`/`Scale` value decouples the
    /// marched pixel count from the window size.
    render_res: crate::RenderResolution,
    /// RP.1 — supersampling factor. `1` = off (the raycaster marches at the
    /// logical size). `>1` marches at `logical × ssaa` and box-downfilters back
    /// to logical before the upscale — anti-aliasing the retro grid. The
    /// [`Self::framebuffer`] is sized to the march resolution (`logical × ssaa`).
    ssaa: u32,
    /// RP.1 — logical-sized buffer holding the box-downfiltered scene when
    /// `ssaa > 1`. Empty when `ssaa == 1` (the framebuffer is already logical).
    /// Also holds the posterized image (RP.2) when posterize is active.
    resolve: Vec<u32>,
    /// RP.2 — reduced-palette post applied at logical resolution in the resolve
    /// step. `None` = off (when `ssaa == 1` the framebuffer is presented as-is).
    posterize: Option<crate::PosterizeConfig>,
    /// WT.2 — per-frame full-screen tint in the wire form
    /// ([`crate::Tint::quantized`]: packed `0x00RRGGBB` + non-zero
    /// 8-bit strength), captured from [`crate::FrameParams::tint`]
    /// each render; applied in the resolve step BEFORE posterize.
    tint: Option<(u32, u8)>,
    /// RP.0 — native-size scratch buffer the logical scene is nearest-upscaled
    /// into before present, in the non-`Native` path. The egui overlay
    /// rasterises here (at native res) so the HUD stays crisp. Empty in the
    /// `Native` path (which presents the logical buffer directly).
    output: Vec<u32>,
    zbuffer: Vec<f32>,
    /// Framebuffer dimensions of the last `render` — the `zbuffer`
    /// stride for [`Self::pick_depth`].
    last_dims: (u32, u32),
    /// [`Self::ssaa`] of the last `render`. The setting may change before
    /// that frame is presented.
    last_ssaa: u32,
    /// Opticast projection params `(hx, hy, hz)` of the last `render`,
    /// from its [`OpticastSettings`] — the CPU unproject for
    /// [`Self::pixel_ray`].
    last_hxyz: (f32, f32, f32),
    clear_sky: u32,
    /// Pre-built per-instance sprites (one per [`SpriteSet`] instance,
    /// model KV6 cloned once at `set_sprites`), drawn each frame after
    /// the world via `draw_sprite`.
    sprites: Vec<Sprite>,
    /// GPU.12 incremental — source [`SpriteSet::models`] index per entry
    /// in [`sprites`](Self::sprites), so
    /// [`update_sprite_model`](Self::update_sprite_model) can swap one
    /// model's `kv6` into every instance of it without a full rebuild.
    sprite_models: Vec<usize>,
    /// Model templates from the last [`SpriteSet`] (`set.models`), kept so
    /// [`Self::add_dyn_instance_posed`] can clone a model by id. The GPU backend
    /// keeps the analogous `sprite_models_tpl`.
    models: Vec<Sprite>,
    /// Dynamically added instances (see [`Self::add_dyn_instance_posed`]) — a
    /// swap-removable tail sublist drawn after the static sprites, the CPU
    /// analogue of the GPU registry's appended instances.
    dyn_sprites: Vec<Sprite>,
    /// Source model index per entry in [`dyn_sprites`](Self::dyn_sprites),
    /// so [`Self::update_sprite_model`] refreshes dynamic instances too.
    dyn_models: Vec<usize>,
    /// Decoded animated voxel clips, one cached [`ClipFlipbook`] each
    /// (VCL.3). A clip's frames are decoded once at
    /// [`Self::add_voxel_clip`]; per-frame playback is a grid select.
    clip_books: Vec<ClipFlipbook>,
    /// Posed KFA limbs (flattened across all registered KFA sprites),
    /// refreshed by [`Self::update_kfa_poses`] and drawn after the
    /// static sprites each frame via `draw_sprite`.
    kfa_limbs: Vec<Sprite>,
    /// FW.4 review #7 — per `kfa_limbs` entry, its ACTOR's world root
    /// anchor (`KfaSprite.p`). The fog / cutaway cull tests THIS (one
    /// verdict per actor) so a body straddling a cell boundary is not
    /// dismembered. Parallel to [`kfa_limbs`](Self::kfa_limbs).
    kfa_limb_root: Vec<[f32; 3]>,
    /// PF.5 — the shadow-caster demotion count last warned about, so the
    /// over-cap `eprintln` fires once per change instead of every frame.
    shadow_demote_warned: usize,
    /// PF.7 — reusable composed-render scratch (temp fb/zb pair + per-grid
    /// light scratch): kills two full-frame allocations per frame.
    scene_scratch: SceneRenderScratch,
    /// PF.8 — cached dense decodes per model template (parallel to
    /// [`models`](Self::models)): the draw + shadow-occluder paths share
    /// one `Arc<SpriteDense>` per model instead of re-densifying every
    /// instance every frame. Explicitly invalidated on model changes; the
    /// stored kv6 shape key backstops any missed path (a mismatching
    /// instance falls back to an inline decode).
    model_dense: Vec<Option<DenseCacheEntry>>,
    /// PF.8 — cached dense decodes per posed KFA limb (flat, parallel to
    /// [`kfa_limbs`](Self::kfa_limbs)); limb voxels are pose-invariant.
    limb_dense: Vec<Option<DenseCacheEntry>>,
    /// `F`-capture: when set, the next frame copies its composited
    /// buffer into `captured` before presenting.
    capture_next: bool,
    captured: Option<(Vec<u32>, u32, u32)>,
    /// Owned composited frame (`0x00RRGGBB`), sized `width*height` of the
    /// last [`Self::render`]. `render` composites the scene + sprites
    /// here without touching the window; [`Self::present`] blits it into
    /// the softbuffer surface and presents, and [`Self::paint_egui`]
    /// rasterises egui over it first. Decoupling the composite from the
    /// present lets a host slot a UI pass between them.
    framebuffer: Vec<u32>,
    /// Mirror the composited scene horizontally just before display (set via
    /// [`SceneRenderer::set_flip_x`](crate::SceneRenderer::set_flip_x)). The
    /// flip is applied to the scene framebuffer *before* the egui overlay, so
    /// the 3D view un-mirrors while the UI stays upright.
    flip_x: bool,
    /// Retained image-sprite textures, indexed by [`ImageId`]. A dropped
    /// slot is `None` and may be re-used by a later `upload_image`.
    images: Vec<Option<CpuImage>>,
    /// egui atlas cache + software rasteriser (`hud` feature).
    #[cfg(feature = "hud")]
    egui_raster: crate::cpu_egui::EguiRaster,
}

impl CpuBackend {
    /// Shared construction: build the pool / z-buffer / framebuffer
    /// around an already-created `present_target` (native softbuffer
    /// surface or wasm WebGL2 blitter).
    pub(crate) fn assemble(
        present_target: Presenter,
        size: (u32, u32),
        opts: &RenderOptions,
    ) -> Self {
        let (w, h) = (size.0.max(1), size.1.max(1));
        let zbuffer = vec![f32::INFINITY; (w as usize) * (h as usize)];
        let framebuffer = vec![opts.clear_sky.0; (w as usize) * (h as usize)];

        Self {
            present_target,
            current_dims: (w, h),
            render_res: crate::RenderResolution::Native,
            ssaa: 1,
            resolve: Vec::new(),
            posterize: None,
            tint: None,
            output: Vec::new(),
            zbuffer,
            last_dims: (w, h),
            last_ssaa: 1,
            last_hxyz: (0.0, 0.0, 0.0),
            clear_sky: opts.clear_sky.0,
            sprites: Vec::new(),
            sprite_models: Vec::new(),
            models: Vec::new(),
            dyn_sprites: Vec::new(),
            dyn_models: Vec::new(),
            clip_books: Vec::new(),
            kfa_limbs: Vec::new(),
            kfa_limb_root: Vec::new(),
            shadow_demote_warned: 0,
            scene_scratch: SceneRenderScratch::default(),
            model_dense: Vec::new(),
            limb_dense: Vec::new(),
            capture_next: false,
            captured: None,
            framebuffer,
            flip_x: false,
            images: Vec::new(),
            #[cfg(feature = "hud")]
            egui_raster: crate::cpu_egui::EguiRaster::default(),
        }
    }

    /// Toggle the horizontal scene flip (see [`Self::flip_x`]).
    pub(crate) fn set_flip_x(&mut self, flip: bool) {
        self.flip_x = flip;
    }

    /// Reverse each framebuffer row in place — a horizontal mirror of the
    /// composited scene. Called before display, before any egui overlay.
    fn flip_framebuffer(&mut self) {
        let w = self.last_dims.0 as usize;
        if w == 0 {
            return;
        }
        for row in self.framebuffer.chunks_mut(w) {
            row.reverse();
        }
    }
}

impl CpuBackend {
    /// Native: present into a `softbuffer` surface bound to `window`.
    /// QE.2b — fallible: a display/surface the software presenter can't
    /// bind (broken Wayland/X11 connection, unsupported handle kind)
    /// surfaces as [`RenderError::CpuSurface`] instead of a panic.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn try_new<W>(
        window: Arc<W>,
        size: (u32, u32),
        opts: &RenderOptions,
    ) -> Result<Self, crate::RenderError>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        // Erase the concrete window type behind two `Arc<dyn …>`
        // handles. `raw-window-handle` implements `HasDisplayHandle` /
        // `HasWindowHandle` for `Arc<H>` with `H: ?Sized`, and a bare
        // trait object implements its own (object-safe) trait, so both
        // erased Arcs satisfy softbuffer's bounds.
        let display: Arc<DynDisplay> = window.clone();
        let window: Arc<DynWindow> = window;
        let context = softbuffer::Context::new(display)
            .map_err(|e| crate::RenderError::CpuSurface(format!("softbuffer context: {e}")))?;
        let surface = softbuffer::Surface::new(&context, window)
            .map_err(|e| crate::RenderError::CpuSurface(format!("softbuffer surface: {e}")))?;
        Ok(Self::assemble(Box::new(surface), size, opts))
    }

    /// wasm: present into a WebGL2 blitter over `canvas` (no softbuffer
    /// in the browser).
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn new_from_canvas(
        canvas: &web_sys::HtmlCanvasElement,
        size: (u32, u32),
        opts: &RenderOptions,
    ) -> Self {
        let (w, h) = (size.0.max(1), size.1.max(1));
        let blit =
            crate::cpu_blit::WebGlBlit::new(canvas, w, h).expect("roxlap-render: WebGL2 blit init");
        Self::assemble(Box::new(blit), size, opts)
    }
}

impl CpuBackend {
    /// Request that the next rendered frame be captured for readback.
    pub(crate) fn request_capture(&mut self) {
        self.capture_next = true;
    }

    /// Take the most recently captured frame, if any.
    pub(crate) fn take_capture(&mut self) -> Option<(Vec<u32>, u32, u32)> {
        self.captured.take()
    }

    /// World-space view-ray direction (un-normalised) for pixel
    /// `(x, y)` under the CPU opticast projection (voxlap `setcamera`):
    /// `(x - hx)·right + (y - hy)·down + hz·forward`, using the last
    /// frame's `(hx, hy, hz)`. `None` before the first render.
    pub(crate) fn pixel_ray(&self, camera: &Camera, x: f64, y: f64) -> Option<[f64; 3]> {
        let (hx, hy, hz) = self.last_hxyz;
        if hz <= 0.0 {
            return None;
        }
        // RP.0 — `(x, y)` are window pixels; the projection (`hx,hy,hz`) was
        // derived at the logical size, so map window → logical first.
        let (lx, ly) = self.window_to_logical_f(x, y);
        Some(setcamera_pixel_ray(
            camera.right,
            camera.down,
            camera.forward,
            lx,
            ly,
            hx,
            hy,
            hz,
        ))
    }

    /// Map a window (native) pixel coordinate to the logical render-target
    /// coordinate the last frame marched at. Identity under `Native`.
    fn window_to_logical_f(&self, x: f64, y: f64) -> (f64, f64) {
        crate::rescale_pixel(x, y, self.current_dims, self.last_dims)
    }

    /// …and back: a logical pixel as the window pixel it is blitted to.
    /// The inverse of [`Self::window_to_logical_f`], for the projection
    /// that answers in the frame it drew.
    fn logical_to_window_f(&self, x: f32, y: f32) -> (f32, f32) {
        let (wx, wy) = crate::rescale_pixel(
            f64::from(x),
            f64::from(y),
            self.last_dims,
            self.current_dims,
        );
        #[allow(clippy::cast_possible_truncation)]
        (wx as f32, wy as f32)
    }

    /// Distance along the view ray to the surface at window pixel `(x, y)` of
    /// the last frame. `None` for out-of-bounds pixels or sky (`+INF`). See
    /// [`SceneRenderer::pick_depth`].
    pub(crate) fn pick_depth(&self, x: u32, y: u32) -> Option<f32> {
        let (lx, ly) = crate::window_to_render((x, y), self.current_dims, self.last_dims)?;
        let depth = *self.zbuffer.get((ly * self.last_dims.0 + lx) as usize)?;
        // The buffer holds the distance along the camera's forward axis.
        let (hx, hy, hz) = self.last_hxyz;
        let (x, y) = self.window_to_logical_f(x.into(), y.into());
        let ray = DVec3::new(x - f64::from(hx), y - f64::from(hy), f64::from(hz));
        depth
            .is_finite()
            .then(|| depth * (ray.length() / ray.z) as f32)
    }

    pub(crate) fn window_dims(&self) -> (u32, u32) {
        self.current_dims
    }

    /// Pre-build one [`Sprite`] per instance (model KV6 cloned, the
    /// instance position applied) so per-frame drawing never re-clones.
    pub(crate) fn set_sprites(&mut self, set: &SpriteSet) {
        let mut sprites = Vec::with_capacity(set.instances.len());
        let mut sprite_models = Vec::with_capacity(set.instances.len());
        for inst in &set.instances {
            if let Some(model) = set.models.get(inst.model) {
                let mut s = model.clone();
                s.p = inst.pos;
                sprites.push(s);
                sprite_models.push(inst.model);
            }
        }
        self.sprites = sprites;
        self.sprite_models = sprite_models;
        // Retain templates for dynamic adds; a new set drops old dynamics.
        self.models.clone_from(&set.models);
        self.dyn_sprites.clear();
        self.dyn_models.clear();
        self.kfa_limbs.clear();
        self.kfa_limb_root.clear();
        self.limb_dense.clear();
        // Mirror the GPU backend: drop the registered clip flipbooks too, so
        // clip indices restart at 0 on both backends (and the old volumes
        // don't leak).
        self.clip_books.clear();
        // PF.8 — a fresh model set invalidates every cached decode.
        self.model_dense.clear();
    }

    /// Append one dynamic instance of `model_index` pre-posed by `xf`;
    /// returns its dynamic-sublist index (always the new last), or
    /// `None` (appending nothing) if the model id is unknown - so the
    /// facade never books a handle for an instance that was not
    /// created (QE.3a).
    pub(crate) fn add_dyn_instance_posed(
        &mut self,
        model_index: usize,
        xf: DynSpriteTransform,
    ) -> Option<usize> {
        let idx = self.dyn_sprites.len();
        let model = self.models.get(model_index)?;
        let mut s = model.clone();
        xf.apply_to(&mut s);
        self.dyn_sprites.push(s);
        self.dyn_models.push(model_index);
        Some(idx)
    }

    /// O(1) per-frame pose update of dynamic instance `idx` (position +
    /// orientation). No-op if `idx` is out of range.
    pub(crate) fn set_dyn_instance_transform(&mut self, idx: usize, xf: DynSpriteTransform) {
        if let Some(s) = self.dyn_sprites.get_mut(idx) {
            xf.apply_to(s);
        }
    }

    /// Set dynamic instance `idx`'s voxel-material id (TV stage). No-op if
    /// `idx` is out of range.
    pub(crate) fn set_dyn_instance_material(&mut self, idx: usize, material: u8) {
        if let Some(s) = self.dyn_sprites.get_mut(idx) {
            s.material = material;
        }
    }

    /// Set dynamic instance `idx`'s per-instance alpha multiplier (TV stage,
    /// `255` = unscaled). No-op if `idx` is out of range.
    pub(crate) fn set_dyn_instance_alpha(&mut self, idx: usize, alpha_mul: u8) {
        if let Some(s) = self.dyn_sprites.get_mut(idx) {
            s.alpha_mul = alpha_mul;
        }
    }

    /// Set dynamic instance `idx`'s per-instance RGB tint (`0x00RRGGBB`, white
    /// = no-op). No-op if `idx` is out of range.
    pub(crate) fn set_dyn_instance_tint(&mut self, idx: usize, tint: u32) {
        if let Some(s) = self.dyn_sprites.get_mut(idx) {
            s.tint = tint & 0x00FF_FFFF;
        }
    }

    /// Set dynamic instance `idx`'s shadow cast/receive flags live (XS.4 /
    /// BB.3), preserving its other flag bits. No-op if `idx` is out of range.
    pub(crate) fn set_dyn_instance_shadow_flags(
        &mut self,
        idx: usize,
        casts: bool,
        receives: bool,
    ) {
        if let Some(s) = self.dyn_sprites.get_mut(idx) {
            crate::apply_shadow_flags(&mut s.flags, casts, receives);
        }
    }

    /// Set dynamic instance `idx`'s lighting mode live (BB.2b), preserving its
    /// other flag bits. No-op if `idx` is out of range.
    pub(crate) fn set_dyn_instance_lighting(&mut self, idx: usize, mode: crate::BillboardLighting) {
        if let Some(s) = self.dyn_sprites.get_mut(idx) {
            crate::apply_lighting_flags(&mut s.flags, mode);
        }
    }

    /// Register a new model template (axis-aligned, kv6 cloned once) and
    /// return its positional index. The streaming-in counterpart to
    /// [`Self::add_dyn_instance_posed`] for unique generated geometry.
    pub(crate) fn add_model(&mut self, kv6: &Kv6) -> usize {
        let idx = self.models.len();
        self.models
            .push(Sprite::axis_aligned(kv6.clone(), [0.0, 0.0, 0.0]));
        idx
    }

    /// Register a model template carrying a per-voxel material colour map
    /// (TV.3 mixed models). Instances clone it, so the map travels with each
    /// spawned instance and the per-draw decode classifies voxels by colour.
    pub(crate) fn add_model_with_materials(
        &mut self,
        kv6: &Kv6,
        material_map: &[(Rgb, u8)],
    ) -> usize {
        let idx = self.models.len();
        let mut s = Sprite::axis_aligned(kv6.clone(), [0.0, 0.0, 0.0]);
        s.material_map = material_map.to_vec();
        self.models.push(s);
        idx
    }

    /// Tombstone model template `host_idx` in place: replace it with an
    /// empty placeholder (freeing its kv6) but keep the slot, mirroring
    /// the GPU backend's in-place tombstone. Existing instances keep their
    /// own kv6 clones and draw until removed via
    /// [`Self::remove_dyn_instance`]. No-op if `host_idx` is out of range.
    pub(crate) fn remove_model(&mut self, host_idx: usize) {
        // PF.8 — drop the cached decode; lingering instances (which keep
        // their own kv6 clones) fall back to inline decodes via the shape
        // key mismatch.
        if let Some(slot) = self.model_dense.get_mut(host_idx) {
            *slot = None;
        }
        if let Some(t) = self.models.get_mut(host_idx) {
            *t = Sprite::axis_aligned(empty_kv6(), [0.0, 0.0, 0.0]);
        }
    }

    /// No reclamation step on the CPU backend — removed templates already
    /// dropped their kv6 in [`Self::remove_model`], and live instances own
    /// independent clones. Present only for facade parity with the GPU
    /// backend's buffer repack.
    #[allow(clippy::unused_self)]
    pub(crate) fn compact_models(&mut self) {}

    /// Remove the dynamic instance at `idx` by swap-remove. Returns
    /// `Some(old_last)` when a different instance was moved into `idx`, or
    /// `None` if `idx` was the last / out of range — matching the GPU
    /// backend so the facade's handle fixup is identical.
    pub(crate) fn remove_dyn_instance(&mut self, idx: usize) -> Option<usize> {
        if idx >= self.dyn_sprites.len() {
            return None;
        }
        let last = self.dyn_sprites.len() - 1;
        self.dyn_sprites.swap_remove(idx);
        self.dyn_models.swap_remove(idx);
        (idx != last).then_some(last)
    }

    /// Register an animated voxel clip (VCL.4): decode every frame into a
    /// cached [`ClipFlipbook`]. With a non-empty `material_map` (TV.3), each
    /// frame's voxels are classified into per-voxel material ids by colour —
    /// the clip analogue of [`Self::add_model_with_materials`]. An empty map
    /// is the plain all-opaque clip.
    pub(crate) fn add_voxel_clip_with_materials(
        &mut self,
        clip: &DecodedClip,
        material_map: &[(Rgb, u8)],
    ) -> usize {
        let idx = self.clip_books.len();
        self.clip_books
            .push(ClipFlipbook::from_decoded_with_materials(
                clip,
                material_map,
            ));
        idx
    }

    /// Tombstone clip `clip_idx` in place (replace its flipbook with an
    /// empty one). Existing instances of it then draw nothing; the slot is
    /// kept so other clip indices stay valid. No-op if out of range.
    pub(crate) fn remove_voxel_clip(&mut self, clip_idx: usize) {
        // The facade detaches the clip's instances in its shared
        // bookkeeping (QE.3a); this backend just empties the flipbook.
        if let Some(book) = self.clip_books.get_mut(clip_idx) {
            *book = ClipFlipbook::empty();
        }
    }

    /// Append a dynamic instance playing clip `clip_idx`, posed by `xf`,
    /// starting on frame 0. Returns its dynamic-sublist index. The
    /// `dyn_sprites` entry is a pose carrier (empty kv6); the clip's
    /// frames supply the pixels — which frame comes from the facade's
    /// [`SceneState::dyn_clip`](crate::SceneState) bookkeeping (QE.3a).
    /// `Option` for facade parity with the GPU backend, which can
    /// decline (empty clip / no registry); the CPU path always appends.
    #[allow(clippy::unnecessary_wraps)]
    pub(crate) fn add_clip_instance(
        &mut self,
        _clip_idx: usize,
        xf: DynSpriteTransform,
    ) -> Option<usize> {
        let idx = self.dyn_sprites.len();
        let mut s = Sprite::axis_aligned(empty_kv6(), [0.0, 0.0, 0.0]);
        xf.apply_to(&mut s);
        self.dyn_sprites.push(s);
        self.dyn_models.push(usize::MAX); // not a KV6 model
        Some(idx)
    }

    /// Replace one frame's cached dense grid of clip `clip_idx` (the editor's
    /// single-frame edit). Returns `false` if out of range.
    pub(crate) fn update_clip_frame(
        &mut self,
        clip_idx: usize,
        frame: usize,
        vf: &VoxelFrame,
        dims: [u32; 3],
        pivot: [f32; 3],
        voxel_world_size: f32,
        material_map: &[(Rgb, u8)],
    ) -> bool {
        let dense = SpriteDense::from_voxel_frame_with_materials(vf, dims, pivot, material_map)
            .with_voxel_world_size(voxel_world_size);
        self.clip_books
            .get_mut(clip_idx)
            .is_some_and(|b| b.set_frame(frame, dense))
    }

    /// GPU.12 incremental — swap the edited `kv6` into every cached
    /// instance of host model `model_index`, keeping each instance's
    /// world position. Mirrors the GPU backend's single-model update on
    /// the software path (where "rebuild" is just a kv6 clone per
    /// instance, so the win is parity rather than bandwidth). No-op if no
    /// instance references `model_index`.
    pub(crate) fn update_sprite_model(&mut self, model_index: usize, kv6: &Kv6) {
        self.update_sprite_model_with_materials(model_index, kv6, None);
    }

    /// Like [`Self::update_sprite_model`] but also overwrites the per-voxel
    /// material colour map on the model's instances/template (TV.3) — the
    /// material-aware refresh behind the streaming-clip path. `Some(map)`
    /// replaces the map (empty clears it); `None` leaves the existing map
    /// untouched (the plain `refresh_sprite_model` behaviour).
    pub(crate) fn update_sprite_model_with_materials(
        &mut self,
        model_index: usize,
        kv6: &Kv6,
        material_map: Option<&[(Rgb, u8)]>,
    ) {
        for (s, &m) in self.sprites.iter_mut().zip(&self.sprite_models) {
            if m == model_index {
                s.kv6 = kv6.clone();
                if let Some(map) = material_map {
                    s.material_map = map.to_vec();
                }
            }
        }
        // Dynamic instances of the same model refresh too.
        for (s, &m) in self.dyn_sprites.iter_mut().zip(&self.dyn_models) {
            if m == model_index {
                s.kv6 = kv6.clone();
                if let Some(map) = material_map {
                    s.material_map = map.to_vec();
                }
            }
        }
        // Keep the stored template current so future dynamic adds use it.
        if let Some(t) = self.models.get_mut(model_index) {
            t.kv6 = kv6.clone();
            if let Some(map) = material_map {
                t.material_map = map.to_vec();
            }
        }
        // PF.8 — the swapped kv6 invalidates the cached decode (explicit:
        // the shape key alone can collide across e.g. streaming-clip
        // frames with equal dims + voxel counts).
        if let Some(slot) = self.model_dense.get_mut(model_index) {
            *slot = None;
        }
    }

    /// Register KFA sprites: solve every limb's world transform and cache
    /// the posed [`Sprite`]s (full clone, including each limb's kv6 —
    /// once, at registration). PF.8 — also resets the limb dense cache.
    pub(crate) fn set_kfa_sprites(&mut self, kfas: &mut [KfaSprite]) {
        self.kfa_limbs.clear();
        self.limb_dense.clear();
        // FW.4 review #7 — one fog/cutaway verdict per ACTOR, not per
        // limb: record each limb's actor-root anchor (`kfa.p`) so a body
        // straddling a Visible/Memory cell boundary isn't dismembered.
        self.kfa_limb_root.clear();
        for kfa in kfas.iter_mut() {
            solve_kfa_limbs(kfa);
            self.kfa_limbs.extend(kfa.limbs.iter().cloned());
            self.kfa_limb_root
                .extend(std::iter::repeat_n(kfa.p, kfa.limbs.len()));
        }
    }

    /// Re-solve every KFA limb's world transform for the next
    /// [`Self::render`]. PF.8 — pose-only: limb voxel data is animation-
    /// invariant, so only the transform + display fields are copied (the
    /// old full-clone path deep-copied every limb's kv6 EVERY pose
    /// update). A limb-count mismatch (re-registration) falls back to the
    /// full rebuild.
    pub(crate) fn update_kfa_poses(&mut self, kfas: &mut [KfaSprite]) {
        let total: usize = kfas.iter().map(|k| k.limbs.len()).sum();
        if total != self.kfa_limbs.len() {
            self.set_kfa_sprites(kfas);
            return;
        }
        let mut i = 0usize;
        for kfa in kfas.iter_mut() {
            solve_kfa_limbs(kfa);
            for limb in &kfa.limbs {
                self.kfa_limb_root[i] = kfa.p; // FW.4 #7 — per-actor root
                let dst = &mut self.kfa_limbs[i];
                dst.p = limb.p;
                dst.s = limb.s;
                dst.h = limb.h;
                dst.f = limb.f;
                dst.flags = limb.flags;
                dst.material = limb.material;
                dst.alpha_mul = limb.alpha_mul;
                dst.tint = limb.tint;
                i += 1;
            }
        }
    }

    /// PF.8 — refresh the dense-decode caches for everything the frame
    /// will draw: model templates referenced by static/dynamic instances,
    /// and posed KFA limbs. One decode per model/limb, reused by the draw
    /// AND the shadow-occluder build.
    fn ensure_dense_caches(&mut self) {
        if self.model_dense.len() < self.models.len() {
            self.model_dense.resize_with(self.models.len(), || None);
        }
        for &m in self.sprite_models.iter().chain(self.dyn_models.iter()) {
            let Some(slot) = self.model_dense.get_mut(m) else {
                continue; // usize::MAX clip sentinel / stale index
            };
            let Some(t) = self.models.get(m) else {
                continue;
            };
            let key = kv6_key(&t.kv6);
            if slot.as_ref().is_none_or(|e| e.key != key) {
                *slot = Some(DenseCacheEntry {
                    key,
                    dense: std::sync::Arc::new(decode_dense(t)),
                });
            }
        }
        if self.limb_dense.len() != self.kfa_limbs.len() {
            self.limb_dense = (0..self.kfa_limbs.len()).map(|_| None).collect();
        }
        for (slot, limb) in self.limb_dense.iter_mut().zip(&self.kfa_limbs) {
            let key = kv6_key(&limb.kv6);
            if slot.as_ref().is_none_or(|e| e.key != key) {
                *slot = Some(DenseCacheEntry {
                    key,
                    dense: std::sync::Arc::new(decode_dense(limb)),
                });
            }
        }
    }
}

impl CpuBackend {
    pub(crate) fn resize(&mut self, width: u32, height: u32) {
        // softbuffer + the pool resize lazily inside `render`; we just
        // record the new size the host reported (replacing the old
        // per-frame `window.inner_size()` poll). The WebGL2 blitter's
        // texture, by contrast, must be re-allocated eagerly — to the
        // **native** size, since the present surface is the window (the
        // logical→native upscale happens before the blitter sees pixels).
        self.current_dims = (width.max(1), height.max(1));
        self.present_target
            .resize(self.current_dims.0, self.current_dims.1);
    }
}

impl CpuBackend {
    /// RP.0 — set the logical render resolution policy.
    pub(crate) fn set_render_resolution(&mut self, res: crate::RenderResolution) {
        self.render_res = res;
    }

    /// RP.1 — set the supersampling factor (clamped to `1..=4`). `1` = off.
    pub(crate) fn set_ssaa(&mut self, factor: u8) {
        self.ssaa = u32::from(factor).clamp(1, 4);
    }

    /// RP.2 — set (or clear) the reduced-palette posterize post.
    pub(crate) fn set_posterize(&mut self, cfg: Option<crate::PosterizeConfig>) {
        self.posterize = cfg;
    }

    /// Whether the resolve step has work to do (SSAA downfilter,
    /// posterize, or a WT.2 tint this frame).
    fn resolve_active(&self) -> bool {
        self.last_ssaa > 1 || self.posterize.is_some() || self.tint.is_some()
    }

    /// RP.1 — the resolution the raycaster actually marches at:
    /// `logical × ssaa`. The framebuffer/zbuffer are sized to this.
    pub(crate) fn render_dims(&self) -> (u32, u32) {
        let (lw, lh) = self.logical_dims();
        (lw * self.ssaa, lh * self.ssaa)
    }

    /// Logical size of the frame waiting to be presented.
    fn frame_dims(&self) -> (u32, u32) {
        let (w, h) = self.last_dims;
        (w / self.last_ssaa, h / self.last_ssaa)
    }

    /// RP.0 — the logical (retro) grid size the scene resolves to before the
    /// nearest upscale to the window, resolved against the current window size.
    pub(crate) fn logical_dims(&self) -> (u32, u32) {
        self.render_res.logical_for(self.current_dims)
    }
}

impl CpuBackend {
    /// Blit the composited [`Self::framebuffer`] into the softbuffer
    /// surface and present it. The no-UI counterpart to
    /// [`Self::paint_egui`]; both finish the frame `render` started.
    pub(crate) fn present(&mut self) {
        // Flip is applied in render (march) space before any resolve/upscale,
        // matching the pre-RP order (a box downfilter commutes with the flip).
        if self.flip_x {
            self.flip_framebuffer();
        }
        let logical = self.frame_dims();
        let native = self.current_dims;
        // RP.1 — resolve march → logical (box downfilter) when supersampling;
        // otherwise the framebuffer is already the logical image.
        let logical_src = self.resolve_scene(logical);
        // QE.7a — capture the POST-resolve logical image (post-tint /
        // posterize, pre-upscale — what the GPU capture returns too).
        self.capture_logical(logical_src, logical);
        if logical == native {
            // Present the logical buffer directly (Native + ssaa==1 ⇒ pre-RP).
            self.blit_and_present_from(logical_src, native);
        } else {
            // Nearest-upscale logical → native, then present.
            self.upscale_to_output(logical_src, logical, native);
            self.blit_and_present_from(CpuSrc::Output, native);
        }
    }

    /// QE.7a (moved here by WT.2) — snapshot the post-resolve logical
    /// image when a capture is pending. Runs in the present-side
    /// pipeline right after [`Self::resolve_scene`], so the grabbed
    /// pixels include the WT.2 tint and the RP.2 posterize exactly as
    /// shown (the old render-time capture snapshotted the raw march
    /// buffer — a tinted frame captured without its grade).
    fn capture_logical(&mut self, src: CpuSrc, logical: (u32, u32)) {
        if !self.capture_next {
            return;
        }
        self.capture_next = false;
        let n = (logical.0 as usize) * (logical.1 as usize);
        let buf = match src {
            CpuSrc::Frame => &self.framebuffer,
            CpuSrc::Resolve => &self.resolve,
            CpuSrc::Output => &self.output,
        };
        if buf.len() < n {
            return; // nothing rendered at this size yet
        }
        self.captured = Some((buf[..n].to_vec(), logical.0, logical.1));
    }

    /// RP.1 — box-downfilter the march-resolution [`Self::framebuffer`]
    /// (`logical × ssaa`) into the logical-size [`Self::resolve`] buffer and
    /// return [`CpuSrc::Resolve`]. When `ssaa == 1` the framebuffer is already
    /// the logical image, so this is a no-op returning [`CpuSrc::Frame`].
    fn resolve_scene(&mut self, logical: (u32, u32)) -> CpuSrc {
        // `ssaa == 1` + no posterize ⇒ the framebuffer is already the final
        // logical image (RP.0/RP.1 fast path, byte-identical).
        if !self.resolve_active() {
            return CpuSrc::Frame;
        }
        let (lw, lh) = (logical.0 as usize, logical.1 as usize);
        let s = self.last_ssaa as usize;
        let (mw, mh) = (lw * s, lh * s);
        let lpc = lw * lh;
        if self.framebuffer.len() < mw * mh {
            return CpuSrc::Frame; // not yet rendered at this size; nothing to do
        }
        if self.resolve.len() < lpc {
            self.resolve.resize(lpc, self.clear_sky);
        }
        let post = self.posterize;
        // WT.2 — the tint colour + strength are frame constants, so the
        // per-channel blends collapse into three 256-entry LUTs (built
        // from the same `tint_channel` the scalar reference uses).
        let tint_luts = self.tint.map(|(color, s8)| {
            let mut luts = [[0u32; 256]; 3];
            for (i, shift) in [16u32, 8, 0].into_iter().enumerate() {
                let t = (color >> shift) & 0xff;
                for (c, out) in luts[i].iter_mut().enumerate() {
                    *out = tint_channel(c as u32, t, u32::from(s8));
                }
            }
            luts
        });
        let Self {
            framebuffer,
            resolve,
            ..
        } = self;
        for ly in 0..lh {
            for lx in 0..lw {
                // RP.1 box downfilter (1×1 = copy when ssaa==1), then the
                // WT.2 tint (grade), then RP.2 posterize + dither
                // (quantize) — all at the logical resolution.
                let mut px = downfilter_pixel(framebuffer, mw, lx, ly, s);
                if let Some(luts) = &tint_luts {
                    px = luts[0][(px >> 16 & 0xff) as usize] << 16
                        | luts[1][(px >> 8 & 0xff) as usize] << 8
                        | luts[2][(px & 0xff) as usize];
                }
                if let Some(cfg) = post {
                    px = posterize_pixel(px, lx, ly, cfg);
                }
                resolve[ly * lw + lx] = px;
            }
        }
        CpuSrc::Resolve
    }

    /// No GPU work in flight on the software backend — teardown is a plain
    /// drop. Present for facade parity (see
    /// [`SceneRenderer::wait_idle`](crate::SceneRenderer::wait_idle)).
    #[allow(clippy::unused_self)]
    pub(crate) fn wait_idle(&mut self) {}
}

impl CpuBackend {
    /// Upload (or replace) an RGBA8 image; reuses a freed slot when one
    /// exists, else appends. See [`SceneRenderer::upload_image`].
    /// Returns the SLOT the image landed in (append or reuse); the
    /// facade owns the generational handle. Input is facade-validated.
    pub(crate) fn upload_image(&mut self, rgba: &[u8], width: u32, height: u32) -> usize {
        debug_assert!(
            width > 0 && height > 0 && rgba.len() == (width as usize) * (height as usize) * 4
        );
        let img = CpuImage {
            rgba: rgba.to_vec(),
            width,
            height,
        };
        if let Some(slot) = self.images.iter().position(Option::is_none) {
            self.images[slot] = Some(img);
            slot
        } else {
            self.images.push(Some(img));
            self.images.len() - 1
        }
    }

    /// Release a previously uploaded image (the slot becomes reusable).
    pub(crate) fn drop_image(&mut self, slot: usize) {
        if let Some(s) = self.images.get_mut(slot) {
            *s = None;
        }
    }

    /// Source `(width, height)` of an uploaded image, for `pick_image`.
    pub(crate) fn image_dims(&self, slot: usize) -> Option<(u32, u32)> {
        self.images
            .get(slot)
            .and_then(Option::as_ref)
            .map(|img| (img.width, img.height))
    }

    /// Alpha byte of texel `(tx, ty)`; `0` for an unknown id / out-of-range.
    pub(crate) fn image_alpha_at(&self, slot: usize, tx: u32, ty: u32) -> u8 {
        let Some(Some(img)) = self.images.get(slot) else {
            return 0;
        };
        if tx >= img.width || ty >= img.height {
            return 0;
        }
        let idx = ((ty * img.width + tx) * 4 + 3) as usize;
        img.rgba.get(idx).copied().unwrap_or(0)
    }
}

impl CpuBackend {
    /// Borrow the owned buffer a [`CpuSrc`] names (disjoint from the rest of
    /// `self` via destructure at the call site).
    fn src_slice<'a>(
        framebuffer: &'a [u32],
        resolve: &'a [u32],
        output: &'a [u32],
        src: CpuSrc,
    ) -> &'a [u32] {
        match src {
            CpuSrc::Frame => framebuffer,
            CpuSrc::Resolve => resolve,
            CpuSrc::Output => output,
        }
    }

    /// RP.0/RP.1 — nearest-upscale the logical scene buffer `src` (`logical`
    /// dims) into the native-size [`Self::output`] (`native` dims). Each native
    /// pixel samples the logical texel at `floor(x·lw/nw, y·lh/nh)` (hard
    /// pixels — the retro look). Only used when `logical != native`.
    fn upscale_to_output(&mut self, src: CpuSrc, logical: (u32, u32), native: (u32, u32)) {
        let (lw, lh) = (logical.0 as usize, logical.1 as usize);
        let (nw, nh) = (native.0 as usize, native.1 as usize);
        let (npc, lpc) = (nw * nh, lw * lh);
        if lw == 0 || lh == 0 || nw == 0 || nh == 0 {
            return;
        }
        if self.output.len() < npc {
            self.output.resize(npc, self.clear_sky);
        }
        let Self {
            framebuffer,
            resolve,
            output,
            ..
        } = self;
        let src_buf = Self::src_slice(framebuffer, resolve, &[], src);
        if src_buf.len() < lpc {
            return;
        }
        for y in 0..nh {
            let sy = (y * lh) / nh;
            let src_row = sy * lw;
            let dst_row = y * nw;
            for x in 0..nw {
                let sx = (x * lw) / nw;
                output[dst_row + x] = src_buf[src_row + sx];
            }
        }
    }

    /// Shared tail of `present` / `paint_egui`: copy the [`CpuSrc`] buffer to
    /// the window surface at `(width, height)` and present. The destructure
    /// gives disjoint borrows of `present_target` and the source slice.
    fn blit_and_present_from(&mut self, src: CpuSrc, dims: (u32, u32)) {
        let (width, height) = dims;
        let pixel_count = (width as usize) * (height as usize);
        let Self {
            present_target,
            framebuffer,
            resolve,
            output,
            ..
        } = self;
        let src: &[u32] = Self::src_slice(framebuffer, resolve, output, src);
        if pixel_count == 0 || src.len() < pixel_count {
            return;
        }
        present_target.present(&src[..pixel_count], width, height);
    }

    /// Software-rasterise the egui `jobs` over the composited
    /// framebuffer, then present (`hud` feature). Replaces
    /// [`Self::present`] for the UI-overlay path.
    #[cfg(feature = "hud")]
    pub(crate) fn paint_egui(
        &mut self,
        jobs: &[egui::ClippedPrimitive],
        textures: &egui::TexturesDelta,
        pixels_per_point: f32,
    ) {
        let logical = self.frame_dims();
        let native = self.current_dims;
        let lpc = (logical.0 as usize) * (logical.1 as usize);
        // Mirror the 3D scene (in render space) before the UI is drawn over
        // it, so the egui overlay stays upright.
        if self.flip_x {
            self.flip_framebuffer();
        }
        // RP.1 — resolve march → logical (box downfilter) when supersampling.
        let logical_src = self.resolve_scene(logical);
        // QE.7a — capture BEFORE the UI rasterises over the logical
        // buffer (the GPU capture reads resolve_buf, also pre-UI).
        self.capture_logical(logical_src, logical);
        self.egui_raster.update_textures(textures);
        if logical == native {
            // Logical == window — rasterise egui straight into the logical
            // buffer at window res (Native + ssaa==1 ⇒ pre-RP), then present.
            let Self {
                framebuffer,
                resolve,
                egui_raster,
                ..
            } = self;
            let buf: &mut [u32] = match logical_src {
                CpuSrc::Resolve => &mut resolve[..lpc],
                _ => &mut framebuffer[..lpc],
            };
            egui_raster.paint(buf, native.0, native.1, jobs, pixels_per_point);
            egui_raster.free_textures(textures);
            self.blit_and_present_from(logical_src, native);
        } else {
            // Fixed/scaled — upscale the scene first, then rasterise egui into
            // the native-size output so the HUD stays crisp (RP.0 locked #6).
            self.upscale_to_output(logical_src, logical, native);
            let npc = (native.0 as usize) * (native.1 as usize);
            self.egui_raster.paint(
                &mut self.output[..npc],
                native.0,
                native.1,
                jobs,
                pixels_per_point,
            );
            self.egui_raster.free_textures(textures);
            self.blit_and_present_from(CpuSrc::Output, native);
        }
    }
}

#[cfg(test)]
impl CpuBackend {
    /// Replace the drawn frame with one colour per column.
    pub(crate) fn paint_test_columns(&mut self, w: u32, h: u32, color: impl Fn(u32) -> u32) {
        self.framebuffer = (0..w * h).map(|i| color(i % w)).collect();
    }
}

/// Keeps the last presented frame where a test can look at it.
#[cfg(test)]
#[derive(Clone, Default)]
pub(crate) struct Shown(Arc<std::sync::Mutex<(Vec<u32>, u32, u32)>>);

#[cfg(test)]
impl Shown {
    pub(crate) fn frame(&self) -> (Vec<u32>, u32, u32) {
        self.0.lock().unwrap().clone()
    }
}

#[cfg(test)]
impl Present for Shown {
    fn present(&mut self, pixels: &[u32], width: u32, height: u32) {
        *self.0.lock().unwrap() = (pixels.to_vec(), width, height);
    }
}

#[cfg(test)]
mod posterize_tests {
    use super::{posterize_pixel, quantize_channel};
    use crate::{DitherMode, PosterizeConfig};

    /// `levels <= 1` leaves a channel untouched (the byte-identical guard).
    #[test]
    fn levels_one_is_identity() {
        for c in [0, 1, 127, 128, 200, 255] {
            assert_eq!(quantize_channel(c, 1, 0.5), c);
            assert_eq!(quantize_channel(c, 0, 0.5), c);
        }
    }

    /// 2-level, no-dither quantization snaps to black/white at the midpoint.
    #[test]
    fn two_levels_round_to_nearest() {
        assert_eq!(quantize_channel(0, 2, 0.5), 0);
        assert_eq!(quantize_channel(127, 2, 0.5), 0);
        assert_eq!(quantize_channel(128, 2, 0.5), 255);
        assert_eq!(quantize_channel(255, 2, 0.5), 255);
    }

    /// 4 levels map to the evenly-spaced palette {0, 85, 170, 255}.
    #[test]
    fn four_levels_palette() {
        let p = |c| quantize_channel(c, 4, 0.5);
        assert_eq!(p(0), 0);
        assert_eq!(p(255), 255);
        assert_eq!(p(85), 85);
        assert_eq!(p(170), 170);
        // Every output is one of the 4 levels.
        for c in 0..=255u32 {
            assert!(matches!(p(c), 0 | 85 | 170 | 255), "c={c} → {}", p(c));
        }
    }

    /// `None` posterize round-trips the whole pixel unchanged (per channel
    /// `levels == 1`), and a uniform config touches every channel.
    #[test]
    fn posterize_pixel_per_channel() {
        let cfg = PosterizeConfig::uniform(2, DitherMode::None);
        // r=200→255, g=10→0, b=130→255.
        assert_eq!(posterize_pixel(0x00_c8_0a_82, 0, 0, cfg), 0x00_ff_00_ff);
    }

    // ---- WT.2: tint ----
    //
    // Cross-backend parity is STRUCTURAL, not tested: both backends run
    // the same integer expression (`tint_channel` here; the identical
    // u32 arithmetic in scene_resolve.wgsl), so there is no float
    // rounding to diverge — a previous f32 version provably drifted ±1
    // from WGSL `mix` + `pack4x8unorm` on ~2.5% of byte pairs, and its
    // "GPU emulation" test used the CPU's own formula (a tautology).
    // These tests pin the integer blend's PROPERTIES instead.

    /// s₈ = 0 is a byte-exact identity, s₈ = 255 paints the tint
    /// colour flat — for EVERY byte pair (brute force).
    #[test]
    fn tint_channel_endpoints_exact() {
        for c in 0..=255u32 {
            for t in 0..=255u32 {
                assert_eq!(super::tint_channel(c, t, 0), c);
                assert_eq!(super::tint_channel(c, t, 255), t);
            }
        }
    }

    /// The blend never leaves the [min(c,t), max(c,t)] interval and is
    /// monotone in the strength (brute force over a value lattice).
    #[test]
    fn tint_channel_bounded_and_monotone() {
        for &c in &[0u32, 1, 7, 100, 128, 254, 255] {
            for &t in &[0u32, 2, 64, 127, 200, 255] {
                let mut prev = super::tint_channel(c, t, 0);
                for s8 in 1..=255u32 {
                    let v = super::tint_channel(c, t, s8);
                    assert!(v >= c.min(t) && v <= c.max(t), "c={c} t={t} s8={s8}");
                    if t >= c {
                        assert!(v >= prev, "not monotone up: c={c} t={t} s8={s8}");
                    } else {
                        assert!(v <= prev, "not monotone down: c={c} t={t} s8={s8}");
                    }
                    prev = v;
                }
            }
        }
    }

    /// Hand-checked values + the packed per-channel form.
    #[test]
    fn tint_pixel_hand_checked() {
        // s8=128: 0→255 blends to (0·127 + 255·128 + 127)/255 = 128.
        assert_eq!(super::tint_channel(0, 255, 128), 128);
        // The reviewer's old ±1 witness pair, now exact by definition:
        // c=7, t=2, s8=26 (≈0.1): (7·229 + 2·26 + 127)/255 = 6.
        assert_eq!(super::tint_channel(7, 2, 26), 6);
        // Packed: r 200→100 s8=128 ⇒ (200·127+100·128+127)/255 = 150.
        assert_eq!(
            super::tint_pixel(0x00c8_0040, 0x0064_ff40, 128),
            0x0096_8040
        );
    }

    /// Dither pushes a near-boundary value across the threshold for some
    /// pixels but not others (so a flat ramp breaks into a stable pattern).
    #[test]
    fn dither_varies_by_pixel() {
        let cfg = PosterizeConfig::uniform(2, DitherMode::Bayer4x4);
        // Mid-grey 0x80 sits right at the 2-level boundary; Bayer must yield
        // both black and white across the 4×4 tile.
        let mut blacks = 0;
        let mut whites = 0;
        for y in 0..4 {
            for x in 0..4 {
                match posterize_pixel(0x00_80_80_80, x, y, cfg) & 0xff {
                    0 => blacks += 1,
                    255 => whites += 1,
                    other => panic!("unexpected {other}"),
                }
            }
        }
        assert!(blacks > 0 && whites > 0, "blacks={blacks} whites={whites}");
    }
}

#[cfg(test)]
mod downfilter_tests {
    use super::downfilter_pixel;

    /// `ssaa == 1` is the identity — every source pixel passes through
    /// unchanged (the byte-identical guarantee for the non-SSAA path).
    #[test]
    fn ssaa1_is_identity() {
        let fb = [0x00_12_34_56, 0x00_ab_cd_ef, 0x00_00_00_00, 0x00_ff_ff_ff];
        for (i, &px) in fb.iter().enumerate() {
            assert_eq!(downfilter_pixel(&fb, 2, i % 2, i / 2, 1), px);
        }
    }

    /// A uniform `s × s` block resolves to that exact colour (no drift).
    #[test]
    fn uniform_block_is_exact() {
        let fb = vec![0x00_40_80_c0_u32; 16]; // 4×4 march
        assert_eq!(downfilter_pixel(&fb, 4, 0, 0, 2), 0x00_40_80_c0);
        assert_eq!(downfilter_pixel(&fb, 4, 1, 1, 2), 0x00_40_80_c0);
    }

    /// 2×2 average with round-to-nearest, per channel independently.
    #[test]
    fn averages_with_rounding() {
        // Red: 0,0,0,2 → 2/4 = 0.5 → 1. Green: 10,10,10,10 → 10.
        // Blue: 0,1,2,3 → 6/4 = 1.5 → 2.
        let fb = [0x00_00_0a_00, 0x00_00_0a_01, 0x00_00_0a_02, 0x00_02_0a_03];
        assert_eq!(downfilter_pixel(&fb, 2, 0, 0, 2), 0x00_01_0a_02);
    }
}

#[cfg(test)]
mod cpu_ray_tests {
    use super::setcamera_pixel_ray;

    const RIGHT: [f64; 3] = [1.0, 0.0, 0.0];
    const DOWN: [f64; 3] = [0.0, 1.0, 0.0];
    const FWD: [f64; 3] = [0.0, 0.0, 1.0]; // voxlap z-down "look down"

    // Centre pixel (hx, hy) → straight along `forward`.
    #[test]
    fn centre_pixel_is_forward() {
        let d = setcamera_pixel_ray(RIGHT, DOWN, FWD, 320.0, 240.0, 320.0, 240.0, 320.0);
        assert_eq!(d, [0.0, 0.0, 320.0]);
    }

    // Off-centre pixel tilts proportionally: (px-hx, py-hy, hz).
    #[test]
    fn offcentre_pixel_tilts_linearly() {
        let d = setcamera_pixel_ray(RIGHT, DOWN, FWD, 384.0, 272.0, 320.0, 240.0, 320.0);
        assert_eq!(d, [64.0, 32.0, 320.0]);
    }
}

#[cfg(test)]
mod blend_tests {
    use super::blend_rgb;

    #[test]
    fn opaque_replaces_destination() {
        // alpha = 255 → source colour, ignoring the destination.
        assert_eq!(blend_rgb(0x00_12_34_56, 0xAA_BB_CC, 255), 0x00_AA_BB_CC);
    }

    #[test]
    fn zero_alpha_keeps_destination() {
        // alpha = 0 → 100% destination (the caller skips alpha==0, but
        // the blend itself must still be a no-op).
        assert_eq!(blend_rgb(0x00_12_34_56, 0xAA_BB_CC, 0), 0x00_12_34_56);
    }

    #[test]
    fn half_alpha_is_midpoint() {
        // white over black at ~50% → mid grey, per channel (255*128/255).
        let out = blend_rgb(0x00_00_00_00, 0x00_FF_FF_FF, 128);
        assert_eq!(out, 0x00_80_80_80);
    }

    #[test]
    fn result_has_no_high_byte() {
        // Output must stay 0x00RRGGBB to match the framebuffer packing.
        assert_eq!(
            blend_rgb(0x00_FF_FF_FF, 0xFF_FF_FF_FF, 200) & 0xFF00_0000,
            0
        );
    }
}
