//! CPU backend — the `roxlap-core` per-pixel DDA renderer presented
//! via `softbuffer` (native) / a WebGL2 blit (wasm).
//!
//! Owns the software surface, the framebuffer + z-buffer, and the
//! multi-grid compositor ([`render_scene_composed`]), plus the CPU
//! sides of sprites, clips, billboards, materials, dynamic lighting
//! and the post pipeline.

mod frame;
mod overlay;
mod post;
pub(crate) mod raster;
mod sprites;

#[cfg(not(target_arch = "wasm32"))]
use std::num::NonZeroU32;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

use overlay::CpuImage;
use post::Post;
use sprites::DenseCacheEntry;

use glam::DVec3;
use roxlap_core::Camera;
use roxlap_core::dda_sprite::ClipFlipbook;
use roxlap_formats::kv6::Kv6;

use roxlap_formats::sprite::Sprite;
use roxlap_scene::render::SceneRenderScratch;

use crate::RenderOptions;
#[cfg(not(target_arch = "wasm32"))]
use crate::{DynDisplay, DynWindow, HasDisplayHandle, HasWindowHandle};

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
    /// What happens to a drawn frame on its way to the window.
    post: Post,
    zbuffer: Vec<f32>,
    /// Framebuffer dimensions of the last `render` — the `zbuffer`
    /// stride for [`Self::pick_depth`].
    last_dims: (u32, u32),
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
    /// Owned composited frame (`0x00RRGGBB`), sized `width*height` of the
    /// last [`Self::render`]. `render` composites the scene + sprites
    /// here without touching the window; [`Self::present`] blits it into
    /// the softbuffer surface and presents, and [`Self::paint_egui`]
    /// rasterises egui over it first. Decoupling the composite from the
    /// present lets a host slot a UI pass between them.
    framebuffer: Vec<u32>,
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
            post: Post::default(),
            zbuffer,
            last_dims: (w, h),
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
            framebuffer,
            images: Vec::new(),
            #[cfg(feature = "hud")]
            egui_raster: crate::cpu_egui::EguiRaster::default(),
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
        crate::picking::rescale_pixel(x, y, self.current_dims, self.last_dims)
    }

    /// …and back: a logical pixel as the window pixel it is blitted to.
    /// The inverse of [`Self::window_to_logical_f`], for the projection
    /// that answers in the frame it drew.
    fn logical_to_window_f(&self, x: f32, y: f32) -> (f32, f32) {
        let (wx, wy) = crate::picking::rescale_pixel(
            f64::from(x),
            f64::from(y),
            self.last_dims,
            self.current_dims,
        );
        (wx as f32, wy as f32)
    }

    /// Distance along the view ray to the surface at window pixel `(x, y)` of
    /// the last frame. `None` for out-of-bounds pixels or sky (`+INF`). See
    /// [`SceneRenderer::pick_depth`].
    pub(crate) fn pick_depth(&self, x: u32, y: u32) -> Option<f32> {
        let (lx, ly) = crate::picking::window_to_render((x, y), self.current_dims, self.last_dims)?;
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

    /// The size of the picture before it is scaled to the window.
    pub(crate) fn logical_dims(&self) -> (u32, u32) {
        self.post.resolution.logical_for(self.current_dims)
    }

    /// The size the next frame is marched at.
    pub(crate) fn render_dims(&self) -> (u32, u32) {
        let (width, height) = self.logical_dims();
        (width * self.post.ssaa, height * self.post.ssaa)
    }

    pub(crate) fn set_render_resolution(&mut self, res: crate::RenderResolution) {
        self.post.resolution = res;
    }

    pub(crate) fn set_ssaa(&mut self, factor: u8) {
        self.post.ssaa = u32::from(factor).clamp(1, 4);
    }

    pub(crate) fn set_posterize(&mut self, cfg: Option<crate::PosterizeConfig>) {
        self.post.posterize = cfg;
    }

    pub(crate) fn set_flip_x(&mut self, flip: bool) {
        self.post.flip_x = flip;
    }

    pub(crate) fn request_capture(&mut self) {
        self.post.capture_next = true;
    }

    pub(crate) fn take_capture(&mut self) -> Option<(Vec<u32>, u32, u32)> {
        self.post.captured.take()
    }

    /// Show the frame `render` drew.
    pub(crate) fn present(&mut self) {
        let window = self.current_dims;
        let picture = self
            .post
            .finish(&mut self.framebuffer, self.last_dims, window);
        if let Some(pixels) = picture {
            self.present_target.present(pixels, window.0, window.1);
        }
    }

    /// [`Self::present`] with a UI painted over the frame at window size.
    #[cfg(feature = "hud")]
    pub(crate) fn paint_egui(
        &mut self,
        jobs: &[egui::ClippedPrimitive],
        textures: &egui::TexturesDelta,
        pixels_per_point: f32,
    ) {
        let window = self.current_dims;
        self.egui_raster.update_textures(textures);
        let picture = self
            .post
            .finish(&mut self.framebuffer, self.last_dims, window);
        if let Some(pixels) = picture {
            self.egui_raster
                .paint(pixels, window.0, window.1, jobs, pixels_per_point);
            self.present_target.present(pixels, window.0, window.1);
        }
        // This frame may still have used them.
        self.egui_raster.free_textures(textures);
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
    /// No GPU work in flight on the software backend — teardown is a plain
    /// drop. Present for facade parity (see
    /// [`SceneRenderer::wait_idle`](crate::SceneRenderer::wait_idle)).
    #[allow(clippy::unused_self)]
    pub(crate) fn wait_idle(&mut self) {}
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
