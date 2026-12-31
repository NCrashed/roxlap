//! roxlap-render — unified CPU/GPU renderer facade.
//!
//! New to roxlap? **[The roxlap book](https://ncrashed.github.io/roxlap/)**
//! is the guide (quickstart, concepts, rendering, lighting, sprites);
//! this page is the API reference.
//!
//! One [`SceneRenderer`] hides the choice between the CPU opticast
//! path (`roxlap-core` / `roxlap-scene`, presented via `softbuffer`)
//! and the GPU compute-shader path (`roxlap-gpu`, presented via its
//! own wgpu surface). Construction picks the GPU backend when asked
//! and able, and **falls back to CPU automatically** when WGPU init
//! fails — so a host never has to branch on GPU availability or carry
//! the `Scene`→GPU upload/refresh/transform glue itself.
//!
//! Hosts stay thin: build a `Scene`, advance it from input, then call
//! [`SceneRenderer::render`] each frame. The facade owns the window
//! surface, the framebuffer/z-buffer (CPU) or the resident scene +
//! dirty-chunk tracking (GPU), and presentation.
//!
//! The per-frame flow is `render` → *(optional overlays)* → finish.
//! Between [`SceneRenderer::render`] and the finishing
//! [`SceneRenderer::present`] / `paint_egui` (`hud` feature) call, a
//! host may overlay depth-tested world-space lines with
//! [`SceneRenderer::draw_lines`] (editor gizmos, debug geometry — see
//! [`Line3`]); they land in the framebuffer, occluded by the rendered
//! scene, with egui still painting panels on top.
//!
//! Beyond the scene render itself, the facade owns sprites (static +
//! per-instance dynamic), animated voxel clips, billboard sprites +
//! actors, characters (`.rkc`), materials + transparency, dynamic
//! lighting ([`FrameParams::lights`]), screen→world picking, overlay
//! lines / images / egui, and the fixed-resolution post pipeline
//! ([`SceneRenderer::set_render_resolution`] / `set_ssaa` /
//! `set_posterize`).

#![forbid(unsafe_code)]
// Compile the workspace README's Rust snippets as doctests so the
// "Use it in your game" example can never rot the way the pre-QE.0
// Multicore snippet did (it kept calling API deleted releases earlier).
// `cfg(doctest)` keeps the README out of the rendered crate docs.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct ReadmeDoctests;

/// Call the same method on whichever backend is active.
macro_rules! on_backend {
    ($inner:expr, $b:ident => $call:expr) => {
        match $inner {
            crate::BackendImpl::Cpu($b) => $call,
            crate::BackendImpl::Gpu($b) => $call,
        }
    };
}

mod aerial;
mod billboard;
mod character;
mod clips;
mod cpu;
/// Presents the CPU backend's frames through WebGL2, since `softbuffer`
/// doesn't support the browser.
#[cfg(target_arch = "wasm32")]
mod cpu_blit;
#[cfg(feature = "hud")]
mod cpu_egui;
mod debris;
mod env_config;
mod fow_cull;
mod frame_params;
mod gpu;
mod handles;
mod images;
mod light;
mod options;
mod particles;
mod picking;
mod prepared_sprite;
mod resolution;
pub mod tour;
pub use resolution::DynamicResolution;
mod sprites;
mod tiles;
pub use roxlap_scene::VoxelSource;
pub use tiles::{TileDelta, TiledSprites, VoxelTiles};

pub use aerial::aerial_color;
pub use billboard::{
    BillboardLighting, BillboardMode, BillboardUp,
    actor::{ActorFacing, ActorState, BillboardActorDef},
};
pub use clips::{ClipMetadata, streaming::StreamingInstanceId};
pub use debris::{DebrisImpact, DebrisSystem};
pub use frame_params::{FrameParams, Tint, ViewCutout};
pub use gpu::detail::{DetailStats, PreloadStats};
pub use gpu::upload::{PreparedScene, SceneLoader};
pub use handles::{
    BillboardActorId, CharacterId, SpriteInstanceId, SpriteModelId, StreamingClipId, VoxelClipId,
};
pub use images::{ImageFacing, ImageId, ImagePickHit, ImageSprite, Line3};
pub use light::{DirectionalLight, LightRig, PointLight, SpotLight};
pub use options::{
    Backend, BackendPreference, DitherMode, Feature, PosterizeConfig, RenderError, RenderOptions,
    RenderResolution,
};
pub use particles::{
    CARVE_DEBRIS_CAP, CollisionMode, ConeDef, DEFAULT_MAX_PARTICLES, EmitterId, EmitterShape,
    Particle, ParticleEmitterDef, ParticleSystem, SpawnMode, VelocityDef,
};
pub use picking::{PickHit, Ray};
pub use prepared_sprite::PreparedSpriteModel;
pub use sprites::{DynSpriteTransform, ShadowFlags, SpriteInstanceDesc, SpriteSet, VolumeUnits};

pub use roxlap_formats::character::{Attachment, Character, MeshRef};
pub use roxlap_formats::color::{OverlayColor, Rgb, VoxColor};
/// Animated-GIF → [`VoxelClip`] importer for Doom-style billboard sprites
/// (stage BB). Behind the `gif` feature; see `PORTING-BILLBOARD.md`.
#[cfg(feature = "gif")]
pub use roxlap_formats::gif_import;
pub use roxlap_formats::kfa::KfaSprite;
pub use roxlap_formats::kv6::Kv6;
pub use roxlap_formats::material::{BlendMode, Material};
/// PNG-sequence / APNG → [`VoxelClip`] importer (stage BB). Behind the `png`
/// feature; see `PORTING-BILLBOARD.md`.
#[cfg(feature = "png")]
pub use roxlap_formats::png_import;
pub use roxlap_formats::sprite::Sprite;
pub use roxlap_formats::voxel_clip::{
    DecodeError, DecodedClip, LoopMode, StreamingClip, VoxelClip, VoxelFrame,
};
pub use roxlap_gpu::{
    AerialFog, DensityField, GpuBackends, GpuInitError, GpuInitStage, GpuRendererSettings,
    PowerPreference, SceneUploadProgress, ShaderLoader, ShaderStage, VolumetricLight,
};
// Re-exported so hosts can name the [`SceneRenderer::new`] bounds
// without adding a direct `raw-window-handle` dependency of their own.
pub use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
// Re-exported so hosts feed [`SceneRenderer::paint_egui`] from the exact
// egui version the renderer was built against (`hud` feature).
#[cfg(feature = "hud")]
pub use egui;

use billboard::{BillboardRec, actor::BillboardActor};
use character::CharInstance;
use clips::{RegisteredClip, players::ClipPlayer, streaming::StreamingClipState};
use cpu::CpuBackend;
use glam::{DVec3, Vec3};
use gpu::GpuBackend;
use handles::{EpochSlotMap, InstanceSlotMap};
use images::ImageSlotMap;
use roxlap_core::{Camera, camera_math, opticast::OpticastSettings, sky::Sky};
use roxlap_formats::material::MaterialTable;
use roxlap_scene::Scene;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

/// Type-erased display handle stored by the CPU backend's softbuffer
/// surface. `raw-window-handle` implements `HasDisplayHandle` for
/// `Arc<H>` (`H: ?Sized`), and the bare trait object implements its
/// own object-safe trait — so `Arc<W>` coerces to `Arc<DynDisplay>`
/// for any provider `W`.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) type DynDisplay = dyn HasDisplayHandle + Send + Sync + 'static;

/// Type-erased window handle counterpart to [`DynDisplay`].
#[cfg(not(target_arch = "wasm32"))]
pub(crate) type DynWindow = dyn HasWindowHandle + Send + Sync + 'static;

/// Backend-agnostic scene bookkeeping the facade owns once, so the
/// backends can't drift apart.
///
/// Backends receive `&SceneState` where they need it (the render
/// passes); the truly divergent reactions (CPU flipbook draw, GPU
/// instance-buffer/model-id writes, device palette mirror) stay in the
/// backends behind small `apply_*` hooks.
pub(crate) struct SceneState {
    /// Global voxel-material palette (TV stage): per-voxel material
    /// ids resolve to opacity + blend mode here. The CPU compositor
    /// reads it live each frame; the GPU mirrors it to device
    /// palettes when [`materials_dirty`](Self::materials_dirty).
    pub(crate) materials: MaterialTable,
    /// Terrain colour→material map (TV.4) — matching-colour world
    /// voxels render with that material (glass walls, water).
    pub(crate) terrain_materials: Vec<(Rgb, u8)>,
    /// PF.5 — set when `materials` / `terrain_materials` change;
    /// cleared after each `render` (the GPU mirrors device palettes
    /// only then). Starts `true` so the first GPU frame seeds them.
    pub(crate) materials_dirty: bool,
    /// Per **dynamic** instance (parallel to the backends' dynamic
    /// sublist): `Some((clip_index, current_frame))` for a clip
    /// instance, `None` for a plain model instance. The CPU render
    /// picks each instance's flipbook frame from this; the GPU keeps
    /// its instance buffer in sync via the `apply_clip_*` hooks.
    pub(crate) dyn_clip: Vec<Option<(usize, usize)>>,
}

impl Default for SceneState {
    fn default() -> Self {
        Self {
            materials: MaterialTable::new(),
            terrain_materials: Vec::new(),
            materials_dirty: true,
            dyn_clip: Vec::new(),
        }
    }
}

/// World point or basis vector of a [`Camera`], narrowed to `f32`.
fn narrow(v: [f64; 3]) -> Vec3 {
    DVec3::from_array(v).as_vec3()
}

/// `p` in camera space: its `(right, down, forward)` coordinates
/// relative to `pos`.
pub(crate) fn camera_coords(cam: &camera_math::CameraState, p: [f32; 3]) -> [f32; 3] {
    let d = Vec3::from_array(p) - Vec3::from_array(cam.pos);
    [cam.right, cam.down, cam.forward].map(|axis| Vec3::from_array(axis).dot(d))
}

/// Renderer-internal backend; never exposes wgpu or softbuffer types.
/// The GPU variant owns the whole wgpu device/queue/pipelines, so
/// it's boxed to keep the enum small.
enum BackendImpl {
    // Both variants boxed so the enum stays small regardless of which
    // backend's state is larger (clippy::large_enum_variant).
    Cpu(Box<CpuBackend>),
    Gpu(Box<GpuBackend>),
}

/// Owned logical scene, with no GUI. Move this to a bounded worker queue
/// and call [`CapturedFrame::read`] there to avoid waiting on the render thread.
#[cfg(not(target_arch = "wasm32"))]
pub enum CapturedFrame {
    /// CPU pixels are already available.
    Cpu(Vec<u32>, u32, u32),
    /// A frame in flight, independent of subsequent renders and resizes.
    Gpu(roxlap_gpu::FrameReadback),
}

#[cfg(not(target_arch = "wasm32"))]
impl CapturedFrame {
    /// Return the same format as [`SceneRenderer::take_capture`], waiting for
    /// a pending GPU copy if necessary.
    #[must_use]
    pub fn read(self) -> Option<(Vec<u32>, u32, u32)> {
        match self {
            Self::Cpu(data, w, h) => Some((data, w, h)),
            Self::Gpu(pending) => pending.read(),
        }
    }
}

/// Unified renderer over the CPU and GPU paths. See the crate docs.
pub struct SceneRenderer {
    inner: BackendImpl,
    state: SceneState,
    // Everything below except the images is dropped by `set_sprites`.
    instances: InstanceSlotMap,
    models: EpochSlotMap<SpriteModelId, ()>,
    clips: EpochSlotMap<VoxelClipId, RegisteredClip>,
    clip_players: Vec<ClipPlayer>,
    streaming: EpochSlotMap<StreamingClipId, StreamingClipState>,
    characters: EpochSlotMap<CharacterId, CharInstance>,
    billboards: Vec<BillboardRec>,
    actors: EpochSlotMap<BillboardActorId, BillboardActor>,
    images: ImageSlotMap,
}

impl SceneRenderer {
    /// Current residency and upload counters. Zero on the CPU backend.
    #[must_use]
    pub fn detail_stats(&self) -> DetailStats {
        match &self.inner {
            BackendImpl::Gpu(g) => g.detail_stats(),
            BackendImpl::Cpu(_) => DetailStats::default(),
        }
    }

    /// Prepare opaque terrain, sprites and post-processing on a worker
    /// while drawing an empty scene with the HUD. CPU has no GPU shaders.
    #[must_use]
    pub fn shader_loader(&self) -> Option<ShaderLoader> {
        match &self.inner {
            BackendImpl::Gpu(g) => Some(g.shader_loader()),
            BackendImpl::Cpu(_) => None,
        }
    }

    /// Obtain a window-independent handle for preparing a GPU scene.
    /// CPU rendering reads the scene directly and returns `None`.
    #[must_use]
    pub fn scene_loader(&self) -> Option<SceneLoader> {
        match &self.inner {
            BackendImpl::Gpu(g) => Some(g.scene_loader()),
            BackendImpl::Cpu(_) => None,
        }
    }

    /// Install a completed background upload before the next [`Self::render`].
    /// Returns false without disturbing the current resident if the device,
    /// scene instance or set of rendered grids changed. Normal per-chunk
    /// edits after preparation still reach the next dirty refresh.
    #[must_use]
    pub fn install_prepared(&mut self, scene: &Scene, prepared: PreparedScene) -> bool {
        match &mut self.inner {
            BackendImpl::Gpu(g) => g.install_prepared(scene, prepared),
            BackendImpl::Cpu(_) => false,
        }
    }

    /// Wrap a constructed backend with the facade's (empty) handle
    /// registries — the shared tail of every constructor.
    fn from_backend(inner: BackendImpl) -> Self {
        Self {
            inner,
            state: SceneState::default(),
            instances: InstanceSlotMap::default(),
            models: EpochSlotMap::default(),
            clips: EpochSlotMap::default(),
            clip_players: Vec::new(),
            streaming: EpochSlotMap::default(),
            characters: EpochSlotMap::default(),
            billboards: Vec::new(),
            actors: EpochSlotMap::default(),
            images: ImageSlotMap::default(),
        }
    }

    /// Build a renderer for `window` — any [`raw-window-handle`]
    /// provider (winit, SDL, GLFW, …) in an `Arc`. `size` is the
    /// window's initial physical framebuffer size in pixels; thereafter
    /// the host reports changes via [`Self::resize`]. Passing the size
    /// explicitly keeps the facade decoupled from any one windowing
    /// library's size API.
    ///
    /// Builds the backend [`opts.backend`](RenderOptions::backend)
    /// asks for. Under [`BackendPreference::PreferGpu`] a WGPU-init
    /// failure falls back to the CPU backend with a `warn` through
    /// the [`log`] facade (install a logger like `env_logger` to see
    /// why a machine is software-rendering);
    /// [`BackendPreference::RequireGpu`] turns that failure into an
    /// error instead (QE.7b — headless CI / benchmark rigs must not
    /// silently measure a software render).
    ///
    /// # Errors
    /// [`RenderError::CpuSurface`] — the last-resort softbuffer
    /// context/surface couldn't bind to `window`;
    /// [`RenderError::GpuInit`] — `RequireGpu` and WGPU init failed.
    ///
    /// [`raw-window-handle`]: raw_window_handle
    #[cfg(not(target_arch = "wasm32"))]
    pub fn try_new<W>(
        window: Arc<W>,
        size: (u32, u32),
        opts: &RenderOptions,
    ) -> Result<Self, RenderError>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        Self::try_new_with_progress(window, size, opts, GpuBackends::default(), |_| {})
    }

    /// Like [`Self::try_new`], with a graphics API mask and a callback
    /// before each GPU initialization step. CPU skips these steps.
    ///
    /// # Errors
    /// See [`Self::try_new`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn try_new_with_progress<W>(
        window: Arc<W>,
        size: (u32, u32),
        opts: &RenderOptions,
        backends: GpuBackends,
        report: impl FnMut(GpuInitStage),
    ) -> Result<Self, RenderError>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        Self::try_new_with_diagnostics(window, size, opts, backends, report, |_| {})
    }

    /// Like [`Self::try_new_with_progress`], also reporting why automatic GPU
    /// selection fell back to the CPU before opening the software surface.
    /// Explicit CPU and GPU-only requests never call `fallback`.
    ///
    /// # Errors
    /// See [`Self::try_new`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn try_new_with_diagnostics<W>(
        window: Arc<W>,
        size: (u32, u32),
        opts: &RenderOptions,
        backends: GpuBackends,
        report: impl FnMut(GpuInitStage),
        fallback: impl FnOnce(&GpuInitError),
    ) -> Result<Self, RenderError>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        // QE-C6 — resolve `ROXLAP_*` env overrides once, here, and
        // thread plain options into the backends (no env reads below).
        let opts = &env_config::EnvOverrides::from_env().applied(opts);
        if opts.backend != BackendPreference::Cpu {
            match GpuBackend::new(window.clone(), size, opts, backends, report) {
                Ok(g) => return Ok(Self::from_backend(BackendImpl::Gpu(Box::new(g)))),
                Err(e) if opts.backend == BackendPreference::RequireGpu => {
                    return Err(RenderError::GpuInit(e));
                }
                Err(e) => {
                    log::warn!("GPU init failed ({e}); falling back to the CPU renderer");
                    fallback(&e);
                }
            }
        }
        let cpu = CpuBackend::try_new(window, size, opts)?;
        Ok(Self::from_backend(BackendImpl::Cpu(Box::new(cpu))))
    }

    /// Infallible [`Self::try_new`]: **panics** if even the CPU
    /// software surface can't be created — the convenient default for
    /// demos and tools, where "no window surface at all" has no
    /// meaningful recovery. Games that want to show their own error UI
    /// call [`try_new`](Self::try_new).
    ///
    /// # Panics
    /// When [`Self::try_new`] returns [`RenderError::CpuSurface`].
    #[cfg(not(target_arch = "wasm32"))]
    #[must_use]
    pub fn new<W>(window: Arc<W>, size: (u32, u32), opts: &RenderOptions) -> Self
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        match Self::try_new(window, size, opts) {
            Ok(r) => r,
            Err(e) => panic!("SceneRenderer::new: {e} (use try_new to handle this)"),
        }
    }

    /// wasm/WebGPU build-time entry: build a renderer over an HTML
    /// `canvas`. `size` is the canvas's initial framebuffer size in
    /// pixels; the host reports later changes via [`Self::resize`].
    ///
    /// Async because the browser drives wgpu's adapter/device requests
    /// through its event loop — `await` it inside a
    /// `wasm_bindgen_futures::spawn_local` task. Selects the GPU
    /// (WebGPU) backend when `opts.backend` asks for GPU and WebGPU is
    /// available (`RequireGpu` degrades to `PreferGpu` here — no
    /// `Result` channel in the async wasm constructor);
    /// otherwise (no WebGPU, or init failed) it falls back to the CPU
    /// opticast path presented through a WebGL2 blit on the same canvas.
    /// **Never fails** — the message is logged to the browser console.
    #[cfg(target_arch = "wasm32")]
    pub async fn new_from_canvas_async(
        canvas: web_sys::HtmlCanvasElement,
        size: (u32, u32),
        opts: &RenderOptions,
    ) -> Self {
        // QE-C6 mirror of the native path; on wasm every override is
        // `None` (no process environment), so this is a plain copy.
        let opts = &env_config::EnvOverrides::from_env().applied(opts);
        if opts.backend != BackendPreference::Cpu {
            // `SurfaceTarget::Canvas` moves the canvas into wgpu, so the
            // GPU attempt gets a clone — the CPU fallback keeps the
            // original if WebGPU init fails.
            match GpuBackend::new_async(canvas.clone(), size, opts).await {
                Ok(g) => return Self::from_backend(BackendImpl::Gpu(Box::new(g))),
                Err(e) => {
                    web_sys::console::warn_1(
                        &format!("roxlap-render: WebGPU init failed ({e}); using the CPU renderer")
                            .into(),
                    );
                }
            }
        }
        Self::from_backend(BackendImpl::Cpu(Box::new(CpuBackend::new_from_canvas(
            &canvas, size, opts,
        ))))
    }

    /// Upload one persistent world-space gas volume. Subsequent uploads of
    /// the same dimensions reuse the texture. Pass `None` on scene exit.
    /// Returns false on CPU or for invalid geometry or slice length, leaving
    /// any existing field unchanged. See [`DensityField`] for the pixel format.
    pub fn set_density_field(&mut self, field: Option<DensityField<'_>>) -> bool {
        match &mut self.inner {
            BackendImpl::Gpu(g) => g.set_density_field(field),
            BackendImpl::Cpu(_) => false,
        }
    }

    /// Which backend was selected.
    #[must_use]
    pub fn backend(&self) -> Backend {
        match self.inner {
            BackendImpl::Cpu(_) => Backend::Cpu,
            BackendImpl::Gpu(_) => Backend::Gpu,
        }
    }

    /// Whether the active backend supports `feature` (QE.7a) — the
    /// queryable form of the parity table on [`Feature`]. Methods on
    /// the "❌" side stay callable and degrade to documented no-ops;
    /// use this to pick a strategy up front (e.g. photo mode: capture
    /// vs "not available on this platform").
    #[must_use]
    pub fn supports(&self, feature: Feature) -> bool {
        let gpu = matches!(self.inner, BackendImpl::Gpu(_));
        match feature {
            Feature::Capture => {
                // GPU capture is a blocking readback — native only.
                !gpu || cfg!(not(target_arch = "wasm32"))
            }
            Feature::SkyPanorama
            | Feature::CarveActiveSprite
            | Feature::VolumetricLight
            | Feature::DensityField => gpu,
            // Translucency landed on BOTH backends in the TV stage
            // (TV.3 sprites / TV.6 terrain, GPU visually verified);
            // QE.7a shipped this table stale — saying `!gpu` — and the
            // author re-confirmed the GPU paths before this fix.
            Feature::TranslucentSpriteMaterials | Feature::TranslucentTerrain => true,
            Feature::FreePickDepth => !gpu,
        }
    }

    /// The GPU adapter description when on the GPU backend, else
    /// `None`.
    #[must_use]
    pub fn adapter_info(&self) -> Option<&str> {
        match &self.inner {
            BackendImpl::Gpu(g) => Some(g.adapter_info()),
            BackendImpl::Cpu(_) => None,
        }
    }

    /// Whether the GPU backend uses a CPU rasterizer such as WARP or llvmpipe.
    /// False for integrated GPUs and for Roxlap's own CPU backend.
    #[must_use]
    pub fn is_software_adapter(&self) -> bool {
        matches!(&self.inner, BackendImpl::Gpu(g) if g.is_software_adapter())
    }

    /// `true` when this renderer runs on modest hardware: the CPU
    /// backend, or a GPU adapter that is not a discrete card
    /// (integrated / software / virtual). A hint for hosts to pick a
    /// lighter default render resolution — never consulted internally.
    #[must_use]
    pub fn is_low_power(&self) -> bool {
        match &self.inner {
            BackendImpl::Cpu(_) => true,
            BackendImpl::Gpu(g) => g.low_power(),
        }
    }

    /// Upload an equirectangular sky panorama (RGBA8, `w×h`) for the
    /// GPU marcher's sky sampling. No-op on the CPU backend, which
    /// samples the [`Sky`] passed in each [`FrameParams`] instead.
    pub fn set_sky_panorama(&mut self, rgba: &[u8], w: u32, h: u32) {
        if let BackendImpl::Gpu(g) = &mut self.inner {
            g.set_sky_panorama(rgba, w, h);
        }
    }

    /// CA.5 — runtime override of the GPU scene-LOD scan distance
    /// ([`RenderOptions::gpu_mip_scan_dist`]): a chunk entered at
    /// world-t `t` marches at mip `floor(log2(max(t, d) / d))`. A
    /// distant tele/iso camera (the cutaway "deck view") otherwise
    /// coarsens the whole scene by camera distance — raise this to
    /// keep it at mip 0 out to the working range, and restore the
    /// previous value ([`Self::gpu_mip_scan_dist`]) when leaving the
    /// view. No-op on the CPU backend (its per-grid LOD is driven by
    /// [`roxlap_scene::LodThresholds`] instead).
    pub fn set_gpu_mip_scan_dist(&mut self, dist: f32) {
        if let BackendImpl::Gpu(g) = &mut self.inner {
            g.set_mip_scan_dist(dist);
        }
    }

    /// CA.5 — the current GPU scene-LOD scan distance (see
    /// [`Self::set_gpu_mip_scan_dist`]); the construction-time value
    /// until overridden. `0.0` on the CPU backend.
    #[must_use]
    pub fn gpu_mip_scan_dist(&self) -> f32 {
        match &self.inner {
            BackendImpl::Gpu(g) => g.mip_scan_dist(),
            BackendImpl::Cpu(_) => 0.0,
        }
    }

    /// Follow a window resize. CPU resizes its framebuffer lazily, so
    /// this only matters to the GPU swapchain — but it's safe to call
    /// for both.
    pub fn resize(&mut self, width: u32, height: u32) {
        on_backend!(&mut self.inner, b => b.resize(width, height));
    }

    /// Set the logical (fixed) render resolution (RP.0). The scene marches at
    /// the resolved logical size and is nearest-upscaled to the window, so the
    /// raycaster's cost — and thus FPS — stops depending on the window size.
    /// [`RenderResolution::Native`] (the default) keeps `logical == window`
    /// and is byte-identical to pre-RP rendering. Takes effect from the next
    /// [`render`](Self::render).
    pub fn set_render_resolution(&mut self, res: RenderResolution) {
        on_backend!(&mut self.inner, b => b.set_render_resolution(res));
    }

    /// Set the supersampling factor (RP.1). `1` = off; `2` marches `2×2`
    /// samples per logical pixel and box-downfilters back before the upscale,
    /// anti-aliasing the retro grid. Clamped to `1..=4`. The marcher then runs
    /// at `logical_dims × factor` — predictable cost, independent of the window
    /// size. Takes effect from the next [`render`](Self::render).
    pub fn set_ssaa(&mut self, factor: u8) {
        on_backend!(&mut self.inner, b => b.set_ssaa(factor));
    }

    /// The resolution the raycaster actually runs at this frame —
    /// `logical_dims × ssaa` (RP.1). Reflects the most recent window size,
    /// [`RenderResolution`], and SSAA factor.
    #[must_use]
    pub fn render_dims(&self) -> (u32, u32) {
        on_backend!(&self.inner, b => b.render_dims())
    }

    /// Set the reduced-palette posterize post (RP.2), or `None` to disable it
    /// (the default — RP.0/RP.1 paths verbatim). Quantization runs at the
    /// logical resolution in the resolve step, after the SSAA downfilter and
    /// before the nearest upscale, with the configured dither. Takes effect
    /// from the next [`render`](Self::render).
    pub fn set_posterize(&mut self, cfg: Option<PosterizeConfig>) {
        on_backend!(&mut self.inner, b => b.set_posterize(cfg));
    }

    /// The logical (fixed) render-target size resolved against the current
    /// window size, per the active [`RenderResolution`].
    #[must_use]
    pub fn logical_dims(&self) -> (u32, u32) {
        on_backend!(&self.inner, b => b.logical_dims())
    }

    /// One-call per-frame animation tick (QE.1b): drives **every**
    /// facade-owned animated collection, so no
    /// clip freezes and no billboard stays unfaced. Call once per frame before [`render`](Self::render):
    ///
    /// 1. [`advance_voxel_clips`](Self::advance_voxel_clips) —
    ///    auto-playing flipbook + streaming clip players;
    /// 2. every live character — skeleton + clip attachments (the
    ///    all-characters sweep of
    ///    [`advance_character`](Self::advance_character));
    /// 3. [`update_billboard_actors`](Self::update_billboard_actors) —
    ///    actor direction/state clips + camera facing;
    /// 4. [`face_billboards_to`](Self::face_billboards_to) — plain
    ///    billboard instances.
    ///
    /// The fine-grained methods stay public for hosts that need a
    /// custom per-entity `dt` (slow-motion on one character) or their
    /// own ordering — `tick` is the "do the right thing" default and
    /// is exactly equivalent to calling them in the order above.
    /// KFA sprites driven via
    /// [`update_kfa_poses`](Self::update_kfa_poses) remain a separate
    /// call (they mutate host-owned skeletons).
    pub fn tick(&mut self, camera: &Camera, dt: f64) {
        self.advance_voxel_clips(dt);
        self.advance_characters(dt);
        self.update_billboard_actors(camera, dt);
        self.face_billboards_to(camera);
    }

    /// Composite `scene` from `camera` with `frame` params into the
    /// backend's frame buffer — **without presenting**. The CPU backend
    /// fills sky + runs the opticast compositor into an owned buffer;
    /// the GPU backend uploads/refreshes the scene, runs the compute
    /// marcher + sprite pass, and acquires (but does not present) the
    /// swapchain frame.
    ///
    /// Finish the frame with exactly one of [`present`](Self::present)
    /// (no overlay) or `paint_egui` (`hud` feature; UI overlay).
    /// Calling `render` again without finishing drops the pending frame.
    pub fn render(&mut self, scene: &mut Scene, camera: &Camera, frame: &FrameParams) {
        on_backend!(&mut self.inner, b => b.render(scene, camera, frame, &self.state));
        // The GPU mirrored its device palettes this frame if it needed
        // to; the CPU reads the table live. Either way the change flag
        // is consumed.
        self.state.materials_dirty = false;
    }

    /// Reuse the last GPU scene before drawing fresh overlays and presenting.
    /// Only call this when the camera, world, lighting and sprites are unchanged.
    /// This skips animation and uploads. Grids with streamed detail and
    /// unfinished terrain uploads still need a full render.
    ///
    /// If this returns false (including on CPU), call [`Self::render`] instead.
    pub fn redraw_last_scene(&mut self, scene: &Scene) -> bool {
        match &mut self.inner {
            BackendImpl::Gpu(g) => g.redraw_last_scene(scene),
            BackendImpl::Cpu(_) => false,
        }
    }

    /// Mirror the rendered 3D scene horizontally before display. The flip is
    /// applied *before* any egui overlay, so the UI stays upright while the
    /// viewport un-mirrors — a fix for the engine's left-handed render.
    /// Supported on both backends (CPU reverses the framebuffer rows; GPU
    /// mirrors the scene blit + line/image overlays). Picking/projection are
    /// unchanged, so a host that flips must mirror its cursor X (`width - x`)
    /// for ray casts.
    pub fn set_flip_x(&mut self, flip: bool) {
        on_backend!(&mut self.inner, b => b.set_flip_x(flip));
    }

    /// Present the frame [`render`](Self::render) composited, with no UI
    /// overlay. Pairs with `render`; use `paint_egui` (`hud` feature)
    /// instead to overlay an egui UI before presenting.
    pub fn present(&mut self) {
        on_backend!(&mut self.inner, b => b.present());
    }

    /// Block until the active backend has finished all in-flight work, ready
    /// for a clean teardown. On the GPU backend this drains the device queue
    /// and releases any acquired-but-unpresented swapchain frame; on the CPU
    /// backend it is a no-op (nothing is in flight).
    ///
    /// Call this at shutdown **before dropping the renderer and its window**,
    /// so the GPU device/surface tear down with no commands queued and no
    /// half-presented frame. Skipping it (or dropping the window first) can
    /// leave the driver/compositor showing stale buffers after an exit — the
    /// "leftover triangles / flicker" symptom of an unclean shutdown.
    pub fn wait_idle(&mut self) {
        on_backend!(&mut self.inner, b => b.wait_idle());
    }

    /// Composite `scene` and return a [`Frame`] guard — the type-state
    /// form of the `render → overlays → present`/`paint_egui` protocol
    /// (QE-B6), which the split calls enforce by documentation only.
    /// With the guard, misuse is unrepresentable: overlays can only be
    /// drawn on a live frame (with the camera it was rendered with —
    /// the guard holds it), presenting consumes the guard so a double
    /// present can't compile, and *dropping* an unfinished frame
    /// presents it — a bare `renderer.frame(..);` shows the frame.
    ///
    /// ```ignore
    /// renderer
    ///     .frame(&mut scene, &camera, &params)
    ///     .draw_lines(&gizmo)
    ///     .present(); // or .paint_egui(..); or just drop it
    /// ```
    ///
    /// The split [`render`](Self::render) / [`present`](Self::present)
    /// calls remain available for hosts that need custom control flow
    /// between the stages.
    pub fn frame(&mut self, scene: &mut Scene, camera: &Camera, params: &FrameParams) -> Frame<'_> {
        self.render(scene, camera, params);
        Frame {
            renderer: self,
            camera: *camera,
            finished: false,
        }
    }

    /// Overlay an egui UI on the frame [`render`](Self::render)
    /// composited, then present it (`hud` feature). The host runs egui
    /// itself (e.g. `egui` + `egui-winit`) and passes the tessellated
    /// `jobs` ([`egui::Context::tessellate`]) and the per-frame
    /// `textures` delta from [`egui::FullOutput`]; `pixels_per_point` is
    /// the UI scale (`ctx.pixels_per_point()`).
    ///
    /// The delta is only borrowed: call `textures_delta.clear()` on your
    /// [`egui::FullOutput`] afterwards, or egui asserts in debug builds
    /// when it is dropped.
    ///
    /// The GPU backend paints via `egui-wgpu`; the CPU backend
    /// software-rasterises the tessellation into its framebuffer. Use
    /// this **instead of** [`present`](Self::present) — both finish the
    /// frame.
    #[cfg(feature = "hud")]
    pub fn paint_egui(
        &mut self,
        jobs: &[egui::ClippedPrimitive],
        textures: &egui::TexturesDelta,
        pixels_per_point: f32,
    ) {
        on_backend!(&mut self.inner, b => b.paint_egui(jobs, textures, pixels_per_point));
    }

    /// Request that a frame be captured for
    /// [`take_capture`](Self::take_capture) — screenshots, photo
    /// modes, golden tests. Works on **both** backends. CPU: the next
    /// [`render`](Self::render) copies its composited framebuffer.
    /// GPU: arms [`take_capture`](Self::take_capture) to read back the
    /// most recent frame.
    pub fn request_capture(&mut self) {
        on_backend!(&mut self.inner, b => b.request_capture());
    }

    /// Consume [`Self::request_capture`] after presentation and enqueue the
    /// readback without waiting. The CPU backend hands over its snapshot.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn defer_capture(&mut self) -> Option<CapturedFrame> {
        match &mut self.inner {
            BackendImpl::Cpu(c) => c
                .take_capture()
                .map(|(data, w, h)| CapturedFrame::Cpu(data, w, h)),
            BackendImpl::Gpu(g) => g.defer_capture().map(CapturedFrame::Gpu),
        }
    }

    /// Take the captured frame as packed `0x00RRGGBB` pixels +
    /// dimensions (the **logical** resolution on GPU —
    /// post-SSAA/posterize, pre-upscale), or `None` if no capture was
    /// requested / nothing rendered yet. The GPU readback blocks like
    /// [`pick_depth`](Self::pick_depth) — a hotkey path, not
    /// per-frame — and returns `None` on wasm (WebGPU can't block).
    pub fn take_capture(&mut self) -> Option<(Vec<u32>, u32, u32)> {
        on_backend!(&mut self.inner, b => b.take_capture())
    }
}

/// A frame in flight (QE-B6) — returned by [`SceneRenderer::frame`].
/// Overlays draw into the composited frame with the camera it was
/// rendered with; exactly one present happens, by [`Self::present`] /
/// `paint_egui` (`hud` feature) or on drop.
pub struct Frame<'r> {
    renderer: &'r mut SceneRenderer,
    /// The camera the frame composited with — overlays must use it.
    camera: Camera,
    finished: bool,
}

impl Frame<'_> {
    /// Draw world-space overlay lines (see
    /// [`SceneRenderer::draw_lines`]); chainable.
    #[must_use = "the frame must still be presented (or dropped)"]
    pub fn draw_lines(self, lines: &[Line3]) -> Self {
        let cam = self.camera;
        self.renderer.draw_lines(&cam, lines);
        self
    }

    /// Draw 2D image-sprite quads (see
    /// [`SceneRenderer::draw_images`]); chainable.
    #[must_use = "the frame must still be presented (or dropped)"]
    pub fn draw_images(self, images: &[ImageSprite]) -> Self {
        let cam = self.camera;
        self.renderer.draw_images(&cam, images);
        self
    }

    /// Present with no UI overlay. Consuming — a second present
    /// cannot compile.
    pub fn present(mut self) {
        self.finish();
    }

    /// Overlay a tessellated egui UI, then present (`hud` feature) —
    /// see [`SceneRenderer::paint_egui`] for the arguments. Consuming.
    #[cfg(feature = "hud")]
    pub fn paint_egui(
        mut self,
        jobs: &[egui::ClippedPrimitive],
        textures: &egui::TexturesDelta,
        pixels_per_point: f32,
    ) {
        self.finished = true;
        self.renderer.paint_egui(jobs, textures, pixels_per_point);
    }

    fn finish(&mut self) {
        if !self.finished {
            self.finished = true;
            self.renderer.present();
        }
    }
}

impl Drop for Frame<'_> {
    /// An unfinished frame presents itself — forgetting to present is
    /// not representable.
    fn drop(&mut self) {
        self.finish();
    }
}

#[cfg(test)]
mod tests;
