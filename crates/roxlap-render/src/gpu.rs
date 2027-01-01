//! GPU backend — `roxlap-gpu` compute marcher.
//!
//! Owns the [`GpuRenderer`] plus the `Scene`→GPU bridge: the scene upload, the
//! per-frame dirty-chunk refresh, and the per-grid world→grid-local
//! camera transform. The host hands a `Scene` + world `Camera`; this
//! backend keeps GPU residency in sync and marches it.
//!
//! Streaming/edits stay the host's job (it mutates the `Scene` before
//! calling render); this backend only *observes* chunk versions to
//! decide what to re-upload.

pub(crate) mod detail;
mod grids;
mod sprites;
pub(crate) mod upload;

use crate::{FrameParams, Line3, RenderOptions, images::QuadDraw};
#[cfg(not(target_arch = "wasm32"))]
use crate::{HasDisplayHandle, HasWindowHandle};
use glam::{DVec3, IVec3};
use grids::grid_local_camera;
use roxlap_core::Camera;
use roxlap_gpu::{
    GpuInitError, GpuRenderer, GpuSceneResident, SceneView, SpriteFog, SpriteInstance,
    SpriteModelRegistry,
};
use roxlap_scene::{GridId, Scene};
use sprites::ModelTemplate;
use std::collections::HashMap;
use upload::{PreparedScene, SceneLoader, rendered_ids};

/// Chunk width for signed cell coordinates.
const CS_XY_I: i32 = roxlap_scene::CHUNK_SIZE_XY as i32;

/// Unpack a `0x00RRGGBB` packed colour (the framebuffer / `FrameParams`
/// convention) into `[R, G, B]` bytes.
pub(super) fn unpack_rgb(packed: u32) -> [u8; 3] {
    [
        ((packed >> 16) & 0xff) as u8,
        ((packed >> 8) & 0xff) as u8,
        (packed & 0xff) as u8,
    ]
}

pub(crate) struct GpuBackend {
    gpu: GpuRenderer,
    /// Whole-scene residency; `None` until the first non-empty render.
    /// Has no grids if none of the scene's grids can be drawn.
    resident: Option<GpuSceneResident>,
    /// Lazily-built `grid_count == 0` resident used for the sprite-only
    /// path (a scene with no grids but with sprites — e.g. an asset
    /// viewer). Lets `render_scene` fill the sky background + far depth
    /// and run the sprite pass without any voxel grids. Kept separate
    /// from [`resident`](Self::resident) (which stays `None` for empty
    /// scenes) so [`upload_scene`](Self::upload_scene) still re-runs and
    /// picks up grids added later.
    empty_resident: Option<GpuSceneResident>,
    /// Grid ids in upload order — index = per-grid camera slot.
    grid_ids: Vec<GridId>,
    /// FW.3 — `(fog grid, mask version, resident slot)`
    /// last uploaded, so the mask is re-packed + re-uploaded only when
    /// one of those changes (and cleared when `FrameParams::fow` goes
    /// away / the grid isn't resident). `None` = no fog mask resident.
    last_fog: Option<(GridId, u64, usize)>,
    /// Sorted raw grid ids of the scene the [`resident`](Self::resident)
    /// was last built for. A scene switch swaps the whole grid set; when
    /// this no longer matches the incoming scene the resident is stale and
    /// gets rebuilt — otherwise the previous scene's grids (e.g. the World
    /// scene's ship) would ghost into a gridless scene. (The CPU backend
    /// renders straight from the scene each frame, so it can't go stale.)
    resident_scene_grids: Vec<u32>,
    /// Which scene value the resident was built from. A replacement scene
    /// can reuse the same grid ids and chunk versions as the one it
    /// replaces; without this its unedited chunks would never re-upload
    /// and the old geometry would stay on screen.
    resident_scene: Option<roxlap_scene::SceneInstance>,
    /// Per-grid record of what the resident scene last synced (QE.3b —
    /// one struct with its invariants documented in place, replacing
    /// two parallel vectors whose update rules lived only in comments).
    /// Parallel to [`grid_ids`](Self::grid_ids).
    sync: Vec<GridSync>,
    /// First grid offered the shared upload budget next frame.
    next_upload_grid: usize,
    skipped: upload::Skipped,
    detail: detail::Cache,
    /// Instanced sprite registry + the uploaded instance list; `None`
    /// until [`set_sprites`](Self::set_sprites).
    sprite_registry: Option<SpriteModelRegistry>,
    sprite_instances: Vec<SpriteInstance>,
    /// GPU.10 KFA — the registry model id of each limb, in instance order.
    kfa_limb_models: Vec<u32>,
    /// Index into [`sprite_instances`] where the KFA limb instances
    /// begin (static [`SpriteSet`] instances occupy `[0, kfa_base)`).
    kfa_base: usize,
    /// What a new instance of each host model starts with.
    templates: Vec<ModelTemplate>,
    /// Count of dynamically added instances (see [`Self::add_dyn_instance_posed`]),
    /// which occupy the tail of [`sprite_instances`] after the static set +
    /// KFA limbs. Their base index is `sprite_instances.len() - dyn_count`.
    dyn_count: usize,
    /// Registered animated voxel clips: per clip, one registry LOD-chain
    /// id per frame (the flipbook, VCL.2). A clip instance is a regular
    /// dynamic instance whose `model_id` we swap between these chains.
    clips: Vec<Vec<u32>>,
    /// GPU.12 incremental — registry LOD-chain id per static
    /// [`SpriteSet::models`] index (built in [`set_sprites`]), so
    /// [`update_sprite_model`](Self::update_sprite_model) can map a host
    /// model index to its chain for a single-model re-upload.
    sprite_model_ids: Vec<u32>,
    /// Registry model id the `G`-carve edits + its next z-layer.
    carve_model_id: Option<u32>,
    carve_z: u32,
    /// `true` once the host uploads a real sky panorama via
    /// [`set_sky_panorama`](Self::set_sky_panorama). Until then the
    /// backend mirrors [`FrameParams::sky_color`] into a 1×1 sky
    /// texture each render so the GPU sky matches the CPU's flat sky
    /// (the engine otherwise samples a default grey panorama).
    host_sky_set: bool,
    /// Last `sky_color` auto-uploaded under the parity path above —
    /// re-uploads the 1×1 texture only when it changes.
    auto_sky_color: Option<u32>,
    /// Max dirty chunks installed per frame in [`Self::refresh_dirty`].
    /// Bounds the streaming upload spike: a frame that would otherwise
    /// decompress + upload a whole batch of newly-streamed chunks at once
    /// (a multi-hundred-ms freeze) installs at most this many and lets the
    /// rest ride the next frames (refresh runs every frame). `u32::MAX`
    /// (env `ROXLAP_GPU_CHUNK_BUDGET=0`) restores the old unbounded path.
    chunk_upload_budget: u32,
    /// Flush the device staging pool every this-many frame uploads while
    /// registering a flipbook clip ([`Self::add_voxel_clip`]): an N-frame
    /// flipbook (or many clips at once) would otherwise stage N volumes of
    /// `write_buffer`s before the next submit and exhaust the pool (#4).
    /// `u32::MAX` (env `ROXLAP_GPU_CLIP_BUDGET=0`) restores the unbounded
    /// path. (Streaming clips upload one model, so they never hit this.)
    clip_upload_budget: u32,
    /// CPU shadow copy of each uploaded image (`rgba`, `w`, `h`), keyed by
    /// the [`ImageId`] `roxlap-gpu` hands back. The GPU texture isn't read
    /// back, so `pick_image`'s alpha test samples this instead. Indexed by
    /// id (resized on demand); a dropped slot is `None`.
    image_pixels: Vec<Option<(Vec<u8>, u32, u32)>>,
    /// Set when [`Self::set_dyn_instance_transform`] mutates a dynamic
    /// instance's pose; [`Self::render`] flushes all pending poses to the
    /// device once (full ordered slice) and clears it. Coalesces a whole
    /// frame's per-instance updates into one upload (avoids O(n²)).
    transforms_dirty: bool,
    /// GPU scene-grid LOD scan distance (world units; GPU.11.1). QE.2a:
    /// seeded from [`RenderOptions::gpu_mip_scan_dist`] (env
    /// `ROXLAP_GPU_MIP_SCAN_DIST` overrides at construction) instead of
    /// arriving through every `FrameParams`.
    mip_scan_dist: f32,
    /// QE.7a - armed by `request_capture`; `take_capture` then reads
    /// back the most recent frame (and disarms).
    capture_armed: bool,
    capture_images: Option<(roxlap_gpu::GpuLineCamera, Vec<roxlap_gpu::GpuImageQuad>)>,
}

/// What the GPU resident has synced from one grid (QE.3b): the
/// per-chunk upload watermark plus the quiet-frame counter, updated
/// together so they can't drift.
struct GridSync {
    /// `chunk_idx → last-uploaded version` for the dirty poll.
    chunk_versions: HashMap<IVec3, u64>,
    /// PF.13 (H9) — [`Grid::mutation_counter`] value as of the last
    /// **complete** `refresh_dirty` pass. A matching live counter means
    /// nothing changed since, so the O(chunks) version poll +
    /// stale-eviction scan are skipped. Holds `u64::MAX` (never a live
    /// counter right after upload) until the first full pass, and is
    /// NOT advanced when a pass is cut short by the upload budget or a
    /// failed refresh — a budget-deferred chunk must keep the scans
    /// alive.
    complete_at: u64,
    /// Finish a pass before re-enqueuing the chunks just uploaded. Only
    /// addresses wait in the queue, so subsequent edits coalesce in Grid.
    waiting: std::collections::VecDeque<IVec3>,
    round_at: u64,
}

impl GridSync {
    fn new(grid: &roxlap_scene::Grid) -> Self {
        Self {
            // Raw imports may omit version-zero chunks. They are already
            // resident, and a second refresh would unmap their warm pages.
            chunk_versions: grid
                .chunk_indices()
                .map(|&at| (at, grid.chunk_version(at)))
                .collect(),
            complete_at: u64::MAX,
            waiting: std::collections::VecDeque::new(),
            round_at: grid.mutation_counter(),
        }
    }

    fn current(&self, grid: &roxlap_scene::Grid) -> bool {
        self.complete_at == grid.mutation_counter()
    }

    // Release before installing. A moving window can reuse its outgoing
    // payloads immediately, even when the frame has a zero upload budget.
    fn recycle(&mut self, grid: &roxlap_scene::Grid, mut evict: impl FnMut(IVec3)) -> usize {
        let before = self.chunk_versions.len();
        self.chunk_versions.retain(|at, _| {
            let present = grid.has_chunk(*at);
            if !present {
                evict(*at);
            }
            present
        });
        before - self.chunk_versions.len()
    }

    // A new chunk needs a full install. For known chunks pad the edit by
    // one more column to cover every column remip_bbox may have rewritten.
    fn dirty_rect(&self, at: IVec3, extent: Option<roxlap_scene::DirtyExtent>) -> Option<[i32; 4]> {
        let roxlap_scene::DirtyExtent::Bbox(lo, hi) = extent? else {
            return None;
        };
        self.chunk_versions
            .contains_key(&at)
            .then(|| [lo.x - 1, lo.y - 1, hi.x + 1, hi.y + 1])
    }

    fn pending(&mut self, grid: &roxlap_scene::Grid, budget: u32) -> (Vec<(IVec3, u64)>, bool) {
        if self.waiting.is_empty() {
            self.round_at = grid.mutation_counter();
            self.waiting.extend(
                grid.chunk_indices()
                    .copied()
                    .filter(|at| self.chunk_versions.get(at) != Some(&grid.chunk_version(*at))),
            );
        }
        let mut batch = Vec::new();
        while batch.len() < budget as usize {
            let Some(at) = self.waiting.pop_front() else {
                break;
            };
            if grid.has_chunk(at) {
                batch.push((at, grid.chunk_version(at)));
            }
        }
        // Earlier uploads may have changed again while this pass drained.
        let complete = self.waiting.is_empty() && self.round_at == grid.mutation_counter();
        (batch, complete)
    }
}

/// An upload budget as stored: the `0 = unbounded` public convention
/// mapped to `u32::MAX` so the per-frame counters can compare plainly.
/// Env-vs-option resolution happened upstream (`env_config`, QE-C6).
fn budget_value(raw: u32) -> u32 {
    if raw == 0 { u32::MAX } else { raw }
}

impl GpuBackend {
    pub(crate) fn set_density_field(&mut self, field: Option<crate::DensityField<'_>>) -> bool {
        self.gpu.set_density_field(field)
    }

    /// Backend-agnostic field seeding shared by the native + wasm
    /// constructors, given an already-initialised [`GpuRenderer`].
    fn from_gpu(gpu: GpuRenderer, opts: &RenderOptions) -> Self {
        let mut gpu = gpu;
        // QE.8 — sprite mip-LOD threshold (projected mip-0 voxel size,
        // screen px, below which the pass steps to a coarser mip).
        gpu.set_sprite_lod_px(opts.gpu_sprite_lod_px);
        Self {
            gpu,
            resident: None,
            empty_resident: None,
            grid_ids: Vec::new(),
            last_fog: None,
            resident_scene_grids: Vec::new(),
            resident_scene: None,
            sync: Vec::new(),
            next_upload_grid: 0,
            skipped: upload::Skipped::default(),
            detail: detail::Cache::default(),
            sprite_registry: None,
            sprite_instances: Vec::new(),
            kfa_limb_models: Vec::new(),
            kfa_base: 0,
            templates: Vec::new(),
            dyn_count: 0,
            clips: Vec::new(),
            sprite_model_ids: Vec::new(),
            carve_model_id: None,
            carve_z: 0,
            host_sky_set: false,
            auto_sky_color: None,
            chunk_upload_budget: budget_value(opts.gpu_chunk_upload_budget),
            clip_upload_budget: budget_value(opts.gpu_clip_upload_budget),
            image_pixels: Vec::new(),
            transforms_dirty: false,
            mip_scan_dist: opts.gpu_mip_scan_dist,
            capture_armed: false,
            capture_images: None,
        }
    }

    /// Native: block on the async wgpu init against a window handle.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn new<W>(
        window: std::sync::Arc<W>,
        size: (u32, u32),
        opts: &RenderOptions,
        backends: crate::GpuBackends,
        report: impl FnMut(crate::GpuInitStage),
    ) -> Result<Self, GpuInitError>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        let gpu =
            GpuRenderer::new_blocking_with_progress(window, size, opts.gpu, backends, report)?;
        Ok(Self::from_gpu(gpu, opts))
    }

    /// wasm/WebGPU: await the async wgpu init against an HTML canvas.
    /// The browser drives the adapter/device futures through its event
    /// loop, so there's no blocking wrapper here.
    #[cfg(target_arch = "wasm32")]
    pub(crate) async fn new_async(
        canvas: web_sys::HtmlCanvasElement,
        size: (u32, u32),
        opts: &RenderOptions,
    ) -> Result<Self, GpuInitError> {
        let gpu = GpuRenderer::new_from_canvas(canvas, size, opts.gpu).await?;
        Ok(Self::from_gpu(gpu, opts))
    }

    /// QE.7a — arm the next [`Self::take_capture`].
    pub(crate) fn request_capture(&mut self) {
        self.capture_images = None;
        self.capture_armed = true;
    }

    /// QE.7a — blocking colour readback of the most recent frame at
    /// the logical resolution, `0x00RRGGBB`. `None` when not armed via
    /// [`Self::request_capture`], before the first render, or on wasm
    /// (WebGPU's poll can't block the browser thread).
    pub(crate) fn take_capture(&mut self) -> Option<(Vec<u32>, u32, u32)> {
        #[cfg(target_arch = "wasm32")]
        {
            self.capture_armed = false;
            self.capture_images = None;
            None
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.defer_capture()?.read()
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn defer_capture(&mut self) -> Option<roxlap_gpu::FrameReadback> {
        if !std::mem::take(&mut self.capture_armed) {
            return None;
        }
        match self.capture_images.take() {
            Some((cam, images)) => self.gpu.stage_frame_with_images(&cam, &images),
            None => self.gpu.stage_frame_pixels(),
        }
    }

    pub(crate) fn adapter_info(&self) -> &str {
        self.gpu.adapter_info()
    }

    pub(crate) fn low_power(&self) -> bool {
        self.gpu.low_power()
    }

    pub(crate) fn is_software_adapter(&self) -> bool {
        self.gpu.is_software_adapter()
    }

    /// World-t depth at window pixel `(x, y)` from the last frame (for
    /// screen→world picking). See [`SceneRenderer::pick_depth`].
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn pick_depth(&self, x: u32, y: u32) -> Option<f32> {
        // RP.0 — map the window pixel to the render-target (logical) grid the
        // depth buffer is stored at.
        let (rx, ry) = crate::picking::window_to_render(
            (x, y),
            self.gpu.surface_dims(),
            self.gpu.render_dims(),
        )?;
        self.gpu.read_depth_pixel(rx, ry)
    }

    /// wasm (PW.1): one-frame-latency async pick — WebGPU has no
    /// blocking readback, so this call SUBMITS the readback for
    /// `(x, y)` and returns the latest COMPLETED pick: usually `None`
    /// on the first call and the value on the next (which may
    /// correspond to the previously requested pixel). Hosts poll —
    /// call it again next frame. The CPU fallback picks synchronously.
    #[cfg(target_arch = "wasm32")]
    pub(crate) fn pick_depth(&self, x: u32, y: u32) -> Option<f32> {
        let (rx, ry) = crate::picking::window_to_render(
            (x, y),
            self.gpu.surface_dims(),
            self.gpu.render_dims(),
        )?;
        self.gpu.read_depth_pixel_async(rx, ry)
    }

    /// World-space view ray for pixel `(x, y)` under the GPU marcher's
    /// projection. See [`SceneRenderer::pixel_ray`].
    pub(crate) fn pixel_ray(&self, camera: &Camera, x: f64, y: f64) -> Option<[f64; 3]> {
        let (rx, ry) = self.window_to_render_f(x, y);
        self.gpu
            .pixel_ray(camera.right, camera.down, camera.forward, rx, ry)
    }

    /// Map a window (native) pixel to the render-target (logical) grid.
    /// Identity under `RenderResolution::Native`.
    fn window_to_render_f(&self, x: f64, y: f64) -> (f64, f64) {
        crate::picking::rescale_pixel(x, y, self.gpu.surface_dims(), self.gpu.render_dims())
    }

    pub(crate) fn window_dims(&self) -> (u32, u32) {
        self.gpu.surface_dims()
    }

    pub(crate) fn resize(&mut self, width: u32, height: u32) {
        self.gpu.resize(width, height);
    }

    /// RP.0 — set the logical render resolution. Converts the facade policy
    /// to the engine's mirror enum.
    pub(crate) fn set_render_resolution(&mut self, res: crate::RenderResolution) {
        let g = match res {
            crate::RenderResolution::Native => roxlap_gpu::RenderResolution::Native,
            crate::RenderResolution::Fixed { w, h } => roxlap_gpu::RenderResolution::Fixed { w, h },
            crate::RenderResolution::Scale(f) => roxlap_gpu::RenderResolution::Scale(f),
        };
        self.gpu.set_render_resolution(g);
    }

    /// RP.1 — set the supersampling factor.
    pub(crate) fn set_ssaa(&mut self, factor: u8) {
        self.gpu.set_ssaa(factor);
    }

    /// RP.2 — set (or clear) the reduced-palette posterize post. Converts the
    /// facade config to the engine's flat uniform representation.
    pub(crate) fn set_posterize(&mut self, cfg: Option<crate::PosterizeConfig>) {
        let g = cfg.map(|c| roxlap_gpu::PosterizeGpu {
            levels: [
                u32::from(c.levels_r),
                u32::from(c.levels_g),
                u32::from(c.levels_b),
            ],
            dither: match c.dither {
                crate::DitherMode::None => 0,
                crate::DitherMode::Bayer4x4 => 1,
                crate::DitherMode::BlueNoise => 2,
            },
        });
        self.gpu.set_posterize(g);
    }

    /// RP.0 — the logical (retro) grid size before the upscale.
    pub(crate) fn logical_dims(&self) -> (u32, u32) {
        self.gpu.logical_dims()
    }

    /// RP.1 — the resolution the scene marches at (`logical × ssaa`).
    pub(crate) fn render_dims(&self) -> (u32, u32) {
        self.gpu.render_dims()
    }

    /// Upload a sky panorama for the GPU shader's sky sampling.
    pub(crate) fn set_sky_panorama(&mut self, rgba: &[u8], w: u32, h: u32) {
        self.gpu.set_sky_panorama(rgba, w, h);
        // The host owns the sky now — stop mirroring `sky_color`.
        self.host_sky_set = true;
    }

    /// CA.5 — runtime scene-LOD scan-distance override (the render
    /// path re-pushes `mip_scan_dist` to the device every frame, so
    /// this takes effect on the next render).
    pub(crate) fn set_mip_scan_dist(&mut self, dist: f32) {
        self.mip_scan_dist = dist;
    }

    /// CA.5 — the current scene-LOD scan distance.
    pub(crate) fn mip_scan_dist(&self) -> f32 {
        self.mip_scan_dist
    }

    /// FW.3 — pack + upload the fog-of-war mask for the twin grid named
    /// by `FrameParams::fow` (or clear it), version-gated. The gate key is
    /// `(grid, mask_version, slot_index)` — every
    /// input the packed bytes depend on:
    /// - `mask_version` — the mask contents (fades bump it);
    /// - `slot_index` — the twin's per-grid camera slot (baked into
    ///   `FOG_GRID`; shifts on a scene switch / grid add-remove).
    ///
    /// Falls back to a DISABLED mask (LIVE — every cell shown) rather
    /// than an all-Hidden one when the twin has no residency hint or is
    /// not resident: a fog grid the GPU can't place must render normally,
    /// not vanish. A previously-uploaded mask is cleared in both cases,
    /// and a lost twin warns once.
    fn sync_fog_mask(&mut self, scene: &Scene, frame: &FrameParams) {
        let Some((gid, fow)) = frame.fow else {
            self.clear_fog_mask();
            return;
        };
        let slot = self.grid_ids.iter().position(|g| *g == gid);
        let hint = scene.grid(gid).and_then(|g| g.gpu_residency_hint);
        // The mask needs both a resident slot AND a placement bbox; without
        // either the GPU can't apply it → show the grid LIVE (clear).
        let (Some(slot), Some((oc, dims))) = (slot, hint) else {
            if slot.is_none() {
                Self::warn_fog_grid_not_resident();
            }
            self.clear_fog_mask();
            return;
        };
        let key = (gid, fow.mask_version(), slot);
        if self.last_fog == Some(key) {
            return;
        }
        let (origin_cell, w, h) = (
            glam::IVec2::new(oc[0] * CS_XY_I, oc[1] * CS_XY_I),
            dims[0] * roxlap_scene::CHUNK_SIZE_XY,
            dims[1] * roxlap_scene::CHUNK_SIZE_XY,
        );
        let mask = fow.gpu_mask(origin_cell, w, h);
        let words = roxlap_gpu::fow::pack_fog_mask(&roxlap_gpu::fow::FogMask {
            grid_index: u32::try_from(slot).unwrap_or(0),
            origin_cell: mask.origin_cell,
            width: mask.width,
            height: mask.height,
            cell_span: mask.cell_span,
            decks: &mask.decks,
            active_deck: mask.active_deck,
            memory_dim: mask.memory_dim,
            memory_desaturate: mask.memory_desaturate,
            unseen_occludes: mask.unseen_occludes,
            cells: &mask.cells,
        });
        self.gpu.set_fog_mask(&words);
        self.last_fog = Some(key);
    }

    /// FW.3 — upload the disabled dummy mask if one is currently resident,
    /// clearing the version gate. Idempotent.
    fn clear_fog_mask(&mut self) {
        if self.last_fog.take().is_some() {
            self.gpu.set_fog_mask(&[]);
        }
    }

    /// FW.3 — the replacement for the removed FW.2 "GPU ignores fow"
    /// guard: `FrameParams::fow` names a grid that is not in the GPU
    /// resident set (wrong `GridId`, or the twin was filtered out of the
    /// upload), so its fog won't render. Warn once instead of silently
    /// dropping it.
    fn warn_fog_grid_not_resident() {
        use std::sync::atomic::{AtomicBool, Ordering};
        static WARNED: AtomicBool = AtomicBool::new(false);
        if !WARNED.swap(true, Ordering::Relaxed) {
            log::warn!(
                "FrameParams::fow names a grid that is not GPU-resident — its \
                 fog-of-war will not render (the grid renders LIVE). Check the \
                 GridId, or that the twin is not render-excluded from the upload."
            );
        }
    }

    /// Mirror the CPU path's flat sky + distance fog onto the GPU from
    /// the per-frame [`FrameParams`]. The GPU marcher samples its own
    /// sky *texture* (default grey) and carries its own fog state, so
    /// without this the GPU diverges from the CPU's `sky_color` /
    /// `fog_color` every frame. Skips the sky mirror once the host has
    /// uploaded a real panorama.
    fn sync_sky_and_fog(&mut self, frame: &FrameParams) {
        if !self.host_sky_set && self.auto_sky_color != Some(frame.sky_color.0) {
            let [r, g, b] = unpack_rgb(frame.sky_color.0);
            self.gpu.set_sky_panorama(&[r, g, b, 0xff], 1, 1);
            self.auto_sky_color = Some(frame.sky_color.0);
        }

        // Config-driven fog, matching the CPU/DDA path (which reads the
        // pool's fog state): on iff `fog_max_scan_dist > 0`, a linear
        // ramp from t=0 to that distance toward `fog_color`. Off ⇒ a huge
        // far ≈ no fog. The host (e.g. the scene demo) drives the fog
        // colour/distance via `FrameParams`.
        let far = if frame.fog_max_scan_dist > 0 {
            frame.fog_max_scan_dist as f32
        } else {
            1.0e30
        };
        let [r, g, b] = unpack_rgb(frame.fog_color.0);
        let color = [
            f32::from(r) / 255.0,
            f32::from(g) / 255.0,
            f32::from(b) / 255.0,
        ];
        // near = 0 + linear curve (matched in the shader) = the CPU LUT
        // / DDA `clamp(t / far)` blend.
        self.gpu.set_fog(color, 0.0, far);
        self.gpu
            .set_aerial_fog(frame.aerial_fog.filter(|_| frame.fog_max_scan_dist > 0));
    }

    /// The view cutout as a cone around the focus, or `None` if the focus is
    /// behind the near plane. An angle doesn't depend on the supersampling.
    fn cutout_cone(
        &self,
        camera: &Camera,
        frame: &FrameParams,
    ) -> Option<roxlap_gpu::GpuViewCutout> {
        let cutout = frame.view_cutout?;
        let (width, height) = self.gpu.logical_dims();
        let fov_y = frame.fov_y_rad();
        if width == 0 || height == 0 || fov_y <= 0.0 {
            return None;
        }
        let focus = DVec3::from_array(cutout.focus_world.map(f64::from));
        let depth = DVec3::from_array(camera.forward).dot(focus - DVec3::from_array(camera.pos));
        // In logical pixels, like the radius.
        let focal = (f64::from(height) * 0.5 / f64::from((fov_y * 0.5).tan())) as f32;
        if depth < crate::frame_params::CUTOUT_NEAR_Z || focal <= 0.0 {
            return None;
        }
        let (tan_outer, tan_inner) =
            crate::frame_params::cutout_cone_tans(cutout.radius_px, cutout.feather_px, focal);
        Some(roxlap_gpu::GpuViewCutout {
            tan_outer,
            tan_inner,
            margin: cutout.margin.max(0.0),
        })
    }

    pub(crate) fn render(
        &mut self,
        scene: &mut Scene,
        camera: &Camera,
        frame: &FrameParams,
        shared: &crate::SceneState,
    ) {
        self.capture_images = None;
        // CPU/GPU parity: mirror the frame's flat sky + fog onto the GPU
        // (which carries its own sky texture + fog state).
        self.sync_sky_and_fog(frame);
        self.gpu
            .set_projected_sun(frame.projected_sun.map(|s| s.gpu_params()));

        // WT.2 — forward this frame's full-screen tint to the resolve
        // pass in the quantized wire form (`Tint::quantized` folds
        // strength-0 to None, same as the CPU backend — one fold, one
        // place).
        self.gpu
            .set_tint(frame.tint.and_then(crate::Tint::quantized));

        self.gpu.set_view_cutout(self.cutout_cone(camera, frame));

        // Drop a resident built for a different scene (a scene switch swaps
        // the whole grid set). Without this the previous scene's grids —
        // e.g. the World scene's ship saucer — ghost into a gridless scene,
        // since `refresh_dirty` only walks the resident's own grid ids.
        if self.resident.is_some() && !self.resident_matches_scene(scene) {
            self.resident = None;
        }

        if self.resident.is_some() && (self.skipped.may_fit(scene) || !self.refresh_dirty(scene)) {
            // Repack with the new chunk bounds and colour capacities.
            self.resident = None;
        }
        self.stream_detail(scene, camera.pos.into());

        // FW.3 — upload the fog-of-war mask for the twin grid (or clear
        // it). AFTER `stream_detail` so `self.grid_ids` is current — the
        // header bakes the twin's per-grid SLOT index, which shifts on a
        // scene switch / grid add-remove.
        self.sync_fog_mask(scene, frame);

        // Flush any dynamic-instance pose changes accumulated this frame
        // via `set_dyn_instance_transform` in a single device upload (the
        // full ordered slice), coalescing N per-instance setters into one.
        // The per-frame cull re-reads the new `cull` data, so no extra GPU
        // work beyond this write.
        if self.transforms_dirty {
            self.gpu
                .update_sprite_instance_transforms(&self.sprite_instances);
            self.transforms_dirty = false;
        }

        // GPU scene-LOD knob (GPU.11.1) — construction-time since QE.2a
        // (`RenderOptions::gpu_mip_scan_dist` / env override).
        self.gpu.set_scene_mip_scan_dist(self.mip_scan_dist);

        // Per-face grid shading (voxlap setsideshades) — the scene-DDA
        // pass darkens a hit voxel's brightness by the hit face's shade,
        // matching the CPU rasteriser. With a flat (un-baked) brightness
        // byte it's pure runtime side-shading; with baked light it
        // stacks, exactly as voxlap does. Default [0;6] = no shading.
        self.gpu.set_scene_side_shades(frame.side_shades);

        // DL — translate this frame's world-space LightRig into each grid's
        // local frame and hand it to the GPU. Only the GPU scatters in air.
        self.sync_lights(scene, frame);
        self.gpu.set_volumetric_light(frame.volumetric_light);

        // TV — mirror the global voxel-material palette to the sprite pass
        // and the terrain palette + colour→material map to the scene pass
        // (glass/water as world geometry). PF.5 — only when something
        // actually changed (materials are effectively static at runtime).
        if shared.materials_dirty {
            self.gpu.set_sprite_materials(&shared.materials);
            self.gpu
                .set_scene_terrain_materials(&shared.materials, &shared.terrain_materials);
        }

        // Sprites render flat-lit (identity `kv6colmul`, the GPU default)
        // to match the CPU backend's clean-room DDA sprite raycaster —
        // the voxlap directional `sprite_colmul` shading is not used.

        let cameras = self.grid_cameras(scene, camera);
        // XS.3 — per-grid world transforms (parallel to `cameras`) so the
        // scene shader can lift a shadow ray to world space and test it
        // against every grid (cross-grid shadows).
        let grid_world = self.grid_world_transforms(scene, frame.view_cutout.as_ref());
        // Sprites are world-space, so they project through the world
        // camera (identity transform), not any grid-local one. Without
        // this the GPU sprite pass used `cameras[0]` and shifted every
        // instance by grid 0's origin/rotation.
        let sprite_camera = grid_local_camera(glam::DQuat::IDENTITY, DVec3::ZERO, camera);
        // QE.2a — both backends project from `frame.settings`: one FOV,
        // one scan budget, no per-backend desync.
        let fov_y = frame.fov_y_rad();
        let outer_steps = frame.gpu_outer_steps();
        // FW.4 — fog-of-war sprite hide: the SHARED `FogSpriteCull`
        // (same rule as the CPU path — review perf #2) gives the GPU cull
        // a per-instance world-centre test. `cull_key` folds in the
        // Visible-set `sprite_epoch` (NOT the fade-bumped `mask_version`
        // — review perf #1) + the fog grid's transform (review #4), and
        // is never 0 (reserved for "no fog" — review #3).
        let fow_cull = crate::fow_cull::FogSpriteCull::resolve(scene, frame.fow);
        let fog_version = fow_cull
            .as_ref()
            .map_or(0, crate::fow_cull::FogSpriteCull::cull_key);
        let fog_closure = fow_cull
            .as_ref()
            .map(|c| move |center: [f32; 3]| c.hides(center));
        let sprite_fog = fog_closure.as_ref().map(|hidden| SpriteFog {
            hidden,
            version: fog_version,
        });
        let view = |scene| SceneView {
            scene,
            cameras: &cameras,
            grid_world: &grid_world,
            world_camera: &sprite_camera,
            fov_y_rad: fov_y,
            max_outer_steps: outer_steps,
        };
        if let Some(resident) = &self.resident {
            self.gpu.render_scene(&view(resident), sprite_fog);
        } else if !self.sprite_instances.is_empty() || self.gpu.has_density_field() {
            // Sprite-only scene (no voxel grids — e.g. an asset/model
            // viewer). Render through a zero-grid resident so the scene
            // pass fills the sky background + far depth and the sprite
            // pass composites the models over it (CPU/GPU parity). The
            // sky comes from the 1×1 auto-sky (= `frame.sky_color.0`), so
            // the background matches the CPU backend.
            let empty = self.empty_resident.get_or_insert_with(|| {
                let info = roxlap_gpu::SceneUpload { grids: Vec::new() };
                GpuSceneResident::upload(self.gpu.device(), &info)
            });
            let view = SceneView {
                cameras: &[],
                grid_world: &[],
                ..view(empty)
            };
            // A sprite-only scene has no voxel fog grid → no fog test.
            self.gpu.render_scene(&view, None);
        } else {
            // Truly empty (no grids, no sprites) — clear to colour
            // (deferred, so a HUD can still be painted over it).
            self.gpu.render_clear_deferred();
        }
    }

    pub(crate) fn redraw_last_scene(&mut self, scene: &Scene) -> bool {
        self.capture_images = None;
        // Streamed detail and predictive loads need their per-frame pump.
        // On regular grids, let budgeted edits drain before reusing a frame.
        self.detail.stats.capacity == 0
            && self.resident_matches_scene(scene)
            && self
                .grid_ids
                .iter()
                .zip(&self.sync)
                .all(|(&id, sync)| scene.grid(id).is_some_and(|grid| sync.current(grid)))
            && self.gpu.redraw_last_scene()
    }

    /// Present the frame `render` composited, with no UI overlay.
    pub(crate) fn present(&mut self) {
        self.gpu.present();
    }

    /// Drain in-flight GPU work before teardown (see
    /// [`SceneRenderer::wait_idle`](crate::SceneRenderer::wait_idle)).
    pub(crate) fn wait_idle(&mut self) {
        self.gpu.wait_idle();
    }

    /// Horizontal scene flip — mirrors the marched scene + line/image
    /// overlays on present, leaving egui upright.
    pub(crate) fn set_flip_x(&mut self, flip: bool) {
        self.gpu.set_flip_x(flip);
    }

    /// Draw depth-tested world-space line segments over the pending frame
    /// (L3.2). Converts the facade [`Line3`]s + world `camera` to the GPU
    /// line types and runs the `roxlap-gpu` line pipeline, which projects
    /// the endpoints (marcher pinhole), expands them to screen quads, and
    /// composites with a `LoadOp::Load` pass. Depth-tested lines are
    /// occluded by nearer marched geometry (euclidean `best_t`).
    pub(crate) fn draw_lines(&mut self, camera: &Camera, lines: &[Line3]) {
        if lines.is_empty() {
            return;
        }
        let cam = roxlap_gpu::GpuLineCamera {
            pos: camera.pos.map(|v| v as f32),
            right: camera.right.map(|v| v as f32),
            down: camera.down.map(|v| v as f32),
            forward: camera.forward.map(|v| v as f32),
        };
        let glines: Vec<roxlap_gpu::GpuLine> = lines
            .iter()
            .map(|l| {
                // 0xAARRGGBB → straight RGBA in 0..=1 (alpha = over-blend).
                let a = ((l.color.0 >> 24) & 0xff) as f32 / 255.0;
                let r = ((l.color.0 >> 16) & 0xff) as f32 / 255.0;
                let g = ((l.color.0 >> 8) & 0xff) as f32 / 255.0;
                let b = (l.color.0 & 0xff) as f32 / 255.0;
                roxlap_gpu::GpuLine {
                    a: DVec3::from_array(l.a).as_vec3().to_array(),
                    b: DVec3::from_array(l.b).as_vec3().to_array(),
                    color: [r, g, b, a],
                    width_px: l.width_px,
                    depth_test: l.depth_test,
                }
            })
            .collect();
        self.gpu.draw_lines_deferred(&cam, &glines);
    }

    /// Upload (or replace) an RGBA8 image-sprite texture, keeping a CPU
    /// shadow copy so `pick_image`'s alpha test can sample it (the GPU
    /// texture isn't read back).
    /// Returns the SLOT the image landed in; the facade owns the
    /// generational handle. Input is facade-validated.
    pub(crate) fn upload_image(&mut self, rgba: &[u8], width: u32, height: u32) -> Option<usize> {
        let id = self.gpu.upload_image(rgba, width, height)?;
        if id >= self.image_pixels.len() {
            self.image_pixels.resize_with(id + 1, || None);
        }
        self.image_pixels[id] = Some((rgba.to_vec(), width, height));
        Some(id)
    }

    /// Release a previously uploaded image-sprite texture.
    pub(crate) fn drop_image(&mut self, slot: usize) {
        self.gpu.drop_image(slot);
        if let Some(s) = self.image_pixels.get_mut(slot) {
            *s = None;
        }
    }

    /// Source `(width, height)` of an uploaded image, for `pick_image`.
    pub(crate) fn image_dims(&self, slot: usize) -> Option<(u32, u32)> {
        self.image_pixels
            .get(slot)
            .and_then(Option::as_ref)
            .map(|(_, w, h)| (*w, *h))
    }

    /// Alpha byte of texel `(tx, ty)` from the shadow copy; `0` for an
    /// unknown id / out-of-range texel.
    pub(crate) fn image_alpha_at(&self, slot: usize, tx: u32, ty: u32) -> u8 {
        let Some(Some((rgba, w, h))) = self.image_pixels.get(slot) else {
            return 0;
        };
        if tx >= *w || ty >= *h {
            return 0;
        }
        let idx = ((ty * w + tx) * 4 + 3) as usize;
        rgba.get(idx).copied().unwrap_or(0)
    }

    /// Project a world point to window pixels under the marcher's
    /// projection. See [`SceneRenderer::project_point`].
    pub(crate) fn project_point(&self, camera: &Camera, world: [f32; 3]) -> Option<(f32, f32)> {
        let (px, py) = self.gpu.project_point(
            camera.pos.map(|v| v as f32),
            camera.right.map(|v| v as f32),
            camera.down.map(|v| v as f32),
            camera.forward.map(|v| v as f32),
            world,
        )?;
        // RP.0 — the marcher projects into the RENDER grid, and the caller
        // is placing something over the window (this is `pixel_ray` run
        // backwards, and that takes window pixels).
        Some(self.render_to_window_f(px, py))
    }

    /// Map a render-target (logical) pixel back to the window it is
    /// blitted to. The inverse of [`Self::window_to_render_f`]; identity
    /// under `RenderResolution::Native`.
    fn render_to_window_f(&self, x: f32, y: f32) -> (f32, f32) {
        let (wx, wy) = crate::picking::rescale_pixel(
            f64::from(x),
            f64::from(y),
            self.gpu.render_dims(),
            self.gpu.surface_dims(),
        );
        (wx as f32, wy as f32)
    }

    /// Draw world-space 2D image sprites over the pending frame — the
    /// textured-quad sibling of [`Self::draw_lines`]. Converts the
    /// facade-resolved [`QuadDraw`]s + world `camera` to the GPU image
    /// types and runs the `roxlap-gpu` image pipeline (perspective-correct
    /// UV, manual depth test against the marched `best_t`).
    pub(crate) fn draw_images(&mut self, camera: &Camera, quads: &[QuadDraw], in_scene: bool) {
        if quads.is_empty() {
            return;
        }
        let cam = roxlap_gpu::GpuLineCamera {
            pos: camera.pos.map(|v| v as f32),
            right: camera.right.map(|v| v as f32),
            down: camera.down.map(|v| v as f32),
            forward: camera.forward.map(|v| v as f32),
        };
        let gquads: Vec<roxlap_gpu::GpuImageQuad> = quads
            .iter()
            .map(|q| {
                // 0xAARRGGBB tint → straight RGBA in 0..=1.
                let a = ((q.tint.0 >> 24) & 0xff) as f32 / 255.0;
                let r = ((q.tint.0 >> 16) & 0xff) as f32 / 255.0;
                let g = ((q.tint.0 >> 8) & 0xff) as f32 / 255.0;
                let b = (q.tint.0 & 0xff) as f32 / 255.0;
                roxlap_gpu::GpuImageQuad {
                    corners: q.corners,
                    image: q.image,
                    tint: [r, g, b, a],
                    depth_test: q.depth_test,
                    alpha_cutoff: q.alpha_cutoff,
                }
            })
            .collect();
        self.gpu.draw_images_deferred(&cam, &gquads);
        if in_scene && self.capture_armed {
            if let Some((_, images)) = &mut self.capture_images {
                images.extend(gquads);
            } else {
                self.capture_images = Some((cam, gquads));
            }
        }
    }

    /// Overlay egui on the pending frame, then present (`hud` feature).
    #[cfg(feature = "hud")]
    pub(crate) fn paint_egui(
        &mut self,
        jobs: &[egui::ClippedPrimitive],
        textures: &egui::TexturesDelta,
        pixels_per_point: f32,
    ) {
        self.gpu.paint_egui(jobs, textures, pixels_per_point);
    }

    fn resident_matches_scene(&self, scene: &Scene) -> bool {
        self.resident_scene == Some(scene.instance())
            && self.resident_scene_grids == rendered_ids(scene)
    }

    pub(crate) fn shader_loader(&self) -> roxlap_gpu::ShaderLoader {
        self.gpu.shader_loader()
    }

    pub(crate) fn scene_loader(&self) -> SceneLoader {
        SceneLoader {
            device: self.gpu.device().clone(),
            queue: self.gpu.queue().clone(),
            scan: self.mip_scan_dist,
        }
    }

    pub(crate) fn install_prepared(&mut self, scene: &Scene, prepared: PreparedScene) -> bool {
        if !prepared.matches(self.gpu.device(), scene) {
            return false;
        }
        self.install(prepared);
        true
    }

    fn stream_detail(&mut self, scene: &mut Scene, eye: DVec3) {
        if let Some(resident) = self.resident.as_mut() {
            self.detail.advance(
                scene,
                eye,
                self.mip_scan_dist,
                self.gpu.queue(),
                resident,
                &self.sync,
            );
            self.detail.trim(scene);
        } else {
            let prepared = self.scene_loader().prepare_at(scene, eye, |_| {});
            self.install(prepared);
        }
    }

    pub(crate) fn detail_stats(&self) -> detail::DetailStats {
        self.detail.stats
    }

    fn install(&mut self, prepared: PreparedScene) {
        self.resident_scene = Some(prepared.instance);
        self.resident_scene_grids = prepared.rendered;
        self.resident = prepared.resident;
        self.grid_ids = prepared.grid_ids;
        self.sync = prepared.sync;
        self.next_upload_grid = 0;
        self.skipped = prepared.skipped;
        self.detail = prepared.detail;
        // The mask names a grid by its slot, which may now be another grid.
        self.clear_fog_mask();
    }

    /// Recycle stale payloads and upload changes within the frame budget.
    /// A rejected install needs a fresh resident sized for the new grid.
    fn refresh_dirty(&mut self, scene: &mut Scene) -> bool {
        let Some(resident) = self.resident.as_mut() else {
            return true;
        };
        let queue = self.gpu.queue();
        let mut uploaded = 0u32;
        let mut evicted = 0usize;
        let count = self.grid_ids.len();
        let start = self.next_upload_grid;
        for offset in 0..count {
            let index = (start + offset) % count;
            let id = self.grid_ids[index];
            let sync = &mut self.sync[index];
            let Some(grid) = scene.grid_mut(id) else {
                continue;
            };
            let mutations = grid.mutation_counter();
            if sync.current(grid) {
                continue;
            }
            evicted += sync.recycle(grid, |at| {
                resident.evict_chunk(queue, index, at.to_array());
            });
            let remaining = self.chunk_upload_budget.saturating_sub(uploaded);
            let (batch, complete) = sync.pending(grid, remaining);
            if !batch.is_empty() {
                self.next_upload_grid = (index + 1) % count;
            }
            for (at, version) in batch {
                let rect = sync.dirty_rect(at, grid.take_chunk_dirty(at));
                if !upload::refresh(
                    resident,
                    queue,
                    index,
                    at.to_array(),
                    grid.chunk(at).expect("dirty chunk"),
                    rect,
                ) {
                    log::info!("chunk {at} no longer fits, rebuilding scene");
                    return false;
                }
                sync.chunk_versions.insert(at, version);
                uploaded += 1;
            }
            // Only a complete pass can arm the quiet-frame skip.
            if complete {
                sync.complete_at = mutations;
            }
        }
        if uploaded > 8 || evicted > 0 {
            log::debug!("refreshed {uploaded} chunks, evicted {evicted}");
        }
        true
    }
}
