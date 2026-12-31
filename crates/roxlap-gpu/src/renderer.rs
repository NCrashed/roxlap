//! The window renderer: its state, settings and frame loop.

use std::sync::Arc;

use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use roxlap_formats::Rgb;
use roxlap_formats::material::MaterialTable;

use crate::ShaderLoader;
use crate::bindings::{BindGroupCache, dispatch_pixels, screen_pass};
use crate::frame::{DistanceFog, SceneFrame, grid_cameras, pack_side_shades};
use crate::lights::{LightCounts, pack_scene_lights, pack_sprite_lights};
use crate::materials::{Palette, TerrainMaterials};
use crate::overlay::{LINE_NEAR_Z, Overlays};
use crate::pending_pick::AsyncPickState;
use crate::post::{FrameTargets, Grade};
use crate::projected_sun::SunAtlas;
use crate::scene_pass::{SceneInputs, SpriteCasters};
use crate::sky::SkyPanorama;
use crate::sprite_model::{SpriteRegistryResident, VisibleSprites};
use crate::sprite_pass::{SpritePass, sprite_uniform};
use crate::{
    GpuInitError, GpuRendererSettings, GpuViewCutout, PosterizeGpu, RenderResolution, SceneLights,
    SceneView, SpriteFog, VolumetricLight, camera_coords, device,
};

/// WGPU-backed renderer bound to a host window: owns the device, queue,
/// surface and every pass. [`Self::render_scene`] marches the frame,
/// [`Self::present`] shows it. Construct with [`Self::new`] /
/// [`Self::new_blocking`] and fall back to the CPU path on error.
///
/// The window handle is consumed only at construction: wgpu's
/// `Surface<'static>` keeps its own `Arc` clone.
#[expect(clippy::struct_excessive_bools, reason = "independent settings")]
pub struct GpuRenderer {
    pub(crate) surface: wgpu::Surface<'static>,
    pub(crate) surface_config: wgpu::SurfaceConfiguration,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    adapter_info: String,
    device_type: wgpu::DeviceType,
    /// Whether the device grants enough storage buffers per stage for
    /// sprite shadows. Without them sprites are drawn unshadowed.
    sprite_shadows_capable: bool,

    // Host settings.
    clear_colour: [f64; 3],
    pub(crate) flip_x: bool,
    render_res: RenderResolution,
    /// March at the logical size times this, then average down.
    ssaa: u32,
    grade: Grade,
    view_cutout: Option<GpuViewCutout>,
    fog_mask_enabled: bool,
    fog: DistanceFog,
    pub(crate) aerial: [[f32; 4]; 6],
    pub(crate) sprite_lod_px: f32,
    mip_scan_dist: f32,
    side_shades: [[i32; 4]; 2],
    pub(crate) scene_lights: SceneLights,
    pub(crate) volumetric_light: Option<VolumetricLight>,
    terrain: TerrainMaterials,
    pub(crate) sprite_palette: Palette,

    // Passes. The pipelines compile on first use and survive a resize.
    pub(crate) targets: Option<FrameTargets>,
    shaders: ShaderLoader,
    scene_inputs: SceneInputs,
    scene_bind_group: BindGroupCache,
    pub(crate) sky: SkyPanorama,
    pub(crate) projected_sun: SunAtlas,
    pub(crate) sprite_registry: Option<SpriteRegistryResident>,
    pub(crate) sprite_pass: Option<SpritePass>,
    pub(crate) overlays: Overlays,
    /// Lazy-built `egui-wgpu` paint pipeline.
    #[cfg(feature = "hud")]
    pub(crate) egui_renderer: Option<egui_wgpu::Renderer>,

    // What the light buffers hold, `None` once the lights changed. Each
    // pass has its own: the sprite pass may not run for many frames.
    /// Also depends on the grid count, since there is a row per grid.
    pub(crate) scene_light_counts: Option<(u32, LightCounts)>,
    pub(crate) sprite_light_counts: Option<LightCounts>,

    // The current frame.
    /// Acquired but not yet presented, so a host can draw overlays and
    /// its UI between the scene and [`Self::present`].
    pub(crate) pending_frame: Option<(wgpu::SurfaceTexture, wgpu::TextureView)>,
    /// Whether the pending frame drew a scene. A cleared frame leaves an
    /// older scene's depth behind, which overlays must not test against.
    pub(crate) scene_depth_valid: bool,
    /// Zero until the first scene, which picking and overlays check.
    pub(crate) last_fov_y_rad: f32,
    /// Behind a mutex because picking takes `&self`.
    pub(crate) async_pick: std::sync::Mutex<AsyncPickState>,
}

impl GpuRenderer {
    /// Stand up the device + surface + swapchain on `window`. Async
    /// because `wgpu::Adapter`/`Device` requests are.
    ///
    /// `window` is any [`raw-window-handle`] provider (winit, SDL,
    /// GLFW, …) wrapped in an `Arc`; `size` is its initial physical
    /// framebuffer size in pixels — passed explicitly so the renderer
    /// stays decoupled from any one windowing library's size API.
    ///
    /// [`raw-window-handle`]: raw_window_handle
    ///
    /// # Errors
    /// Returns [`GpuInitError`] if surface creation, adapter
    /// selection, device creation or the startup transfer fails. Hosts treat any error as
    /// "fall back to the CPU path".
    pub async fn new<W>(
        window: Arc<W>,
        size: (u32, u32),
        settings: GpuRendererSettings,
    ) -> Result<Self, GpuInitError>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        Self::init(window, size, settings, wgpu::Backends::default(), |_| {}).await
    }

    async fn init<W>(
        window: Arc<W>,
        size: (u32, u32),
        settings: GpuRendererSettings,
        backends: wgpu::Backends,
        mut report: impl FnMut(crate::GpuInitStage),
    ) -> Result<Self, GpuInitError>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        use crate::GpuInitStage;
        report(GpuInitStage::Instance);
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = backends;
        let instance = wgpu::Instance::new(descriptor);
        report(GpuInitStage::Surface);
        let surface = instance.create_surface(window)?;
        report(GpuInitStage::Adapter);
        let (adapter, device, queue) =
            device::open(&instance, Some(&surface), settings, &mut report).await?;
        report(GpuInitStage::Presentation);
        Ok(Self::finish_init(
            &adapter, device, queue, surface, size, settings,
        ))
    }

    /// wasm/WebGPU: build the renderer against an HTML `canvas`. No
    /// `Send + Sync` bound — wgpu's surface/device/queue are `!Send` on
    /// the `+atomics` shared-memory wasm build, and the browser host is
    /// single-threaded (`Rc<RefCell<…>>`). The native generic-`W` entry
    /// (which carries the bound) isn't reachable on wasm.
    ///
    /// Probes for an adapter **before** `create_surface`: on wasm,
    /// creating the surface calls `canvas.getContext("webgpu")`, which
    /// permanently locks the canvas's context type. If we bound it and
    /// then found no adapter, a CPU/WebGL2 fallback on the *same* canvas
    /// (the facade clones the handle, but it's the same DOM element)
    /// would fail with "no webgl2 context". Probing first leaves the
    /// canvas pristine when WebGPU is unavailable.
    ///
    /// # Errors
    /// See [`Self::new`].
    #[cfg(target_arch = "wasm32")]
    pub async fn new_from_canvas(
        canvas: web_sys::HtmlCanvasElement,
        size: (u32, u32),
        settings: GpuRendererSettings,
    ) -> Result<Self, GpuInitError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        // Requesting the device can fail too, so the surface comes last.
        let adapter = device::request_adapter(&instance, None, settings).await?;
        let (device, queue) = device::request_device(&adapter).await?;
        let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas))?;
        Ok(Self::finish_init(
            &adapter, device, queue, surface, size, settings,
        ))
    }

    fn finish_init(
        adapter: &wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        surface: wgpu::Surface<'static>,
        (width, height): (u32, u32),
        settings: GpuRendererSettings,
    ) -> Self {
        let info = adapter.get_info();
        let caps = surface.get_capabilities(adapter);
        let present_mode = device::present_mode(&caps.present_modes, settings.uncapped_present);
        // Under Fifo the frame rate is capped by the display, which hides
        // any change in render time.
        log::info!(
            "present mode {present_mode:?} (available: {:?})",
            caps.present_modes
        );
        let surface_config = wgpu::SurfaceConfiguration {
            color_space: wgpu::SurfaceColorSpace::Auto,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: device::surface_format(&caps.formats),
            width: width.max(1),
            height: height.max(1),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let sprite_shadows_capable = device.limits().max_storage_buffers_per_shader_stage
            >= device::SPRITE_SHADOW_MIN_STORAGE_BUFFERS;
        let terrain = TerrainMaterials::default();
        let mut scene_inputs = SceneInputs::new(&device, sprite_shadows_capable);
        scene_inputs.write_materials(&device, &queue, &terrain);

        let shaders = ShaderLoader::new(&device, surface_config.format, sprite_shadows_capable);
        Self {
            surface,
            surface_config,
            adapter_info: device::describe(&info),
            device_type: info.device_type,
            sprite_shadows_capable,
            clear_colour: settings.clear_colour,
            flip_x: false,
            render_res: RenderResolution::Native,
            ssaa: 1,
            grade: Grade::default(),
            view_cutout: None,
            fog_mask_enabled: false,
            fog: DistanceFog {
                color: [0.66, 0.74, 0.88],
                near: 0.0,
                far: 1.0e30, // off until the host sets a distance
            },
            aerial: [[0.; 4]; 6],
            // Step to a coarser mip only once a voxel is below a pixel,
            // which looks the same as the CPU renderer.
            sprite_lod_px: 1.0,
            mip_scan_dist: 64.0,
            side_shades: [[0; 4]; 2],
            scene_lights: SceneLights::default(),
            volumetric_light: None,
            terrain,
            sprite_palette: Palette::default(),
            targets: None,
            shaders,
            scene_inputs,
            scene_bind_group: BindGroupCache::default(),
            // Mid-grey until the host sets a panorama.
            sky: SkyPanorama::new(&device, &queue, [0x80, 0x80, 0x80, 0xff]),
            projected_sun: SunAtlas::new(&device, 1),
            sprite_registry: None,
            sprite_pass: None,
            overlays: Overlays::default(),
            #[cfg(feature = "hud")]
            egui_renderer: None,
            scene_light_counts: None,
            sprite_light_counts: None,
            pending_frame: None,
            scene_depth_valid: false,
            last_fov_y_rad: 0.0,
            async_pick: std::sync::Mutex::new(AsyncPickState::default()),
            device,
            queue,
        }
    }

    /// Synchronous wrapper for hosts that don't have an async
    /// runtime. Internally `pollster::block_on`s [`Self::new`].
    ///
    /// # Errors
    /// See [`Self::new`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_blocking<W>(
        window: Arc<W>,
        size: (u32, u32),
        settings: GpuRendererSettings,
    ) -> Result<Self, GpuInitError>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        pollster::block_on(Self::new(window, size, settings))
    }

    /// Like [`Self::new_blocking`], with an explicit graphics API mask
    /// and progress reports even before a GPU device exists.
    ///
    /// # Errors
    /// See [`Self::new`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_blocking_with_progress<W>(
        window: Arc<W>,
        size: (u32, u32),
        settings: GpuRendererSettings,
        backends: wgpu::Backends,
        report: impl FnMut(crate::GpuInitStage),
    ) -> Result<Self, GpuInitError>
    where
        W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
    {
        pollster::block_on(Self::init(window, size, settings, backends, report))
    }

    /// Human-readable adapter description — name + backend +
    /// device type. The demo host prints this in the title bar.
    pub fn adapter_info(&self) -> &str {
        &self.adapter_info
    }

    /// `true` when the adapter is NOT a discrete GPU (integrated,
    /// software rasterizer, virtual, unknown) — a hint that hosts
    /// should default to a lighter render resolution.
    pub fn low_power(&self) -> bool {
        self.device_type != wgpu::DeviceType::DiscreteGpu
    }

    /// Whether wgpu classified this adapter as a CPU rasterizer (e.g. WARP).
    pub fn is_software_adapter(&self) -> bool {
        self.device_type == wgpu::DeviceType::Cpu
    }

    /// Borrow the underlying wgpu device — hosts use this to build
    /// chunk uploads (`GpuChunkResident::upload(gpu.device(), …)`).
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// Whether this device can run GPU sprite shadows (it granted
    /// enough storage buffers per shader stage for the cross-pass occupancy
    /// bindings). `false` ⇒ GPU sprites render unshadowed; the CPU backend
    /// always has sprite shadows. Lets the facade/host report the fallback.
    #[must_use]
    pub fn sprite_shadows_capable(&self) -> bool {
        self.sprite_shadows_capable
    }

    /// Borrow the wgpu queue — hosts use this for read-back paths
    /// (`GpuChunkResident::read_voxel_blocking(gpu.device(), gpu.queue(), …)`).
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Mirror the marched scene (and its line/image overlays) horizontally
    /// on present, leaving the egui overlay upright. See `Self::flip_x`.
    pub fn set_flip_x(&mut self, flip: bool) {
        self.flip_x = flip;
    }

    /// Upload a row-major RGBA8 panorama. Voxlap stores elevation
    /// along the width and azimuth along the height. Updating at the
    /// same dimensions reuses the texture and its bindings.
    ///
    /// # Panics
    /// If `rgba.len() != (width * height * 4) as usize`.
    pub fn set_sky_panorama(&mut self, rgba: &[u8], width: u32, height: u32) {
        self.sky
            .upload(&self.device, &self.queue, rgba, width, height);
    }

    /// Set fog RGB (each channel in 0..=1) and the near and far ray
    /// distances in world voxels. The blend is linear by default.
    /// See [`Self::set_aerial_fog`] for height and direction dependence.
    pub fn set_fog(&mut self, color: [f32; 3], near: f32, far: f32) {
        self.fog = DistanceFog {
            color,
            near,
            far: far.max(near + 1.0),
        };
    }

    /// Re-configure the swapchain to a new physical size. Call from
    /// `WindowEvent::Resized`. The next [`Self::render_scene`] draws at
    /// the new size.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        // A swapchain can't be replaced while one of its frames is held.
        self.pending_frame = None;
        self.surface.configure(&self.device, &self.surface_config);
        self.targets = None;
        self.overlays.release_depth();
    }

    /// Set the logical render resolution, from the next
    /// [`Self::render_scene`] on.
    pub fn set_render_resolution(&mut self, res: RenderResolution) {
        self.render_res = res;
    }

    /// Set the supersampling factor (clamped to `1..=4`). `1` = off.
    pub fn set_ssaa(&mut self, factor: u8) {
        self.ssaa = u32::from(factor).clamp(1, 4);
    }

    /// Set (or clear) posterization, applied at the logical resolution.
    pub fn set_posterize(&mut self, cfg: Option<PosterizeGpu>) {
        self.grade.posterize = cfg;
    }

    /// Set (or clear) the full-screen tint: packed `0x00RRGGBB` and a
    /// strength of `0..=255`, where `0` is the same as `None`. The blend
    /// `(c·(255−s) + t·s + 127)/255` is the CPU renderer's integer
    /// expression, so tinted frames match exactly. Applied at the logical
    /// resolution, before posterization.
    pub fn set_tint(&mut self, tint: Option<(u32, u8)>) {
        self.grade.tint = tint.filter(|&(_, strength)| strength > 0);
    }

    /// Set (or clear) the view cutout. Each grid also needs its focus in
    /// [`GridWorldTransform`](crate::GridWorldTransform).
    pub fn set_view_cutout(&mut self, cutout: Option<GpuViewCutout>) {
        self.view_cutout = cutout;
    }

    /// Upload the fog-of-war mask from
    /// [`pack_fog_mask`](crate::fow::pack_fog_mask), or switch it off with
    /// an empty slice. It stays in effect until the next call.
    pub fn set_fog_mask(&mut self, words: &[u32]) {
        self.fog_mask_enabled = words.first().is_some_and(|&flags| flags != 0);
        let off = crate::fow::disabled_fog_mask();
        let words = if words.is_empty() { &off } else { words };
        self.scene_inputs
            .fog_mask
            .write(&self.device, &self.queue, words);
    }

    /// Set the scan distance of terrain LOD in world units. A chunk
    /// entered at distance `t` is marched at mip
    /// `floor(log2(max(t, dist) / dist))`, clamped to its grid's ladder.
    /// `0` disables LOD. Larger values push the coarser mips farther out,
    /// which hides banding along the axes. Default 64, as on the CPU.
    pub fn set_scene_mip_scan_dist(&mut self, dist: f32) {
        self.mip_scan_dist = dist.max(0.0);
    }

    /// Set per-face terrain shading: voxlap's
    /// `setsideshades(top, bot, left, right, up, down)`. Each value, as a
    /// `u8`, is subtracted from the brightness byte of a voxel hit on that
    /// face. `[0; 6]` disables it (the default).
    pub fn set_scene_side_shades(&mut self, s: [i8; 6]) {
        self.side_shades = pack_side_shades(s);
    }

    /// Set the terrain's material palette and which colours use it.
    /// Matching voxels become translucent and/or emissive. The map holds
    /// up to 256 colours.
    pub fn set_scene_terrain_materials(&mut self, table: &MaterialTable, map: &[(Rgb, u8)]) {
        self.terrain = TerrainMaterials::new(table, map);
        self.scene_inputs
            .write_materials(&self.device, &self.queue, &self.terrain);
    }

    /// The size the scene resolves to before the upscale. Equal to
    /// [`Self::surface_dims`] under [`RenderResolution::Native`].
    #[must_use]
    pub fn logical_dims(&self) -> (u32, u32) {
        self.render_res.logical_for(self.surface_dims())
    }

    /// The size the scene is marched at: [`Self::logical_dims`] times the
    /// supersampling factor.
    #[must_use]
    pub fn render_dims(&self) -> (u32, u32) {
        let (w, h) = self.logical_dims();
        (w * self.ssaa, h * self.ssaa)
    }

    /// The window's size in pixels.
    #[must_use]
    pub fn surface_dims(&self) -> (u32, u32) {
        (self.surface_config.width, self.surface_config.height)
    }

    /// Start a frame, or `None` to skip it. An outdated or lost surface is
    /// configured again for the next one.
    fn begin_frame(&mut self) -> Option<(wgpu::SurfaceTexture, wgpu::TextureView)> {
        use wgpu::CurrentSurfaceTexture as C;
        // The host may have skipped presenting. Show that frame instead of
        // dropping it: on Vulkan wgpu never returns a dropped image to the
        // swapchain, and with none left every later frame is skipped.
        self.present();
        let texture = match self.surface.get_current_texture() {
            C::Success(t) | C::Suboptimal(t) => t,
            C::Outdated | C::Lost => {
                self.surface.configure(&self.device, &self.surface_config);
                return None;
            }
            C::Timeout | C::Occluded | C::Validation => return None,
        };
        let view = texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        Some((texture, view))
    }

    // Only the terrain pass is specialized. Sprites use world-space lights
    // and their own shadow and visibility tests.
    fn sun_only(&self, view: &SceneView) -> bool {
        self.scene_lights.enabled
            && self.scene_lights.sun_casts_shadow
            && !self.terrain.translucent
            && !self.fog_mask_enabled
            && self.view_cutout.is_none()
            && view
                .grid_world
                .iter()
                .all(|grid| grid.cutout_focus_z == i32::MIN)
            && !self
                .scene_lights
                .grid_point_lights
                .iter()
                .flatten()
                .any(|light| light.casts_shadow)
    }

    fn ensure_sprite_pass(&mut self) {
        self.sprite_pass.get_or_insert_with(|| {
            let mut pass = SpritePass::new(
                &self.device,
                &self.sprite_palette,
                self.shaders.sprites().clone(),
            );
            pass.write_materials(&self.device, &self.queue, &self.sprite_palette);
            pass
        });
    }

    fn prepare_sprite_pass(&mut self, sprites: Option<VisibleSprites>) -> Option<VisibleSprites> {
        if sprites.is_some() {
            self.ensure_sprite_pass();
            return sprites;
        }
        // The gas can cover the screen even when the sprite bins are empty.
        self.has_density_field().then_some(VisibleSprites {
            count: 0,
            tiles_x: 0,
        })
    }

    /// Replace the scene's gas volume, or clear it with `None`. Returns
    /// false for an invalid layout or extent and keeps the previous field.
    pub fn set_density_field(&mut self, field: Option<crate::DensityField<'_>>) -> bool {
        if field.is_some() {
            self.ensure_sprite_pass();
        }
        self.sprite_pass
            .as_mut()
            .is_none_or(|pass| pass.set_density(&self.device, &self.queue, field))
    }

    /// Whether a gas volume must be drawn even when there are no sprites.
    #[must_use]
    pub fn has_density_field(&self) -> bool {
        self.sprite_pass
            .as_ref()
            .is_some_and(|p| p.density.active())
    }

    /// Draw the grids and sprites of one frame. [`Self::present`] shows
    /// it, after any overlays. `fog` hides sprites the player can't see;
    /// terrain fog comes from [`Self::set_fog_mask`].
    ///
    /// # Panics
    /// If there isn't exactly one camera per grid.
    pub fn render_scene(&mut self, view: &SceneView, fog: Option<SpriteFog>) {
        // A failed acquisition must not make an older image reusable for
        // a new camera or newly edited scene.
        self.scene_depth_valid = false;
        self.last_fov_y_rad = view.fov_y_rad; // picking uses the same projection
        let Some(frame) = self.begin_frame() else {
            return;
        };
        self.prepare_targets();
        let sprites = self.cull_sprites(view, fog);
        let visible = self.prepare_sprite_pass(sprites);
        let shadows = self.scene_lights.needs_shadows();
        let sun_only = self.sun_only(view);

        // Only sprites in view cast, and only this cull knows them.
        let cast = self.sprite_shadows_capable && shadows && sprites.is_some();
        let nodes = self
            .sprite_registry
            .as_mut()
            .filter(|_| cast)
            .and_then(|r| r.shadow_nodes(&self.device, &self.queue))
            .map(|(nodes, count)| (nodes.clone(), count));

        let light_counts = self.upload_scene_lights(view.scene.grid_count);
        let scene_frame = SceneFrame {
            view: *view,
            size: self.render_dims(),
            fog: self.fog,
            aerial: self.aerial,
            mip_scan_dist: self.mip_scan_dist,
            mapped_colours: self.terrain.mapped_colours(),
            side_shades: self.side_shades,
            lights: &self.scene_lights,
            light_counts,
            volume: VolumetricLight::for_frame(
                self.volumetric_light,
                &self.scene_lights,
                view.scene.grid_count,
            ),
            cutout: self.view_cutout,
            sprite_cast_count: nodes.as_ref().map_or(0, |(_, count)| *count),
            projected_sun: self.projected_sun.params,
        };
        let uniform = scene_frame.uniform();
        let (device, queue) = (&self.device, &self.queue);
        self.scene_inputs.write_frame(
            device,
            queue,
            &uniform,
            &grid_cameras(view, &self.scene_lights),
        );

        let targets = self.targets.as_mut().expect("prepared above");
        let march = self.shaders.terrain();
        let casters = self.sprite_registry.as_ref().map(|registry| SpriteCasters {
            registry,
            nodes: nodes.as_ref(),
        });
        let scene_group = self.scene_bind_group.get(
            device,
            "roxlap-gpu scene",
            &march.bgl,
            self.scene_inputs.bindings(
                view.scene,
                &targets.march,
                &self.sky,
                &self.projected_sun,
                casters.as_ref(),
            ),
        );

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("roxlap-gpu scene"),
        });
        dispatch_pixels(
            &mut encoder,
            "roxlap-gpu scene",
            if sun_only {
                march.sun_only(device)
            } else {
                march.select(device, shadows, self.terrain.translucent)
            },
            &scene_group,
            targets.march.size,
        );
        // After the terrain, whose depth the sprites are tested against.
        if let (Some(visible), Some(pass)) = (visible, &mut self.sprite_pass) {
            let registry = self.sprite_registry.as_ref();
            let counts = *self.sprite_light_counts.get_or_insert_with(|| {
                let (lights, counts) = pack_sprite_lights(&self.scene_lights);
                pass.lights.write(device, queue, &lights);
                counts
            });
            let terrain = if self.sprite_shadows_capable {
                self.scene_inputs.terrain_for_sprites(view.scene)
            } else {
                Vec::new()
            };
            let uniform = sprite_uniform(&scene_frame, visible, counts, &self.sprite_palette);
            let group = pass.prepare(device, queue, &uniform, registry, &targets.march, terrain);
            dispatch_pixels(
                &mut encoder,
                "roxlap-gpu sprites",
                pass.pipelines
                    .sprites(device, shadows, pass.density.active()),
                &group,
                targets.march.size,
            );
        }
        march.scatter(
            device,
            &mut encoder,
            &scene_group,
            &uniform,
            self.sprite_shadows_capable,
        );
        self.finish_scene(frame, encoder);
    }

    /// Reuse the last scene colour and depth for a new frame, applying the
    /// current post-processing, without tracing rays. The caller must know
    /// the world, camera and lighting are unchanged. Draw overlays again.
    /// Returns false if a normal render is needed instead.
    pub fn redraw_last_scene(&mut self) -> bool {
        if !self.scene_depth_valid
            || !self.targets.as_ref().is_some_and(|targets| {
                targets.fits(self.render_dims(), self.logical_dims(), self.surface_dims())
            })
        {
            return false;
        }
        let Some(frame) = self.begin_frame() else {
            // The surface is unavailable. Skip as render_scene would.
            return true;
        };
        let encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("roxlap-gpu reuse scene"),
            });
        self.finish_scene(frame, encoder);
        true
    }

    fn finish_scene(
        &mut self,
        frame: (wgpu::SurfaceTexture, wgpu::TextureView),
        mut encoder: wgpu::CommandEncoder,
    ) {
        self.targets.as_mut().expect("prepared scene").finish(
            &self.queue,
            &mut encoder,
            self.shaders.post(),
            &frame.1,
            self.grade,
            self.flip_x,
        );
        self.queue.submit([encoder.finish()]);
        self.scene_depth_valid = true;
        self.pending_frame = Some(frame);
    }

    /// Share the renderer’s pipeline cache with a loading worker.
    #[must_use]
    pub fn shader_loader(&self) -> ShaderLoader {
        self.shaders.clone()
    }

    fn prepare_targets(&mut self) {
        let (march, logical, surface) =
            (self.render_dims(), self.logical_dims(), self.surface_dims());
        let post = self.shaders.post();
        if !self
            .targets
            .as_ref()
            .is_some_and(|t| t.fits(march, logical, surface))
        {
            let targets = FrameTargets::new(&self.device, post, march, logical, surface);
            self.targets = Some(targets);
            self.overlays.release_depth();
        }
    }

    /// Pack the terrain's lights if they or the grid count changed.
    fn upload_scene_lights(&mut self, grids: u32) -> LightCounts {
        if let Some((packed_for, counts)) = self.scene_light_counts
            && packed_for == grids
        {
            return counts;
        }
        let (lights, counts) = pack_scene_lights(&self.scene_lights, grids);
        self.scene_inputs
            .write_lights(&self.device, &self.queue, &lights);
        self.scene_light_counts = Some((grids, counts));
        counts
    }

    /// Clear to the settings' colour instead of drawing a scene, for a
    /// frame with nothing resident. Overlays and a UI still work.
    pub fn render_clear_deferred(&mut self) {
        self.scene_depth_valid = false;
        let Some(frame) = self.begin_frame() else {
            return;
        };
        let [r, g, b] = self.clear_colour;
        let clear = wgpu::LoadOp::Clear(wgpu::Color { r, g, b, a: 1.0 });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        drop(screen_pass(
            &mut encoder,
            "roxlap-gpu clear",
            &frame.1,
            clear,
        ));
        self.queue.submit([encoder.finish()]);
        self.pending_frame = Some(frame);
    }

    /// Present the frame stashed by the last deferred render
    /// ([`Self::render_scene`] / [`Self::render_clear_deferred`]). No-op
    /// if nothing is pending (e.g. the surface was lost mid-render).
    pub fn present(&mut self) {
        if let Some((surf_tex, _view)) = self.pending_frame.take() {
            self.queue.present(surf_tex);
        }
    }

    /// Block until the GPU has drained every submitted command (queue
    /// idle), dropping any not-yet-presented swapchain frame first. Call at
    /// shutdown — before the [`GpuRenderer`] (and its window) drop — so the
    /// device is torn down with no work in flight and no half-presented
    /// frame, instead of yanking the swapchain mid-submission (which leaves
    /// the driver/compositor compositing stale buffers — the "leftover
    /// triangles / flicker after an unclean exit" symptom). No-op on wasm
    /// (`poll(Wait)` is unavailable there; the browser reclaims the device).
    pub fn wait_idle(&mut self) {
        self.pending_frame = None;
        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll(wgpu::PollType::wait_indefinitely()).ok();
    }

    /// Project a world point to window pixels under the marcher's
    /// vertical-FOV pinhole (the inverse of [`Self::pixel_ray`]), using
    /// the last-rendered frame's size + FOV. `None` before the first
    /// scene render or for a point at/behind the near plane.
    #[must_use]
    pub fn project_point(
        &self,
        cam_pos: [f32; 3],
        right: [f32; 3],
        down: [f32; 3],
        forward: [f32; 3],
        world: [f32; 3],
    ) -> Option<(f32, f32)> {
        let (w, h) = self.targets.as_ref()?.march.size;
        if self.last_fov_y_rad <= 0.0 {
            return None;
        }
        let [cx, cy, cz] = camera_coords(cam_pos, right, down, forward, world);
        if cz < LINE_NEAR_Z {
            return None;
        }
        let (w, h) = (w as f32, h as f32);
        let half_h = (self.last_fov_y_rad * 0.5).tan();
        let half_w = half_h * (w / h);
        let (x, y) = (cx / (cz * half_w), cy / (cz * half_h));
        Some(((x * 0.5 + 0.5) * w, (y * 0.5 + 0.5) * h))
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests;
