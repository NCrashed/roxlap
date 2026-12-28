//! Scene-level CPU rendering: runs the DDA renderer over the grids of a
//! [`Scene`].
//!
//! - [`render_scene_composed_frame`] draws any scene. Each grid renders into
//!   a temporary buffer pair, which is merged into the output by per-pixel
//!   min-z. The other `render_scene_composed*` functions forward to it.
//! - [`render_scene`] draws straight into the output, so it is only correct
//!   for a single grid. Useful for tests and sanity checks.
//!
//! Per grid, the world camera is moved into grid-local voxel space, so the
//! ray march always sees an axis-aligned chunk grid.

// `fb` / `zb` are the framebuffer and the z-buffer.

use std::collections::HashMap;

use glam::DVec3;
use roxlap_core::dda::{CpuLights, CpuPointLight, DdaEnv, FowStyler, render_dda_parallel};
use roxlap_core::opticast::OpticastSettings;
use roxlap_core::sky::Sky;
use roxlap_core::{Camera, ChunkGrid, CompositeOccluder, GridView, WorldOccluder};
use roxlap_formats::color::Rgb;
use roxlap_formats::material::MaterialTable;

use crate::billboard::{
    self, BillboardCache, BillboardSnapshot, DEFAULT_RESOLUTION as BILLBOARD_RESOLUTION,
};
use crate::chunks::ChunkXyBacking;
use crate::lod::Lod;
use crate::occluder::SceneOccluder;
use crate::{CHUNK_SIZE_XY, GridId, Scene};

mod compose;
mod local;
#[cfg(test)]
mod tests;

pub use compose::compose_into;
pub use local::{SceneViewCutout, cutout_grid_local};

use compose::{
    SKY_MASK_SENTINEL, ScreenRect, compose_rect, fill_rect, mask_sky, project_box_to_screen,
    scale_depth_rect,
};
use local::{
    grid_env, grid_local_cutout, grid_local_lights, grid_world_bounds, scale_scan_dist_i32,
    voxel_to_world, world_camera_to_grid_local, world_shadow_ctx,
};

/// CPU fog + per-face shading config for the scene render entry points.
///
/// `max_scan_dist <= 0` disables fog (no distance blend). Otherwise the
/// DDA renderer linearly ramps a hit's colour toward [`Self::color`]
/// over `max_scan_dist` voxels. `side_shades` darkens each of the six
/// voxel faces — `[x-, x+, y-, y+, z-, z+]`.
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuFog {
    /// Low-24-bit RGB fog colour.
    pub color: u32,
    /// Distance (voxels) at which fog is fully opaque; `<= 0` ⇒ fog OFF.
    pub max_scan_dist: i32,
    /// Per-face brightness reduction `[x-, x+, y-, y+, z-, z+]`.
    pub side_shades: [i8; 6],
}

/// The composed render's bundled per-frame inputs: the positional
/// wrapper ladder (`render_scene_composed` → `_with_materials` →
/// `_with_materials_scratch`) had reached 17 arguments with adjacent
/// same-typed `Option`s a compiler can't tell apart — a swapped slot
/// would compile fine. `#[non_exhaustive]`: construct with
/// [`ComposedFrameParams::new`] and override fields, so future frame
/// inputs (OC.4 ghost mode, …) are field additions, not new wrappers.
#[non_exhaustive]
pub struct ComposedFrameParams<'a> {
    /// World camera.
    pub camera: &'a Camera,
    /// Projection + scan settings.
    pub settings: &'a OpticastSettings,
    /// Fog + per-face side shades.
    pub fog: CpuFog,
    /// Solid sky colour for the per-grid temp pre-fill.
    pub sky_color: u32,
    /// Optional textured sky panorama.
    pub sky: Option<&'a Sky>,
    /// TV — global voxel-material palette.
    pub materials: Option<&'a MaterialTable>,
    /// TV.4 — terrain colour→material map.
    pub terrain_materials: &'a [(Rgb, u8)],
    /// CPU.1 — world-space dynamic lights (transformed per grid).
    pub lights: CpuLights<'a>,
    /// XS.2 — sprite-volume occluder (sprites cast onto terrain).
    pub sprite_occluder: Option<&'a dyn WorldOccluder>,
    /// Directional shadows sampled in world space before fog.
    pub projected_sun: Option<roxlap_core::projected_sun::ProjectedSun<'a>>,
    /// OC — the frame's view cutout (keyhole).
    pub view_cutout: Option<&'a SceneViewCutout>,
    /// FW.2 — fog-of-war styling for ONE grid (the twin): its
    /// [`GridId`] plus the mask/config to style it with. Only that grid
    /// gets the per-hit dim / desaturate / hide; every other grid
    /// renders normally. `None` (the default) = no fog styling,
    /// byte-identical.
    pub fow: Option<(crate::GridId, &'a crate::FogOfWar)>,
}

impl<'a> ComposedFrameParams<'a> {
    /// Params with every optional input off — override what differs.
    #[must_use]
    pub fn new(camera: &'a Camera, settings: &'a OpticastSettings) -> Self {
        Self {
            camera,
            settings,
            fog: CpuFog::default(),
            sky_color: 0,
            sky: None,
            materials: None,
            terrain_materials: &[],
            lights: CpuLights::default(),
            sprite_occluder: None,
            projected_sun: None,
            view_cutout: None,
            fow: None,
        }
    }
}

/// The composed multi-grid render with its per-frame inputs bundled
/// ([`ComposedFrameParams`]) — the production entry point (the
/// positional wrappers below predate it and forward here). Caller
/// pre-fills `fb` with sky and `zb` with `INFINITY`; grids z-merge in.
#[must_use]
pub fn render_scene_composed_frame(
    fb: &mut [u32],
    zb: &mut [f32],
    pitch_pixels: usize,
    width: u32,
    height: u32,
    scene: &mut Scene,
    params: &ComposedFrameParams<'_>,
    scratch: &mut SceneRenderScratch,
) -> RenderOutcome {
    render_scene_composed_scissored(
        fb,
        zb,
        pitch_pixels,
        width,
        height,
        scene,
        params,
        true,
        scratch,
    )
}

/// Outcome of a [`render_scene`] / [`render_scene_composed`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderOutcome {
    /// At least one grid produced a render.
    Rendered {
        /// Number of grids that were drawn.
        grids_drawn: usize,
    },
    /// No grid rendered — the scene was empty (no populated grids).
    Empty,
}

impl RenderOutcome {
    fn from_count(grids_drawn: usize) -> Self {
        if grids_drawn == 0 {
            Self::Empty
        } else {
            Self::Rendered { grids_drawn }
        }
    }
}

/// PR.3 — the cheapest `GridView` for a grid's chunk layout. A grid with a
/// single chunk at `(0, 0, 0)` uses that chunk's own view and skips the
/// per-step chunk lookup of the multi-chunk path.
fn grid_view<'a>(backing: &ChunkXyBacking<'a>, chunk_grid: &'a ChunkGrid<'a>) -> GridView<'a> {
    if let [Some(single)] = backing.chunks[..]
        && backing.origin_chunk_xy == [0, 0]
        && backing.origin_chunk_z == 0
    {
        return single;
    }
    GridView::from_chunk_grid(chunk_grid, CHUNK_SIZE_XY)
}

/// Render every grid in `scene` directly into `(fb, zb)` — no
/// per-grid temp buffer, no compose merge. For multi-grid scenes
/// this is last-grid-wins (each grid clears the buffers first), so it's
/// only correct for single-grid scenes. Unlit and opaque-only: lights,
/// materials and the view cutout need the composed path.
///
/// Each drawn grid resets `fb` to black and `zb` to [`f32::INFINITY`].
/// Without any populated grid both buffers are left untouched.
pub fn render_scene(
    fb: &mut [u32],
    zb: &mut [f32],
    pitch_pixels: usize,
    width: u32,
    height: u32,
    fog: CpuFog,
    scene: &mut Scene,
    camera: &Camera,
    settings: &OpticastSettings,
    sky: Option<&Sky>,
) -> RenderOutcome {
    debug_assert_eq!(fb.len(), zb.len());
    let pixel_count = (width as usize) * (height as usize);
    debug_assert_eq!(fb.len(), pixel_count);

    let mut grids_drawn = 0usize;
    for (_id, grid) in scene.render_grids_mut() {
        // Needs `&mut grid`, so it runs before `backing` borrows the grid.
        let dda_mip = grid.ensure_dda_bricks(0);
        let Some(backing) = grid.chunk_xyz_backing() else {
            continue;
        };
        let chunk_grid = backing.chunk_grid();
        fb.fill(0);
        zb.fill(f32::INFINITY);

        let vws = grid.transform.voxel_world_size;
        let ray_settings = OpticastSettings {
            max_scan_dist: scale_scan_dist_i32(settings.max_scan_dist, vws),
            ..*settings
        };
        render_dda_parallel(
            &world_camera_to_grid_local(camera, &grid.transform),
            &ray_settings,
            grid_view(&backing, &chunk_grid),
            fb,
            zb,
            pitch_pixels,
            &grid_env(grid, fog, 0, sky),
            &grid.dda_brick_cache,
            dda_mip,
        );
        scale_depth_rect(zb, pitch_pixels, ScreenRect::full(width, height), vws);
        grids_drawn += 1;
    }
    RenderOutcome::from_count(grids_drawn)
}

/// PF.7 (C6) — reusable scratch for the composed scene render: the
/// per-grid temp framebuffer/z-buffer pair (was two full-frame `vec!`
/// allocations + initialising writes per call — ≈7.4 MB at 720p, ×16
/// under 4×SSAA), the per-grid light scratch, and the phase-A mip map.
/// Own one per renderer and pass it to
/// [`render_scene_composed_with_materials_scratch`]; the buffers grow to
/// the frame size on first use and are reused verbatim afterwards (every
/// pixel the render reads is filled per grid first, so no per-frame
/// clear is needed).
#[derive(Default)]
pub struct SceneRenderScratch {
    temp_fb: Vec<u32>,
    temp_zb: Vec<f32>,
    lights: Vec<CpuPointLight>,
    eff_mips: HashMap<GridId, u32>,
}

/// Render every grid in `scene`, merging them by per-pixel min-z.
///
/// The caller pre-fills `fb` with the sky colour and `zb` with
/// [`f32::INFINITY`]. `pitch_pixels` is the row stride in pixels, and
/// `width` × `height` must equal the length of both buffers. `sky` is an
/// optional textured sky; `None` ⇒ solid `sky_color`.
///
/// Allocates its temporary buffers on every call. For repeated frames use
/// [`render_scene_composed_frame`] with a kept [`SceneRenderScratch`].
pub fn render_scene_composed(
    fb: &mut [u32],
    zb: &mut [f32],
    pitch_pixels: usize,
    width: u32,
    height: u32,
    fog: CpuFog,
    scene: &mut Scene,
    camera: &Camera,
    settings: &OpticastSettings,
    sky_color: u32,
    sky: Option<&Sky>,
) -> RenderOutcome {
    let mut params = ComposedFrameParams::new(camera, settings);
    params.fog = fog;
    params.sky_color = sky_color;
    params.sky = sky;
    render_scene_composed_frame(
        fb,
        zb,
        pitch_pixels,
        width,
        height,
        scene,
        &params,
        &mut SceneRenderScratch::default(),
    )
}

/// [`render_scene_composed`] with TV terrain materials: `materials` is the
/// global palette and `terrain_materials` the colour→material map; together
/// they make matching-colour terrain voxels translucent (front-to-back
/// composited). An empty map / `None` palette renders identically to
/// [`render_scene_composed`].
pub fn render_scene_composed_with_materials(
    fb: &mut [u32],
    zb: &mut [f32],
    pitch_pixels: usize,
    width: u32,
    height: u32,
    fog: CpuFog,
    scene: &mut Scene,
    camera: &Camera,
    settings: &OpticastSettings,
    sky_color: u32,
    sky: Option<&Sky>,
    materials: Option<&MaterialTable>,
    terrain_materials: &[(Rgb, u8)],
    lights: CpuLights<'_>,
    // XS.2 — sprite-cast shadow occluder (so sprites darken terrain). `None` ⇒
    // grids-only shadows.
    sprite_occluder: Option<&dyn WorldOccluder>,
) -> RenderOutcome {
    render_scene_composed_with_materials_scratch(
        fb,
        zb,
        pitch_pixels,
        width,
        height,
        fog,
        scene,
        camera,
        settings,
        sky_color,
        sky,
        materials,
        terrain_materials,
        lights,
        sprite_occluder,
        &mut SceneRenderScratch::default(),
    )
}

/// [`render_scene_composed_with_materials`] with a caller-owned
/// [`SceneRenderScratch`] (PF.7) — the temp buffer pair and per-grid
/// scratch are reused across frames instead of re-allocated per call.
/// (New inputs land as [`ComposedFrameParams`] fields consumed by
/// [`render_scene_composed_frame`] — this positional family is frozen.)
pub fn render_scene_composed_with_materials_scratch(
    fb: &mut [u32],
    zb: &mut [f32],
    pitch_pixels: usize,
    width: u32,
    height: u32,
    fog: CpuFog,
    scene: &mut Scene,
    camera: &Camera,
    settings: &OpticastSettings,
    sky_color: u32,
    sky: Option<&Sky>,
    materials: Option<&MaterialTable>,
    terrain_materials: &[(Rgb, u8)],
    lights: CpuLights<'_>,
    sprite_occluder: Option<&dyn WorldOccluder>,
    scratch: &mut SceneRenderScratch,
) -> RenderOutcome {
    let mut params = ComposedFrameParams::new(camera, settings);
    params.fog = fog;
    params.sky_color = sky_color;
    params.sky = sky;
    params.materials = materials;
    params.terrain_materials = terrain_materials;
    params.lights = lights;
    params.sprite_occluder = sprite_occluder;
    render_scene_composed_frame(fb, zb, pitch_pixels, width, height, scene, &params, scratch)
}

/// Backing implementation of [`render_scene_composed`] with the
/// per-grid screen-AABB scissor toggleable. `scissor = true` is the
/// production path; the regression test renders the same scene with
/// `false` (full-frame per grid, the pre-scissor behaviour) and asserts
/// the framebuffer is byte-identical — the scissor must be a pure
/// speed-up, never change a pixel.
fn render_scene_composed_scissored(
    fb: &mut [u32],
    zb: &mut [f32],
    pitch_pixels: usize,
    width: u32,
    height: u32,
    scene: &mut Scene,
    params: &ComposedFrameParams<'_>,
    scissor: bool,
    // PF.7 — caller-owned reusable buffers (see [`SceneRenderScratch`]).
    scratch: &mut SceneRenderScratch,
) -> RenderOutcome {
    // Every field is `Copy` (values or shared refs) — unpack under the
    // historical local names so the body reads unchanged.
    let &ComposedFrameParams {
        camera,
        settings,
        fog,
        sky_color,
        sky,
        materials,
        terrain_materials,
        lights,
        sprite_occluder,
        projected_sun,
        view_cutout,
        fow,
    } = params;
    debug_assert_eq!(fb.len(), zb.len());
    let pixel_count = (width as usize) * (height as usize);
    debug_assert_eq!(fb.len(), pixel_count);

    // PF.7 (C6) — size (don't clear) the temp pair: every pixel the render
    // reads inside a grid's rect is filled for that grid first, so stale
    // contents are never observed.
    scratch.temp_fb.resize(pixel_count, 0);
    scratch.temp_zb.resize(pixel_count, f32::INFINITY);
    let temp_fb = &mut scratch.temp_fb[..];
    let temp_zb = &mut scratch.temp_zb[..];

    // XS.1 — everything needing `&mut` grids happens here, so the loop below
    // can share the scene with the cross-grid shadow occluder.
    let cam_pos = DVec3::from_array(camera.pos);
    prepare_grid_caches(scene, cam_pos, &mut scratch.eff_mips);
    let scene: &Scene = scene;

    // XS.1 / XS.2 — what shadow rays test: every grid plus the sprites.
    // `None` (shadows off, or nothing to cast) ⇒ single-grid shadows.
    let shadows_on = lights.enabled
        && lights.shadow_strength > 0.0
        && (lights.sun_casts_shadow || lights.points.iter().any(|p| p.casts_shadow));
    let sprite_occluder = sprite_occluder.filter(|_| shadows_on);
    let grid_occluder = shadows_on
        .then(|| SceneOccluder::build(scene, fow))
        .filter(|o| !o.is_empty());
    let composite;
    let occluder: Option<&dyn WorldOccluder> = match (&grid_occluder, sprite_occluder) {
        (Some(a), Some(b)) => {
            composite = CompositeOccluder { a, b };
            Some(&composite)
        }
        (Some(g), None) => Some(g),
        (None, s) => s,
    };

    let mut grids_drawn = 0usize;
    for (grid_id, grid) in scene.render_grids() {
        if grid.select_lod(cam_pos) == Lod::Far {
            // S6.3 — Far grids blit a pre-rendered impostor instead.
            let (centre, radius) = grid_world_bounds(grid);
            if let Some(snapshot) = nearest_impostor(grid, cam_pos - centre) {
                billboard::billboard_blit_into(
                    fb,
                    zb,
                    pitch_pixels,
                    width,
                    height,
                    snapshot,
                    centre,
                    radius,
                    camera,
                    settings,
                );
                grids_drawn += 1;
            }
            continue;
        }

        let Some(backing) = grid.chunk_xyz_backing() else {
            continue;
        };
        let (centre, radius) = grid_world_bounds(grid);
        if out_of_scan_range(camera, centre, radius, settings.max_scan_dist) {
            continue;
        }

        // Confine the render, temp reset and compose to the screen rect the
        // grid projects to (conservative, so no pixel changes). `None` means
        // the camera is inside or near the grid: render full-frame.
        let rect = grid
            .voxel_bounds()
            .filter(|_| scissor)
            .and_then(|bounds| project_box_to_screen(camera, &grid.transform, bounds, settings))
            .unwrap_or(ScreenRect::full(width, height));
        if rect.is_empty() {
            continue;
        }

        // S5.2 — a grid with `render_sky = false` (a rotating ship) must not
        // draw sky: its lookup would rotate with the grid. Its misses keep a
        // sentinel colour that `mask_sky` drops before the compose.
        let (sky, miss_color) = if grid.render_sky {
            (sky, sky_color)
        } else {
            (None, SKY_MASK_SENTINEL)
        };
        fill_rect(temp_fb, pitch_pixels, rect, miss_color);
        fill_rect(temp_zb, pitch_pixels, rect, f32::INFINITY);

        let vws = grid.transform.voxel_world_size;
        let mut ray_settings = settings
            .with_y_range(rect.y0, rect.y1)
            .with_x_range(rect.x0, rect.x1);
        ray_settings.max_scan_dist = scale_scan_dist_i32(settings.max_scan_dist, vws);

        // FW.2 — fog-of-war styling for the twin grid only.
        let fow_styler = fow
            .filter(|(fow_grid, _)| *fow_grid == grid_id)
            .map(|(_, f)| crate::fow::FowRender::new(f));
        let env = DdaEnv {
            materials,
            terrain_materials,
            lights: grid_local_lights(
                &lights,
                &grid.transform,
                &mut scratch.lights,
                Some((centre, radius)),
            ),
            projected_sun: projected_sun.map(|sun| (sun, voxel_to_world(&grid.transform))),
            world_shadow: occluder.map(|o| world_shadow_ctx(o, &grid.transform)),
            cutout: view_cutout.map(|c| grid_local_cutout(c, &grid.transform)),
            fow: fow_styler.as_ref().map(|s| s as &dyn FowStyler),
            ..grid_env(grid, fog, sky_color, sky)
        };
        let chunk_grid = backing.chunk_grid();
        render_dda_parallel(
            &world_camera_to_grid_local(camera, &grid.transform),
            &ray_settings,
            grid_view(&backing, &chunk_grid),
            temp_fb,
            temp_zb,
            pitch_pixels,
            &env,
            &grid.dda_brick_cache,
            scratch.eff_mips.get(&grid_id).copied().unwrap_or(0),
        );
        scale_depth_rect(temp_zb, pitch_pixels, rect, vws);
        if !grid.render_sky {
            mask_sky(temp_fb, temp_zb, pitch_pixels, rect);
        }
        compose_rect(fb, zb, temp_fb, temp_zb, pitch_pixels, rect);
        grids_drawn += 1;
    }
    RenderOutcome::from_count(grids_drawn)
}

/// Build the caches this frame's render reads: impostors for Far grids, DDA
/// bricks for the rest. Records each Near/Mid grid's effective mip.
fn prepare_grid_caches(scene: &mut Scene, cam_pos: DVec3, eff_mips: &mut HashMap<GridId, u32>) {
    eff_mips.clear();
    for (id, grid) in scene.render_grids_mut() {
        let mut levels = match grid.select_lod(cam_pos) {
            Lod::Near => 1,
            Lod::Mid => grid.lod_thresholds.mid_mip_levels.unwrap_or(1),
            Lod::Far => {
                // CA — also rebuild a cache made under another cutaway clip:
                // hosts can write `grid.z_clip` directly.
                let fresh = grid
                    .billboards
                    .as_ref()
                    .is_some_and(|c| c.built_z_clip == grid.z_clip);
                if grid.chunk_count() > 0 && !fresh {
                    grid.billboards = Some(BillboardCache::build(grid, BILLBOARD_RESOLUTION));
                }
                continue;
            }
        };
        if let Some(cap) = grid.mip_levels_override {
            levels = levels.min(cap);
        }
        eff_mips.insert(id, grid.ensure_dda_bricks(levels.saturating_sub(1)));
    }
}

/// The impostor of a Far grid that best matches the view direction.
/// `centre_to_cam` is in world space. `None` for an empty grid, or when the
/// camera sits on the centre and no direction is defined.
fn nearest_impostor(grid: &crate::Grid, centre_to_cam: DVec3) -> Option<&BillboardSnapshot> {
    let dist = centre_to_cam.length();
    if grid.chunk_count() == 0 || !dist.is_finite() || dist < 1e-9 {
        return None;
    }
    let view_dir = grid.transform.world_dir_to_local(centre_to_cam / dist);
    grid.billboards.as_ref()?.pick_nearest(view_dir)
}

/// Whether no ray can reach the sphere `(centre, radius)`. Rays stop by depth
/// along the view direction, not by straight-line distance, which is larger
/// towards the screen edges. A sphere wholly behind the camera has no depth
/// to compare, so distance decides there.
fn out_of_scan_range(camera: &Camera, centre: DVec3, radius: f64, max_scan_dist: i32) -> bool {
    let to_centre = centre - DVec3::from_array(camera.pos);
    let depth = to_centre.dot(DVec3::from_array(camera.forward));
    let max_depth = f64::from(max_scan_dist);
    let behind = depth + radius < 0.0;
    depth - radius > max_depth || behind && to_centre.length() - radius > max_depth
}
