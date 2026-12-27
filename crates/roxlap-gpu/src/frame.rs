//! What one frame of the scene pass draws, and its uniform layout.

use bytemuck::{Pod, Zeroable};

use crate::lights::LightCounts;
use crate::{Camera, GpuSceneResident, SceneLights, VolumetricLight};

/// The grids to draw and the cameras to draw them with.
#[derive(Clone, Copy)]
pub struct SceneView<'a> {
    /// The uploaded grids.
    pub scene: &'a GpuSceneResident,
    /// The world camera in each grid's local frame, one per grid.
    pub cameras: &'a [Camera],
    /// Where each grid sits in the world, for shadows between grids.
    /// Missing entries count as untransformed.
    pub grid_world: &'a [GridWorldTransform],
    /// The camera in world space. Sprites and the sky use it, so it is
    /// needed even with no grids.
    pub world_camera: &'a Camera,
    /// Vertical field of view in radians.
    pub fov_y_rad: f32,
    /// Chunks a ray may cross in one grid at world scale. The shaders
    /// raise it for diagonal rays and small voxels.
    pub max_outer_steps: u32,
}

/// Linear distance fog, before any directional profile.
#[derive(Clone, Copy)]
pub(crate) struct DistanceFog {
    pub(crate) color: [f32; 3],
    pub(crate) near: f32,
    pub(crate) far: f32,
}

impl DistanceFog {
    /// `near` and `far` lie past any reachable distance.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) const OFF: Self = Self {
        color: [0.0; 3],
        near: 1.0e29,
        far: 1.0e30,
    };

    /// Colour with the near distance in the fourth lane.
    pub(crate) fn packed(self) -> [f32; 4] {
        with_w(self.color, self.near)
    }
}

/// Per-face darkening for `top, bottom, left, right, up, down`, as the
/// two uniform rows. Each `i8` is reinterpreted as `u8`, like voxlap.
pub(crate) fn pack_side_shades(shades: [i8; 6]) -> [[i32; 4]; 2] {
    let [top, bottom, left, right, up, down] = shades.map(|s| i32::from(s.cast_unsigned()));
    [[top, bottom, left, right], [up, down, 0, 0]]
}

pub(crate) fn with_w([x, y, z]: [f32; 3], w: f32) -> [f32; 4] {
    [x, y, z, w]
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SceneDdaPerGridCamera {
    pos: [f32; 3],
    _pad0: f32,
    right: [f32; 3],
    _pad1: f32,
    down: [f32; 3],
    _pad2: f32,
    forward: [f32; 3],
    /// The grid's cutaway clip (grid-local absolute voxel z,
    /// z-down; hide `z < z_clip`), riding the old `_pad3` lane as a
    /// REAL `i32`. (An f32 bit-carrier would make every clip in
    /// `1..=0x7fffff` a subnormal, which the WGSL spec permits a
    /// driver to flush to zero on load — a silent, GPU-only,
    /// value-dependent "clip off".) [`Z_CLIP_DISABLED`] (`i32::MIN`)
    /// ⇒ no clip. Re-uploaded per frame with the per-grid cameras.
    z_clip: i32,
    /// Unit direction TO the sun in this grid's local frame (xyz; w
    /// unused). Packed here rather than a separate per-grid storage buffer
    /// because the device's `max_storage_buffers_per_shader_stage` (16) is
    /// already saturated. Zero ⇒ no sun (the uniform's `sun_flags` gates).
    sun_dir: [f32; 4],
    /// This grid's world transform, for cross-grid shadows: a shadow
    /// ray (grid-local in the grid being shaded) is lifted to world space and
    /// tested against every grid. `world_origin` (xyz) is the grid origin;
    /// `rot0/1/2` (xyz) are the local→world rotation columns (world images of
    /// grid-local axes x/y/z). Packed here for the same buffer-limit reason.
    world_origin: [f32; 4],
    /// XS.3 rotation columns; OC.0 — `rot0[3]` (unused as rotation
    /// data) carries the grid's cutout focus-plane z as an f32 VALUE
    /// (grid-local absolute voxel z, exact for any |z| < 2²⁴ — a real
    /// float, not a bit-carrier, so no subnormal-flush hazard). Only
    /// consulted while the per-cell z-gate passes (`i32::MIN` sentinel
    /// = off).
    rot0: [f32; 4],
    rot1: [f32; 4],
    rot2: [f32; 4],
    /// OC — the view cutout's focus in THIS grid's frame (xyz,
    /// march/world units; w spare), converted host-side in f64 by the
    /// shared `roxlap-scene` helper the CPU path also uses — the
    /// kernel does no world→grid conversion of its own. Zero while
    /// the cutout is off. Keep the WGSL mirrors' stride in lockstep
    /// (`scene_dda.wgsl` + `sprite_terrain_shadow.wgsl`, 160 B).
    cutout_focus_local: [f32; 4],
}

/// Sentinel for "no cutaway clip" in
/// [`SceneDdaPerGridCamera::z_clip`] (and its WGSL mirror): `i32::MIN`
/// can never be a real clip (grid-local voxel z is bounded by the
/// chunk stack) and it stays below any real cell even after the
/// shader's per-chunk `>> mip`.
const Z_CLIP_DISABLED: i32 = i32::MIN;

impl SceneDdaPerGridCamera {
    fn from_camera(c: &Camera) -> Self {
        let mut camera = Self {
            pos: c.position,
            right: c.right,
            down: c.down,
            forward: c.forward,
            ..Self::zeroed()
        };
        camera.set_world_transform(&GridWorldTransform::default());
        camera
    }

    /// Place the grid in the world. The spare lanes carry its voxel size
    /// and the cutout's focus plane.
    fn set_world_transform(&mut self, t: &GridWorldTransform) {
        self.world_origin = with_w(t.origin, t.voxel_world_size);
        let [x, y, z] = t.rot_cols;
        self.rot0 = with_w(x, t.cutout_focus_z as f32);
        self.rot1 = with_w(y, 0.0);
        self.rot2 = with_w(z, 0.0);
        self.cutout_focus_local = with_w(t.cutout_focus_local, 0.0);
        self.z_clip = t.z_clip.unwrap_or(Z_CLIP_DISABLED);
    }
}

/// A grid's world transform for cross-grid shadows: world origin +
/// the local→world rotation columns (`rot_cols[i]` = world image of grid-local
/// axis `i`). Built host-side per frame from the grid's `GridTransform` and
/// passed in [`SceneView::grid_world`].
#[derive(Clone, Copy)]
pub struct GridWorldTransform {
    /// World position of the grid's local origin, voxel units.
    pub origin: [f32; 3],
    /// Local→world rotation as columns: `rot_cols[i]` is the world
    /// image of grid-local axis `i` (unit vectors for a pure rotation).
    /// Identity for an unrotated grid.
    pub rot_cols: [[f32; 3]; 3],
    /// World units per voxel. The scene DDA marcher scales its
    /// chunk/voxel cell dimensions by this, so a scaled grid renders,
    /// shadows, and composites at its true world footprint. `1.0` for an
    /// unscaled grid (byte-identical to pre-SC).
    pub voxel_world_size: f32,
    /// The grid's cutaway clip (`Grid::z_clip` host-side):
    /// grid-local absolute voxel z below which (`z < z_clip`, z-down)
    /// the grid renders as air. `None` (the default) = no clip,
    /// byte-identical to pre-CA renders.
    pub z_clip: Option<i32>,
    /// The grid's materialised XY chunk footprint `[lo, hi)` in
    /// grid-local voxel coords, for the sprite footprint rule. Must
    /// come from the HOST's scene (all materialised chunks — what
    /// `Grid::cutaway_hides_point` tests), not the GPU-resident slot
    /// subset, so both backends hide the same sprites on streaming
    /// grids. Only consulted when [`Self::z_clip`] is set; `None` ⇒
    /// the clip hides no sprites (an empty grid).
    pub cutaway_footprint: Option<([f32; 2], [f32; 2])>,
    /// OC.0 — the view cutout's focus-plane z in this grid's local
    /// frame (**absolute** voxel z, z-down, mip-0; z-bias already
    /// folded in by the facade — the identical world→grid conversion
    /// the CPU path runs, so both backends cut the same plane). The
    /// kernel's per-cell hide rule gates on `z < cutout_focus_z >> mip`
    /// FIRST, so `i32::MIN` (the default) disables it for one
    /// never-true compare — the same sentinel the CPU sampler uses.
    pub cutout_focus_z: i32,
    /// OC — the view cutout's focus point in this grid's local frame,
    /// **march units** (world units within the grid frame — the
    /// grid-local voxel focus × `voxel_world_size`), converted
    /// host-side by the same shared `roxlap-scene` helper the CPU
    /// path uses. `[0.0; 3]` while the cutout is off.
    pub cutout_focus_local: [f32; 3],
}

impl Default for GridWorldTransform {
    fn default() -> Self {
        Self {
            origin: [0.0; 3],
            rot_cols: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            voxel_world_size: 1.0,
            z_clip: None,
            cutaway_footprint: None,
            cutout_focus_z: i32::MIN,
            cutout_focus_local: [0.0; 3],
        }
    }
}

/// OC.0 — the frame's view cutout ("keyhole", stage OC) in the wire
/// form the scene kernel consumes: the view-cone half-angle tangents
/// (derived by the facade from the keyhole's pixel radius and the
/// frame's focal length — resolution-invariant, so no SSAA scaling)
/// plus the column margin. The kernel classifies whole CELLS by their
/// centres against the tapered eye→focus cone (the same rule as the
/// CPU `CpuCutout`); the focus itself arrives PER GRID, pre-converted
/// into each grid's frame
/// ([`GridWorldTransform::cutout_focus_local`], with the focus-plane
/// z in [`GridWorldTransform::cutout_focus_z`]). Primary rays only —
/// the shadow marches never read it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuViewCutout {
    /// Tangent of the cone's outer half-angle (`radius_px / focal`).
    pub tan_outer: f32,
    /// Tangent of the full-reveal inner half-angle: the reveal
    /// distance tapers linearly to zero between the two (a
    /// deterministic geometric funnel rim, no dither).
    pub tan_inner: f32,
    /// How far short of the character COLUMN the reveal stops, world
    /// units (non-negative). The reveal surface hugs the column — the
    /// vertical segment at the focus xy between the focus plane
    /// ([`GridWorldTransform::cutout_focus_z`], the feet) and its
    /// mirror above the focus (the head) — so an obstacle the
    /// character stands right behind cuts down to the boots, not just
    /// to a fixed eye-distance sphere through the chest.
    pub margin: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct SceneDdaUniform {
    fov_y_rad: f32,
    grid_count: u32,
    max_outer_steps: u32,
    _pad0: u32,
    pub(crate) screen_size: [u32; 2],
    _pad1: [u32; 2],
    /// GPU.8 — `[r, g, b, fog_near]`. The `near` distance is packed
    /// into the colour's alpha channel to keep std140 alignment
    /// tidy (a bare `f32` after the `vec4` would force extra pads).
    fog_color: [f32; 4],
    fog_far: f32,
    /// GPU.9 — `1` when the sprite pass is active (scene pass then
    /// records `best_t` into the depth buffer), `0` otherwise.
    write_depth: u32,
    /// Occupancy paging: words per storage page (see
    /// `scene::split_occupancy_pages`). Only consulted by the shader
    /// when `occ_num_pages > 1`.
    occ_page_words: u32,
    /// Number of real occupancy pages (1 on multi-GiB GPUs → the
    /// shader takes a branch-free single-page read).
    occ_num_pages: u32,
    /// Scene-grid LOD scan distance (world units). A chunk
    /// entered at world-t `t` marches at mip
    /// `floor(log2(max(t, msd) / msd))`, clamped to the grid's mip
    /// count. `0` disables LOD (always mip-0).
    mip_scan_dist: f32,
    _pad_material: u32,
    /// Number of `(rgb, material_id)` entries in the terrain map.
    terrain_map_count: u32,
    _pad4: u32,
    /// World camera used only to derive the per-pixel sky direction —
    /// always valid, so a `grid_count == 0` (sprite-only / empty) scene
    /// still paints a proper sky instead of a degenerate `(0,0,1)`
    /// (whose `atan2(0,0)` sky lookup samples black).
    sky_cam: SceneDdaPerGridCamera,
    /// Per-face side-shade intensities (voxlap setsideshades), each the
    /// u8 shade subtracted from a voxel's brightness byte at a hit.
    /// `side_shades0 = (top, bot, left, right)`,
    /// `side_shades1 = (up, down, _, _)`. All-zero = no shading.
    side_shades0: [i32; 4],
    side_shades1: [i32; 4],
    // ── DL — dynamic lighting (appended; all-zero ⇒ pre-DL render) ──
    /// `rgb` = sun colour, `w` = sun intensity.
    sun_color: [f32; 4],
    /// `rgb` = ambient multiplier on the baked byte, `w` = shadow strength.
    ambient_color: [f32; 4],
    /// Bit 0 = sun enabled, bit 1 = sun casts shadow.
    sun_flags: u32,
    /// Number of point lights per grid (rows in the binding-18 buffer).
    point_light_count: u32,
    /// Shadow-ray step budget (DL.3).
    shadow_max_steps: u32,
    pub(crate) volume_steps: u32,
    /// Shadow-ray origin bias along the surface normal (voxel units).
    shadow_bias: f32,
    /// Sun shadow-ray length cap (world units).
    shadow_max_dist: f32,
    volume_density: f32,
    volume_distance: f32,
    /// Stylized ramp's cool shadow tint (rgb; w unused).
    shadow_tint: [f32; 4],
    /// Cel band count; 0 = smooth (no banding / gradient map).
    style_bands: u32,
    /// BVH node count for the scene pass's
    /// sprite-cast shadow march (sprites cast onto terrain). `0` ⇒ no sprite
    /// casters (the loop is skipped); only consulted by the capable variant.
    sprite_cast_count: u32,
    _pad7: [u32; 2],
    /// OC.0 — view cutout cone: `[margin, tan_outer, tan_inner,
    /// enable]`. `margin` is world units (how far short of the
    /// character column the reveal stops); `enable` is `1.0` while a
    /// cutout is set, `0.0` otherwise. Angles are
    /// resolution-invariant.
    cutout_a: [f32; 4],
    /// OC.0 — spare (the focus now rides per grid in
    /// `SceneDdaPerGridCamera::cutout_focus_local`, pre-converted
    /// host-side). Kept zeroed for the WGSL layout.
    cutout_b: [f32; 4],
    caustics: [[f32; 4]; 2],
    aerial: [[f32; 4]; 6],
    projected_sun: [[f32; 4]; 9],
}

/// Everything the scene pass reads besides the voxels themselves.
pub(crate) struct SceneFrame<'a> {
    pub(crate) view: SceneView<'a>,
    /// Pixels marched, after supersampling.
    pub(crate) size: (u32, u32),
    pub(crate) fog: DistanceFog,
    pub(crate) aerial: [[f32; 4]; 6],
    pub(crate) mip_scan_dist: f32,
    pub(crate) mapped_colours: u32,
    pub(crate) side_shades: [[i32; 4]; 2],
    pub(crate) lights: &'a SceneLights,
    pub(crate) light_counts: LightCounts,
    pub(crate) volume: VolumetricLight,
    pub(crate) cutout: Option<GpuViewCutout>,
    /// Nodes in the sprite shadow tree, zero without casters.
    pub(crate) sprite_cast_count: u32,
    pub(crate) projected_sun: [[f32; 4]; 9],
}

impl SceneFrame<'_> {
    pub(crate) fn uniform(&self) -> SceneDdaUniform {
        let Self {
            view,
            lights,
            volume,
            ..
        } = self;
        SceneDdaUniform {
            fov_y_rad: view.fov_y_rad,
            grid_count: view.scene.grid_count,
            max_outer_steps: view.max_outer_steps,
            screen_size: self.size.into(),
            fog_color: self.fog.packed(),
            fog_far: self.fog.far,
            // Sprites, picking and overlays all read the depth back.
            write_depth: 1,
            occ_page_words: view.scene.occupancy_page_words,
            occ_num_pages: view.scene.occupancy_num_pages,
            mip_scan_dist: self.mip_scan_dist,
            terrain_map_count: self.mapped_colours,
            sky_cam: SceneDdaPerGridCamera::from_camera(view.world_camera),
            side_shades0: self.side_shades[0],
            side_shades1: self.side_shades[1],
            sun_color: with_w(lights.sun_color, lights.sun_intensity),
            ambient_color: with_w(lights.ambient, lights.shadow_strength),
            sun_flags: self.light_counts.sun_flags,
            point_light_count: self.light_counts.points,
            shadow_max_steps: lights.shadow_max_steps,
            volume_steps: volume.steps,
            shadow_bias: lights.shadow_bias,
            shadow_max_dist: lights.shadow_max_dist,
            volume_density: volume.density,
            volume_distance: volume.max_distance,
            shadow_tint: with_w(lights.shadow_tint, 0.0),
            style_bands: lights.style_bands,
            sprite_cast_count: self.sprite_cast_count,
            cutout_a: self
                .cutout
                .map_or([0.0; 4], |c| [c.margin, c.tan_outer, c.tan_inner, 1.0]),
            caustics: lights.caustics,
            aerial: self.aerial,
            projected_sun: self.projected_sun,
            ..SceneDdaUniform::zeroed()
        }
    }
}

/// One camera record per grid, with its world transform and sun direction.
///
/// # Panics
/// If there isn't exactly one camera per grid.
pub(crate) fn grid_cameras(view: &SceneView, lights: &SceneLights) -> Vec<SceneDdaPerGridCamera> {
    assert_eq!(
        view.cameras.len(),
        view.scene.grid_count as usize,
        "one camera per grid"
    );
    let mut cameras: Vec<_> = view
        .cameras
        .iter()
        .map(SceneDdaPerGridCamera::from_camera)
        .collect();
    for (camera, transform) in cameras.iter_mut().zip(view.grid_world) {
        camera.set_world_transform(transform);
    }
    for (camera, &sun) in cameras.iter_mut().zip(&lights.grid_sun_dirs) {
        camera.sun_dir = with_w(sun, 0.0);
    }
    cameras
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn side_shades_keep_voxlaps_byte_reinterpretation() {
        assert_eq!(
            pack_side_shades([1, -1, 2, i8::MIN, 0, 127]),
            [[1, 255, 2, 128], [0, 127, 0, 0]]
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn grids_without_a_transform_or_sun_get_the_identity_camera() {
        use crate::headless_scene::tests::{CAMERA, floor};
        let Ok(gpu) = crate::HeadlessGpu::new_blocking(crate::GpuRendererSettings::default())
        else {
            eprintln!("[skip] no GPU adapter reachable");
            return;
        };
        let transform = GridWorldTransform {
            origin: [4.0, 5.0, 6.0],
            voxel_world_size: 2.0,
            z_clip: Some(19),
            ..Default::default()
        };
        let lights = SceneLights {
            grid_sun_dirs: vec![[0.0, 0.0, -1.0]],
            ..Default::default()
        };
        let view = SceneView {
            scene: &floor(&gpu.device, 2),
            cameras: &[CAMERA; 2],
            grid_world: &[transform],
            world_camera: &CAMERA,
            fov_y_rad: CAMERA.fov_y_rad,
            max_outer_steps: 64,
        };
        let rows = grid_cameras(&view, &lights);
        assert_eq!(rows[0].world_origin, [4.0, 5.0, 6.0, 2.0]);
        assert_eq!(rows[0].z_clip, 19);
        assert_eq!(rows[0].sun_dir, [0.0, 0.0, -1.0, 0.0]);
        let identity = SceneDdaPerGridCamera::from_camera(&CAMERA);
        assert_eq!(bytemuck::bytes_of(&rows[1]), bytemuck::bytes_of(&identity));
    }
}
