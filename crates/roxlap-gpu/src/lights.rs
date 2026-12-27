//! QE.8b — dynamic-lighting upload, split verbatim out of `lib.rs`
//! (stages DL + SL): the [`SceneLights`] per-frame rig, the packed
//! [`GpuPointLight`] GPU mirror, the pack/upload helpers shared by
//! the surface + headless paths, and the `set_scene_lights` entry
//! points on both renderers.

use bytemuck::{Pod, Zeroable};

use crate::{GpuRenderer, HeadlessSceneRenderer, SceneDdaPerGridCamera};

// ───────────────────────── DL — dynamic lighting ─────────────────────────
// Stage DL (GPU-only). The scene-DDA pass gains a runtime sun + point
// lights + stylized hard shadows. The host passes lights already
// transformed into each grid's local frame (mirroring the per-grid
// cameras); the shader works entirely in grid-local space. DL.0 wires the
// buffers + uniform fields + bindings; the shader receives them but does
// not yet read them (the hit-site shading lands in DL.1+).

/// Max point lights honoured per frame. Excess are dropped with a warning
/// (never silently truncated). The per-grid buffer is sized
/// `grid_count * point_count`.
pub const MAX_POINT_LIGHTS: usize = 32;
/// Max simultaneous shadow casters (the sun counts as one). Lights flagged
/// to cast beyond this are demoted to shadowless with a warning. Enforced
/// in DL.3 (shadow stage); declared here so the budget is one constant.
pub const MAX_SHADOW_CASTERS: usize = 4;

/// A point light in a grid's **local** space, as handed to
/// [`GpuRenderer::set_scene_lights`]. The facade transforms world-space
/// `roxlap_render::PointLight`s into each grid's frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuLight {
    /// Grid-local position (voxel units).
    pub position: [f32; 3],
    /// Hard cutoff distance, world/voxel units.
    pub radius: f32,
    /// Linear RGB, `0..1`.
    pub color: [f32; 3],
    /// Scalar multiplier on [`Self::color`] in the diffuse term
    /// (`albedo · color · intensity · N·L · falloff`). `1.0` = nominal;
    /// values above 1 over-brighten.
    pub intensity: f32,
    /// Whether this light marches occlusion (shadow) rays. Honoured up
    /// to the [`MAX_SHADOW_CASTERS`] budget (the sun counts as one);
    /// over-budget lights are demoted to shadowless with a warning.
    pub casts_shadow: bool,
    /// SL — spot (cone) axis: unit direction the light shines **along**,
    /// in the same frame as [`Self::position`] (grid-local for the scene
    /// pass, world for the sprite pass). Ignored when [`Self::cos_outer`]
    /// is `-1.0`.
    pub spot_dir: [f32; 3],
    /// SL — cosine of the inner cone half-angle (full brightness within it).
    pub cos_inner: f32,
    /// SL — cosine of the outer cone half-angle (zero past it; soft between).
    /// `-1.0` (180° cone) ⇒ a pure point light: the cone mask is skipped.
    pub cos_outer: f32,
}

/// The whole per-frame light environment, already transformed per grid.
/// `grid_sun_dirs` and `grid_point_lights` are indexed by grid (outer
/// length == `grid_count`); empty ⇒ that light type is off. Set each frame
/// via [`GpuRenderer::set_scene_lights`]; [`Default`] = no lights (the
/// pre-DL render).
#[derive(Clone, Default, PartialEq)]
pub struct SceneLights {
    /// Whether a dynamic-lighting rig is active this frame. `false` (the
    /// default) ⇒ the shader takes the unchanged baked-only path
    /// (byte-identical to pre-DL). `true` ⇒ the lit path runs (ambient
    /// term + sun + point lights), even with no sun/points set, so the
    /// `ambient` multiplier still applies.
    pub enabled: bool,
    /// Water Z, inverse spacing, time, inverse half-depth, then RGB and enable.
    pub caustics: [[f32; 4]; 2],
    /// Per-grid unit direction **to** the sun (grid-local). Empty ⇒ no sun.
    pub grid_sun_dirs: Vec<[f32; 3]>,
    /// Sun colour, linear RGB `0..1`. The shader's sun term is
    /// `albedo · sun_color · sun_intensity · N·L · shadow`.
    pub sun_color: [f32; 3],
    /// Scalar multiplier on [`Self::sun_color`]; `0.0` blacks the sun
    /// out even when `grid_sun_dirs` is set.
    pub sun_intensity: f32,
    /// Whether the sun marches shadow rays. When `true` the sun takes
    /// the first slot of the [`MAX_SHADOW_CASTERS`] budget.
    pub sun_casts_shadow: bool,
    /// Per-grid point lights (grid-local). Outer len == `grid_count`; the
    /// inner len (the point count) is the same for every grid.
    pub grid_point_lights: Vec<Vec<GpuLight>>,
    /// Multiplier on the baked ambient byte.
    pub ambient: [f32; 3],
    /// Fraction of a caster's light removed at shadowed hits, `0..=1`
    /// (`1.0` = fully black shadows, `0.0` = shadows invisible). The
    /// shader applies `in_shadow = 1 - shadow_strength`; the facade
    /// default is `0.7`.
    pub shadow_strength: f32,
    /// Shadow-ray origin offset along the hit's surface normal, in
    /// voxel units — kills self-shadow acne. The facade passes
    /// `LightRig::shadow_bias_voxels` (default `1.5`).
    pub shadow_bias: f32,
    /// Length cap for **sun** shadow rays, world/voxel units (facade
    /// default `512`). Point-light shadow rays stop at the light itself
    /// instead.
    pub shadow_max_dist: f32,
    /// Hard cap on voxel steps per shadow ray so the occlusion march
    /// always terminates (the facade passes `256`). Past the cap the
    /// point is treated as unshadowed.
    pub shadow_max_steps: u32,
    /// DL.4 — **world-space** unit direction to the sun, for the sprite
    /// pass (sprites render in world space, not grid-local). `[0;3]` ⇒ no
    /// sun. Empty `grid_sun_dirs` and a zero `world_sun_dir` both mean
    /// "no sun" for their respective passes.
    pub world_sun_dir: [f32; 3],
    /// DL.4 — world-space point lights for the sprite pass (positions in
    /// world coords; same colour/intensity/radius as the per-grid copies).
    pub world_points: Vec<GpuLight>,
    /// DL.6 — stylized cel banding: `0` = smooth, `≥1` = quantize the
    /// diffuse to `bands + 1` levels + gradient-map the sun key.
    pub style_bands: u32,
    /// DL.6 — cool shadow/ambient tint (the stylized ramp's unlit end).
    pub shadow_tint: [f32; 3],
}

impl SceneLights {
    pub(super) fn sprite_points(&self) -> &[GpuLight] {
        &self.world_points[..self.world_points.len().min(MAX_POINT_LIGHTS)]
    }

    /// The grid shadow budget doesn't apply to world-space sprite lights.
    pub(super) fn pack_sprite_lights(&self) -> Vec<GpuPointLight> {
        self.sprite_points()
            .iter()
            .map(|p| p.packed(true))
            .collect()
    }

    /// The scene packer grants shadow slots from the first grid's row.
    /// Sprites use a separate world-space list, even in a gridless scene.
    pub(super) fn needs_shadows(&self) -> bool {
        let mut points = self
            .grid_point_lights
            .first()
            .into_iter()
            .flatten()
            .chain(&self.world_points);
        self.enabled && (self.sun_casts_shadow || points.any(|p| p.casts_shadow))
    }
}

/// One point light packed for the GPU (binding 18, std430, 64 bytes —
/// four `vec4<f32>`). Mirrors `PointLight` in `scene_dda.wgsl` and
/// `sprite_model_dda.wgsl`. SL grew this 48→64 for the spot (cone) fields;
/// a `-1.0` `cos_outer` marks a pure point light (cone mask skipped).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuPointLight {
    pub(crate) pos: [f32; 3],
    pub(crate) radius: f32,
    pub(crate) color: [f32; 3],
    pub(crate) intensity: f32,
    // SL — spot (cone) fields. `cos_outer == -1.0` ⇒ omnidirectional point.
    pub(crate) spot_dir: [f32; 3],
    pub(crate) cos_outer: f32,
    pub(crate) cos_inner: f32,
    pub(crate) casts_shadow: u32,
    pub(crate) _pad: [u32; 2],
}

// SL — the std430 stride must stay locked to the WGSL `PointLight` (four
// `vec4<f32>`); a mismatch silently corrupts every light past the first.
const _: () = assert!(core::mem::size_of::<GpuPointLight>() == 64);

/// DL — inject each grid's sun direction into `cam_vec[g].sun_dir`
/// (binding 15). PF.5 — split from [`pack_scene_lights`]: the camera
/// vector is rebuilt every frame, so the injection must run every frame,
/// while the point-light pack is gated behind the lights dirty flag.
pub(crate) fn inject_grid_sun_dirs(lights: &SceneLights, cam_vec: &mut [SceneDdaPerGridCamera]) {
    if lights.grid_sun_dirs.is_empty() {
        return;
    }
    for (g, cam) in cam_vec.iter_mut().enumerate() {
        let d = lights.grid_sun_dirs.get(g).copied().unwrap_or([0.0; 3]);
        cam.sun_dir = [d[0], d[1], d[2], 0.0];
    }
}

impl GpuLight {
    pub(super) fn packed(&self, allow_shadow: bool) -> GpuPointLight {
        GpuPointLight {
            pos: self.position,
            radius: self.radius,
            color: self.color,
            intensity: self.intensity,
            spot_dir: self.spot_dir,
            cos_outer: self.cos_outer,
            cos_inner: self.cos_inner,
            casts_shadow: u32::from(self.casts_shadow && allow_shadow),
            _pad: [0; 2],
        }
    }
}

/// Both shaders use the same bit layout. Their sun directions are in
/// different coordinate systems, so the caller supplies the two sun bits.
pub(super) fn sun_flags(sun: bool, casts: bool, enabled: bool) -> u32 {
    u32::from(sun) | (u32::from(casts) << 1) | (u32::from(enabled) << 2)
}

/// Grant slots by index in the first grid. The same light has different
/// positions in other grids, but consumes just one shadow slot.
fn shadow_slots(row: &[GpuLight], sun_casts: bool) -> Vec<bool> {
    let budget = MAX_SHADOW_CASTERS - usize::from(sun_casts);
    let mut casters = 0;
    let slots = row
        .iter()
        .map(|light| {
            casters += usize::from(light.casts_shadow);
            light.casts_shadow && casters <= budget
        })
        .collect();
    let demoted = casters.saturating_sub(budget);
    if demoted > 0 {
        eprintln!(
            "roxlap-gpu: {demoted} shadow-casting point lights > MAX_SHADOW_CASTERS ({MAX_SHADOW_CASTERS}); demoting the excess to shadowless"
        );
    }
    slots
}

/// Binding 18 is grid-major. Every row has the width of the capped first
/// row, with missing entries padded to keep the shader's stride constant.
pub(crate) fn pack_scene_lights(
    lights: &SceneLights,
    grid_count: usize,
) -> (Vec<GpuPointLight>, u32, u32) {
    let sun = !lights.grid_sun_dirs.is_empty();
    let sun_casts = sun && lights.sun_casts_shadow;
    let first = lights
        .grid_point_lights
        .first()
        .map_or(&[][..], Vec::as_slice);
    let point_count = first.len();
    if point_count > MAX_POINT_LIGHTS {
        eprintln!(
            "roxlap-gpu: {point_count} point lights > MAX_POINT_LIGHTS ({MAX_POINT_LIGHTS}); dropping the excess"
        );
    }
    let count = point_count.min(MAX_POINT_LIGHTS);
    let slots = shadow_slots(&first[..count], sun_casts);
    let mut packed = Vec::with_capacity(grid_count * count);
    for g in 0..grid_count {
        let row = lights.grid_point_lights.get(g);
        for (i, &allow) in slots.iter().enumerate() {
            let light = row.and_then(|r| r.get(i));
            packed.push(light.map_or_else(GpuPointLight::zeroed, |l| l.packed(allow)));
        }
    }
    (
        packed,
        sun_flags(sun, sun_casts, lights.enabled),
        count as u32,
    )
}

impl GpuRenderer {
    /// DL — set the per-frame dynamic lights (sun + point lights), already
    /// transformed into each grid's local frame. Call once per frame before
    /// [`Self::render_scene`] (the facade does this from
    /// `FrameParams::lights`). [`SceneLights::default`] clears all lights —
    /// the pre-DL render. GPU-only; the CPU backend has no analogue.
    /// PF.5 — an unchanged rig is a no-op: `render_scene` re-packs +
    /// re-uploads the light buffers only when this actually stores
    /// something different, so a static rig costs nothing per frame.
    pub fn set_scene_lights(&mut self, lights: SceneLights) {
        if self.scene_lights != lights {
            self.scene_lights = lights;
            self.dirty.mark_lights_changed();
        }
    }
}

impl HeadlessSceneRenderer {
    /// DL — set dynamic lights for subsequent [`Self::render`] calls
    /// (already in grid-local space). Lets tests exercise the lit path
    /// (sun N·L, point lights). Default = none (baked-only).
    pub fn set_scene_lights(&mut self, lights: SceneLights) {
        self.lights = lights;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn point(casts_shadow: bool) -> GpuLight {
        GpuLight {
            position: [1., 2., 3.],
            radius: 5.,
            color: [0.2, 0.4, 0.6],
            intensity: 1.,
            casts_shadow,
            spot_dir: [0.; 3],
            cos_inner: 1.,
            cos_outer: -1.,
        }
    }

    #[test]
    fn sprite_points_keep_world_shadow_flags_up_to_the_light_cap() {
        let mut rig = SceneLights {
            world_points: vec![point(true); MAX_POINT_LIGHTS + 1],
            ..Default::default()
        };
        rig.world_points[0].casts_shadow = false;
        let points = rig.pack_sprite_lights();
        assert_eq!(points.len(), MAX_POINT_LIGHTS);
        assert_eq!(points[0].casts_shadow, 0);
        assert!(points[1..].iter().all(|p| p.casts_shadow == 1));
    }

    #[test]
    fn unlit_and_sun_only_grids_need_no_point_storage() {
        let mut rig = SceneLights::default();
        for flags in [0, 3] {
            let (packed, bits, count) = pack_scene_lights(&rig, 2);
            assert!(packed.is_empty());
            assert_eq!((bits, count), (flags, 0));
            rig.grid_sun_dirs = vec![[0., 0., -1.]; 2];
            rig.sun_casts_shadow = true;
        }
    }

    #[test]
    fn the_sun_takes_the_first_shadow_slot() {
        let rig = SceneLights {
            grid_sun_dirs: vec![[0., 0., -1.]],
            sun_casts_shadow: true,
            grid_point_lights: vec![vec![point(true); MAX_SHADOW_CASTERS]],
            ..Default::default()
        };
        let (packed, _, _) = pack_scene_lights(&rig, 1);
        assert_eq!(packed.last().unwrap().casts_shadow, 0);
        assert_eq!(packed[0].casts_shadow, 1);
    }

    #[test]
    fn shadow_slots_follow_grid_zero_even_for_short_or_missing_rows() {
        let mut row = vec![point(true); MAX_POINT_LIGHTS + 1];
        row[1].casts_shadow = false;
        let mut rig = SceneLights {
            enabled: true,
            sun_casts_shadow: true,
            grid_sun_dirs: vec![[0., 0., -1.]],
            grid_point_lights: vec![row, vec![point(false), point(true)]],
            ..Default::default()
        };
        let (packed, flags, count) = pack_scene_lights(&rig, 3);
        assert_eq!(flags, 0b111);
        assert_eq!(count as usize, MAX_POINT_LIGHTS);
        assert_eq!(packed.len(), 3 * MAX_POINT_LIGHTS);
        let shadows =
            |row: &[GpuPointLight]| row.iter().map(|p| p.casts_shadow).collect::<Vec<_>>();
        assert_eq!(shadows(&packed[..6]), [1, 0, 1, 1, 0, 0]);
        assert_eq!(shadows(&packed[MAX_POINT_LIGHTS..][..2]), [0, 0]);
        assert!(
            bytemuck::cast_slice::<_, u8>(&packed[MAX_POINT_LIGHTS + 2..])
                .iter()
                .all(|&b| b == 0)
        );

        rig.grid_sun_dirs.clear();
        let (packed, flags, _) = pack_scene_lights(&rig, 1);
        assert_eq!(flags, 0b100);
        assert_eq!(shadows(&packed[..6]), [1, 0, 1, 1, 1, 0]);
        rig.grid_sun_dirs.push([1., 0., 0.]);
        rig.sun_casts_shadow = false;
        rig.enabled = false;
        let (packed, flags, _) = pack_scene_lights(&rig, 1);
        assert_eq!(flags, 0b001);
        assert_eq!(shadows(&packed[..6]), [1, 0, 1, 1, 1, 0]);
    }

    #[test]
    fn shadow_march_follows_the_rig_in_both_coordinate_systems() {
        let point = point(false);
        let mut rig = SceneLights {
            enabled: true,
            grid_sun_dirs: vec![[0.0, 0.0, -1.0]],
            grid_point_lights: vec![vec![point, point]],
            world_points: vec![point, point],
            ..Default::default()
        };
        assert!(!rig.needs_shadows());
        rig.sun_casts_shadow = true;
        assert!(rig.needs_shadows());
        rig.sun_casts_shadow = false;
        rig.grid_point_lights[0][1].casts_shadow = true;
        assert!(rig.needs_shadows());
        rig.grid_point_lights.clear();
        assert!(!rig.needs_shadows());
        rig.world_points[1].casts_shadow = true;
        assert!(rig.needs_shadows());
        rig.enabled = false;
        assert!(!rig.needs_shadows());
    }
}
