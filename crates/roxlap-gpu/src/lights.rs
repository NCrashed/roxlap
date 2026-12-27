//! Dynamic lights: what the host sets, and how it is packed for the
//! terrain and sprite passes.

use bytemuck::{Pod, Zeroable};

use crate::GpuRenderer;

/// Max point lights honoured per frame. Excess are dropped with a warning
/// (never silently truncated). The per-grid buffer is sized
/// `grid_count * point_count`.
pub const MAX_POINT_LIGHTS: usize = 32;
/// Max simultaneous shadow casters (the sun counts as one). Lights flagged
/// to cast beyond this are demoted to shadowless with a warning.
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
    /// World-space point lights for the sprite pass (positions in
    /// world coords; same colour/intensity/radius as the per-grid copies).
    pub world_points: Vec<GpuLight>,
    /// Stylized cel banding: `0` = smooth, `≥1` = quantize the
    /// diffuse to `bands + 1` levels + gradient-map the sun key.
    pub style_bands: u32,
    /// Cool shadow/ambient tint (the stylized ramp's unlit end).
    pub shadow_tint: [f32; 3],
}

impl SceneLights {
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

impl GpuPointLight {
    fn new(l: &GpuLight, casts_shadow: bool) -> Self {
        Self {
            pos: l.position,
            radius: l.radius,
            color: l.color,
            intensity: l.intensity,
            spot_dir: l.spot_dir,
            cos_outer: l.cos_outer,
            cos_inner: l.cos_inner,
            casts_shadow: casts_shadow.into(),
            _pad: [0; 2],
        }
    }
}

/// How the shaders read the lights of one frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct LightCounts {
    /// Bit 0: there is a sun. Bit 1: it casts shadows. Bit 2: dynamic
    /// lighting is on.
    pub(crate) sun_flags: u32,
    /// Lights per grid, or in the world list for sprites.
    pub(crate) points: u32,
}

impl LightCounts {
    fn new(lights: &SceneLights, sun: bool, points: usize) -> Self {
        let sun_casts = sun && lights.sun_casts_shadow;
        Self {
            sun_flags: u32::from(sun) | u32::from(sun_casts) << 1 | u32::from(lights.enabled) << 2,
            points: points.min(MAX_POINT_LIGHTS) as u32,
        }
    }

    fn sun_casts(self) -> bool {
        self.sun_flags & 2 != 0
    }
}

/// Which lights of a list may cast shadows: the first ones that ask, until
/// they and the sun have used up [`MAX_SHADOW_CASTERS`].
fn shadow_slots(row: &[GpuLight], sun_casts: bool) -> impl Iterator<Item = bool> + '_ {
    let mut free = MAX_SHADOW_CASTERS - usize::from(sun_casts);
    row.iter().take(MAX_POINT_LIGHTS).map(move |light| {
        let granted = light.casts_shadow && free > 0;
        free -= usize::from(granted);
        granted
    })
}

/// Lights for the terrain pass, one row per grid. The rows hold the same
/// lights and differ only in position. Logs what the caps drop, so call
/// it when the lights change and not every frame.
pub(crate) fn pack_scene_lights(
    lights: &SceneLights,
    grid_count: u32,
) -> (Vec<GpuPointLight>, LightCounts) {
    let row = |g: usize| {
        lights
            .grid_point_lights
            .get(g)
            .map_or(&[][..], Vec::as_slice)
    };
    let first = row(0);
    let counts = LightCounts::new(lights, !lights.grid_sun_dirs.is_empty(), first.len());
    let points = counts.points as usize;
    if first.len() > points {
        log::warn!(
            "{} point lights > MAX_POINT_LIGHTS ({MAX_POINT_LIGHTS}); dropping the excess",
            first.len()
        );
    }
    let asked =
        usize::from(counts.sun_casts()) + first[..points].iter().filter(|l| l.casts_shadow).count();
    if asked > MAX_SHADOW_CASTERS {
        log::warn!(
            "{asked} shadow casters > MAX_SHADOW_CASTERS ({MAX_SHADOW_CASTERS}); the last ones cast no shadow"
        );
    }
    // A light has the same index in every grid and takes one slot in all.
    let slots: Vec<_> = shadow_slots(first, counts.sun_casts()).collect();
    let mut packed = Vec::with_capacity(grid_count as usize * points);
    for g in 0..grid_count as usize {
        let lights = row(g).iter().zip(&slots);
        packed.extend(lights.map(|(l, &slot)| GpuPointLight::new(l, l.casts_shadow && slot)));
        packed.resize((g + 1) * points, GpuPointLight::zeroed());
    }
    (packed, counts)
}

/// Lights for the sprite pass, which works in world space.
pub(crate) fn pack_sprite_lights(lights: &SceneLights) -> (Vec<GpuPointLight>, LightCounts) {
    let sun = lights.world_sun_dir != [0.0; 3];
    let counts = LightCounts::new(lights, sun, lights.world_points.len());
    let slots = shadow_slots(&lights.world_points, counts.sun_casts());
    let packed = lights.world_points.iter().zip(slots);
    let packed = packed
        .map(|(l, slot)| GpuPointLight::new(l, slot))
        .collect();
    (packed, counts)
}

impl GpuRenderer {
    /// Set the per-frame dynamic lights (sun + point lights), already
    /// transformed into each grid's local frame. Call once per frame before
    /// [`Self::render_scene`] (the facade does this from
    /// `FrameParams::lights`). [`SceneLights::default`] clears all lights —
    /// the pre-DL render. GPU-only; the CPU backend has no analogue.
    /// An unchanged rig is a no-op: `render_scene` re-packs +
    /// re-uploads the light buffers only when this actually stores
    /// something different, so a static rig costs nothing per frame.
    pub fn set_scene_lights(&mut self, lights: SceneLights) {
        if self.scene_lights != lights {
            self.scene_lights = lights;
            self.scene_light_counts = None;
            self.sprite_light_counts = None;
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl crate::HeadlessSceneRenderer {
    /// Set dynamic lights for subsequent [`Self::render`] calls
    /// (already in grid-local space). Lets tests exercise the lit path
    /// (sun N·L, point lights). Default = none (baked-only).
    pub fn set_scene_lights(&mut self, lights: SceneLights) {
        self.lights = lights;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadow_march_follows_the_rig_in_both_coordinate_systems() {
        let point = GpuLight {
            position: [1.0; 3],
            radius: 5.0,
            color: [1.0; 3],
            intensity: 1.0,
            casts_shadow: false,
            spot_dir: [0.0; 3],
            cos_inner: 1.0,
            cos_outer: -1.0,
        };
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

    #[test]
    fn terrain_and_sprites_grant_the_same_lights_shadows() {
        let light = GpuLight {
            position: [0.0; 3],
            radius: 5.0,
            color: [1.0; 3],
            intensity: 1.0,
            casts_shadow: true,
            spot_dir: [0.0; 3],
            cos_inner: 1.0,
            cos_outer: -1.0,
        };
        let mut row = vec![light; MAX_POINT_LIGHTS + 3];
        row[1].casts_shadow = false;
        let mut rig = SceneLights {
            enabled: true,
            sun_casts_shadow: true,
            grid_sun_dirs: vec![[0.0, 0.0, -1.0]; 2],
            world_sun_dir: [0.0, 0.0, -1.0],
            grid_point_lights: vec![row.clone(), row.clone()],
            world_points: row,
            ..Default::default()
        };
        let casters = |lights: &[GpuPointLight]| -> Vec<usize> {
            let cast = |(i, l): (usize, &GpuPointLight)| (l.casts_shadow != 0).then_some(i);
            lights.iter().enumerate().filter_map(cast).collect()
        };
        let check = |rig: &SceneLights, sun_flags, expected: &[usize]| {
            let (terrain, counts) = pack_scene_lights(rig, 3);
            let (sprites, sprite_counts) = pack_sprite_lights(rig);
            assert_eq!(counts, sprite_counts);
            assert_eq!(counts.sun_flags, sun_flags);
            assert_eq!(counts.points as usize, MAX_POINT_LIGHTS);
            let rows: Vec<_> = terrain.chunks(MAX_POINT_LIGHTS).map(casters).collect();
            // The third grid has no row of its own.
            assert_eq!(rows, [expected, expected, &[]]);
            assert_eq!(casters(&sprites), expected);
        };
        check(&rig, 0b111, &[0, 2, 3]);
        rig.sun_casts_shadow = false;
        check(&rig, 0b101, &[0, 2, 3, 4]);
    }

    fn point(casts_shadow: bool) -> GpuLight {
        GpuLight {
            position: [1.0, 2.0, 3.0],
            radius: 5.0,
            color: [0.2, 0.4, 0.6],
            intensity: 1.0,
            casts_shadow,
            spot_dir: [0.0; 3],
            cos_inner: 1.0,
            cos_outer: -1.0,
        }
    }

    #[test]
    fn unlit_and_sun_only_grids_need_no_point_storage() {
        let mut rig = SceneLights::default();
        for sun_flags in [0, 3] {
            let (packed, counts) = pack_scene_lights(&rig, 2);
            assert!(packed.is_empty());
            assert_eq!(
                counts,
                LightCounts {
                    sun_flags,
                    points: 0
                }
            );
            rig.grid_sun_dirs = vec![[0.0, 0.0, -1.0]; 2];
            rig.sun_casts_shadow = true;
        }
    }

    #[test]
    fn shadow_slots_follow_grid_zero_even_for_short_or_missing_rows() {
        let mut row = vec![point(true); MAX_POINT_LIGHTS + 1];
        row[1].casts_shadow = false;
        let rig = SceneLights {
            enabled: true,
            sun_casts_shadow: true,
            grid_sun_dirs: vec![[0.0, 0.0, -1.0]],
            grid_point_lights: vec![row, vec![point(false), point(true)]],
            ..Default::default()
        };
        let (packed, counts) = pack_scene_lights(&rig, 3);
        assert_eq!(counts.points as usize, MAX_POINT_LIGHTS);
        assert_eq!(packed.len(), 3 * MAX_POINT_LIGHTS);
        let shadows =
            |row: &[GpuPointLight]| -> Vec<u32> { row.iter().map(|p| p.casts_shadow).collect() };
        assert_eq!(shadows(&packed[..6]), [1, 0, 1, 1, 0, 0]);
        assert_eq!(shadows(&packed[MAX_POINT_LIGHTS..][..2]), [0, 0]);
        assert!(
            bytemuck::cast_slice::<_, u8>(&packed[MAX_POINT_LIGHTS + 2..])
                .iter()
                .all(|&b| b == 0)
        );
    }

    #[test]
    fn sprites_take_the_sun_from_the_world_direction() {
        let mut rig = SceneLights {
            enabled: true,
            grid_sun_dirs: vec![[0.0, 0.0, -1.0]],
            ..Default::default()
        };
        assert_eq!(pack_sprite_lights(&rig).1.sun_flags, 0b100);
        rig.grid_sun_dirs.clear();
        rig.world_sun_dir = [0.0, 1.0, 0.0];
        rig.sun_casts_shadow = true;
        assert_eq!(pack_sprite_lights(&rig).1.sun_flags, 0b111);
    }
}
