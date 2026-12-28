//! The colour of a sprite's voxels: materials, tint and light.

use glam::{IVec3, Mat3, Vec3};
use roxlap_formats::Rgb;
use roxlap_formats::material::MaterialTable;
use roxlap_formats::sprite::{SPRITE_FLAG_LIGHT_AMBIENT_ONLY, SPRITE_FLAG_LIGHT_WORLD_UP};

use super::SpriteDense;
#[cfg(doc)]
use super::{ClipFlipbook, draw_sprite_dense_shaded};
use crate::color::{brightness, channels, f32_to_rgb, full_bright, pack, rgb_to_f32};
use crate::dda::{
    CpuLights, ShadowTester, WorldOccluder, WorldShadow, WorldShadowCtx, emissive_shade, shade,
    shade_dynamic,
};
use crate::face_cache::FaceCache;
use crate::grid_walk::GridWalk;

/// Material context for a translucent sprite draw (TV stage): the global
/// [`MaterialTable`] plus this instance's uniform material id and per-frame
/// alpha multiplier. Passed (as `Some`) to [`draw_sprite_dense_shaded`] /
/// [`ClipFlipbook::draw_frame_shaded`] to enable front-to-back
/// accumulate-and-continue compositing; `None` (or an all-opaque effective
/// material) takes the existing first-hit opaque path byte-for-byte.
#[derive(Clone, Copy)]
pub struct SpriteShade<'a> {
    /// Global voxel-material palette (per-voxel id → opacity + blend mode).
    pub materials: &'a MaterialTable,
    /// Uniform material id for every voxel of this sprite whose dense
    /// per-voxel `mat` array is empty (the TV.1 whole-sprite material).
    pub material: u8,
    /// Per-instance opacity multiplier (`255` = unscaled), so an effect can
    /// fade out by cheap per-frame updates without re-uploading the volume.
    pub alpha_mul: u8,
    /// Per-instance RGB colour tint, packed `0x00RRGGBB` — each rendered
    /// voxel's colour is multiplied by it. `0x00FF_FFFF` (white) is a no-op.
    pub tint: u32,
    /// DL.7 — world-space dynamic lights. When `enabled`, the opaque hit is
    /// lit (sun + point lights + cel + ramp, flat per voxel) instead of the
    /// baked `shade`. `CpuLights::default()` (disabled) ⇒ unchanged.
    pub lights: CpuLights<'a>,
    /// XS.2 — world-space scene occluder for **sprites receiving** hard
    /// shadows: a lit sprite voxel marches a shadow ray (world space) against
    /// this and is darkened where terrain / other sprites block the caster.
    /// `None` (the default) ⇒ unshadowed sprites (the pre-XS.2 look).
    pub shadow: Option<&'a dyn WorldOccluder>,
}

/// Per-instance RGB tint: multiply `color`'s RGB by `tint`'s (both packed,
/// `tint`'s channels normalised by 255), preserving `color`'s high byte. White
/// tint (`0x00FF_FFFF`) returns `color` unchanged. Mirrors the GPU `apply_tint`.
#[inline]
fn tint_packed(color: u32, tint: u32) -> u32 {
    if full_bright(tint) == full_bright(Rgb::WHITE.0) {
        return color;
    }
    pack(brightness(color), channels(color) * channels(tint) / 255)
}

/// Per-instance billboard lighting mode (BB.2b), decoded from the sprite
/// `flags` (bits 6/7). Controls the surface normal / direct-light handling at
/// the sprite shade site so a camera-facing billboard needn't suffer the
/// camera-dependent N·L of its (camera-tracking) face normal.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpriteLightMode {
    /// The DDA hit-face normal (default; today's DL.7 look).
    FaceNormal,
    /// A fixed world-up normal (stable directional shading).
    WorldUp,
    /// Ambient only — no sun / point-light direct term (flat cutout).
    AmbientOnly,
    /// Full-bright / emissive — the voxel colour at full intensity, ignoring
    /// lighting (glows: fire, spell auras). Encoded as **both** flag bits set.
    FullBright,
}

impl SpriteLightMode {
    /// Decode the mode from a sprite instance's `flags` word (bits
    /// 6/7 — `SPRITE_FLAG_LIGHT_WORLD_UP` /
    /// `SPRITE_FLAG_LIGHT_AMBIENT_ONLY`). Neither bit ⇒
    /// [`FaceNormal`](Self::FaceNormal) (the default); both ⇒
    /// [`FullBright`](Self::FullBright).
    #[must_use]
    pub fn from_flags(flags: u32) -> Self {
        let world_up = flags & SPRITE_FLAG_LIGHT_WORLD_UP != 0;
        let ambient_only = flags & SPRITE_FLAG_LIGHT_AMBIENT_ONLY != 0;
        match (ambient_only, world_up) {
            (true, true) => Self::FullBright, // both bits set
            (true, false) => Self::AmbientOnly,
            (false, true) => Self::WorldUp,
            (false, false) => Self::FaceNormal,
        }
    }
}

/// Shade a sprite voxel under a [`SpriteLightMode`] (BB.2b): `FaceNormal` is
/// the plain [`shade_dynamic`]; `WorldUp` swaps in a fixed world-up normal;
/// `AmbientOnly` drops the sun + point lights (and stylization) for a flat
/// ambient term. Shared by both sprite shade sites (opaque + translucent).
pub(super) fn shade_dynamic_mode(
    mode: SpriteLightMode,
    albedo: Vec3,
    n_world: Vec3,
    center: Vec3,
    shadow_offset: f32,
    lights: &CpuLights<'_>,
    tester: Option<&dyn ShadowTester>,
) -> u32 {
    let lit =
        |n, lights, tester| shade_dynamic(albedo, 1.0, n, center, shadow_offset, lights, tester);
    match mode {
        SpriteLightMode::FaceNormal => lit(n_world, lights, tester),
        // voxlap is z-down, so up is `-z`.
        SpriteLightMode::WorldUp => lit(Vec3::NEG_Z, lights, tester),
        SpriteLightMode::AmbientOnly => {
            let amb = CpuLights {
                sun: false,
                points: &[],
                bands: 0, // smooth ambient (no cel ramp toward shadow_tint)
                ..*lights
            };
            lit(n_world, &amb, None)
        }
        // Emissive: the voxel colour at full intensity, ignoring the rig.
        SpriteLightMode::FullBright => f32_to_rgb(albedo),
    }
}

/// Lit faces of one sprite: few are in view at once.
pub(super) type SpriteFaces = FaceCache<256>;

/// World-space centre of a voxel, for flat-per-voxel lighting.
#[inline]
fn voxel_center_world(basis: Mat3, pos: Vec3, pivot: Vec3, cell: [i32; 3]) -> Vec3 {
    pos + basis * (IVec3::from(cell).as_vec3() + 0.5 - pivot)
}

/// Turns the voxels of one sprite draw into final colours.
pub(super) struct VoxelShader<'a> {
    pub(super) dense: &'a SpriteDense,
    /// Instance pose: model→world basis and pivot position.
    pub(super) basis: Mat3,
    /// Inverse of `basis`.
    pub(super) minv: Mat3,
    pub(super) pos: Vec3,
    pub(super) light_mode: SpriteLightMode,
    pub(super) ctx: Option<&'a SpriteShade<'a>>,
}

impl VoxelShader<'_> {
    /// Material id of voxel `idx`: its own, or the whole sprite's.
    #[inline]
    pub(super) fn material_id(&self, ctx: &SpriteShade, idx: usize) -> u8 {
        let own = &self.dense.mat;
        if own.is_empty() {
            ctx.material
        } else {
            own[idx]
        }
    }

    /// Colour of voxel `idx`, where `walk` stands. In order: emissive (EV,
    /// ignores all lighting), dynamic lights (DL.7), else the baked `shade`;
    /// then the instance tint.
    #[inline]
    pub(super) fn color(
        &self,
        faces: &mut SpriteFaces,
        walk: &GridWalk,
        idx: usize,
        emissive: u8,
    ) -> u32 {
        let color = self.dense.col[idx];
        let lights = self.ctx.map(|c| &c.lights).filter(|l| l.enabled);
        let lit = match (emissive, lights) {
            (1.., _) => emissive_shade(color, emissive),
            (0, Some(lights)) => {
                let n = walk.normal();
                faces.get(walk.cell, n, || {
                    self.light(color, n.into(), walk.cell, lights)
                })
            }
            (0, None) => shade(color, 0),
        };
        tint_packed(lit, self.ctx.map_or(Rgb::WHITE.0, |c| c.tint))
    }

    /// Dynamic light on one voxel face, flat over the face. Shading is in
    /// world space, so the shadow query (XS.2) needs no transform.
    fn light(&self, color: u32, n_local: Vec3, cell: [i32; 3], lights: &CpuLights) -> u32 {
        let center = voxel_center_world(self.basis, self.pos, self.dense.pivot.into(), cell);
        let shadow = self.ctx.and_then(|c| c.shadow).map(|occ| WorldShadow {
            ctx: WorldShadowCtx::identity(occ),
        });
        let tester = shadow.as_ref().map(|t| t as &dyn ShadowTester);
        // The basis may be scaled: normals go through the inverse transpose,
        // and the shadow offset, given in voxels, grows with the voxel.
        let normal = (self.minv.transpose() * n_local).normalize_or_zero();
        let shadow_offset = lights.shadow_bias * (self.basis * n_local).length();
        shade_dynamic_mode(
            self.light_mode,
            rgb_to_f32(color),
            normal,
            center,
            shadow_offset,
            lights,
            tester,
        )
    }
}
