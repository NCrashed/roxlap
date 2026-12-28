//! Surface shading: baked brightness, side shades, dynamic lights and fog.

use glam::{IVec3, Vec3};

use super::shadow::ShadowTester;
use super::{CpuLights, DdaEnv};
use crate::color::{NEUTRAL, brightness, channels, f32_to_rgb, pack, rgb_to_f32};
use crate::grid_walk::GridWalk;

/// Apply the voxel's baked directional brightness (Substage DDA.5).
///
/// Voxlap (and the GPU marcher, `grid_dda.wgsl`) store per-voxel
/// brightness in the colour's high byte on a `0..128` scale — `0x80`
/// is full brightness — written by `Grid::bake_lightmode` (estnorm
/// directional shading). The shaded channel is `c · a / 128`, so the
/// DDA matches the GPU look; an unbaked / full-bright voxel (`a =
/// 0x80`) passes through unchanged. Output alpha is normalised to
/// `0x80` (the standard "lit" flag; the present blit ignores it).
///
/// The renderer only *reads* the baked byte — it computes no normals
/// itself, so per-impact relight is free (re-bake the chunk and the
/// byte updates). The byte comes from [`crate::world_lighting`].
///
/// `bright_sub` is the per-face `side_shades` reduction (DDA.5): voxlap
/// subtracts it from the brightness byte before the multiply, so a
/// shaded face is uniformly darker. `0` = no side shading.
#[inline]
pub(crate) fn shade(color: u32, bright_sub: u32) -> u32 {
    scale(color, brightness(color).saturating_sub(bright_sub))
}

/// EV.1 — shade an **emissive** voxel: the baked brightness byte, the
/// per-face side shade and the dynamic rig are all ignored; the albedo
/// is scaled by `(128 + (emissive >> 1)) / 128` on the same `>> 7`
/// fixed-point ladder as [`shade`] — ~1.0× at `emissive = 0..=1` up to
/// ~2.0× over-bright (channel-clamped) at `255`. Fog is applied by the
/// caller as for any other hit.
#[inline]
pub(crate) fn emissive_shade(color: u32, emissive: u8) -> u32 {
    scale(color, NEUTRAL + u32::from(emissive >> 1))
}

/// `color` times `factor / NEUTRAL`, each channel clamped.
#[inline]
pub(super) fn scale(color: u32, factor: u32) -> u32 {
    let rgb = channels(color).map(|c| (c * factor / NEUTRAL).min(255));
    pack(NEUTRAL, rgb)
}

// CPU.1 — cel quantization: snap a 0..1 factor to `bands + 1` levels.
#[inline]
pub(super) fn cel_band(x: f32, bands: u32) -> f32 {
    let b = bands as f32;
    ((x * b).round() / b).clamp(0.0, 1.0)
}

// CPU.1 — point-light distance falloff (mirror of the GPU's): smooth
// quadratic from 1 at the light to 0 at `radius`, hard-cut beyond.
#[inline]
pub(super) fn point_falloff(d: f32, radius: f32) -> f32 {
    let x = (1.0 - d / radius).clamp(0.0, 1.0);
    x * x
}

// SL — Hermite `smoothstep` (mirror of WGSL's), with a defined hard-edge case:
// when `edge0 == edge1` WGSL is undefined, so we step at the shared threshold.
#[inline]
pub(super) fn smoothstep_scalar(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// SL — spot (cone) angular mask (mirror of the shaders' `spot_cone`). `ldir` is
// the unit direction from the surface TO the light; `axis` the cone axis (the
// way the light shines). Returns 1.0 for a pure point light (`cos_outer <=
// -0.999`, the 180° degenerate); else a soft `smoothstep` from 0 at the outer
// half-angle to 1 at the inner (hard step when the two coincide).
#[inline]
pub(super) fn spot_cone(ldir: Vec3, axis: Vec3, cos_inner: f32, cos_outer: f32) -> f32 {
    if cos_outer <= -0.999 {
        return 1.0;
    }
    let cd = -ldir.dot(axis);
    smoothstep_scalar(cos_outer, cos_inner, cd)
}

// CPU.1 — face normal (grid-local) from the crossed axis + step: points back
// toward the incoming ray. `axis == 3` (the camera is inside the voxel, so no
// face was crossed) falls back to up (-z, voxlap z-down).
#[inline]
pub(super) fn face_normal_cpu(axis: usize, step: [i32; 3]) -> Vec3 {
    let mut n = [0.0f32; 3];
    if axis < GridWalk::NO_AXIS {
        n[axis] = -(step[axis] as f32);
    } else {
        n[2] = -1.0;
    }
    n.into()
}

/// CPU.1 — dynamic-lighting shade for a terrain voxel (the CPU mirror of the
/// GPU `shade_lit`): raw albedo × (ambient/AO + sun + point lights), evaluated
/// **flat per voxel** (at the voxel centre, so a whole face reads one tone —
/// the retro look). `tester` decides what is in shadow; `None` leaves
/// everything lit. See [`shade_dynamic`] for the light model.
pub(super) fn shade_lit_cpu(
    color: u32,
    bright_sub: u32,
    axis: usize,
    step: [i32; 3],
    cellc: [i32; 3],
    cell_size: f32,
    l: &CpuLights<'_>,
    shadow: Option<&dyn ShadowTester>,
) -> u32 {
    let ao = brightness(color).saturating_sub(bright_sub) as f32 / NEUTRAL as f32;
    let n = face_normal_cpu(axis, step);
    // Voxel centre (grid-local) — flat per-voxel sample point.
    let center = (IVec3::from(cellc).as_vec3() + 0.5) * cell_size;
    // `shadow_bias` is meant for one-unit voxels, where the face is 0.5 from
    // the centre. Coarse voxels reach further, so start from their face.
    let shadow_offset = l.shadow_bias - 0.5 + cell_size / 2.0;
    let albedo = rgb_to_f32(color);
    shade_dynamic(albedo, ao, n, center, shadow_offset, l, shadow)
}

/// CPU.1/DL.7 — the shared dynamic-lighting core (terrain + sprites): raw
/// `albedo` × (ambient/AO + sun + point lights), sampled **flat per voxel**
/// at `sample` with unit surface normal `n`; shadow rays start
/// `shadow_offset` off `sample` along it. `bands > 0` quantizes (cel) and
/// gradient-maps the sun key from `shadow_tint` (cool) to the sun colour
/// (warm). Optional water caustics are additive. Returns a packed `0x80RRGGBB` colour.
pub(crate) fn shade_dynamic(
    albedo: Vec3,
    ao: f32,
    n: Vec3,
    sample: Vec3,
    shadow_offset: f32,
    l: &CpuLights<'_>,
    shadow: Option<&dyn ShadowTester>,
) -> u32 {
    // CPU.2 — shadow ray origin: bias off the surface along the normal to
    // avoid self-shadow acne (shared by every caster).
    let shadow_origin = sample + n * shadow_offset;

    // Sun key (0..1): N·L × shadow factor.
    let sun_key = if l.sun {
        let sun_dir = Vec3::from(l.sun_dir);
        let ndl = n.dot(sun_dir).max(0.0);
        let occluded = ndl > 0.0
            && l.sun_casts_shadow
            && shadow.is_some_and(|s| s.occluded(shadow_origin, sun_dir, l.shadow_max_dist));
        if occluded {
            ndl * (1.0 - l.shadow_strength)
        } else {
            ndl
        }
    } else {
        0.0
    };

    // Base term: ambient + sun. Smooth = additive; stylized = gradient map.
    let sun_color = Vec3::from(l.sun_color);
    let lit = if l.bands > 0 {
        let cool = Vec3::from(l.shadow_tint);
        let warm = sun_color * l.sun_intensity;
        albedo * ((cool + (warm - cool) * cel_band(sun_key, l.bands)) * ao)
    } else {
        albedo * Vec3::from(l.ambient) * ao + albedo * sun_color * l.sun_intensity * sun_key
    };

    let lit = if let Some((field, basis)) = l.caustics {
        let world = basis.transform_point3(sample);
        let normal = basis.transform_vector3(n).normalize_or_zero();
        lit + field.light(world, normal.z, albedo)
    } else {
        lit
    };

    f32_to_rgb(add_points(lit, albedo, n, sample, l, shadow_origin, shadow))
}

// `lit` plus the light of every point light. The shadow origin is shared with
// the sun. The caustic projection and the ambient term need no shadow ray or
// point-light traversal.
#[inline]
pub(super) fn add_points(
    mut lit: Vec3,
    albedo: Vec3,
    n: Vec3,
    sample: Vec3,
    l: &CpuLights<'_>,
    shadow_origin: Vec3,
    shadow: Option<&dyn ShadowTester>,
) -> Vec3 {
    // Light kept in shadow (1.0 ⇒ shadows effectively off).
    let in_shadow = 1.0 - l.shadow_strength;
    // Point lights (flat per voxel). CPU.2 — a flagged caster's shadow ray
    // marches to the light; an occluded sample keeps `in_shadow` of it.
    for p in l.points {
        let to_light = Vec3::from(p.pos) - sample;
        // PF.7 (C4) — squared-distance reject first: the sqrt only runs
        // for lights actually within radius (same thresholds squared).
        let d2 = to_light.length_squared();
        if d2 < p.radius * p.radius && d2 > 1e-8 {
            let dist = d2.sqrt();
            let ldir = to_light * (1.0 / dist);
            let ndl = n.dot(ldir).max(0.0);
            // SL — spot cone mask (1.0 for a pure point light). Computed
            // before the shadow march so an off-cone spot skips it entirely.
            let cone = spot_cone(ldir, p.spot_dir.into(), p.cos_inner, p.cos_outer);
            if ndl > 0.0 && cone > 0.0 {
                // The shadow ray starts off the surface, so aim it from there:
                // it has to end at the light, not in the ceiling behind it.
                let to_light = (Vec3::from(p.pos) - shadow_origin) / dist;
                let sh = if p.casts_shadow
                    && shadow.is_some_and(|s| s.occluded(shadow_origin, to_light, dist))
                {
                    in_shadow
                } else {
                    1.0
                };
                let f = ndl * point_falloff(dist, p.radius) * cone * sh;
                let f = if l.bands > 0 { cel_band(f, l.bands) } else { f };
                lit += albedo * Vec3::from(p.color) * p.intensity * f;
            }
        }
    }
    lit
}

/// Blend `color` toward `env.fog_color` by perpendicular `depth`
/// (linear, fully fogged at `env.fog_max_dist`). No-op when fog is
/// disabled (`fog_max_dist <= 0`).
#[inline]
pub(super) fn apply_fog(color: u32, depth: f32, env: &DdaEnv<'_>) -> u32 {
    if env.fog_max_dist <= 0.0 {
        return color;
    }
    let f = ((depth / env.fog_max_dist).clamp(0.0, 1.0) * 256.0) as u32; // 0..256
    let rgb = channels(color) * (256 - f) + channels(env.fog_color) * f;
    pack(NEUTRAL, rgb / 256)
}

/// Does any light need shadow rays?
pub(super) fn casts_shadows(lights: &CpuLights<'_>) -> bool {
    lights.enabled
        && lights.shadow_strength > 0.0
        && (lights.sun_casts_shadow || lights.points.iter().any(|p| p.casts_shadow))
}

/// Per-face brightness reduction for the hit face. `axis` is the axis
/// the ray crossed to enter the hit voxel (`3` = camera inside it, no face);
/// `step[axis]` gives the crossing direction. Maps to the
/// `[x-, x+, y-, y+, z-, z+]` `side_shades` entry of the face the ray
/// looks at (a `+step` crossing enters through the low / `-` face).
#[inline]
pub(super) fn side_shade_sub(env: &DdaEnv<'_>, axis: usize, step: [i32; 3]) -> u32 {
    if axis >= GridWalk::NO_AXIS {
        return 0;
    }
    let face = axis * 2 + usize::from(step[axis] < 0);
    env.side_shades[face].max(0) as u32
}
