//! Moving the camera, lights and distances of a frame into one grid's voxel
//! frame.

use glam::{Affine3A, DAffine3, DMat3, DVec3};
use roxlap_core::dda::{CpuCutout, CpuLights, CpuPointLight, DdaEnv};
use roxlap_core::sky::Sky;
use roxlap_core::{Camera, WorldOccluder, WorldShadowCtx};

use super::CpuFog;
#[cfg(doc)]
use super::compose::scale_depth_rect;
use crate::{GridTransform, billboard};

/// Project a world-space [`Camera`] into a grid's local frame:
/// translate by `-transform.origin`, then apply
/// `transform.rotation.inverse()` to the position and the
/// orthonormal basis (`right` / `down` / `forward`).
///
/// Even for a rotated grid the ray march sees an axis-aligned chunk grid:
/// rotation is invisible below this layer.
///
/// The basis is rotated as a free vector (no translation
/// component); position is rotated about the grid origin.
pub(super) fn world_camera_to_grid_local(camera: &Camera, transform: &GridTransform) -> Camera {
    // SC — un-rotate into the grid frame, then divide the origin AND the
    // pinhole basis by the grid's world units per voxel so the whole
    // world ray `pos + t·(px·right + py·down + hz·forward)` maps into
    // voxel space. The caller scales the depth back to world units, see
    // `scale_depth_rect`.
    let vws = transform.voxel_world_size;
    let local_dir = |d| transform.world_dir_to_local(DVec3::from_array(d)) / vws;
    let local_pos = transform.world_to_local(DVec3::from_array(camera.pos));
    let local_right = local_dir(camera.right);
    let local_down = local_dir(camera.down);
    let local_forward = local_dir(camera.forward);
    Camera {
        pos: local_pos.to_array(),
        right: local_right.to_array(),
        down: local_down.to_array(),
        forward: local_forward.to_array(),
    }
}

/// SC — the world→grid-local camera divides the whole pinhole basis by
/// `vws` (see [`world_camera_to_grid_local`]), so the ray march
/// writes `depth = world / vws²` (see [`scale_depth_rect`]). Any WORLD distance
/// it compares against that depth must be divided by `vws²` so the
/// comparison fires at the intended world range.
///
/// This governs the two ray-*terminating* thresholds — the scan cutoff
/// (`max_scan_dist`, `depth > max_dist`) and the opaque-fog distance
/// (`fog_max_dist`, `depth >= fog_max_dist`). Both stop the ray, so
/// leaving them unscaled is **geometry-affecting**, not merely cosmetic: a
/// fine grid (`vws < 1`) would have its visible terrain clipped to
/// `range · vws²` — only 6 % of the intended distance at `vws = 0.25`.
///
/// Identity — and byte-identical — at `vws == 1.0`.
pub(super) fn scale_world_dist_f32(world_dist: f32, voxel_world_size: f64) -> f32 {
    if (voxel_world_size - 1.0).abs() <= f64::EPSILON {
        return world_dist;
    }
    (f64::from(world_dist) / (voxel_world_size * voxel_world_size)) as f32
}

/// SC — [`scale_world_dist_f32`] for the integer `max_scan_dist` handed to
/// the ray march. Rounds and clamps to `[1, i32::MAX]`. Identity at
/// `vws == 1.0` (byte-identical). The world-space grid distance cull uses
/// the *unscaled* `settings.max_scan_dist`, so only the copy passed to the
/// ray is rescaled here.
pub(super) fn scale_scan_dist_i32(max_scan_dist: i32, voxel_world_size: f64) -> i32 {
    if (voxel_world_size - 1.0).abs() <= f64::EPSILON {
        return max_scan_dist;
    }
    (f64::from(max_scan_dist) / (voxel_world_size * voxel_world_size))
        .round()
        .clamp(1.0, f64::from(i32::MAX)) as i32
}

/// SC.3 — a grid's bounding sphere in **world** space. [`billboard::grid_bounds`]
/// returns grid-local (voxel) units, so the world sphere scales the centre
/// AND radius by `voxel_world_size` (the centre is then rotated + translated
/// into world). Used by the per-frame distance cull, screen-rect projection,
/// billboard blit, and light-reach cull — all world-space. Identity — and
/// byte-identical — at `vws == 1.0`.
pub(super) fn grid_world_bounds(grid: &crate::Grid) -> (DVec3, f64) {
    let b = billboard::grid_bounds(grid);
    let vws = grid.transform.voxel_world_size;
    let centre = grid.transform.origin + grid.transform.rotation * (b.centre * vws);
    (centre, b.radius * vws)
}

/// The part of a grid's shading environment both render paths share: sky,
/// fog, side shades and the cutaway clip. Everything else is off.
///
/// Fog is on iff `fog.max_scan_dist > 0`. Opaque fog ends the ray, so its
/// distance is scaled like the scan cutoff (see [`scale_world_dist_f32`]).
/// Without fog its colour is `sky_color`, which glass with nothing behind it
/// is blended over.
pub(super) fn grid_env<'a>(
    grid: &crate::Grid,
    fog: CpuFog,
    sky_color: u32,
    sky: Option<&'a Sky>,
) -> DdaEnv<'a> {
    let (fog_color, fog_max_dist) = if fog.max_scan_dist > 0 {
        let dist = fog.max_scan_dist as f32;
        let vws = grid.transform.voxel_world_size;
        (fog.color, scale_world_dist_f32(dist, vws))
    } else {
        (sky_color, 0.0)
    };
    DdaEnv {
        sky,
        fog_color,
        fog_max_dist,
        side_shades: fog.side_shades,
        z_clip: grid.z_clip,
        ..DdaEnv::default()
    }
}

/// A grid's voxel coordinates → world units.
pub(super) fn voxel_to_world(transform: &GridTransform) -> Affine3A {
    DAffine3::from_scale_rotation_translation(
        DVec3::splat(transform.voxel_world_size),
        transform.rotation,
        transform.origin,
    )
    .as_affine3a()
}

/// XS.1 — pair the scene-wide occluder with a grid's local→world transform,
/// so its shadow rays are tested against every grid.
pub(super) fn world_shadow_ctx<'a>(
    occluder: &'a dyn WorldOccluder,
    transform: &GridTransform,
) -> WorldShadowCtx<'a> {
    WorldShadowCtx {
        occluder,
        // SC.2 — the origin stays at full f64 precision.
        origin: transform.origin,
        rotation: DMat3::from_quat(transform.rotation).as_mat3(),
        voxel_world_size: transform.voxel_world_size as f32,
    }
}

/// CPU.1 — transform world-space dynamic lights into a grid's local frame
/// (the same translate + inverse-rotation as [`world_camera_to_grid_local`]):
/// point positions are points (origin-relative + inverse-rotated); the sun
/// direction is a vector (inverse-rotated only). Point lights land in `scratch`
/// so the returned [`CpuLights`] can borrow them for the grid's render.
///
/// PF.7 (C4) — `grid_sphere` is the grid's world-space bounding sphere
/// `(centre, radius)`: a light whose reach-sphere can't touch it (with
/// slack for the shadow-bias sample offset) is dropped BEFORE the
/// transform, so the per-hit light loop never sees it. Conservative ⇒
/// byte-identical (a dropped light's `point_falloff` would be 0 at every
/// reachable sample anyway). `None` skips the cull.
pub(super) fn grid_local_lights<'a>(
    world: &CpuLights<'_>,
    transform: &GridTransform,
    scratch: &'a mut Vec<CpuPointLight>,
    grid_sphere: Option<(DVec3, f64)>,
) -> CpuLights<'a> {
    scratch.clear();
    if !world.enabled {
        return CpuLights::default();
    }
    let vws = transform.voxel_world_size;
    let sun_dir = if world.sun {
        let d = transform.world_dir_to_local(DVec3::from_array(world.sun_dir.map(f64::from)));
        d.as_vec3().to_array()
    } else {
        [0.0; 3]
    };
    // Shade samples sit on voxel surfaces inside the bounding sphere,
    // nudged up to `shadow_bias` along the normal — expand by that plus
    // a unit of float slack.
    let cull_slack = f64::from(world.shadow_bias) + 1.0;
    for p in world.points {
        if let Some((centre, radius)) = grid_sphere {
            let lp = DVec3::from_array(p.pos.map(f64::from));
            if (lp - centre).length() > f64::from(p.radius) + radius + cull_slack {
                continue;
            }
        }
        // SC — the shade evaluates falloff in the grid's VOXEL frame, so
        // the light's POSITION divides by `voxel_world_size` (a point)
        // and its RADIUS too (a world distance → voxel distance), so the
        // reach sphere stays the same world size. The cone axis is a
        // direction — scale-invariant (uniform scale), rotate only.
        let lp = transform.world_to_local(DVec3::from_array(p.pos.map(f64::from)));
        // SL — the cone axis is a vector: inverse-rotate only (no origin).
        let sd = transform.world_dir_to_local(DVec3::from_array(p.spot_dir.map(f64::from)));
        scratch.push(CpuPointLight {
            pos: lp.as_vec3().to_array(),
            color: p.color,
            intensity: p.intensity,
            radius: (f64::from(p.radius) / vws) as f32,
            casts_shadow: p.casts_shadow,
            spot_dir: sd.as_vec3().to_array(),
            cos_inner: p.cos_inner,
            cos_outer: p.cos_outer,
        });
    }
    CpuLights {
        enabled: true,
        caustics: world
            .caustics
            .map(|(field, _)| (field, voxel_to_world(transform))),
        sun: world.sun,
        sun_dir,
        sun_color: world.sun_color,
        sun_intensity: world.sun_intensity,
        sun_casts_shadow: world.sun_casts_shadow,
        points: scratch.as_slice(),
        ambient: world.ambient,
        bands: world.bands,
        shadow_tint: world.shadow_tint,
        shadow_strength: world.shadow_strength,
        shadow_bias: world.shadow_bias,
        // SC.2 — `shadow_max_dist` is a WORLD distance (uniform across grids):
        // the sun shadow ray works in this grid's VOXEL frame, so divide by
        // vws to a voxel cap. `WorldShadow`'s ×vws lift (or a single-grid
        // `SamplerShadow`'s voxel march) then reaches `shadow_max_dist` world
        // units on every grid — a fine grid (vws<1) gets full world shadow
        // reach instead of `shadow_max_dist·vws`. Point-light shadows are
        // unaffected (they march to the light's actual `dist`, not this cap).
        // Byte-identical at vws == 1.0.
        shadow_max_dist: (f64::from(world.shadow_max_dist) / vws) as f32,
    }
}

/// OC.0 — the frame's view cutout ("keyhole", stage OC) as the facade
/// hands it to the composed render: the view-cone half-angles (already
/// derived from the keyhole's pixel radius under the frame's own
/// projection — hazard 1: never window/host pixels; angles are
/// resolution- and rotation-invariant) plus the world-space camera +
/// focus the per-grid loop converts into each grid's frame (exactly
/// like the lights / CA clip conversions). Per-frame VIEW state —
/// primary rays only: shadows, occluders, collision and gameplay
/// raycasts never see it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneViewCutout {
    /// Tangent of the cone's outer half-angle (`radius_px / focal`).
    pub tan_outer: f32,
    /// Tangent of the full-reveal inner half-angle
    /// (`(radius − feather)/focal`, clamped ≥ 0): the reveal distance
    /// tapers linearly to zero between the two.
    pub tan_inner: f32,
    /// World-space focus point (the controlled character).
    pub focus_world: [f64; 3],
    /// How far short of the character column the reveal stops, WORLD
    /// units (non-negative); per grid it converts to voxel units
    /// (`/vws`) before entering the ray loop.
    pub margin: f32,
    /// Focus-plane bias, WORLD units along grid-local z (z-down:
    /// positive lowers the plane, cutting more). Divided by the grid's
    /// `voxel_world_size` at the per-grid conversion.
    pub z_bias: f64,
}

/// OC — the view cutout's focus in a grid's frame: world focus →
/// grid-local VOXEL coordinates plus the biased focus-plane z
/// (`floor()` into the kernels' `>> mip` integer domain). The ONE
/// conversion both backends' facades feed their kernels from — a
/// one-voxel drift between hand-copies would cut the floor out from
/// under the character on one backend only.
#[must_use]
pub fn cutout_grid_local(
    focus_world: DVec3,
    z_bias: f64,
    transform: &GridTransform,
) -> (DVec3, i32) {
    let vws = transform.voxel_world_size;
    let local = transform.world_to_local(focus_world);
    let plane = (local.z + z_bias / vws).floor() as i32;
    (local, plane)
}

/// OC — the frame's view cutout in a grid's voxel frame. The margin is a
/// linear distance, so it divides by `vws`, not by the `vws²` of ray depth;
/// the cone angles do not change.
pub(super) fn grid_local_cutout(cutout: &SceneViewCutout, transform: &GridTransform) -> CpuCutout {
    let (focus, focus_z) = cutout_grid_local(
        DVec3::from_array(cutout.focus_world),
        cutout.z_bias,
        transform,
    );
    CpuCutout {
        focus_local: focus.as_vec3().to_array(),
        tan_outer: cutout.tan_outer,
        tan_inner: cutout.tan_inner,
        margin: (f64::from(cutout.margin) / transform.voxel_world_size) as f32,
        focus_z,
    }
}
