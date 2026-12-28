//! Cameras, lights and transforms as each grid sees them.
use super::GpuBackend;
use crate::{Camera, FrameParams, PointLight, Scene, SpotLight};
use glam::DVec3;
use roxlap_gpu::GpuLight;

fn point_light(light: &PointLight, position: [f32; 3]) -> GpuLight {
    GpuLight {
        position,
        radius: light.radius,
        color: light.color,
        intensity: light.intensity,
        casts_shadow: light.casts_shadow,
        // Below every cosine, so the shader applies no cone.
        spot_dir: [0.0, 0.0, 1.0],
        cos_inner: -1.0,
        cos_outer: -1.0,
    }
}

fn spot_light(light: &SpotLight, position: [f32; 3], spot_dir: [f32; 3]) -> GpuLight {
    GpuLight {
        position,
        radius: light.radius,
        color: light.color,
        intensity: light.intensity,
        casts_shadow: light.casts_shadow,
        spot_dir,
        cos_inner: light.cos_inner(),
        cos_outer: light.cos_outer(),
    }
}

impl GpuBackend {
    /// DL — translate the per-frame world-space [`LightRig`] into each
    /// grid's local frame (sun direction as a vector, point positions as
    /// points — mirroring [`grid_local_camera`]) and upload it. `None`
    /// clears all lights (the pre-DL render). Iterates `self.grid_ids` in
    /// the same order as [`Self::grid_cameras`], so per-grid light rows
    /// line up with the per-grid cameras `render_scene` marches with.
    pub(super) fn sync_lights(&mut self, scene: &Scene, frame: &FrameParams) {
        let Some(rig) = frame.lights.as_ref() else {
            self.gpu
                .set_scene_lights(roxlap_gpu::SceneLights::default());
            return;
        };
        let mut lights = roxlap_gpu::SceneLights {
            caustics: frame
                .caustics
                .map_or([[0.0; 4]; 2], roxlap_core::Caustics::uniforms),
            // A rig is present ⇒ take the lit path (so `ambient` applies even
            // with no sun/points). `None` keeps the default `enabled: false`.
            enabled: true,
            sun_color: rig.sun.map_or([0.0; 3], |s| s.color),
            sun_intensity: rig.sun.map_or(0.0, |s| s.intensity),
            sun_casts_shadow: rig.sun.is_some_and(|s| s.casts_shadow),
            ambient: rig.ambient,
            shadow_strength: rig.shadow_strength,
            shadow_bias: rig.shadow_bias_voxels,
            shadow_max_dist: rig.shadow_max_dist,
            // Shadow-ray voxel-step budget (consumed in DL.3). SC.4 — a
            // shadow ray crossing a *fine* grid's chunk marches many tiny
            // voxels of empty space (the shadow inner loop has no empty-skip),
            // so a fine occluder (a mini ship over a coarse planet) can need
            // more than the pre-scale 256; 768 matches the primary ray's
            // `MAX_INNER_STEPS` and is still bounded by `shadow_max_dist`. The
            // CPU occluder uses 4096 + a three-tier skip.
            shadow_max_steps: 768,
            // DL.6 — stylized lighting (cel banding + gradient-map ramp).
            style_bands: rig.bands,
            shadow_tint: rig.shadow_tint,
            ..Default::default()
        };
        for gid in &self.grid_ids {
            let (rotation, origin) = scene
                .grid(*gid)
                .map_or((glam::DQuat::IDENTITY, DVec3::ZERO), |g| {
                    (g.transform.rotation, g.transform.origin)
                });
            if let Some(sun) = rig.sun {
                lights
                    .grid_sun_dirs
                    .push(grid_local_sun_dir(rotation, sun.direction));
            }
            let points = rig
                .points
                .iter()
                .map(|p| point_light(p, grid_local_point(rotation, origin, p.position)));
            // The cone axis is where the light goes, so it isn't negated.
            let spots = rig.spots.iter().map(|s| {
                let position = grid_local_point(rotation, origin, s.position);
                spot_light(s, position, grid_local_dir(rotation, s.direction))
            });
            let pts = points.chain(spots).collect();
            lights.grid_point_lights.push(pts);
        }
        // DL.4 — world-space copies for the sprite pass (sprites render in
        // world space, not grid-local). Sun dir = normalized −travel.
        if let Some(sun) = rig.sun {
            let to_sun = (-DVec3::from_array(sun.direction.map(f64::from))).normalize_or_zero();
            lights.world_sun_dir = to_sun.as_vec3().to_array();
        }
        // In the same order as each grid's lights.
        let points = rig.points.iter().map(|p| point_light(p, p.position));
        let spots = rig
            .spots
            .iter()
            .map(|s| spot_light(s, s.position, s.axis()));
        lights.world_points = points.chain(spots).collect();
        self.gpu.set_scene_lights(lights);
    }

    /// One per-grid [`roxlap_gpu::Camera`]: the world camera
    /// transformed into each grid's local frame via the inverse
    /// `GridTransform`. Moved from the scene-demo's `redraw_gpu`.
    pub(super) fn grid_cameras(&self, scene: &Scene, camera: &Camera) -> Vec<roxlap_gpu::Camera> {
        let mut cameras = Vec::with_capacity(self.grid_ids.len());
        for gid in &self.grid_ids {
            let Some(grid) = scene.grid(*gid) else {
                cameras.push(roxlap_gpu::Camera::default());
                continue;
            };
            cameras.push(grid_local_camera(
                grid.transform.rotation,
                grid.transform.origin,
                camera,
            ));
        }
        cameras
    }

    /// XS.3 — per-grid world transforms (parallel to [`Self::grid_cameras`]):
    /// world origin + the local→world rotation columns, for cross-grid shadows.
    pub(super) fn grid_world_transforms(
        &self,
        scene: &Scene,
        view_cutout: Option<&crate::ViewCutout>,
    ) -> Vec<roxlap_gpu::GridWorldTransform> {
        let mut out = Vec::with_capacity(self.grid_ids.len());
        for gid in &self.grid_ids {
            let Some(grid) = scene.grid(*gid) else {
                out.push(roxlap_gpu::GridWorldTransform::default());
                continue;
            };
            let o = grid.transform.origin;
            let r = grid.transform.rotation;
            let col = |v: DVec3| {
                let w = r * v;
                w.as_vec3().to_array()
            };
            // OC — the cutout's focus + focus plane in this grid's
            // frame via the SHARED `roxlap-scene` conversion the CPU
            // path also calls (one formula, one crate — a hand-copy
            // drifting by a voxel would cut the floor out from under
            // the character on one backend only). The kernel marches
            // in world-scale grid units, so the voxel-space focus
            // scales back by `vws`.
            let cutout = view_cutout.map(|c| {
                let (local, plane) = roxlap_scene::render::cutout_grid_local(
                    DVec3::from_array(c.focus_world.map(f64::from)),
                    f64::from(c.z_bias),
                    &grid.transform,
                );
                let vws = grid.transform.voxel_world_size;
                ((local * vws).as_vec3().to_array(), plane)
            });
            out.push(roxlap_gpu::GridWorldTransform {
                origin: o.as_vec3().to_array(),
                rot_cols: [col(DVec3::X), col(DVec3::Y), col(DVec3::Z)],
                // SC.4 — the shader marcher scales chunk/voxel dims by this.
                voxel_world_size: grid.transform.voxel_world_size as f32,
                // CA — per-grid cutaway clip for the marcher/shadow
                // paths, plus the SCENE-side materialised-chunk XY
                // footprint for the sprite cull (the same set the CPU
                // footprint rule tests — never the GPU-resident slot
                // subset, which drifts on streaming grids).
                z_clip: grid.z_clip,
                cutaway_footprint: grid.cutaway_volume().map(|v| {
                    let (lo, hi) = v.footprint_xy();
                    let narrow = |v| glam::DVec2::from_array(v).as_vec2().to_array();
                    (narrow(lo), narrow(hi))
                }),
                // `i32::MIN` = no cutout (the kernel's first-gate
                // sentinel).
                cutout_focus_z: cutout.map_or(i32::MIN, |(_, plane)| plane),
                cutout_focus_local: cutout.map_or([0.0; 3], |(local, _)| local),
            });
        }
        out
    }
}

/// Transform a world [`Camera`] into a grid's local frame: apply the
/// inverse grid rotation to the basis + the origin-relative position.
/// Rigid transforms preserve handedness, so `right × down == forward`
/// carries through — important, since a flipped basis silently culls
/// the whole grid (see the voxlap-basis-chirality note).
pub(crate) fn grid_local_camera(
    rotation: glam::DQuat,
    origin: DVec3,
    camera: &Camera,
) -> roxlap_gpu::Camera {
    let inv_rot = rotation.inverse();
    let local_pos = inv_rot * (DVec3::from_array(camera.pos) - origin);
    let local_right = inv_rot * DVec3::from_array(camera.right);
    let local_down = inv_rot * DVec3::from_array(camera.down);
    let local_forward = inv_rot * DVec3::from_array(camera.forward);
    roxlap_gpu::Camera {
        position: local_pos.as_vec3().to_array(),
        right: local_right.as_vec3().to_array(),
        down: local_down.as_vec3().to_array(),
        forward: local_forward.as_vec3().to_array(),
        // fov is passed to render_scene separately; the per-grid
        // Camera's fov field is unused by the marcher.
        fov_y_rad: 60_f32.to_radians(),
    }
}

/// DL — a world-space sun **travel** direction → the unit direction **to**
/// the sun in a grid's local frame. A direction is a vector, so only the
/// inverse rotation applies (no translation); the negation flips travel →
/// toward-light for the shader's N·L. Handedness is preserved (rigid
/// rotation), so the sign convention stays consistent under rotation — the
/// chirality footgun the per-grid cameras also have to respect.
pub(crate) fn grid_local_sun_dir(rotation: glam::DQuat, travel_world: [f32; 3]) -> [f32; 3] {
    let to_sun = (rotation.inverse() * (-DVec3::from_array(travel_world.map(f64::from))))
        .normalize_or_zero();
    to_sun.as_vec3().to_array()
}

/// DL — a world-space point-light position → its position in a grid's
/// local frame (inverse rotation + origin-relative translation, exactly
/// like [`grid_local_camera`]'s position).
pub(crate) fn grid_local_point(
    rotation: glam::DQuat,
    origin: DVec3,
    pos_world: [f32; 3],
) -> [f32; 3] {
    let local = rotation.inverse() * (DVec3::from_array(pos_world.map(f64::from)) - origin);
    local.as_vec3().to_array()
}

/// SL — a world-space spot cone axis (travel direction) → its grid-local
/// frame. Like [`grid_local_sun_dir`] but WITHOUT the negation: the shader's
/// `spot_cone` wants the travel direction, not the toward-light vector.
pub(crate) fn grid_local_dir(rotation: glam::DQuat, dir_world: [f32; 3]) -> [f32; 3] {
    let d = (rotation.inverse() * DVec3::from_array(dir_world.map(f64::from))).normalize_or_zero();
    d.as_vec3().to_array()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn world_cam() -> Camera {
        Camera {
            pos: [10.0, 20.0, 30.0],
            right: [1.0, 0.0, 0.0],
            down: [0.0, 0.0, 1.0],
            forward: [0.0, 1.0, 0.0],
        }
    }

    /// Sign of the basis triple product `(right × down) · forward` —
    /// the handedness a flipped transform would silently invert
    /// (→ whole-grid cull, per the voxlap-basis-chirality note).
    fn handedness(r: [f32; 3], d: [f32; 3], f: [f32; 3]) -> f32 {
        glam::Vec3::from_array(r)
            .cross(glam::Vec3::from_array(d))
            .dot(glam::Vec3::from_array(f))
            .signum()
    }

    #[test]
    fn identity_transform_is_pass_through() {
        let c = grid_local_camera(glam::DQuat::IDENTITY, DVec3::ZERO, &world_cam());
        assert_eq!(c.position, [10.0, 20.0, 30.0]);
        assert_eq!(c.right, [1.0, 0.0, 0.0]);
        assert_eq!(c.down, [0.0, 0.0, 1.0]);
        assert_eq!(c.forward, [0.0, 1.0, 0.0]);
    }

    #[test]
    fn origin_offset_shifts_position_only() {
        let c = grid_local_camera(
            glam::DQuat::IDENTITY,
            DVec3::new(10.0, 20.0, 30.0),
            &world_cam(),
        );
        assert_eq!(c.position, [0.0, 0.0, 0.0]);
        assert_eq!(c.forward, [0.0, 1.0, 0.0], "basis unaffected by origin");
    }

    #[test]
    fn rotation_preserves_basis_handedness() {
        // A proper rotation must NOT flip handedness — a flipped local
        // basis silently culls the whole grid in the marcher.
        let cam = world_cam();
        let world_h = handedness(
            [
                cam.right[0] as f32,
                cam.right[1] as f32,
                cam.right[2] as f32,
            ],
            [cam.down[0] as f32, cam.down[1] as f32, cam.down[2] as f32],
            [
                cam.forward[0] as f32,
                cam.forward[1] as f32,
                cam.forward[2] as f32,
            ],
        );
        let rot = glam::DQuat::from_euler(glam::EulerRot::XYZ, 0.5, -0.8, 0.3);
        let c = grid_local_camera(rot, DVec3::new(1.0, 2.0, 3.0), &cam);
        assert_eq!(
            handedness(c.right, c.down, c.forward),
            world_h,
            "grid-local transform flipped the basis handedness",
        );
    }

    // ───────────────────────── DL — light transforms ─────────────────────────

    fn approx(a: [f32; 3], b: [f32; 3]) {
        for i in 0..3 {
            assert!((a[i] - b[i]).abs() < 1e-5, "{a:?} != {b:?}");
        }
    }

    #[test]
    fn sun_dir_negates_travel_and_normalizes() {
        // Identity grid: a sun travelling +z (straight down, voxlap z-down)
        // → direction TO the sun is -z (straight up), unit length.
        let d = grid_local_sun_dir(glam::DQuat::IDENTITY, [0.0, 0.0, 5.0]);
        approx(d, [0.0, 0.0, -1.0]);
    }

    #[test]
    fn sun_dir_follows_inverse_grid_rotation() {
        // Grid yawed +90° about z: a world sun travelling +x maps to a
        // to-sun direction of -x in world, then into grid-local via the
        // inverse rotation. Cross-check against the raw quat math.
        let rot = glam::DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
        let got = grid_local_sun_dir(rot, [3.0, 0.0, 0.0]);
        let want = rot.inverse() * DVec3::new(-1.0, 0.0, 0.0); // -travel, normalized
        approx(got, want.as_vec3().to_array());
        // Still unit length after the rotation.
        let len = (got[0] * got[0] + got[1] * got[1] + got[2] * got[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-5, "sun dir not unit: {len}");
    }

    #[test]
    fn point_pos_is_translation_plus_inverse_rotation() {
        // Identity rotation: only the origin-relative shift applies.
        let p = grid_local_point(
            glam::DQuat::IDENTITY,
            DVec3::new(10.0, 20.0, 30.0),
            [12.0, 24.0, 33.0],
        );
        approx(p, [2.0, 4.0, 3.0]);
        // A light sitting on the grid origin maps to the local origin
        // regardless of rotation.
        let rot = glam::DQuat::from_euler(glam::EulerRot::XYZ, 0.4, -0.7, 0.2);
        let origin = DVec3::new(5.0, -6.0, 7.0);
        let at_origin = grid_local_point(rot, origin, [5.0, -6.0, 7.0]);
        approx(at_origin, [0.0, 0.0, 0.0]);
    }
}
