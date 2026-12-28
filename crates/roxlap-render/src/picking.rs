//! From window pixels to the scene and back.
use crate::{Camera, Scene, SceneRenderer};
use glam::DVec3;

/// Result of [`SceneRenderer::pick`] — a resolved screen→world voxel
/// hit. `world` is the surface point (`cam.pos + t · normalize(ray)`);
/// `grid` + `voxel` are the owning grid and its **grid-local** voxel
/// (transform-correct for rotated / translated grids).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PickHit {
    /// World-space surface point of the hit.
    pub world: [f32; 3],
    /// The grid owning the hit voxel.
    pub grid: roxlap_scene::GridId,
    /// The hit voxel, in `grid`-local coordinates.
    pub voxel: glam::IVec3,
}

/// A world-space view ray: the canonical unproject output of
/// [`SceneRenderer::view_ray`]. `dir` is unit-length. Feed it straight
/// to [`roxlap_scene::Scene::raycast`] for depth-free, backend-agnostic
/// voxel picking (`scene.raycast(ray.origin, ray.dir, max_dist)`), or
/// intersect it with a plane for tile selection.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Ray {
    /// World-space ray origin (the camera position for view rays).
    pub origin: glam::DVec3,
    /// Unit-length world-space ray direction.
    pub dir: glam::DVec3,
}

/// The rendered pixel shown at window pixel `(x, y)`, or `None` outside.
pub(crate) fn window_to_render(
    (x, y): (u32, u32),
    window: (u32, u32),
    render: (u32, u32),
) -> Option<(u32, u32)> {
    let map = |at: u32, from: u32, to: u32| {
        (at < from).then(|| (u64::from(at) * u64::from(to) / u64::from(from)) as u32)
    };
    Some((map(x, window.0, render.0)?, map(y, window.1, render.1)?))
}

/// RP.0 — carry a pixel from one raster to another: the window and the
/// grid the scene is actually marched in.
///
/// **Both directions, one rule.** A host hands in window pixels (a
/// cursor) and gets window pixels back (a projected point), while the
/// marcher works in its own grid — so every one of those crossings is
/// this ratio, and the pair that went missing was the way back. Identity
/// when the two rasters agree, which is `RenderResolution::Native` and
/// was every frame before the scene could be marched smaller.
pub(crate) fn rescale_pixel(x: f64, y: f64, from: (u32, u32), to: (u32, u32)) -> (f64, f64) {
    if from.0 == 0 || from.1 == 0 || from == to {
        return (x, y);
    }
    (
        x * f64::from(to.0) / f64::from(from.0),
        y * f64::from(to.1) / f64::from(from.1),
    )
}

impl SceneRenderer {
    /// Project a world point to window pixel coordinates `(x, y)` under
    /// the projection the **last frame** rendered with — the backend-correct
    /// `world → screen` inverse of [`view_ray`](Self::view_ray). `None`
    /// before the first frame or for a point at/behind the camera near
    /// plane.
    ///
    /// Both backends honour their own projection (CPU `setcamera`
    /// `hx/hy/hz`, GPU vertical-FOV pinhole), so hosts never reconstruct
    /// it themselves. The returned `(x, y)` may fall outside `[0, w) ×
    /// [0, h)` for points off-screen but in front of the camera.
    #[must_use]
    pub fn project_point(&self, camera: &Camera, world: [f32; 3]) -> Option<(f32, f32)> {
        on_backend!(&self.inner, b => b.project_point(camera, world))
    }

    /// Screen→world picking input: the world-space hit distance `t` at
    /// window pixel `(x, y)` from the **last rendered frame**, or `None`
    /// for out-of-bounds pixels and sky / no-hit. The host reconstructs
    /// the world hit point as `cam.pos + t * normalize(ray_dir)`, where
    /// `ray_dir` is the same per-pixel ray the frame was rendered with
    /// (see the backend's projection).
    ///
    /// `t` is the distance to the nearest **scene-grid** surface
    /// (terrain + grids); sprites do not occlude it (the sprite pass
    /// reads depth read-only), so a cursor sprite under the pointer is
    /// transparent to the pick.
    ///
    /// Cost: the CPU backend reads its in-memory z-buffer (free); the
    /// GPU backend stages the depth buffer and blocks on a device poll
    /// (cheap at click time — do not call every frame). The scene pass
    /// always writes depth (L3.1), so the pick works with or without
    /// sprites in the frame.
    ///
    /// **wasm GPU path (PW.1): one-frame latency.** WebGPU has no
    /// blocking readback, so the call submits the readback for
    /// `(x, y)` and returns the latest **completed** pick — usually
    /// `None` on the first call and the value on the next; the value
    /// may correspond to the previously requested pixel. Poll by
    /// calling again next frame. Hosts needing synchronous picks use
    /// the CPU backend (which is synchronous everywhere).
    #[must_use]
    pub fn pick_depth(&self, x: u32, y: u32) -> Option<f32> {
        on_backend!(&self.inner, b => b.pick_depth(x, y))
    }

    /// World-space view-ray direction (un-normalised) for window pixel
    /// `(x, y)`, under the projection the **last frame** rendered with.
    /// The backends differ (CPU `setcamera` vs GPU vertical-FOV
    /// pinhole), so this hides which one is active. `None` before the
    /// first frame. Intersect it with a plane for tile picking, or feed
    /// it to [`Self::pick`] for a voxel.
    #[must_use]
    pub fn pixel_ray(&self, camera: &Camera, x: f64, y: f64) -> Option<[f64; 3]> {
        on_backend!(&self.inner, b => b.pixel_ray(camera, x, y))
    }

    /// Canonical screen→world unproject: the full view [`Ray`]
    /// (`camera.pos` origin + unit direction) for window pixel
    /// `(x, y)`, under whichever projection the last frame used. The
    /// one entry point both backends honour — hosts never reconstruct
    /// the projection. `None` before the first frame or for a
    /// degenerate ray.
    ///
    /// Compose with [`roxlap_scene::Scene::raycast`] for depth-free
    /// picking that's identical on CPU and GPU:
    /// `renderer.view_ray(cam, x, y).and_then(|r| scene.raycast(r.origin, r.dir, max))`.
    #[must_use]
    pub fn view_ray(&self, camera: &Camera, x: f64, y: f64) -> Option<Ray> {
        let d = DVec3::from_array(self.pixel_ray(camera, x, y)?);
        let len = d.length();
        if len < 1e-12 {
            return None;
        }
        Some(Ray {
            origin: DVec3::from_array(camera.pos),
            dir: d / len,
        })
    }

    /// One-call screen→world voxel pick: unproject pixel `(x, y)` with
    /// the active backend's projection, read the last frame's depth
    /// there, reconstruct the world hit, and resolve it to the owning
    /// grid + grid-local voxel via [`Scene::resolve_voxel`]. `None` on
    /// sky / no-hit, or when no grid claims the surface.
    ///
    /// `scene` and `camera` must be the ones the last frame rendered;
    /// the projection (size + FOV / `hx,hy,hz`) is taken from that
    /// frame. Cheap on CPU (in-memory z-buffer); on GPU it stages the
    /// depth buffer (a click-time device poll — not per frame). On the
    /// **wasm GPU path** the underlying [`Self::pick_depth`] has
    /// one-frame latency — expect `None` on the first call after a
    /// click and poll again next frame.
    #[must_use]
    pub fn pick(&self, scene: &Scene, camera: &Camera, x: u32, y: u32) -> Option<PickHit> {
        let dir = DVec3::from_array(self.pixel_ray(camera, f64::from(x), f64::from(y))?);
        let t = f64::from(self.pick_depth(x, y)?);
        let len = dir.length();
        if len < 1e-9 {
            return None;
        }
        let s = t / len; // world = cam.pos + t · (dir / |dir|)
        let world = DVec3::from_array(camera.pos) + dir * s;
        let (grid, voxel) = scene.resolve_voxel(world, dir)?;
        let world_f32 = world.as_vec3().to_array();
        Some(PickHit {
            world: world_f32,
            grid,
            voxel,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RP.0 — a pixel carried between the window and the march grid comes
    /// home, and a raster that matches is left alone (the identity path
    /// every native frame takes).
    #[test]
    fn rescale_pixel_round_trips_between_rasters() {
        let (win, march) = ((1920, 1080), (960, 540));
        let (mx, my) = rescale_pixel(1600.0, 900.0, win, march);
        assert!((mx - 800.0).abs() < 1e-9 && (my - 450.0).abs() < 1e-9);
        let (wx, wy) = rescale_pixel(mx, my, march, win);
        assert!((wx - 1600.0).abs() < 1e-9 && (wy - 900.0).abs() < 1e-9);
        // Same raster, and a degenerate one, are both left verbatim.
        assert_eq!(rescale_pixel(3.5, 4.5, win, win), (3.5, 4.5));
        assert_eq!(rescale_pixel(3.5, 4.5, (0, 0), win), (3.5, 4.5));
    }
}
