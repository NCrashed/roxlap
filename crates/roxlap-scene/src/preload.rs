use crate::Scene;
use glam::DVec3;
use std::time::{Duration, Instant};

impl Scene {
    /// Ask the GPU streamer to prepare the finest terrain around a future
    /// camera position in world space. This only records the request. Render
    /// the current view normally while background work and uploads progress.
    ///
    /// One destination per scene. A new request replaces it or renews its
    /// lifetime, measured from this call by a monotonic clock. The current
    /// camera's near pages always take priority within the shared pool.
    /// The request is ignored by renderers without a streamed detail pool.
    ///
    /// Returns false for an invalid position, zero or unrepresentable
    /// lifetime, or on WebAssembly. A rejected request leaves any prior
    /// destination unchanged.
    pub fn preload_detail(&mut self, eye: DVec3, lifetime: Duration) -> bool {
        if cfg!(target_arch = "wasm32") || !eye.is_finite() || lifetime.is_zero() {
            return false;
        }
        let Some(until) = Instant::now().checked_add(lifetime) else {
            return false;
        };
        self.detail_preload = Some((eye, until));
        true
    }

    /// Cancel early, for example after arrival or closing a portal.
    /// At the next render, pages needed by the real camera stay resident.
    pub fn cancel_detail_preload(&mut self) {
        self.detail_preload = None;
    }

    /// Active destination, if its lifetime hasn't elapsed. The renderer
    /// reports actual progress separately in its per-frame detail stats.
    #[must_use]
    pub fn detail_preload(&self) -> Option<DVec3> {
        let (eye, until) = self.detail_preload?;
        (Instant::now() < until).then_some(eye)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn a_remote_destination_outside_chunk_coordinates_finds_nothing() {
        for eye in [DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)] {
            crate::streaming::for_each_chunk_in_radius(eye, 280., |_| panic!("unexpected chunk"));
        }
    }

    #[test]
    fn request_lifetime_and_scene_identity() {
        let mut scene = Scene::new();
        let ttl = Duration::from_secs(30);
        assert!(scene.detail_preload().is_none());
        assert!(scene.preload_detail(DVec3::X, ttl));
        assert!(!scene.preload_detail(DVec3::NAN, ttl));
        assert!(!scene.preload_detail(DVec3::ZERO, Duration::ZERO));
        assert!(!scene.preload_detail(DVec3::ZERO, Duration::MAX));
        assert_eq!(scene.detail_preload(), Some(DVec3::X));
        assert!(scene.preload_detail(DVec3::Y, ttl));
        assert_eq!(scene.detail_preload(), Some(DVec3::Y));
        assert!(
            Scene::load_snapshot(&scene.save_snapshot())
                .unwrap()
                .detail_preload()
                .is_none()
        );
        let deadline = scene.detail_preload.unwrap().1;
        assert!(scene.preload_detail(DVec3::Y, ttl * 2));
        assert!(scene.detail_preload.unwrap().1 > deadline);
        scene.detail_preload.as_mut().unwrap().1 = Instant::now();
        assert!(scene.detail_preload().is_none());
        assert!(scene.preload_detail(DVec3::Z, ttl));
        scene.cancel_detail_preload();
        assert!(scene.detail_preload().is_none());
    }
}
