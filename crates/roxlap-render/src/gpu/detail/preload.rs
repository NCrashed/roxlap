use super::{Cache, DVec3, GridId, Key, Scene};

/// Progress of the scene's explicit destination at the last render.
#[derive(Clone, Copy, Debug)]
pub struct PreloadStats {
    /// Requested camera position in world space.
    pub eye: DVec3,
    /// Number of chunks needing mip zero at the destination.
    pub required: usize,
    /// Required pages already on the GPU, including shared camera pages.
    pub resident: usize,
    /// Pages that cannot fit while protecting the current view.
    pub over_budget: usize,
}

impl PreloadStats {
    /// True when arriving here would need no further near-page uploads.
    #[must_use]
    pub fn ready(self) -> bool {
        self.resident == self.required
    }
}

#[derive(Default)]
pub(super) struct Destination {
    eye: Option<DVec3>,
    nearby: Vec<(f64, Key)>,
    // Do not let a preload alone qualify a page for camera hysteresis.
    pub(super) remote: Vec<Key>,
    over_budget: usize,
}

impl Destination {
    pub(super) fn plan(
        &mut self,
        scene: &Scene,
        grids: &[(usize, GridId)],
        near: f64,
        wanted: &mut Vec<(f64, Key)>,
        camera_near: usize,
        capacity: usize,
    ) {
        self.remote.clear();
        self.eye = scene.detail_preload();
        let Some(eye) = self.eye else {
            self.nearby.clear();
            return;
        };
        Cache::nearby(
            grids,
            scene,
            eye,
            near,
            |d, _| d < near * near,
            &mut self.nearby,
        );
        self.merge(wanted, camera_near.min(capacity), capacity);
    }

    // Keep the near camera prefix intact. Place unique destination pages
    // ahead of speculative camera lead, nearest first at both positions.
    fn merge(&mut self, wanted: &mut Vec<(f64, Key)>, mut next: usize, capacity: usize) {
        self.over_budget = 0;
        for &(distance, key) in &self.nearby {
            let existing = wanted.iter().position(|&(_, k)| k == key);
            if existing.is_some_and(|index| index < next) {
                continue;
            }
            if next == capacity {
                self.over_budget += 1;
                continue;
            }
            if let Some(index) = existing {
                wanted.remove(index);
            } else {
                self.remote.push(key);
            }
            wanted.insert(next, (distance, key));
            next += 1;
        }
        wanted.truncate(capacity);
    }

    pub(super) fn stats(&self, pages: &[Option<Key>]) -> Option<PreloadStats> {
        Some(PreloadStats {
            eye: self.eye?,
            required: self.nearby.len(),
            resident: self
                .nearby
                .iter()
                .filter(|(_, key)| pages.contains(&Some(*key)))
                .count(),
            over_budget: self.over_budget,
        })
    }
}
