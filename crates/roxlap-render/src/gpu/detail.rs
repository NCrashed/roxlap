//! Only a private channel from this resident can publish into its GPU pages.
//! Replacing the scene drops the receivers, including on same-id restarts.
use super::GridSync;
use glam::{DVec3, IVec3};
use roxlap_gpu::{
    GpuQueue, GpuSceneResident,
    decompress::{MipUpload, decompress_detail},
};
use roxlap_scene::{GridId, Scene};
use std::sync::mpsc::{Receiver, TryRecvError, sync_channel};

const MAX_JOBS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    grid: usize,
    id: GridId,
    at: IVec3,
    version: u64,
}

/// Snapshot of the shared fine-detail pool for diagnostics.
#[derive(Clone, Copy, Debug, Default)]
pub struct DetailStats {
    /// Allocated mip-zero pages.
    pub capacity: usize,
    /// Currently mapped pages.
    pub resident: usize,
    /// Background tasks, including completed uploads waiting for a turn.
    pub pending: usize,
    /// Pages installed since initial preparation.
    pub uploaded: u64,
    /// Data sent by those installs, excluding mapping updates.
    pub bytes: u64,
    /// Number of near chunks missing their finest level on this frame.
    pub missing: usize,
    /// Exact read-only VXL chunks held on the CPU for streamed grids.
    pub disk_resident: usize,
}

#[derive(Default)]
pub(super) struct Cache {
    grids: Vec<(usize, GridId)>,
    pages: Vec<Option<Key>>,
    jobs: Vec<(Key, Receiver<MipUpload>)>,
    wanted: Vec<(f64, Key)>,
    near_count: usize,
    pub(super) stats: DetailStats,
}

impl Cache {
    pub(super) fn new(capacity: usize, grids: Vec<(usize, GridId)>) -> Self {
        Self {
            grids,
            pages: vec![None; capacity],
            stats: DetailStats {
                capacity,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn wants(&self, key: Key) -> bool {
        self.wanted.iter().any(|&(_, k)| k == key)
    }

    // The projected-size picker first selects mip one at twice scan_dist.
    // Lead it by 104 local voxels, and hold pages for another chunk width.
    fn plan(&mut self, scene: &Scene, eye: DVec3, scan: f32) {
        let near = (2. * f64::from(scan)).clamp(0., 1024.);
        let load = near + 104.;
        self.wanted.clear();
        for &(grid, id) in &self.grids {
            let Some(g) = scene.grid(id) else {
                continue;
            };
            g.nearby_chunks(eye, load + 128., |at, d| {
                let key = Key {
                    grid,
                    id,
                    at,
                    version: g.chunk_version(at),
                };
                if d <= load * load || self.pages.contains(&Some(key)) {
                    self.wanted.push((d, key));
                }
            });
        }
        // Deterministic tie-breaking keeps coplanar chunks from alternating.
        self.wanted.sort_unstable_by(|(da, a), (db, b)| {
            da.total_cmp(db)
                .then_with(|| (a.grid, a.at.to_array()).cmp(&(b.grid, b.at.to_array())))
        });
        self.near_count = self.wanted.partition_point(|(d, _)| *d < near * near);
        self.wanted.truncate(self.pages.len());
    }

    fn account(&mut self) {
        self.stats.pending = self.jobs.len();
        self.stats.resident = self.pages.iter().flatten().count();
        let ready = self
            .wanted
            .iter()
            .take(self.near_count)
            .filter(|(_, key)| self.pages.contains(&Some(*key)))
            .count();
        self.stats.missing = self.near_count - ready;
    }

    fn dispatch(&mut self, scene: &Scene, sync: &[GridSync]) {
        if self.jobs.len() >= MAX_JOBS {
            return;
        }
        let Some(&(_, key)) = self.wanted.iter().find(|(_, key)| {
            // An edit may be waiting for the ordinary upload budget.
            // Never install detail ahead of its matching backdrop.
            sync[key.grid].chunk_versions.get(&key.at) == Some(&key.version)
                && !self.pages.contains(&Some(*key))
                && !self.jobs.iter().any(|(pending, _)| pending == key)
                && !scene
                    .grid(key.id)
                    .and_then(|g| g.archived_chunk(key.at))
                    .is_some_and(roxlap_scene::archive::ArchivedChunk::failed)
        }) else {
            return;
        };
        let grid = scene.grid(key.id).unwrap();
        let (tx, rx) = sync_channel(1);
        self.jobs.push((key, rx));
        if let Some(page) = grid.archived_chunk(key.at).cloned() {
            rayon::spawn(move || match page.load() {
                Ok(vxl) => {
                    let _ = tx.send(decompress_detail(vxl));
                }
                Err(e) => log::error!("failed to read terrain at {}: {e}", key.at),
            });
        } else {
            let source = grid.chunks[&key.at].clone();
            rayon::spawn(move || {
                let _ = tx.send(decompress_detail(&source));
            });
        }
    }

    fn ready(&mut self) -> Option<(Key, MipUpload)> {
        let mut i = 0;
        while i < self.jobs.len() {
            let result = self.jobs[i].1.try_recv();
            if matches!(result, Err(TryRecvError::Empty)) {
                i += 1;
                continue;
            }
            let (key, _) = self.jobs.swap_remove(i);
            if let Ok(mip) = result
                && self.wants(key)
            {
                return Some((key, mip));
            }
        }
        None
    }

    /// The initial warmup runs on the existing scene loader, before reveal.
    pub(super) fn warm(
        &mut self,
        scene: &Scene,
        eye: DVec3,
        scan: f32,
        queue: &GpuQueue,
        gpu: &mut GpuSceneResident,
    ) {
        self.plan(scene, eye, scan);
        for (page, &(_, key)) in self.wanted.iter().enumerate() {
            let vxl = scene
                .grid(key.id)
                .unwrap()
                .chunk(key.at)
                .expect("warm chunk");
            if gpu.install_detail(
                queue,
                page,
                key.grid,
                key.at.to_array(),
                &decompress_detail(vxl),
            ) {
                self.pages[page] = Some(key);
            }
        }
        self.account();
    }

    // No waiting for workers or the device. At most one page per frame,
    // even after a jump, with the permanent level still available meanwhile.
    pub(super) fn advance(
        &mut self,
        scene: &Scene,
        eye: DVec3,
        scan: f32,
        queue: &GpuQueue,
        gpu: &mut GpuSceneResident,
        sync: &[GridSync],
    ) {
        if self.grids.is_empty() {
            return;
        }
        self.plan(scene, eye, scan);
        for page in 0..self.pages.len() {
            if self.pages[page].is_some_and(|key| !self.wants(key)) {
                gpu.release_detail(queue, page);
                self.pages[page] = None;
            }
        }
        if let Some((key, mip)) = self.ready() {
            self.publish(queue, gpu, key, &mip);
        }
        self.dispatch(scene, sync);
        self.account();
    }

    pub(super) fn trim(&mut self, scene: &mut Scene) {
        self.stats.disk_resident = 0;
        for &(grid, id) in &self.grids {
            if let Some(g) = scene.grid_mut(id) {
                g.retain_archive(|at| {
                    self.wanted
                        .iter()
                        .any(|(_, k)| k.grid == grid && k.at == at)
                });
                self.stats.disk_resident += g.archive_resident();
            }
        }
    }

    fn publish(&mut self, queue: &GpuQueue, gpu: &mut GpuSceneResident, key: Key, mip: &MipUpload) {
        let Some(page) = self.pages.iter().position(Option::is_none) else {
            return;
        };
        if gpu.install_detail(queue, page, key.grid, key.at.to_array(), mip) {
            self.pages[page] = Some(key);
            self.stats.uploaded += 1;
            self.stats.bytes += 4
                * (mip.occupancy.len()
                    + mip.solid_occupancy.len()
                    + mip.color_offsets.len()
                    + mip.colors.len()) as u64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_scene::{GridTransform, VoxColor};
    use std::time::{Duration, Instant};
    fn setup() -> (Scene, GridId) {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::at(DVec3::new(700., 0., 0.)));
        let grid = scene.grid_mut(id).unwrap();
        grid.transform.voxel_world_size = 0.5;
        for x in [-12, 0, 1, 2, 12] {
            grid.set_voxel(IVec3::new(x * 128, 0, 3), Some(VoxColor(0x8012_3456)));
        }
        grid.compact_chunks();
        (scene, id)
    }

    #[test]
    fn nearest_first_in_local_voxels_with_a_retention_band() {
        let (scene, id) = setup();
        let mut cache = Cache::new(2, vec![(0, id)]);
        cache.plan(&scene, DVec3::X * 700., 140.);
        assert_eq!(cache.wanted.len(), 2);
        let first = cache.wanted[0].1;
        assert_eq!(first.at, IVec3::ZERO);
        cache.pages[0] = Some(first);
        cache.plan(&scene, DVec3::X * 490., 140.);
        assert!(cache.wants(first));
        cache.plan(&scene, DVec3::X * 430., 140.);
        assert!(!cache.wants(first));
        cache.plan(&scene, DVec3::X * 1468., 140.);
        assert_eq!(cache.wanted[0].1.at, IVec3::X * 12);
    }

    #[test]
    fn prefetch_includes_the_edge_and_missing_counts_even_unallocated_pages() {
        let (scene, id) = setup();
        let mut cache = Cache::new(1, vec![(0, id)]);
        // At half scale, 192 world units is exactly the 384-voxel lead.
        cache.plan(&scene, DVec3::X * 508., 140.);
        assert_eq!(cache.wanted.len(), 1);
        assert_eq!(cache.wanted[0].1.at, IVec3::ZERO);
        cache.plan(&scene, DVec3::X * 560., 140.);
        cache.account();
        assert_eq!(cache.stats.missing, 0); // mip one begins at 280
        cache.plan(&scene, DVec3::X * 561., 140.);
        cache.account();
        assert_eq!(cache.stats.missing, 1);
        cache.pages[0] = Some(cache.wanted[0].1);
        cache.plan(&scene, DVec3::X * 700., 140.);
        cache.account();
        assert_eq!(cache.stats.missing, 2);
    }

    #[test]
    fn stale_work_after_edits_and_teleports_never_replaces_a_live_page() {
        let (mut scene, id) = setup();
        let mut cache = Cache::new(3, vec![(0, id)]);
        cache.plan(&scene, DVec3::X * 700., 140.);
        let sync = [GridSync {
            chunk_versions: scene.grid(id).unwrap().chunk_versions().clone(),
            complete_at: u64::MAX,
        }];
        for _ in 0..6 {
            cache.dispatch(&scene, &sync);
        }
        assert_eq!(cache.jobs.len(), MAX_JOBS);
        scene
            .grid_mut(id)
            .unwrap()
            .set_voxel(IVec3::new(0, 0, 3), None);
        cache.plan(&scene, DVec3::X * 700., 140.);
        assert!(!cache.wants(cache.jobs[0].0));
        cache.plan(&scene, DVec3::X * 1468., 140.);
        let until = Instant::now() + Duration::from_secs(8);
        loop {
            assert!(Instant::now() < until);
            if let Some((key, mip)) = cache.ready() {
                assert_eq!(key.at, IVec3::X * 12);
                assert!(mip.colors.contains(&0x8012_3456));
                break;
            }
            cache.dispatch(&scene, &sync);
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}
