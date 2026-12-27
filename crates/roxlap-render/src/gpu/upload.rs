//! Prepare an independent resident while the window continues to draw.
use super::{GridSync, detail::Cache};
use glam::DVec3;
use roxlap_gpu::scene::GridAllocation;
use roxlap_gpu::{GpuSceneResident, GridUpload, SceneUpload, SceneUploadProgress};
use roxlap_scene::{GridId, Scene, SceneInstance};

/// A surface-independent handle to the renderer's device. On native
/// targets this can travel to a worker while the renderer draws a HUD.
#[derive(Clone)]
pub struct SceneLoader {
    pub(super) device: roxlap_gpu::GpuDevice,
    pub(super) queue: roxlap_gpu::GpuQueue,
    pub(super) scan: f32,
}

/// A finished scene upload, including the version watermarks used to
/// detect later edits. Attach it with
/// [`SceneRenderer::install_prepared`](crate::SceneRenderer::install_prepared).
pub struct PreparedScene {
    device: roxlap_gpu::GpuDevice,
    pub(super) instance: SceneInstance,
    pub(super) rendered: Vec<u32>,
    pub(super) grid_ids: Vec<GridId>,
    pub(super) resident: Option<GpuSceneResident>,
    pub(super) sync: Vec<GridSync>,
    pub(super) detail: Cache,
}

pub(super) fn rendered_ids(scene: &Scene) -> Vec<u32> {
    let mut ids: Vec<_> = scene.render_grids().map(|(id, _)| id.raw()).collect();
    ids.sort_unstable();
    ids
}

impl PreparedScene {
    pub(super) fn matches(&self, device: &roxlap_gpu::GpuDevice, scene: &Scene) -> bool {
        self.device == *device
            && self.instance == scene.instance()
            && self.rendered == rendered_ids(scene)
    }
}

impl SceneLoader {
    /// Build a complete resident on the calling thread. Report work as
    /// chunks are decoded, grids packed and buffers written. Keep the scene
    /// with the result and hand both back to the window thread together.
    #[must_use]
    pub fn prepare(
        &self,
        scene: &Scene,
        progress: impl FnMut(SceneUploadProgress),
    ) -> PreparedScene {
        self.prepare_at(scene, DVec3::ZERO, progress)
    }

    /// Like [`Self::prepare`], prewarming the bounded detail cache at the
    /// arrival camera. Distant chunks retain their permanent mip levels.
    #[must_use]
    pub fn prepare_at(
        &self,
        scene: &Scene,
        eye: DVec3,
        mut progress: impl FnMut(SceneUploadProgress),
    ) -> PreparedScene {
        let mut grids: Vec<_> = scene.render_grids().collect();
        grids.sort_unstable_by_key(|(id, _)| id.raw());
        let total = grids.iter().map(|(_, grid)| grid.chunk_count()).sum();
        let mut done = 0;
        let mut grid_ids = Vec::new();
        let mut sync = Vec::new();
        let mut allocations = Vec::new();
        let mut streamed = Vec::new();
        let mut info = SceneUpload { grids: Vec::new() };
        for (id, grid) in grids {
            // Reserve empty streaming grids and fog-of-war twins too.
            if grid.chunk_count() == 0
                && grid.generator.is_none()
                && grid.gpu_residency_hint.is_none()
            {
                continue;
            }
            let policy = allocation(grid);
            let paged = matches!(policy, GridAllocation::Streamed { .. });
            if paged {
                streamed.push((grid_ids.len(), id));
            }
            info.grids.push(decode(grid, paged, || {
                done += 1;
                progress(SceneUploadProgress::Decompress { done, total });
            }));
            allocations.push(policy);
            grid_ids.push(id);
            sync.push(GridSync {
                // Raw imports may omit version-zero chunks. They are already
                // resident, and a second refresh would unmap their warm pages.
                chunk_versions: grid
                    .chunk_indices()
                    .map(|&at| (at, grid.chunk_version(at)))
                    .collect(),
                complete_at: u64::MAX,
            });
        }
        let mut resident = (!grid_ids.is_empty()).then(|| {
            let resident = GpuSceneResident::upload_with_allocation(
                &self.device,
                &info,
                |i| allocations[i],
                progress,
            );
            log::info!(
                "uploaded scene — {} grids, {total} chunks, {:.1} MiB resident",
                grid_ids.len(),
                resident.resident_bytes() as f64 / (1024.0 * 1024.0)
            );
            resident
        });
        let mut detail = Cache::default();
        if let Some(gpu) = &mut resident
            && !streamed.is_empty()
        {
            detail = Cache::new(gpu.detail_capacity(), streamed);
            detail.warm(scene, eye, self.scan, &self.queue, gpu);
            log::info!(
                "detail cache: {} warm, {} slots",
                detail.stats.resident,
                detail.stats.capacity
            );
        }
        PreparedScene {
            detail,
            device: self.device.clone(),
            instance: scene.instance(),
            rendered: rendered_ids(scene),
            grid_ids,
            resident,
            sync,
        }
    }
}

fn allocation(grid: &roxlap_scene::Grid) -> GridAllocation {
    if grid.generator.is_some()
        || grid.gpu_residency_hint.is_some()
        || !grid.stream_radius.is_disabled()
    {
        GridAllocation::Full
    } else if grid.gpu_detail_slots > 0 && !cfg!(target_arch = "wasm32") {
        // Allow small edits (e.g. carving a sign) even in the densest
        // chunk without resizing the whole resident.
        let color_words = grid
            .chunk_indices()
            .map(|&at| {
                grid.archived_chunk(at).map_or_else(
                    || detail_words(&grid.chunks[&at]),
                    roxlap_scene::archive::ArchivedChunk::detail_words,
                )
            })
            .max()
            .unwrap_or(1);
        GridAllocation::Streamed {
            slots: usize::from(grid.gpu_detail_slots),
            color_words: color_words + 1024,
        }
    } else {
        // Leave room for sparse edits without paying for the whole bbox.
        GridAllocation::Compact {
            spare: grid.chunk_count().div_ceil(32),
        }
    }
}

// Every surface colour takes one word. Exclude the mandatory header
// per column, derived mips and any spare edit arena.
fn detail_words(v: &roxlap_formats::vxl::Vxl) -> usize {
    (0..(v.vsid * v.vsid) as usize)
        .map(|i| v.column_data(i).len() / 4 - 1)
        .sum()
}

fn decode_chunk(v: &roxlap_formats::vxl::Vxl, paged: bool) -> roxlap_gpu::ChunkUpload {
    if paged {
        roxlap_gpu::decompress::decompress_backdrop(v)
    } else {
        roxlap_gpu::decompress_chunk(v)
    }
}

pub(super) fn refresh(
    resident: &mut GpuSceneResident,
    queue: &roxlap_gpu::GpuQueue,
    index: usize,
    at: [i32; 3],
    vxl: &roxlap_formats::vxl::Vxl,
    rect: Option<[i32; 4]>,
) -> bool {
    if let Some([x0, y0, x1, y1]) = rect
        && resident.refresh_chunk_partial(queue, index, at, vxl, x0, y0, x1, y1)
    {
        return true;
    }
    let stride = resident.static_meta[index].detail_stride as usize;
    if stride == 0
        && vxl.mip_count() == 1
        && let Some(rect) = rect
    {
        return resident.refresh_chunk_edit(queue, index, at, vxl, rect)
            == roxlap_gpu::RefreshOutcome::Ok;
    }
    if stride > 0 && detail_words(vxl) > stride {
        // A denser edit needs a larger shared colour allocation.
        return false;
    }
    let chunk = decode_chunk(vxl, stride != 0);
    resident.refresh_chunk(queue, index, at, &chunk) == roxlap_gpu::RefreshOutcome::Ok
}

fn initial_chunk(
    grid: &roxlap_scene::Grid,
    at: glam::IVec3,
    paged: bool,
) -> roxlap_gpu::ChunkUpload {
    if paged && let Some(page) = grid.archived_chunk(at) {
        if let Ok(bytes) = page.backdrop()
            && let Some(chunk) = roxlap_gpu::backdrop::decode(&bytes, roxlap_scene::CHUNK_SIZE_XY)
        {
            return chunk;
        }
        log::warn!("rebuilding unreadable terrain preview at {at}");
    }
    decode_chunk(grid.chunk(at).expect("indexed chunk"), paged)
}

fn decode(grid: &roxlap_scene::Grid, paged: bool, mut chunk_done: impl FnMut()) -> GridUpload {
    // Hints reserve the real grid's full region for a partially explored
    // twin. A generator without a hint uses a rolling modular pool.
    let (origin_chunk, chunks_dims) = grid.gpu_residency_hint.unwrap_or_else(|| {
        roxlap_gpu::bounding_box_of(grid.chunk_indices().map(glam::IVec3::to_array))
            .unwrap_or(([0; 3], [1; 3]))
    });
    let pool_dims = if grid.generator.is_some() && grid.gpu_residency_hint.is_none() {
        [8, 8, 4]
    } else {
        GridUpload::default_pool_dims(chunks_dims)
    };
    let mut keys: Vec<_> = grid.chunk_indices().copied().collect();
    // Archive previews are consecutive in this order.
    keys.sort_unstable_by_key(glam::IVec3::to_array);
    let chunks = keys
        .into_iter()
        .map(|at| {
            let chunk = initial_chunk(grid, at, paged);
            chunk_done();
            (at.to_array(), chunk)
        })
        .collect();
    GridUpload {
        vsid: roxlap_scene::CHUNK_SIZE_XY,
        origin_chunk,
        chunks_dims,
        pool_dims,
        chunks,
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use glam::IVec3;
    use roxlap_scene::{GridTransform, VoxColor};

    #[test]
    fn recycling_precedes_budgeted_installs_and_keeps_deferred_versions_dirty() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let grid = scene.grid_mut(id).unwrap();
        let color = Some(VoxColor(0x8077_7777));
        grid.set_voxel(IVec3::ZERO, color);
        let mut sync = GridSync {
            chunk_versions: grid.chunk_versions().clone(),
            complete_at: u64::MAX,
        };
        let patch = Some(roxlap_scene::DirtyExtent::Bbox(
            IVec3::new(1, 2, 3),
            IVec3::new(5, 6, 7),
        ));
        assert_eq!(sync.dirty_rect(IVec3::ZERO, patch), Some([0, 1, 6, 7]));
        assert_eq!(sync.dirty_rect(IVec3::X, patch), None);
        assert_eq!(
            sync.dirty_rect(IVec3::ZERO, Some(roxlap_scene::DirtyExtent::Full)),
            None
        );
        assert_eq!(sync.dirty_rect(IVec3::ZERO, None), None);
        assert_eq!(sync.pending(grid, 0), (vec![], true));
        grid.chunks.remove(&IVec3::ZERO);
        grid.set_voxel(IVec3::new(129, 10, 10), color);
        grid.set_voxel(IVec3::new(257, 10, 10), color);
        let mut dropped = vec![];
        assert_eq!(sync.recycle(grid, |at| dropped.push(at)), 1);
        assert_eq!(dropped, [IVec3::ZERO]);
        assert_eq!(sync.pending(grid, 0), (vec![], false));
        let (first, complete) = sync.pending(grid, 1);
        assert!(!complete);
        assert_eq!(first.len(), 1);
        sync.chunk_versions.extend(first);
        let (second, complete) = sync.pending(grid, 1);
        assert!(complete);
        assert_eq!(second.len(), 1);
        sync.chunk_versions.extend(second);
        assert_eq!(sync.pending(grid, 1), (vec![], true));
        grid.bump_chunk_version(IVec3::X);
        assert_eq!(
            sync.pending(grid, 1),
            (vec![(IVec3::X, grid.chunk_version(IVec3::X))], true)
        );
        assert_eq!(sync.recycle(grid, |_| panic!("still resident")), 0);
    }

    #[test]
    fn only_static_grids_compact_their_payloads() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let grid = scene.grid_mut(id).unwrap();
        grid.set_voxel(IVec3::ZERO, Some(VoxColor(0x8077_7777)));
        assert_eq!(allocation(grid), GridAllocation::Compact { spare: 1 });
        grid.gpu_residency_hint = Some(([0; 3], [4, 2, 1]));
        assert_eq!(allocation(grid), GridAllocation::Full);
        grid.gpu_residency_hint = None;
        grid.stream_radius = roxlap_scene::StreamRadius::new(64., 128.);
        assert_eq!(allocation(grid), GridAllocation::Full);
    }

    #[test]
    fn archived_terrain_upload_only_reads_nearby_fine_pages() {
        use std::time::{Duration, Instant};
        let Ok(gpu) =
            roxlap_gpu::HeadlessGpu::new_blocking(roxlap_gpu::GpuRendererSettings::default())
        else {
            return;
        };
        let path = std::env::temp_dir().join(format!("roxlap-render-{}.rxp", std::process::id()));
        let mut source = roxlap_scene::Grid::new(GridTransform::identity());
        let far = IVec3::X * 12;
        for at in [IVec3::ZERO, far] {
            source.set_voxel(at * 128, Some(VoxColor(0x8077_7777)));
        }
        source.compact_chunks();
        roxlap_scene::archive::write_archive(&path, &source, roxlap_gpu::backdrop::encode).unwrap();
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let grid = scene.grid_mut(id).unwrap();
        grid.mount_archive(&path, IVec3::ZERO).unwrap();
        grid.gpu_detail_slots = 1;
        let loader = SceneLoader {
            device: gpu.device,
            queue: gpu.queue,
            scan: 140.,
        };
        let outside = DVec3::X * -1000.;
        scene.preload_detail(DVec3::ZERO, Duration::from_secs(30));
        let mut prepared = loader.prepare_at(&scene, outside, |_| {});
        let cache = &mut prepared.detail;
        let resident = prepared.resident.as_mut().unwrap();
        assert_eq!(scene.grid(id).unwrap().archive_resident(), 0);
        assert_eq!(cache.stats.resident, 0);
        // A pre-existing request must load off-thread while the camera
        // stays outside. Cancelling on arrival must reuse that upload.
        let until = Instant::now() + Duration::from_secs(8);
        loop {
            assert!(Instant::now() < until);
            cache.advance(
                &scene,
                outside,
                140.,
                &loader.queue,
                resident,
                &prepared.sync,
            );
            cache.trim(&mut scene);
            assert_eq!(cache.stats.missing, 0);
            let progress = cache.stats.preload.unwrap();
            assert_eq!(progress.eye, DVec3::ZERO);
            assert_eq!(progress.required, 1);
            if progress.ready() {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(cache.stats.disk_resident, 1);
        assert_eq!(cache.stats.uploaded, 1);
        scene.cancel_detail_preload();
        for at in [IVec3::ZERO, far, IVec3::ZERO] {
            let until = Instant::now() + Duration::from_secs(8);
            loop {
                assert!(Instant::now() < until);
                cache.advance(
                    &scene,
                    (at * 128).as_dvec3(),
                    140.,
                    &loader.queue,
                    resident,
                    &prepared.sync,
                );
                cache.trim(&mut scene);
                if cache.stats.missing == 0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(cache.stats.disk_resident, 1);
            let g = scene.grid(id).unwrap();
            assert!(g.voxel_solid(at * 128));
            assert_eq!(g.archive_resident(), 1);
        }
        assert_eq!(cache.stats.uploaded, 3);
        drop(scene);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn streamed_detail_waits_for_matching_edits_and_reuses_the_arrival_page() {
        use std::time::{Duration, Instant};
        let Ok(gpu) =
            roxlap_gpu::HeadlessGpu::new_blocking(roxlap_gpu::GpuRendererSettings::default())
        else {
            eprintln!("No headless GPU, skipping resident upload");
            return;
        };
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let grid = scene.grid_mut(id).unwrap();
        let far = IVec3::X * 12;
        grid.set_voxel(far * 128, Some(VoxColor(0x8077_7777)));
        grid.chunks.insert(IVec3::ZERO, grid.chunks[&far].clone());
        grid.gpu_detail_slots = 1;
        grid.compact_chunks();
        let loader = SceneLoader {
            device: gpu.device,
            queue: gpu.queue,
            scan: 140.,
        };
        let mut prepared = loader.prepare_at(&scene, DVec3::ZERO, |_| {});
        let cache = &mut prepared.detail;
        let resident = prepared.resident.as_mut().unwrap();
        let sync = &mut prepared.sync;
        assert_eq!(sync[0].chunk_versions[&IVec3::ZERO], 0);
        assert!(sync[0].pending(scene.grid(id).unwrap(), 10).0.is_empty());
        let eye = (far * 128).as_dvec3();
        assert_eq!(cache.stats.capacity, 1);
        assert_eq!(cache.stats.resident, 1);
        assert_eq!(cache.stats.missing, 0);
        cache.advance(&scene, eye, 140., &loader.queue, resident, sync);
        assert_eq!(cache.stats.pending, 1);
        assert_eq!(cache.stats.resident, 0);
        assert_eq!(cache.stats.missing, 1);

        // A pending revision is superseded while the coarse update is deferred.
        scene
            .grid_mut(id)
            .unwrap()
            .set_voxel(far * 128, Some(VoxColor(0x8012_3456)));
        let until = Instant::now() + Duration::from_secs(8);
        while cache.stats.pending > 0 {
            assert!(Instant::now() < until);
            cache.advance(&scene, eye, 140., &loader.queue, resident, sync);
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(cache.stats.uploaded, 0);
        let grid = scene.grid(id).unwrap();
        assert!(refresh(
            resident,
            &loader.queue,
            0,
            far.to_array(),
            &grid.chunks[&far],
            Some([0; 4])
        ));
        sync[0].chunk_versions.insert(far, grid.chunk_version(far));
        for (i, pos) in [eye, DVec3::ZERO].into_iter().enumerate() {
            loop {
                assert!(Instant::now() < until);
                cache.advance(&scene, pos, 140., &loader.queue, resident, sync);
                if cache.stats.missing == 0 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            assert_eq!(cache.stats.uploaded, i as u64 + 1);
            assert_eq!(cache.stats.resident, 1);
            assert_eq!(cache.stats.pending, 0);
        }
    }

    #[test]
    fn background_upload_keeps_the_scene_identity_and_version_watermarks() {
        let Ok(gpu) =
            roxlap_gpu::HeadlessGpu::new_blocking(roxlap_gpu::GpuRendererSettings::default())
        else {
            eprintln!("No headless GPU, skipping resident upload");
            return;
        };
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let grid = scene.grid_mut(id).unwrap();
        grid.set_voxel(IVec3::ZERO, Some(VoxColor(0x8077_7777)));
        grid.set_voxel(IVec3::new(128, 0, 0), Some(VoxColor(0x8055_5555)));
        let hidden = scene.add_grid(GridTransform::identity());
        scene.grid_mut(hidden).unwrap().render_excluded = true;
        let lift = scene.add_grid(GridTransform::identity());
        scene.grid_mut(lift).unwrap().gpu_residency_hint = Some(([0; 3], [1; 3]));
        let loader = SceneLoader {
            device: gpu.device.clone(),
            queue: gpu.queue.clone(),
            scan: 140.,
        };
        let (mut scene, prepared, events) = std::thread::spawn(move || {
            let mut events = Vec::new();
            let prepared = loader.prepare(&scene, |event| events.push(event));
            (scene, prepared, events)
        })
        .join()
        .unwrap();
        assert_eq!(prepared.grid_ids, [id, lift]);
        assert!(prepared.matches(&gpu.device, &scene));
        let mut other = Scene::new();
        for _ in 0..3 {
            other.add_grid(GridTransform::identity());
        }
        other.grid_mut(hidden).unwrap().render_excluded = true;
        assert_eq!(rendered_ids(&other), rendered_ids(&scene));
        assert!(!prepared.matches(&gpu.device, &other));
        assert_eq!(
            prepared.sync[0].chunk_versions,
            *scene.grid(id).unwrap().chunk_versions()
        );
        assert_eq!(
            events[0],
            SceneUploadProgress::Decompress { done: 1, total: 2 }
        );
        assert_eq!(
            events[1],
            SceneUploadProgress::Decompress { done: 2, total: 2 }
        );
        assert!(events.contains(&SceneUploadProgress::Pack { done: 2, total: 2 }));
        let bytes = prepared.resident.as_ref().unwrap().resident_bytes();
        assert_eq!(
            events.last(),
            Some(&SceneUploadProgress::Upload {
                done: bytes,
                total: bytes
            })
        );
        scene.grid_mut(hidden).unwrap().render_excluded = false;
        assert!(!prepared.matches(&gpu.device, &scene));
    }
}
