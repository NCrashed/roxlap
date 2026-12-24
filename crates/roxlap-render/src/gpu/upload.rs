//! Prepare an independent resident while the window continues to draw.
use super::GridSync;
use roxlap_gpu::scene::GridAllocation;
use roxlap_gpu::{GpuSceneResident, GridUpload, SceneUpload, SceneUploadProgress};
use roxlap_scene::{GridId, Scene, SceneInstance};

/// A surface-independent handle to the renderer's device. On native
/// targets this can travel to a worker while the renderer draws a HUD.
#[derive(Clone)]
pub struct SceneLoader(pub(super) roxlap_gpu::GpuDevice);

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
        mut progress: impl FnMut(SceneUploadProgress),
    ) -> PreparedScene {
        let mut grids: Vec<_> = scene.render_grids().collect();
        grids.sort_unstable_by_key(|(id, _)| id.raw());
        let total = grids.iter().map(|(_, grid)| grid.chunks.len()).sum();
        let mut done = 0;
        let mut grid_ids = Vec::new();
        let mut sync = Vec::new();
        let mut allocations = Vec::new();
        let mut info = SceneUpload { grids: Vec::new() };
        for (id, grid) in grids {
            // Reserve empty streaming grids and fog-of-war twins too.
            if grid.chunks.is_empty()
                && grid.generator.is_none()
                && grid.gpu_residency_hint.is_none()
            {
                continue;
            }
            info.grids.push(decode(grid, || {
                done += 1;
                progress(SceneUploadProgress::Decompress { done, total });
            }));
            allocations.push(allocation(grid));
            grid_ids.push(id);
            sync.push(GridSync {
                chunk_versions: grid.chunk_versions().clone(),
                complete_at: u64::MAX,
            });
        }
        let resident = (!grid_ids.is_empty()).then(|| {
            let resident = GpuSceneResident::upload_with_allocation(
                &self.0,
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
        PreparedScene {
            device: self.0.clone(),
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
    } else {
        // Leave room for sparse edits without paying for the whole bbox.
        GridAllocation::Compact {
            spare: grid.chunks.len().div_ceil(32),
        }
    }
}

fn decode(grid: &roxlap_scene::Grid, mut chunk_done: impl FnMut()) -> GridUpload {
    // Hints reserve the real grid's full region for a partially explored
    // twin. A generator without a hint uses a rolling modular pool.
    let (origin_chunk, chunks_dims) = grid.gpu_residency_hint.unwrap_or_else(|| {
        roxlap_gpu::bounding_box_of(grid.chunks.keys().map(glam::IVec3::to_array))
            .unwrap_or(([0; 3], [1; 3]))
    });
    let pool_dims = if grid.generator.is_some() && grid.gpu_residency_hint.is_none() {
        [8, 8, 4]
    } else {
        GridUpload::default_pool_dims(chunks_dims)
    };
    let chunks = grid
        .chunks
        .iter()
        .map(|(at, vxl)| {
            let chunk = roxlap_gpu::decompress_chunk(vxl);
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
        let loader = SceneLoader(gpu.device.clone());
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
