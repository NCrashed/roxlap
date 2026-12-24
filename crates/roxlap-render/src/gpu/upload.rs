//! Prepare an independent resident while the window continues to draw.
use super::GridSync;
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
            grid_ids.push(id);
            sync.push(GridSync {
                chunk_versions: grid.chunk_versions().clone(),
                complete_at: u64::MAX,
            });
        }
        let resident = (!grid_ids.is_empty()).then(|| {
            let resident = GpuSceneResident::upload_with_progress(&self.0, &info, progress);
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
