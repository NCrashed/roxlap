//! Prepare an independent resident while the window continues to draw.
use super::{GridSync, detail::Cache};
use glam::DVec3;
use roxlap_gpu::scene::{GridAllocation, SceneBudget};
use roxlap_gpu::{GpuSceneResident, GridUpload, SceneUpload, SceneUploadProgress};
use roxlap_scene::chunks::MAX_BACKING_CHUNKS;
use roxlap_scene::{Grid, GridId, Scene, SceneInstance};
use std::collections::HashSet;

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
    pub(super) skipped: Skipped,
}

/// The grids too big or empty to draw, to try again once that changes.
#[derive(Default)]
pub(super) struct Skipped {
    grids: Vec<SkippedGrid>,
    /// What the grids that are drawn leave free.
    budget: Option<SceneBudget>,
}

struct SkippedGrid {
    id: GridId,
    chunks: Vec<glam::IVec3>,
    /// The grid's mutation counter as of `chunks`.
    seen: u64,
}

impl SkippedGrid {
    fn new(id: GridId, grid: &Grid) -> Self {
        Self {
            id,
            chunks: grid.chunk_indices().copied().collect(),
            seen: grid.mutation_counter(),
        }
    }
}

impl Skipped {
    /// Whether one of the grids can be drawn by now. A rebuild decodes the
    /// whole scene, so only ask for one if the grid's tables would fit, and
    /// after an empty grid got a chunk or another one lost some. Nothing else
    /// frees much space.
    pub(super) fn may_fit(&mut self, scene: &Scene) -> bool {
        let Some(budget) = &self.budget else {
            return false;
        };
        let mut retry = false;
        for skipped in &mut self.grids {
            let Some(grid) = scene.grid(skipped.id) else {
                continue;
            };
            if skipped.seen == grid.mutation_counter() {
                continue;
            }
            let was_empty = skipped.chunks.is_empty();
            let shrunk = skipped.chunks.iter().any(|&at| !grid.has_chunk(at));
            *skipped = SkippedGrid::new(skipped.id, grid);
            retry |= (was_empty || shrunk) && grid.chunk_count() > 0 && {
                let policy = allocation(grid);
                Region::of(grid, policy).is_some_and(|region| {
                    budget.clone().reserve(&region.upload(Vec::new()), policy)
                })
            };
        }
        retry
    }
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
        let mut budget = SceneBudget::new(&self.device.limits());
        let mut skipped = Vec::new();
        for (id, grid) in grids {
            // Reserve empty streaming grids and fog-of-war twins too.
            if grid.chunk_count() == 0
                && grid.generator.is_none()
                && grid.gpu_residency_hint.is_none()
            {
                skipped.push(SkippedGrid::new(id, grid));
                continue;
            }
            let policy = allocation(grid);
            let Some(region) = Region::of(grid, policy) else {
                log::warn!("grid {id:?} spans too many chunks to draw");
                skipped.push(SkippedGrid::new(id, grid));
                continue;
            };
            let paged = matches!(policy, GridAllocation::Streamed { .. });
            let upload = decode(grid, &region, paged, || {
                done += 1;
                progress(SceneUploadProgress::Decompress { done, total });
            });
            if !budget.reserve(&upload, policy) {
                log::warn!("grid {id:?} needs larger buffers than the GPU allows, not drawn");
                skipped.push(SkippedGrid::new(id, grid));
                continue;
            }
            if paged {
                streamed.push((grid_ids.len(), id));
            }
            info.grids.push(upload);
            allocations.push(policy);
            grid_ids.push(id);
            sync.push(GridSync::new(grid));
        }
        // Without a resident the renderer prepares the scene again every
        // frame. That is cheap for empty grids, but not for ones too big.
        let too_big = skipped.iter().any(|grid| !grid.chunks.is_empty());
        let mut resident = (too_big || !grid_ids.is_empty()).then(|| {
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
            skipped: Skipped {
                grids: skipped,
                budget: Some(budget),
            },
        }
    }
}

fn allocation(grid: &roxlap_scene::Grid) -> GridAllocation {
    if grid.gpu_residency_hint.is_some() && grid.gpu_color_words_per_chunk > 0 {
        GridAllocation::Reserved {
            min_words: grid.gpu_color_words_per_chunk,
        }
    } else if grid.generator.is_some()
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
    if let Some(rect) = rect
        && resident.refresh_chunk_partial(queue, index, at, vxl, rect)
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

/// The chunks a grid covers and the size of its slot table.
struct Region {
    origin: [i32; 3],
    dims: [u32; 3],
    pool: [u32; 3],
}

impl Region {
    /// `None` when no table of at most [`MAX_BACKING_CHUNKS`] slots fits.
    fn of(grid: &roxlap_scene::Grid, policy: GridAllocation) -> Option<Self> {
        // Hints reserve the real grid's full region for a partially explored
        // twin. A generator without a hint uses a rolling modular pool.
        let (origin, dims) = grid.gpu_residency_hint.unwrap_or_else(|| {
            roxlap_gpu::bounding_box_of(grid.chunk_indices().map(glam::IVec3::to_array))
                .unwrap_or(([0; 3], [1; 3]))
        });
        let full = if grid.generator.is_some() && grid.gpu_residency_hint.is_none() {
            [8, 8, 4]
        } else {
            GridUpload::default_pool_dims(dims)
        };
        let slots: u128 = full.iter().map(|&n| u128::from(n)).product();
        let pool = if slots <= MAX_BACKING_CHUNKS as u128 {
            full
        } else if policy.is_full() {
            // A chunk that arrives later would replace another.
            return None;
        } else {
            // A few chunks far apart don't need a slot for every chunk
            // between them, only a table where no two share one.
            largest_pools(full)
                .into_iter()
                .find(|&pool| slots_are_unique(grid, pool))?
        };
        Some(Self { origin, dims, pool })
    }

    fn upload(&self, chunks: Vec<([i32; 3], roxlap_gpu::ChunkUpload)>) -> GridUpload {
        GridUpload {
            vsid: roxlap_scene::CHUNK_SIZE_XY,
            origin_chunk: self.origin,
            chunks_dims: self.dims,
            pool_dims: self.pool,
            chunks,
        }
    }
}

/// Every way to cut a table that is too big down to [`MAX_BACKING_CHUNKS`]
/// slots, the most even first. Smaller tables needn't be tried: halving an
/// axis never separates two chunks.
fn largest_pools(full: [u32; 3]) -> Vec<[u32; 3]> {
    let bits = MAX_BACKING_CHUNKS.ilog2();
    let [x, y, z] = full.map(u32::ilog2);
    let mut pools = Vec::new();
    for a in 0..=x.min(bits) {
        for b in 0..=y.min(bits - a) {
            let c = bits - a - b;
            if c <= z {
                pools.push([1 << a, 1 << b, 1 << c]);
            }
        }
    }
    pools.sort_by_key(|pool| pool.iter().max().copied());
    pools
}

fn slots_are_unique(grid: &roxlap_scene::Grid, pool: [u32; 3]) -> bool {
    let mask = glam::UVec3::from_array(pool).as_ivec3() - 1;
    let mut seen = HashSet::with_capacity(grid.chunk_count());
    grid.chunk_indices().all(|&at| seen.insert(at & mask))
}

fn decode(
    grid: &roxlap_scene::Grid,
    region: &Region,
    paged: bool,
    mut chunk_done: impl FnMut(),
) -> GridUpload {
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
    region.upload(chunks)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use glam::IVec3;
    use roxlap_scene::{GridTransform, VoxColor};

    #[test]
    fn continuous_edits_do_not_starve_the_other_half_of_the_drift() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let grid = scene.grid_mut(id).unwrap();
        let cells = [IVec3::ZERO, IVec3::X, IVec3::Y, IVec3::X + IVec3::Y];
        for at in cells {
            grid.set_voxel(at * 128, Some(VoxColor(0x8077_7777)));
        }
        let mut sync = GridSync::new(grid);
        let mut seen = std::collections::HashSet::new();
        for _ in 0..4 {
            for at in cells {
                grid.bump_chunk_version(at);
            }
            let (batch, complete) = sync.pending(grid, 2);
            assert!(!complete);
            assert_eq!(batch.len(), 2);
            for (at, version) in batch {
                assert_eq!(version, grid.chunk_version(at));
                seen.insert(at);
                sync.chunk_versions.insert(at, version);
            }
        }
        assert_eq!(seen.len(), cells.len());
        let (last, complete) = sync.pending(grid, 2);
        assert!(complete);
        assert_eq!(last.len(), 2);
    }

    #[test]
    fn evicting_waiting_chunks_drops_their_uploads_and_admits_new_work() {
        let mut grid = roxlap_scene::Grid::new(GridTransform::identity());
        let mut sync = GridSync::new(&grid);
        let color = Some(VoxColor(0x8077_7777));
        grid.set_voxel(IVec3::ZERO, color);
        assert_eq!(sync.pending(&grid, 0), (vec![], false));
        grid.chunks.remove(&IVec3::ZERO);
        grid.set_voxel(IVec3::X * 128, color);
        assert_eq!(sync.pending(&grid, 1), (vec![], false));
        assert_eq!(
            sync.pending(&grid, 1),
            (vec![(IVec3::X, grid.chunk_version(IVec3::X))], true)
        );
    }

    #[test]
    fn recycling_precedes_budgeted_installs_and_keeps_deferred_versions_dirty() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let grid = scene.grid_mut(id).unwrap();
        let color = Some(VoxColor(0x8077_7777));
        grid.set_voxel(IVec3::ZERO, color);
        let mut sync = GridSync::new(grid);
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
        sync.complete_at = grid.mutation_counter();
        assert!(sync.current(grid));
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
        assert!(!sync.current(grid), "a partial upload cannot enable reuse");
        let (second, complete) = sync.pending(grid, 1);
        assert!(complete);
        assert_eq!(second.len(), 1);
        sync.chunk_versions.extend(second);
        sync.complete_at = grid.mutation_counter();
        assert!(sync.current(grid));
        assert_eq!(sync.pending(grid, 1), (vec![], true));
        grid.bump_chunk_version(IVec3::X);
        assert_eq!(
            sync.pending(grid, 1),
            (vec![(IVec3::X, grid.chunk_version(IVec3::X))], true)
        );
        assert_eq!(sync.recycle(grid, |_| panic!("still resident")), 0);
    }

    #[test]
    fn far_apart_chunks_get_a_small_slot_table() {
        let color = Some(VoxColor(0x8077_7777));
        let with_chunks = |chunks: &[IVec3]| {
            let mut grid = roxlap_scene::Grid::new(GridTransform::identity());
            for &at in chunks {
                grid.set_voxel(at * IVec3::new(128, 128, 256), color);
            }
            grid
        };
        let pool = |grid: &_| Region::of(grid, allocation(grid)).map(|r| r.pool);

        // Ordinary grids keep one slot per chunk of their bounding box.
        assert_eq!(
            pool(&with_chunks(&[IVec3::ZERO, IVec3::new(4, 2, 0)])),
            Some([8, 4, 1])
        );

        // The bounding box here would need 70 TB.
        let mut grid = with_chunks(&[IVec3::ZERO, IVec3::splat(16_000), IVec3::new(-3, 5, 1)]);
        let dims = pool(&grid).unwrap();
        assert!(dims.iter().map(|&n| n as usize).product::<usize>() <= MAX_BACKING_CHUNKS);
        assert!(slots_are_unique(&grid, dims));

        // Streaming needs the whole table, so there is nothing to shrink.
        grid.stream_radius = roxlap_scene::StreamRadius::new(64., 128.);
        assert_eq!(pool(&grid), None);
    }

    #[test]
    fn any_shape_of_slot_table_may_separate_the_chunks() {
        let mut grid = roxlap_scene::Grid::new(GridTransform::identity());
        for at in [[0, 0, 0], [2048, 2048, 0], [1024, 0, 0]] {
            let at = IVec3::from_array(at) * IVec3::new(128, 128, 256);
            grid.set_voxel(at, Some(VoxColor(0x8077_7777)));
        }
        // An even table puts two of them into one slot.
        assert!(!slots_are_unique(&grid, [2048, 2048, 1]));
        let pool = Region::of(&grid, allocation(&grid)).unwrap().pool;
        assert!(slots_are_unique(&grid, pool), "{pool:?}");
        assert!(pool.iter().map(|&n| n as usize).product::<usize>() <= MAX_BACKING_CHUNKS);
    }

    #[test]
    fn grids_too_big_for_the_gpu_are_skipped() {
        let Ok(gpu) =
            roxlap_gpu::HeadlessGpu::new_blocking(roxlap_gpu::GpuRendererSettings::default())
        else {
            eprintln!("No headless GPU, skipping resident upload");
            return;
        };
        let loader = SceneLoader {
            device: gpu.device,
            queue: gpu.queue,
            scan: 140.,
        };
        let color = Some(VoxColor(0x8077_7777));
        let mut scene = Scene::new();
        let wide = scene.add_grid(GridTransform::identity());
        let grid = scene.grid_mut(wide).unwrap();
        grid.set_voxel(IVec3::ZERO, color);
        // 65536 slots pass the slot limit but need 16 GiB for colours.
        grid.set_voxel(IVec3::new(255, 255, 0) * 128, color);
        grid.stream_radius = roxlap_scene::StreamRadius::new(64., 128.);
        let prepared = loader.prepare(&scene, |_| {});
        assert!(prepared.grid_ids.is_empty());
        assert_eq!(prepared.resident.unwrap().grid_count, 0);

        let small = scene.add_grid(GridTransform::identity());
        scene.grid_mut(small).unwrap().set_voxel(IVec3::ZERO, color);
        let prepared = loader.prepare(&scene, |_| {});
        assert_eq!(prepared.grid_ids, [small]);
        assert_eq!(prepared.sync.len(), 1);
        assert_eq!(prepared.resident.unwrap().grid_count, 1);
    }

    #[test]
    fn a_skipped_grid_is_tried_again_once_it_shrinks() {
        let Ok(gpu) =
            roxlap_gpu::HeadlessGpu::new_blocking(roxlap_gpu::GpuRendererSettings::default())
        else {
            eprintln!("No headless GPU, skipping resident upload");
            return;
        };
        let loader = SceneLoader {
            device: gpu.device,
            queue: gpu.queue,
            scan: 140.,
        };
        let color = Some(VoxColor(0x8077_7777));
        // Too much memory for the first distance, too many slots for the second.
        for far in [255, 4000] {
            let mut scene = Scene::new();
            let id = scene.add_grid(GridTransform::identity());
            let grid = scene.grid_mut(id).unwrap();
            grid.stream_radius = roxlap_scene::StreamRadius::new(64., 1000.);
            for at in [0, 1, far] {
                grid.set_voxel(IVec3::new(at, at, 0) * 128, color);
            }
            let mut prepared = loader.prepare(&scene, |_| {});
            assert!(prepared.grid_ids.is_empty());
            let skipped = &mut prepared.skipped;
            assert!(!skipped.may_fit(&scene), "nothing changed");
            // Growing, or losing a chunk that isn't the problem, won't help.
            let grid = scene.grid_mut(id).unwrap();
            grid.set_voxel(IVec3::new(0, 128, 0), color);
            assert!(!skipped.may_fit(&scene), "grew");
            let grid = scene.grid_mut(id).unwrap();
            assert!(grid.chunks.remove(&IVec3::new(1, 1, 0)).is_some());
            grid.bump_chunk_version(IVec3::ZERO);
            assert!(!skipped.may_fit(&scene), "still too wide");
            // The far chunk is out of reach and gets evicted.
            scene.pump_streaming_sync(DVec3::ZERO);
            assert!(skipped.may_fit(&scene));
            let prepared = loader.prepare(&scene, |_| {});
            assert_eq!(prepared.grid_ids, [id]);
        }
    }

    #[test]
    fn an_emptied_grid_is_drawn_again_with_its_first_chunk() {
        let Ok(gpu) =
            roxlap_gpu::HeadlessGpu::new_blocking(roxlap_gpu::GpuRendererSettings::default())
        else {
            eprintln!("No headless GPU, skipping resident upload");
            return;
        };
        let loader = SceneLoader {
            device: gpu.device,
            queue: gpu.queue,
            scan: 140.,
        };
        let color = Some(VoxColor(0x8077_7777));
        let mut scene = Scene::new();
        let other = scene.add_grid(GridTransform::identity());
        scene.grid_mut(other).unwrap().set_voxel(IVec3::ZERO, color);
        let id = scene.add_grid(GridTransform::identity());
        let grid = scene.grid_mut(id).unwrap();
        grid.stream_radius = roxlap_scene::StreamRadius::new(64., 1000.);
        for at in [100, 4000] {
            grid.set_voxel(IVec3::new(at, at, 0) * 128, color);
        }
        let mut before = loader.prepare(&scene, |_| {});
        assert_eq!(before.grid_ids, [other]);
        scene.pump_streaming_sync(DVec3::ZERO);
        assert_eq!(scene.grid(id).unwrap().chunk_count(), 0);
        assert!(!before.skipped.may_fit(&scene), "nothing to draw yet");
        // Something else may rebuild the scene while the grid is empty.
        let mut rebuilt = loader.prepare(&scene, |_| {});
        assert_eq!(rebuilt.grid_ids, [other]);

        scene.grid_mut(id).unwrap().set_voxel(IVec3::ZERO, color);
        for prepared in [&mut before, &mut rebuilt] {
            assert!(prepared.skipped.may_fit(&scene));
            assert!(!prepared.skipped.may_fit(&scene), "only asks once");
        }
        assert_eq!(loader.prepare(&scene, |_| {}).grid_ids, [other, id]);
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
        grid.gpu_color_words_per_chunk = 98_304;
        assert_eq!(
            allocation(grid),
            GridAllocation::Reserved { min_words: 98_304 }
        );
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
