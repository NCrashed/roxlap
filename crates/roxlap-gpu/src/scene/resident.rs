//! The scene's buffers and the CPU state that mirrors them.

use std::collections::HashMap;
use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::IVec3;
use wgpu::util::DeviceExt;

use super::budget::{Totals, binding_words};
use super::detail::{DetailPlan, coarse_id};
use super::occupancy::ChunkOccupancy;
use super::storage::{self, Storage};
use super::{
    GridAllocation, GridStaticMeta, MAX_OCC_PAGES, MipLayout, RefreshOutcome, SLOT_EMPTY_SENTINEL,
    SceneUpload, SceneUploadProgress, modular_slot_idx,
};
use crate::decompress::edits::EditCache;
use crate::decompress::{CHUNK_Z, ChunkUpload, MipUpload};
use crate::grid::GridUpload;

/// Lowest and highest solid voxel of a slot without any.
pub(super) const NO_VOXELS: [i32; 2] = [i32::MAX, i32::MIN];

/// The buffers that hold voxels.
#[derive(Clone, Copy)]
pub(super) enum Array {
    Masks,
    Offsets,
    Colors,
}

/// CPU mirror of one grid.
pub(super) struct GridState {
    pub(super) layout: MipLayout,
    /// Chunk index and payload per slot, as in the shader's slot table.
    pub(super) slots: Vec<[i32; 4]>,
    /// Lowest and highest solid voxel within each slot's chunk.
    pub(super) solid_z: Vec<[i32; 2]>,
    /// The colour offsets of each resident chunk, for partial refreshes.
    /// Streamed grids don't support those and keep none.
    pub(super) offsets: HashMap<usize, Vec<u32>>,
    pub(super) occupancy: ChunkOccupancy,
    storage: Storage,
}

/// Where a chunk's payload starts in each buffer, in words.
pub(super) struct Place {
    pub(super) masks: usize,
    offsets: usize,
    pub(super) colors: Range<usize>,
}

// Masks have a fixed stride even when the packed colour stream shifts.
// Send one span per mask so staging writes stay independent of the cut height.
fn mask_span(mip: &MipUpload, level: usize, dirty: Option<[i32; 4]>) -> Range<usize> {
    let Some([_, y0, _, y1]) = dirty else {
        return 0..mip.occupancy.len();
    };
    let side = mip.vsid as usize;
    let row = |y: i32| ((y >> level).max(0) as usize).min(side - 1);
    let stride = side * mip.occ_words_per_col as usize;
    row(y0) * stride..(row(y1).max(row(y0)) + 1) * stride
}

impl GridState {
    fn plan(grid: &GridUpload, allocation: GridAllocation, streamed: bool) -> Self {
        assert!(
            grid.pool_dims.into_iter().all(u32::is_power_of_two),
            "scene grid: pool_dims {:?} must all be powers of 2",
            grid.pool_dims,
        );
        let slot_count = grid.pool_dims.iter().map(|&n| n as usize).product();
        let (storage, slots) = Storage::plan(grid, slot_count, allocation);
        Self {
            layout: MipLayout::resident(grid.vsid, streamed),
            slots,
            solid_z: vec![NO_VOXELS; slot_count],
            offsets: HashMap::new(),
            occupancy: ChunkOccupancy::empty(grid.pool_dims),
            storage,
        }
    }

    pub(super) fn place(&self, meta: &GridStaticMeta, payload: usize) -> Place {
        let colors = self.storage.colors(payload);
        let first = meta.colors_offset as usize;
        // Not the offsets in `meta`: those start with the detail cache for
        // streamed grids.
        let words = |per_slot: u32| payload * per_slot as usize;
        Place {
            masks: meta.occupancy_offset as usize + words(self.layout.occ_words_per_slot),
            offsets: meta.color_offsets_offset as usize + words(self.layout.offsets_words_per_slot),
            colors: first + colors.start..first + colors.end,
        }
    }

    /// Hand each array of a chunk to `write` with its position. Returns
    /// whether all colours fit.
    fn lay_out(
        &self,
        chunk: &ChunkUpload,
        place: Place,
        dirty: Option<[i32; 4]>,
        mut write: impl FnMut(Array, usize, &[u32]),
    ) -> bool {
        let mut colors = place.colors;
        let mut complete = true;
        for (i, mip) in chunk.mips.iter().enumerate() {
            let span = mask_span(mip, i, dirty);
            let masks = place.masks + self.layout.mip_occ_rel[i] as usize + span.start;
            write(Array::Masks, masks, &mip.occupancy[span.clone()]);
            write(
                Array::Masks,
                masks + mip.occupancy.len(),
                &mip.solid_occupancy[span],
            );
            let offsets = place.offsets + self.layout.mip_coff_rel[i] as usize;
            write(Array::Offsets, offsets, &mip.color_offsets);
            let fitting = mip.colors.len().min(colors.len());
            write(Array::Colors, colors.start, &mip.colors[..fitting]);
            colors.start += fitting;
            complete &= fitting == mip.colors.len();
        }
        complete
    }

    /// Remember what a slot now holds.
    fn track(&mut self, slot: usize, chunk: &ChunkUpload, streamed: bool) {
        self.solid_z[slot] = chunk
            .source_z
            .map_or(NO_VOXELS, |(lo, hi)| [lo as i32, hi as i32]);
        if !streamed {
            let offsets = chunk.mips.iter().flat_map(|m| &m.color_offsets);
            self.offsets.insert(slot, offsets.copied().collect());
        }
    }

    /// The box of occupied chunks, inclusive, and the range of solid
    /// voxels in grid space. Both are inverted for an empty grid, so that
    /// every ray misses it.
    fn bounds(&self) -> (IVec3, IVec3, [i32; 2]) {
        let mut bounds = (IVec3::MAX, IVec3::MIN, NO_VOXELS);
        for (&[x, y, z, _], &[lo, hi]) in self.slots.iter().zip(&self.solid_z) {
            if [x, y, z] == SLOT_EMPTY_SENTINEL {
                continue;
            }
            let at = IVec3::new(x, y, z);
            bounds.0 = bounds.0.min(at);
            bounds.1 = bounds.1.max(at);
            if lo <= hi {
                let base = z * CHUNK_Z as i32;
                bounds.2 = union(bounds.2, [base + lo, base + hi]);
            }
        }
        bounds
    }
}

pub(super) fn union(a: [i32; 2], b: [i32; 2]) -> [i32; 2] {
    [a[0].min(b[0]), a[1].max(b[1])]
}

impl GridStaticMeta {
    /// Returns whether the bounds changed.
    fn set_bounds(&mut self, (min, max, solid_z): (IVec3, IVec3, [i32; 2])) -> bool {
        let old = (self.aabb_min, self.aabb_max, self.vox_z_lo, self.vox_z_hi);
        self.aabb_min = min.to_array();
        self.aabb_max = max.to_array();
        [self.vox_z_lo, self.vox_z_hi] = solid_z;
        old != (self.aabb_min, self.aabb_max, self.vox_z_lo, self.vox_z_hi)
    }
}

impl Totals {
    /// Reserve space for a grid. Its bounds are still empty.
    fn append(
        &mut self,
        grid: &GridUpload,
        state: &GridState,
        allocation: GridAllocation,
    ) -> GridStaticMeta {
        let layout = &state.layout;
        let slot_count = state.slots.len();
        let streamed = matches!(allocation, GridAllocation::Streamed { .. });
        let size = Self::of(grid, allocation);
        let mut take = [
            (&mut self.masks, size.masks),
            (&mut self.offsets, size.offsets),
            (&mut self.colors, size.colors),
            (&mut self.color_bases, size.color_bases),
            (&mut self.occupancy, size.occupancy),
            (&mut self.slots, size.slots),
        ]
        .into_iter()
        .map(|(used, words)| {
            let start = word_offset(*used);
            *used += words;
            start
        });
        let mut next = || take.next().expect("one per buffer");
        let mut meta = GridStaticMeta {
            occupancy_offset: next(),
            color_offsets_offset: next(),
            colors_offset: next(),
            chunk_colors_base_offset: next(),
            chunk_occupancy_offset: next(),
            slot_chunk_idx_offset: next(),
            vsid: grid.vsid,
            total_slots: slot_count as u32,
            pool_dims: grid.pool_dims,
            occ_words_per_slot: layout.occ_words_per_slot,
            offsets_words_per_slot: layout.offsets_words_per_slot,
            mip_count: layout.mip_count,
            // The detail plan replaces this with the real stride.
            detail_stride: streamed.into(),
            mip_occ_rel: layout.mip_occ_rel,
            mip_coff_rel: layout.mip_coff_rel,
            chunk_occ_levels: state.occupancy.pyramid().len() as u32,
            ..GridStaticMeta::zeroed()
        };
        for (offset, start) in meta
            .chunk_occ_mip_off
            .iter_mut()
            .zip(state.occupancy.pyramid_starts())
        {
            *offset = word_offset(meta.chunk_occupancy_offset as usize + start);
        }
        meta
    }
}

fn word_offset(words: usize) -> u32 {
    u32::try_from(words).expect("scene fits GPU addressing")
}

/// Zeroed words, at least `min` as a binding can't be empty. Untouched
/// parts of a big buffer cost no memory until the upload reads them.
fn zeros(words: usize, min: usize) -> Vec<u32> {
    vec![0; words.max(min)]
}

fn bytes_of<T>(data: &[T]) -> u64 {
    size_of_val(data) as u64
}

/// GPU-resident storage for an entire scene's grids.
pub struct GpuSceneResident {
    /// Number of grids uploaded (= `SceneUpload::grid_count()`); the
    /// shader's grid loop bound and the length of [`Self::static_meta`].
    pub grid_count: u32,
    /// Grid and slot that use each page of the detail cache.
    pub(super) detail_owners: Vec<Option<(usize, usize)>>,
    /// Concatenated per-slot occupancy, split into up to
    /// [`MAX_OCC_PAGES`] storage bindings so no single binding
    /// exceeds the device's `max_storage_buffer_binding_size`. The
    /// vec is always exactly `MAX_OCC_PAGES` long — pages past
    /// `occupancy_num_pages` are 1-word dummies kept only so the
    /// bind group has a buffer for every layout entry. Page p holds
    /// the global word range `[p*occupancy_page_words,
    /// (p+1)*occupancy_page_words)`, clipped to the buffer length.
    pub occupancy_pages: Vec<wgpu::Buffer>,
    /// Words per occupancy page, aligned to the largest conventional slot.
    pub occupancy_page_words: u32,
    /// Number of real (non-dummy) pages in `occupancy_pages`.
    pub occupancy_num_pages: u32,
    /// Binding 2 — concatenated per-slot `color_offsets` prefix tables
    /// (all grids, all mips). Grid `g`'s region starts at
    /// `static_meta[g].color_offsets_offset` words.
    pub all_color_offsets: wgpu::Buffer,
    /// Binding 3 — concatenated packed voxel colours (all grids).
    /// Each word is the voxlap wire format the shader unpacks: blue in
    /// bits 0-7, green 8-15, red 16-23, and a **brightness** byte (not
    /// alpha) in bits 24-31 with `0x80` = neutral.
    pub all_colors: wgpu::Buffer,
    /// Binding 4 — per-slot colour base table: word `meta_id` of grid
    /// `g`'s region holds the slot's colour start (in words, relative
    /// to `static_meta[g].colors_offset`).
    pub all_chunk_colors_base: wgpu::Buffer,
    /// Binding 5 — per-grid chunk-occupancy bitmaps (one bit per pool
    /// slot: set iff the slot holds a non-empty chunk). The outer DDA
    /// tests it to skip whole 128×128×256 chunks per step.
    pub all_chunk_occupancy: wgpu::Buffer,
    /// per-slot chunk_idx for identity verification in the
    /// shader. Each `vec4<i32>` stores xyz identity and the payload index.
    pub all_slot_chunk_idx: wgpu::Buffer,
    /// Binding 6 — the [`GridStaticMeta`] array, one element per grid.
    /// Mostly upload-time constant; the live chunk-AABB fields are
    /// patched in place on `refresh_chunk` / `evict_chunk`.
    pub grid_static_meta: wgpu::Buffer,
    /// Total bytes allocated across all the resident storage buffers,
    /// for VRAM accounting (see [`Self::resident_bytes`]).
    pub total_bytes: u64,
    /// Cached static metadata for the host's frame-loop work.
    pub static_meta: Vec<GridStaticMeta>,
    /// What the buffers hold, one per grid.
    pub(super) grids: Vec<GridState>,
    /// Recently edited chunks. Any other write to a slot drops its entry.
    pub(super) edits: EditCache,
}

impl GpuSceneResident {
    /// Pack and upload `info`. Each grid is uploaded as a contiguous
    /// slab inside the shared storage buffers; per-grid offsets
    /// live in `grid_static_meta`. The grid count is bounded only by
    /// the device's storage-buffer limits (per-grid cameras + metadata
    /// are runtime-sized storage arrays, not a fixed shader array).
    pub fn upload(device: &wgpu::Device, info: &SceneUpload) -> Self {
        Self::upload_with_progress(device, info, |_| {})
    }

    /// Like [`Self::upload`], reporting completed grids and buffer writes
    /// on the calling thread. This does not acquire a surface texture.
    pub fn upload_with_progress(
        device: &wgpu::Device,
        info: &SceneUpload,
        progress: impl FnMut(SceneUploadProgress),
    ) -> Self {
        Self::upload_with_allocation(device, info, |_| GridAllocation::Full, progress)
    }

    /// Choose a storage policy per grid in upload order. Logical coordinates,
    /// occupancy pyramids and shader bindings are independent of this choice.
    /// Compact grids require collision-free initial chunk coordinates.
    ///
    /// # Panics
    /// If the grids don't fit the device. Check them with
    /// [`SceneBudget`](super::SceneBudget) first.
    pub fn upload_with_allocation(
        device: &wgpu::Device,
        info: &SceneUpload,
        allocation: impl Fn(usize) -> GridAllocation,
        mut progress: impl FnMut(SceneUploadProgress),
    ) -> Self {
        // Lay everything out first, so each buffer is allocated once.
        let mut totals = Totals::default();
        let mut details = DetailPlan::default();
        let mut grids = Vec::with_capacity(info.grids.len());
        let mut static_meta = Vec::with_capacity(info.grids.len().max(1));
        for (i, grid) in info.grids.iter().enumerate() {
            let policy = allocation(i);
            let streamed = details.register(policy, grid);
            let state = GridState::plan(grid, policy, streamed);
            static_meta.push(totals.append(grid, &state, policy));
            grids.push(state);
        }
        let detail_count = details.reserve(
            device,
            &mut static_meta,
            [&mut totals.masks, &mut totals.offsets, &mut totals.colors],
        );

        let mut masks = zeros(totals.masks, 1);
        let mut offsets = zeros(totals.offsets, 1);
        let mut colors = zeros(totals.colors, 1);
        let mut color_bases = Vec::with_capacity(totals.color_bases.max(1));
        let mut occupancy = Vec::with_capacity(totals.occupancy.max(1));
        let mut slots = Vec::with_capacity(totals.slots.max(4));
        for (i, (grid, state)) in info.grids.iter().zip(&mut grids).enumerate() {
            let meta = &mut static_meta[i];
            for (at, chunk) in &grid.chunks {
                assert_eq!(chunk.vsid, grid.vsid, "scene grid: chunk vsid mismatch");
                assert_eq!(
                    chunk.mips.len(),
                    state.layout.mip_count as usize,
                    "wrong upload for grid allocation"
                );
                let slot = modular_slot_idx(*at, grid.pool_dims);
                let place = state.place(meta, state.slots[slot][3] as usize);
                state.lay_out(chunk, place, None, |array, at, words| {
                    let buffer = match array {
                        Array::Masks => &mut masks,
                        Array::Offsets => &mut offsets,
                        Array::Colors => &mut colors,
                    };
                    buffer[at..at + words.len()].copy_from_slice(words);
                });
                state.slots[slot][..3].copy_from_slice(at);
                state.track(slot, chunk, meta.detail_stride != 0);
                state.occupancy.set(slot, chunk.source_z.is_some(), |_| ());
            }
            meta.set_bounds(state.bounds());
            color_bases.extend_from_slice(state.storage.bases());
            occupancy.extend(state.occupancy.words());
            slots.extend_from_slice(state.slots.as_flattened());
            progress(SceneUploadProgress::Pack {
                done: i + 1,
                total: info.grids.len(),
            });
        }
        pad_empty(&mut color_bases, 1);
        pad_empty(&mut occupancy, 1);
        pad_empty(&mut slots, 4); // One vec4<i32>.
        pad_empty(&mut static_meta, 1);

        let small_bytes = bytes_of(&color_bases)
            + bytes_of(&occupancy)
            + bytes_of(&slots)
            + bytes_of(&static_meta);
        let total_bytes = bytes_of(&masks) + bytes_of(&offsets) + bytes_of(&colors) + small_bytes;
        // Preserve the usual slot alignment. The shared detail cache and
        // smaller strides can cross a page boundary during updates.
        let slot_words = |g: &GridUpload| MipLayout::for_vsid(g.vsid).occ_words_per_slot;
        let slot_align_words = info.grids.iter().map(slot_words).max().unwrap_or(1);
        let mut written = 0;
        let mut report = |bytes| {
            written += bytes;
            progress(SceneUploadProgress::Upload {
                done: written,
                total: total_bytes,
            });
        };
        let (occupancy_pages, occupancy_page_words, occupancy_num_pages) =
            split_occupancy_pages(device, &masks, slot_align_words.into(), &mut report);
        drop(masks);
        let all_color_offsets = storage_buffer(device, "roxlap-gpu scene.color_offsets", &offsets);
        report(bytes_of(&offsets));
        let all_colors = storage_buffer(device, "roxlap-gpu scene.colors", &colors);
        report(bytes_of(&colors));
        drop(colors);
        let resident = Self {
            grid_count: info.grid_count(),
            detail_owners: vec![None; detail_count],
            occupancy_pages,
            occupancy_page_words,
            occupancy_num_pages,
            all_color_offsets,
            all_colors,
            all_chunk_colors_base: storage_buffer(
                device,
                "roxlap-gpu scene.chunk_colors_base",
                &color_bases,
            ),
            all_chunk_occupancy: storage_buffer(
                device,
                "roxlap-gpu scene.chunk_occupancy",
                &occupancy,
            ),
            all_slot_chunk_idx: storage_buffer(device, "roxlap-gpu scene.slot_chunk_idx", &slots),
            grid_static_meta: storage_buffer(
                device,
                "roxlap-gpu scene.grid_static_meta",
                &static_meta,
            ),
            total_bytes,
            static_meta,
            grids,
            edits: EditCache::default(),
        };
        report(small_bytes);
        resident
    }

    /// GPU memory held by the scene's storage buffers, in bytes —
    /// [`Self::total_bytes`] as computed at upload time (in-place
    /// refreshes never change it).
    pub fn resident_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Install or refresh a chunk in its modular pool slot. Any
    /// chunk_idx maps to a slot via `chunk_idx & (pool_dims - 1)`. Full pools replace the
    /// previous occupant on a collision. Compact pools reject collisions
    /// and exhausted storage with [`RefreshOutcome::ChunkOutOfBbox`].
    /// Streamed grids take `decompress_backdrop`, just like their initial upload.
    pub fn refresh_chunk(
        &mut self,
        queue: &wgpu::Queue,
        scene_idx: usize,
        chunk_idx: [i32; 3],
        chunk: &ChunkUpload,
    ) -> RefreshOutcome {
        self.install_chunk(queue, scene_idx, chunk_idx, chunk, None)
    }

    /// Only a patch of the current occupant can reuse its clean mask rows.
    pub(super) fn install_chunk(
        &mut self,
        queue: &wgpu::Queue,
        scene_idx: usize,
        chunk_idx: [i32; 3],
        chunk: &ChunkUpload,
        dirty: Option<[i32; 4]>,
    ) -> RefreshOutcome {
        let Some(grid) = self.grids.get_mut(scene_idx) else {
            return RefreshOutcome::SceneIdxOob;
        };
        if chunk.mips.len() != grid.layout.mip_count as usize {
            return RefreshOutcome::ChunkOutOfBbox;
        }
        let meta = &self.static_meta[scene_idx];
        let slot = modular_slot_idx(chunk_idx, meta.pool_dims);
        let mut held = grid.slots[slot];
        held[3] = coarse_id(held[3]);
        let needed = storage::words(chunk);
        let Some(payload) = grid.storage.claim(held, chunk_idx, needed) else {
            return RefreshOutcome::ChunkOutOfBbox;
        };
        grid.track(slot, chunk, meta.detail_stride != 0);
        self.edits.take((scene_idx, slot));

        let grid = &self.grids[scene_idx];
        let place = grid.place(meta, payload);
        let capacity = place.colors.len();
        // A denser edit may move to a spare payload in a compact pool.
        let dirty = dirty.filter(|_| held[3] == payload as i32);
        let complete = grid.lay_out(chunk, place, dirty, |array, at, words| {
            self.write(queue, array, at, words);
        });
        self.set_occupied(queue, scene_idx, slot, chunk.source_z.is_some());
        self.set_slot(queue, scene_idx, slot, chunk_idx, payload as i32);
        self.sync_bounds(queue, scene_idx);
        if complete {
            RefreshOutcome::Ok
        } else {
            log::debug!(
                "chunk {chunk_idx:?} of grid {scene_idx} has {needed} colours, \
                 but its slot only holds {capacity}"
            );
            RefreshOutcome::ColorsTruncated
        }
    }

    /// Evict `chunk_idx` from grid `scene_idx`: clear the slot's
    /// chunk-occupancy bit, stamp [`SLOT_EMPTY_SENTINEL`] into its
    /// `slot_chunk_idx` entry, and shrink the grid's chunk-AABB if the
    /// box tightened. The bulk voxel data is left in place — the
    /// cleared occupancy bit + sentinel already make the shader treat
    /// the slot as empty. A no-op (returning `true`) when the slot
    /// meanwhile holds a *different* chunk, so a stale evict can never
    /// wipe a newer occupant. Returns `false` only for an out-of-range
    /// `scene_idx`.
    pub fn evict_chunk(
        &mut self,
        queue: &wgpu::Queue,
        scene_idx: usize,
        chunk_idx: [i32; 3],
    ) -> bool {
        let Some(grid) = self.grids.get_mut(scene_idx) else {
            return false;
        };
        let slot = modular_slot_idx(chunk_idx, self.static_meta[scene_idx].pool_dims);
        let [x, y, z, word] = grid.slots[slot];
        if [x, y, z] != chunk_idx || chunk_idx == SLOT_EMPTY_SENTINEL {
            return true;
        }
        let payload = grid.storage.release(coarse_id(word));
        grid.offsets.remove(&slot);
        grid.solid_z[slot] = NO_VOXELS;
        self.edits.take((scene_idx, slot));
        self.set_occupied(queue, scene_idx, slot, false);
        self.set_slot(queue, scene_idx, slot, SLOT_EMPTY_SENTINEL, payload);
        self.sync_bounds(queue, scene_idx);
        true
    }

    /// The levels above the slots of a grid's occupancy pyramid, as last
    /// written to the GPU. For tests of the bookkeeping.
    ///
    /// # Panics
    /// If there is no such grid.
    #[must_use]
    pub fn chunk_occ_pyramid(&self, scene_idx: usize) -> &[Vec<u32>] {
        self.grids[scene_idx].occupancy.pyramid()
    }

    /// Queue a write at a word offset. The masks are split into pages, and
    /// a write can cross from one into the next.
    pub(super) fn write(&self, queue: &wgpu::Queue, array: Array, at: usize, words: &[u32]) {
        let buffer = match array {
            Array::Offsets => &self.all_color_offsets,
            Array::Colors => &self.all_colors,
            Array::Masks => {
                let page_words = self.occupancy_page_words as usize;
                let (mut at, mut words) = (at, words);
                while !words.is_empty() {
                    let local = at % page_words;
                    let (now, rest) = words.split_at(words.len().min(page_words - local));
                    write_words(queue, &self.occupancy_pages[at / page_words], local, now);
                    at += now.len();
                    words = rest;
                }
                return;
            }
        };
        if !words.is_empty() {
            write_words(queue, buffer, at, words);
        }
    }

    fn set_occupied(&mut self, queue: &wgpu::Queue, scene_idx: usize, slot: usize, solid: bool) {
        let first = self.static_meta[scene_idx].chunk_occupancy_offset as usize;
        let buffer = &self.all_chunk_occupancy;
        self.grids[scene_idx].occupancy.set(slot, solid, |changed| {
            write_words(queue, buffer, first + changed.at, &[changed.word]);
        });
    }

    /// `word` is the payload, for streamed grids with the detail page.
    pub(super) fn set_slot(
        &mut self,
        queue: &wgpu::Queue,
        scene_idx: usize,
        slot: usize,
        [x, y, z]: [i32; 3],
        word: i32,
    ) {
        let entry = [x, y, z, word];
        self.grids[scene_idx].slots[slot] = entry;
        let at = self.static_meta[scene_idx].slot_chunk_idx_offset as usize + slot * 4;
        write_words(queue, &self.all_slot_chunk_idx, at, &entry);
    }

    /// Recompute a grid's bounds after its chunks changed.
    pub(super) fn sync_bounds(&mut self, queue: &wgpu::Queue, scene_idx: usize) {
        let meta = &mut self.static_meta[scene_idx];
        if meta.set_bounds(self.grids[scene_idx].bounds()) {
            let at = scene_idx * size_of::<GridStaticMeta>() / 4;
            write_words(queue, &self.grid_static_meta, at, &[*meta]);
        }
    }
}

fn write_words<T: Pod>(queue: &wgpu::Queue, buffer: &wgpu::Buffer, at: usize, words: &[T]) {
    queue.write_buffer(buffer, at as u64 * 4, bytemuck::cast_slice(words));
}

/// A binding must contain at least one element, even for an empty scene.
fn pad_empty<T: Zeroable + Clone>(words: &mut Vec<T>, count: usize) {
    if words.is_empty() {
        words.resize(count, T::zeroed());
    }
}

fn storage_buffer<T: Pod>(device: &wgpu::Device, label: &str, data: &[T]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(data),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
    })
}

/// Split the concatenated occupancy words into up to
/// [`MAX_OCC_PAGES`] storage buffers, each no larger than the
/// device's `max_storage_buffer_binding_size`, then pad the page
/// list with 1-word dummy buffers so the returned vec is always
/// exactly `MAX_OCC_PAGES` long (one buffer per bind-group entry).
///
/// Align to the largest conventional slot. Mixed strides and shared detail
/// pages can still straddle a binding, so updates split at the actual boundary.
/// Returns `(pages, page_words, num_pages)`.
fn split_occupancy_pages(
    device: &wgpu::Device,
    words: &[u32],
    slot_align_words: u64,
    report: &mut impl FnMut(u64),
) -> (Vec<wgpu::Buffer>, u32, u32) {
    let total_words = words.len() as u64;
    let limit_words = binding_words(&device.limits());
    // Largest slot-aligned page that fits one binding (≥ 1 slot).
    let page_slots = (limit_words / slot_align_words).max(1);
    let mut page_words = page_slots.saturating_mul(slot_align_words);
    // A tiny scene (or the empty-scene 1-word pad) isn't slot-aligned;
    // cap the page at the data length so we don't allocate emptiness.
    page_words = page_words.min(total_words.max(1));
    let num_pages = total_words.div_ceil(page_words);
    assert!(
        num_pages as usize <= MAX_OCC_PAGES,
        "occupancy needs {num_pages} pages (>{MAX_OCC_PAGES}) at this device's \
         {limit_words}-word binding limit; shrink the streaming pool or raise MAX_OCC_PAGES",
    );

    let mut pages: Vec<wgpu::Buffer> = Vec::with_capacity(MAX_OCC_PAGES);
    let page_words_usize = page_words as usize;
    for p in 0..num_pages as usize {
        let start = p * page_words_usize;
        let end = ((p + 1) * page_words_usize).min(words.len());
        pages.push(storage_buffer(
            device,
            &format!("roxlap-gpu scene.occupancy.page{p}"),
            &words[start..end],
        ));
        report(((end - start) * 4) as u64);
    }
    // Dummy 1-word buffers for the unused bindings.
    while pages.len() < MAX_OCC_PAGES {
        pages.push(storage_buffer(
            device,
            "roxlap-gpu scene.occupancy.page_dummy",
            &[0u32],
        ));
    }
    (
        pages,
        u32::try_from(page_words).expect("page_words fits u32"),
        num_pages as u32,
    )
}

#[test]
fn cached_cut_uploads_only_affected_mask_rows_at_every_mip() {
    use roxlap_formats::vxl::Vxl;
    let chunk = crate::decompress_chunk(&Vxl::empty(128));
    let grid = GridUpload {
        vsid: 128,
        origin_chunk: [0; 3],
        chunks_dims: [1; 3],
        pool_dims: [1; 3],
        chunks: vec![([0; 3], chunk)],
    };
    let state = GridState::plan(&grid, GridAllocation::Full, false);
    let chunk = &grid.chunks[0].1;
    let spans = |rect| {
        let mut spans = Vec::new();
        let place = Place {
            masks: 123,
            offsets: 0,
            colors: 0..0,
        };
        assert!(state.lay_out(chunk, place, rect, |array, at, words| {
            if matches!(array, Array::Masks) {
                spans.push(at..at + words.len());
            }
        }));
        spans
    };
    let full = spans(None);
    for (rect, lo, hi) in [
        ([0, -1, 23, 3], 0, 3),
        ([47, 42, 56, 44], 42, 44),
        ([12, 125, 22, 128], 125, 127),
    ] {
        let cut = spans(Some(rect));
        assert_eq!(cut.len(), 2 * chunk.mips.len());
        for (i, range) in cut.iter().enumerate() {
            let level = i / 2;
            let row = full[i].len() / (128 >> level);
            let start = full[i].start + (lo >> level) * row;
            let end = full[i].start + ((hi >> level) + 1) * row;
            assert_eq!(range, &(start..end));
        }
    }
}
