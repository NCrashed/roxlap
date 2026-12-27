//! All grids of a scene in one set of storage buffers.
//!
//! Each buffer holds every chunk of every grid, and [`GridStaticMeta`]
//! says where a grid starts. One bind group therefore serves any number of
//! grids. The shader moves the camera into each grid, walks that grid's
//! chunks and keeps the closest hit.
//!
//! Chunks live in a table of slots, addressed by the low bits of their
//! index. A slot names the chunk it holds, so the shader can tell when it
//! belongs to another one.

mod budget;
mod detail;
mod layout;
mod occupancy;
mod partial;
mod resident;
mod storage;

pub use budget::SceneBudget;
pub use layout::{
    COLORS_PER_CHUNK_WORDS, GridStaticMeta, MAX_GPU_MIPS, MAX_OCC_PAGES, MipLayout,
    SLOT_EMPTY_SENTINEL, colors_stride_for, modular_slot_idx,
};
pub use resident::GpuSceneResident;
pub use storage::GridAllocation;

use crate::grid::GridUpload;

/// Completed work in a scene upload. The host can report decompression
/// while building the input. Packing and device writes are reported by
/// [`GpuSceneResident::upload_with_progress`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneUploadProgress {
    /// Chunks decoded from voxel columns.
    Decompress {
        /// Decoded chunks.
        done: usize,
        /// Materialised chunks across all rendered grids.
        total: usize,
    },
    /// Packed grids, including any reserved empty grids.
    Pack {
        /// Grids packed into the shared layout.
        done: usize,
        /// Grids selected for upload.
        total: usize,
    },
    /// Device buffers initialised. Counts exclude dummy bindings.
    Upload {
        /// Bytes written so far.
        done: u64,
        /// Total resident bytes.
        total: u64,
    },
}

/// CPU-side aggregation of every grid in a scene. Built once at
/// startup; per-grid transforms are recomputed each frame and
/// passed to `render_scene` separately.
pub struct SceneUpload {
    /// One [`GridUpload`] per scene grid, in the order the shader
    /// iterates them; index = the `scene_idx` handed to
    /// [`GpuSceneResident::refresh_chunk`] / `evict_chunk` and the
    /// per-grid camera slot.
    pub grids: Vec<GridUpload>,
}

impl SceneUpload {
    /// Number of grids, saturated into `u32` (the type the shader's
    /// `grid_count` uniform uses).
    #[must_use]
    pub fn grid_count(&self) -> u32 {
        u32::try_from(self.grids.len()).unwrap_or(u32::MAX)
    }
}

/// Outcome of [`GpuSceneResident::refresh_chunk`]. Only `Ok` marks
/// the chunk as fully synchronised.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefreshOutcome {
    /// The chunk was installed/refreshed in full — every mip's
    /// occupancy, offsets, and colours are resident.
    Ok,
    /// The chunk's colours outgrew its slot's stride; the GPU sees the
    /// first `stride` of them. Rebuild the resident (a fresh upload sizes
    /// the stride for the chunk as it is now).
    ColorsTruncated,
    /// A compact pool needs more space or a larger address range.
    /// Nothing was written. Rebuild with the current set of chunks.
    ChunkOutOfBbox,
    /// `scene_idx` is past `grid_count`. Programming error.
    SceneIdxOob,
}

#[cfg(test)]
mod tests;
