//! How chunks are laid out in the scene buffers, as the shaders read them.

use glam::{IVec3, UVec3};

#[cfg(doc)]
use super::{GpuSceneResident, RefreshOutcome};
use crate::decompress::{gpu_mip_count, occ_words_per_column_for_mip};

/// max mip levels the per-slot layout reserves room for in
/// [`GridStaticMeta`]'s relative-offset tables. Matches
/// [`crate::decompress::GPU_MAX_MIPS`]; the shader's `array<u32, N>`
/// must use the same N.
pub const MAX_GPU_MIPS: usize = 6;

/// per-slot occupancy/color-offset strides + per-mip
/// within-slot relative offsets for a grid of side `vsid`. All
/// chunks of a grid share these (uniform mip count by
/// [`gpu_mip_count`]). Each physical payload has a colour base.
/// Its mips share one contiguous range with chunk-local offsets.
#[derive(Debug, Clone, Copy)]
pub struct MipLayout {
    /// Number of mip levels stored per slot = [`gpu_mip_count`]`(vsid)`,
    /// always `1..=`[`MAX_GPU_MIPS`].
    pub mip_count: u32,
    /// Occupancy u32 words per chunk slot, summed over all mips — each
    /// mip stores its textured **and** solid bitmap back-to-back, so
    /// this is `Σ 2·(vsid>>m)²·occ_words_per_column_for_mip(m)`.
    pub occ_words_per_slot: u32,
    /// `color_offsets` u32 words per chunk slot, summed over all mips
    /// (`Σ (vsid>>m)² + 1` — each mip keeps its own `cols + 1` prefix
    /// table).
    pub offsets_words_per_slot: u32,
    /// Within-slot u32 offset where mip `m`'s occupancy starts.
    pub mip_occ_rel: [u32; MAX_GPU_MIPS],
    /// Within-slot u32 offset where mip `m`'s color_offsets start.
    pub mip_coff_rel: [u32; MAX_GPU_MIPS],
}

impl MipLayout {
    /// Compute the per-slot layout for a grid whose chunks are
    /// `vsid × vsid × CHUNK_Z` voxels. Deterministic in `vsid`, so the
    /// upload, [`GpuSceneResident::refresh_chunk`], and the shader all
    /// derive identical strides independently.
    #[must_use]
    pub fn for_vsid(vsid: u32) -> Self {
        let mip_count = gpu_mip_count(vsid);
        let mut mip_occ_rel = [0u32; MAX_GPU_MIPS];
        let mut mip_coff_rel = [0u32; MAX_GPU_MIPS];
        let mut occ_acc = 0u32;
        let mut coff_acc = 0u32;
        for m in 0..mip_count {
            mip_occ_rel[m as usize] = occ_acc;
            mip_coff_rel[m as usize] = coff_acc;
            let vsid_m = vsid >> m;
            let cols = vsid_m * vsid_m;
            // Each mip stores TWO bitmaps back-to-back: the textured
            // occupancy then the solid occupancy (cliff-face fix). The
            // shader reads solid at `tex_base + cols*occ_words_per_col`.
            occ_acc += 2 * cols * occ_words_per_column_for_mip(m);
            coff_acc += cols + 1;
        }
        Self {
            mip_count,
            occ_words_per_slot: occ_acc,
            offsets_words_per_slot: coff_acc,
            mip_occ_rel,
            mip_coff_rel,
        }
    }

    /// The part of the ladder a chunk keeps in its own slot. For streamed
    /// grids that is mip 1 and up, since mip 0 comes from the shared cache.
    pub(super) fn resident(side: u32, streamed: bool) -> Self {
        let mut layout = Self::for_vsid(side);
        if streamed {
            layout.mip_count -= 1;
            for (relative, stride) in [
                (&mut layout.mip_occ_rel, &mut layout.occ_words_per_slot),
                (&mut layout.mip_coff_rel, &mut layout.offsets_words_per_slot),
            ] {
                let first = relative[1];
                *stride -= first;
                relative.rotate_left(1);
                for offset in relative.iter_mut().take(layout.mip_count as usize) {
                    *offset -= first;
                }
            }
        }
        layout
    }
}

/// Default full-pool colour stride, in u32 words (256 KiB). Each
/// chunk's colour data lives at `meta_idx * COLORS_PER_CHUNK_WORDS`
/// within its grid's colours range. Fixed-stride layout means
/// every slot — present or absent at upload time — has the same
/// capacity, so [`GpuSceneResident::refresh_chunk`] can always
/// write new colour data into the slot when a chunk arrives via
/// streaming or is re-baked.
///
/// 65536 u32s = 256 KiB. Scene-demo's densest ground-hills chunks
/// run ~36 k colour entries (~144 KiB) — multiple textured voxels
/// per column at slopes/cliffs; 256 KiB gives ~1.8× headroom.
/// Memory cost on the demo's 32×32×1 static grid: 1024 slots ×
/// 256 KiB = 256 MiB colours (~830 MiB resident scene total).
/// This is the floor; a grid with denser chunks gets a larger stride
/// (see [`colors_stride_for`]), and a chunk that outgrows its slot at
/// run time reports [`RefreshOutcome::ColorsTruncated`] so the caller
/// can rebuild the resident with room for it.
pub const COLORS_PER_CHUNK_WORDS: u32 = 65536;

/// Room left over the densest chunk when a grid's colour stride is
/// chosen, as a fraction of it. Runtime edits add colours (a carve
/// exposes new wall surface); without room the densest chunk overflows
/// its slot on its first edit.
pub(super) const COLORS_HEADROOM_DIV: usize = 4;

/// The per-slot colour stride for a grid whose densest chunk holds
/// `max_chunk_colors`: [`COLORS_PER_CHUNK_WORDS`] at least, and a
/// quarter more than the densest chunk.
#[must_use]
pub fn colors_stride_for(max_chunk_colors: usize) -> usize {
    (COLORS_PER_CHUNK_WORDS as usize).max(max_chunk_colors + max_chunk_colors / COLORS_HEADROOM_DIV)
}

/// Number of separate storage bindings the concatenated occupancy
/// buffer is split ("paged") across. A single storage binding may
/// not exceed the device's `max_storage_buffer_binding_size` — on
/// strict drivers that's a hard 128 MiB (lavapipe), which the
/// streaming demo's occupancy already reaches. Splitting into pages
/// keeps every binding under the limit while preserving a single
/// global word index in the shader. Writes crossing binding
/// boundaries are split where they are queued.
///
/// On GPUs with multi-GiB binding limits (NVK, native Vulkan) the
/// whole buffer fits in page 0, the other bindings get a 1-word
/// dummy, and the shader's page select is a single perfectly-
/// predicted uniform branch → zero hot-loop cost. 4 pages covers
/// 512 MiB of occupancy even on a 128 MiB-per-binding device.
pub const MAX_OCC_PAGES: usize = 4;

/// Per-grid static metadata: offsets into the concatenated storage
/// buffers + the grid's slot-pool dimensions. Uploaded once.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, Debug)]
pub struct GridStaticMeta {
    /// `occupancy` u32-word offset where this grid's data starts.
    pub occupancy_offset: u32,
    /// `all_color_offsets` (binding 2) u32-word offset where this
    /// grid's per-slot colour-offset tables start; slot `meta_id`'s
    /// window is `offsets_words_per_slot` words from
    /// `color_offsets_offset + meta_id * offsets_words_per_slot`.
    pub color_offsets_offset: u32,
    /// `all_colors` (binding 3) u32-word offset where this grid's
    /// packed voxel colours start. The base table addresses each payload.
    pub colors_offset: u32,
    /// `all_chunk_colors_base` (binding 4) u32-word offset of this
    /// grid's per-slot table mapping `meta_id` → the slot's colour
    /// base (in words, relative to `colors_offset`).
    pub chunk_colors_base_offset: u32,
    /// `all_chunk_occupancy` (binding 5) u32-word offset of this
    /// grid's chunk-occupancy bitmap: bit `slot_idx & 31` of word
    /// `slot_idx >> 5` is set iff the slot holds a non-empty chunk —
    /// the outer DDA's whole-chunk skip test.
    pub chunk_occupancy_offset: u32,
    /// u32-word offset where this grid's
    /// `slot_chunk_idx` array starts (xyz identity and physical payload index).
    pub slot_chunk_idx_offset: u32,
    /// Chunk XY extent in voxels (typically 128); the chunk's Z extent
    /// is the fixed `CHUNK_Z = 256`.
    pub vsid: u32,
    /// Slot count in the modular pool
    /// (`pool_dims.x · pool_dims.y · pool_dims.z`).
    pub total_slots: u32,
    /// Slot-pool dimensions (each a power of 2). Chunk
    /// `(chx, chy, chz)` lives in slot
    /// `(chx & (pool_dims.x - 1), chy & …, chz & …)`.
    pub pool_dims: [u32; 3],
    /// Word offset of the shared detail colour cache.
    pub detail_colors: u32,
    /// per-slot occupancy stride (sum over all mips).
    /// `meta_id`'s occupancy slab starts at
    /// `occupancy_offset + meta_id * occ_words_per_slot`.
    pub occ_words_per_slot: u32,
    /// per-slot color_offsets stride (sum over all mips).
    pub offsets_words_per_slot: u32,
    /// number of mip levels stored per slot.
    pub mip_count: u32,
    /// Colour words per detail page. Zero for ordinary grids.
    pub detail_stride: u32,
    /// Within-slot occupancy offsets. For streamed grids entry zero
    /// holds the absolute start of the shared detail masks instead.
    pub mip_occ_rel: [u32; MAX_GPU_MIPS],
    /// Within-slot column table offsets. Streamed entry zero is
    /// the absolute start of the shared detail column tables.
    pub mip_coff_rel: [u32; MAX_GPU_MIPS],
    /// occupied chunk-AABB (inclusive) in chunk-index space.
    /// The outer DDA stops once `p_chunk` passes this box along the
    /// ray's travel direction (no resident chunk can lie ahead). An
    /// empty grid uses the inverted sentinel (`aabb_min = i32::MAX`,
    /// `aabb_max = i32::MIN`) so every ray early-outs immediately.
    /// Maintained live: [`GpuSceneResident::refresh_chunk`] /
    /// [`GpuSceneResident::evict_chunk`] recompute + re-upload it.
    pub aabb_min: [i32; 3],
    /// std430 `vec3<i32>` padding; always 0.
    pub(super) _pad2: i32,
    /// Inclusive upper corner of the occupied chunk-AABB (chunk-index
    /// space); `i32::MIN` sentinel when the grid holds no chunks. See
    /// [`Self::aabb_min`].
    pub aabb_max: [i32; 3],
    /// std430 `vec3<i32>` padding; always 0.
    pub(super) _pad3: i32,
    /// `all_chunk_occupancy` u32-word offsets of this
    /// grid's chunk-occupancy pyramid levels 1..=4 (entry `l - 1` =
    /// level `l`; entries past [`Self::chunk_occ_levels`] are 0).
    /// Level `l` has `max(pool_dims >> l, 1)` cells per axis; a set
    /// bit means "some resident non-empty chunk maps into this
    /// slot-block" — the outer DDA's read-free empty-block skip.
    pub chunk_occ_mip_off: [u32; 4],
    /// pyramid levels stored above L0 (0 = no pyramid,
    /// the single-chunk-pool degenerate case).
    pub chunk_occ_levels: u32,
    /// grid-local SOLID voxel z-extent (inclusive) over all
    /// resident chunks: the marchers clamp their entry fast-forward
    /// box and ray caps to it, so a grid whose content occupies a
    /// slice of its chunk stack (a ship spanning a chz boundary sits
    /// in a 512-voxel-tall chunk AABB but is ~70 voxels of hull) is
    /// entered AT the content and abandoned right past it. Inverted
    /// sentinel (`lo = i32::MAX`, `hi = i32::MIN`) when the grid holds
    /// no solid voxels. Maintained live alongside the chunk AABB
    /// ([`GpuSceneResident::refresh_chunk`] / `evict_chunk`).
    pub vox_z_lo: i32,
    /// See [`Self::vox_z_lo`]; inclusive.
    pub vox_z_hi: i32,
    /// std430 padding; always 0.
    pub(super) _pad4: u32,
}

/// Sentinel chunk_idx written into empty slot_chunk_idx entries.
/// Real chunk indices never use `i32::MIN`, so the shader can
/// distinguish empty slots from collisions via a single equality
/// check.
pub const SLOT_EMPTY_SENTINEL: [i32; 3] = [i32::MIN, i32::MIN, i32::MIN];

/// Modular slot index for `chunk_idx` given the grid's
/// power-of-2 `pool_dims`. Negative `chunk_idx` components map via
/// two's-complement bitwise AND, matching the shader's
/// `chunk_idx & (pool_dims - 1)`.
#[must_use]
pub fn modular_slot_idx(chunk_idx: [i32; 3], pool_dims: [u32; 3]) -> usize {
    let pool = UVec3::from(pool_dims);
    let slot = IVec3::from(chunk_idx).as_uvec3() & (pool - 1);
    (slot.x + pool.x * (slot.y + pool.y * slot.z)) as usize
}

/// Inverse of [`modular_slot_idx`] within the table.
pub(super) fn slot_at(slot: usize, pool_dims: [u32; 3]) -> [u32; 3] {
    let [x, y, _] = pool_dims;
    let slot = slot as u32;
    [slot % x, slot / x % y, slot / (x * y)]
}
