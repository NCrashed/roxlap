//! How much buffer space grids need, and how much a device has.

use super::occupancy::{ChunkOccupancy, slot_count};
use super::storage::capacities;
use super::{GridAllocation, MAX_OCC_PAGES, MipLayout};
use crate::grid::GridUpload;

/// Words of each buffer that grids need. Sizes too big to count saturate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Totals {
    pub(super) masks: usize,
    pub(super) offsets: usize,
    pub(super) colors: usize,
    pub(super) color_bases: usize,
    pub(super) occupancy: usize,
    pub(super) slots: usize,
}

impl Totals {
    pub(super) fn of(grid: &GridUpload, allocation: GridAllocation) -> Self {
        let slots = slot_count(grid.pool_dims);
        let streamed = matches!(allocation, GridAllocation::Streamed { .. });
        let layout = MipLayout::resident(grid.vsid, streamed);
        let (mut payloads, mut colors) = (0usize, 0usize);
        for capacity in capacities(grid, slots, allocation) {
            payloads += 1;
            colors = colors.saturating_add(capacity);
        }
        Self {
            masks: payloads.saturating_mul(layout.occ_words_per_slot as usize),
            offsets: payloads.saturating_mul(layout.offsets_words_per_slot as usize),
            colors,
            color_bases: payloads,
            occupancy: ChunkOccupancy::words_for(grid.pool_dims),
            slots: slots.saturating_mul(4),
        }
    }

    fn plus(self, other: Self) -> Self {
        Self {
            masks: self.masks.saturating_add(other.masks),
            offsets: self.offsets.saturating_add(other.offsets),
            colors: self.colors.saturating_add(other.colors),
            color_bases: self.color_bases.saturating_add(other.color_bases),
            occupancy: self.occupancy.saturating_add(other.occupancy),
            slots: self.slots.saturating_add(other.slots),
        }
    }
}

/// Words that fit into one storage binding.
pub(super) fn binding_words(limits: &wgpu::Limits) -> u64 {
    limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
        / 4
}

/// Tells which grids fit into one scene on a device. This covers the buffer
/// limits and the shader's 32-bit addresses, not how much memory is free.
#[derive(Clone)]
pub struct SceneBudget {
    binding_words: u64,
    /// Masks of the largest chunk so far; mask pages hold whole chunks.
    chunk_masks: u64,
    used: Totals,
}

impl SceneBudget {
    /// The whole budget of a device with these limits.
    #[must_use]
    pub fn new(limits: &wgpu::Limits) -> Self {
        Self {
            binding_words: binding_words(limits),
            chunk_masks: 1,
            used: Totals::default(),
        }
    }

    /// Set space aside for `grid`. Returns `false`, and leaves the budget as
    /// it was, if the grid doesn't fit next to the ones already accepted.
    #[must_use]
    pub fn reserve(&mut self, grid: &GridUpload, allocation: GridAllocation) -> bool {
        let fits = |words: usize, limit: u64| words as u64 <= limit.min(u32::MAX.into());
        // Counting the rest takes a step per slot in some pools.
        let slots = slot_count(grid.pool_dims).saturating_mul(4);
        if !fits(slots, self.binding_words) {
            return false;
        }
        let chunk_masks = MipLayout::for_vsid(grid.vsid).occ_words_per_slot;
        let chunk_masks = self.chunk_masks.max(chunk_masks.into());
        let used = self.used.plus(Totals::of(grid, allocation));

        let page = self.binding_words / chunk_masks * chunk_masks;
        let masks = page.saturating_mul(MAX_OCC_PAGES as u64);
        let fits = fits(used.masks, masks)
            && [
                used.offsets,
                used.colors,
                used.color_bases,
                used.occupancy,
                used.slots,
            ]
            .into_iter()
            .all(|words| fits(words, self.binding_words));
        if fits {
            self.chunk_masks = chunk_masks;
            self.used = used;
        }
        fits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid(pool_dims: [u32; 3]) -> GridUpload {
        GridUpload {
            vsid: 128,
            origin_chunk: [0; 3],
            chunks_dims: pool_dims,
            pool_dims,
            chunks: Vec::new(),
        }
    }

    fn limits(binding: u64) -> wgpu::Limits {
        wgpu::Limits {
            max_storage_buffer_binding_size: binding,
            max_buffer_size: binding,
            ..wgpu::Limits::default()
        }
    }

    #[test]
    fn full_pools_are_limited_by_their_colours() {
        // 256 KiB of colours per slot. Small chunks need less for the masks.
        let small_chunks = |pool| GridUpload {
            vsid: 64,
            ..grid(pool)
        };
        let mut budget = SceneBudget::new(&limits(256 << 20));
        assert!(!budget.reserve(&small_chunks([32, 64, 1]), GridAllocation::Full));
        // Two halves of the buffer fit, so the rejected grid took nothing.
        let half = small_chunks([32, 16, 1]);
        assert!(budget.reserve(&half, GridAllocation::Full));
        assert!(budget.reserve(&half, GridAllocation::Full));
        assert!(!budget.reserve(&small_chunks([1; 3]), GridAllocation::Full));
    }

    #[test]
    fn buffers_beyond_32_bit_addresses_do_not_fit() {
        // Exactly 2^32 words of colours.
        let grid = grid([256, 256, 1]);
        assert_eq!(
            Totals::of(&grid, GridAllocation::Full).colors as u64,
            1 << 32
        );
        let mut budget = SceneBudget::new(&limits(u64::MAX));
        assert!(!budget.reserve(&grid, GridAllocation::Full));
    }

    #[test]
    fn chunks_too_far_apart_for_a_slot_table_do_not_fit() {
        let dims = [32769, 32769, 1];
        let far = grid(GridUpload::default_pool_dims(dims));
        assert_eq!(far.pool_dims, [65536, 65536, 1]);
        let mut budget = SceneBudget::new(&limits(u64::MAX));
        for pool in [far, grid([1 << 31; 3])] {
            for allocation in [GridAllocation::Compact { spare: 1 }, GridAllocation::Full] {
                assert!(!budget.reserve(&pool, allocation));
            }
        }
        assert!(budget.reserve(&grid([1; 3]), GridAllocation::Full));
    }

    #[test]
    fn masks_may_use_every_page() {
        let slot = u64::from(MipLayout::for_vsid(128).occ_words_per_slot) * 4;
        // Four pages of 16 chunks each. The colours would need 16 MiB.
        let limits = limits(slot * 16);
        let compact = GridAllocation::Compact { spare: 64 };
        assert!(SceneBudget::new(&limits).reserve(&grid([64, 1, 1]), compact));
        let compact = GridAllocation::Compact { spare: 65 };
        assert!(!SceneBudget::new(&limits).reserve(&grid([128, 1, 1]), compact));
    }
}
