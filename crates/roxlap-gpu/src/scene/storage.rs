//! Keep the power-of-two address space for cheap shader lookups and
//! empty-block skips. Only the large voxel payloads need physical slots.
use super::layout::COLORS_HEADROOM_DIV;
use super::{SLOT_EMPTY_SENTINEL, colors_stride_for, modular_slot_idx};
use crate::decompress::ChunkUpload;
use crate::grid::GridUpload;

/// Space to reserve for edits and future chunk installs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridAllocation {
    /// Back every logical slot, including unseen chunks. Suitable for
    /// rolling generator pools, fog-of-war twins and residency hints.
    Full,
    /// As in [Self::Full], with additional room for a changing surface.
    Reserved {
        /// Lower bound on packed colour words in every slot, including empty ones.
        min_words: u32,
    },
    /// Permanent mip 1+ data from `decompress_backdrop`. All participating
    /// grids have the same chunk side and share one cache (the maximum
    /// requested slot count and colour stride, capped by device limits).
    Streamed {
        /// Maximum live mip-zero chunks across the whole scene.
        slots: usize,
        /// Capacity of each page in packed colour words.
        color_words: usize,
    },
    /// Back the uploaded chunks plus up to this many spare payloads.
    /// Eviction recycles a payload. If a new chunk cannot fit,
    /// [`refresh_chunk`](super::GpuSceneResident::refresh_chunk) reports
    /// [`ChunkOutOfBbox`](super::RefreshOutcome::ChunkOutOfBbox) without
    /// overwriting any live chunk. Repack from the current grid in that case.
    Compact {
        /// Spare payloads, capped at the remaining logical slot count.
        spare: usize,
    },
}

impl GridAllocation {
    /// Whether every logical slot keeps its own permanent payload.
    #[must_use]
    pub fn is_full(self) -> bool {
        matches!(self, Self::Full | Self::Reserved { .. })
    }
}

/// Colour words to reserve for each payload of a grid with `logical` slots.
pub(super) fn capacities(
    grid: &GridUpload,
    logical: usize,
    allocation: GridAllocation,
) -> impl Iterator<Item = usize> {
    let uploaded = grid.chunks.len();
    let (chunks, minimum, spare) = match allocation {
        GridAllocation::Full => (0, 0, logical),
        GridAllocation::Reserved { min_words } => (0, min_words as usize, logical),
        GridAllocation::Streamed { .. } => (uploaded, 1024, 0),
        GridAllocation::Compact { spare } => {
            (uploaded, 4096, spare.min(logical.saturating_sub(uploaded)))
        }
    };
    let largest = grid.chunks.iter().map(|(_, c)| words(c)).max();
    let stride = colors_stride_for(largest.unwrap_or_default()).max(minimum);
    // Keep a quarter of headroom for carving. Even a bare surface can gain a
    // small patch of colour in place.
    let with_headroom = move |used: usize| (used + used / COLORS_HEADROOM_DIV).max(minimum);
    grid.chunks[..chunks]
        .iter()
        .map(move |(_, chunk)| with_headroom(words(chunk)))
        .chain(std::iter::repeat_n(stride, spare))
}

pub(super) fn words(chunk: &ChunkUpload) -> usize {
    chunk.mips.iter().map(|m| m.colors.len()).sum()
}

pub(super) struct Storage {
    // Prefix sum in GPU words, including an end sentinel.
    offsets: Vec<u32>,
    // Full pools keep a permanent identity mapping. Compact pools reuse
    // evicted payloads, which can have different colour capacities.
    free: Option<Vec<usize>>,
}

impl Storage {
    pub(super) fn plan(
        grid: &GridUpload,
        logical: usize,
        allocation: GridAllocation,
    ) -> (Self, Vec<[i32; 4]>) {
        let [x, y, z] = SLOT_EMPTY_SENTINEL;
        let mut slots = vec![[x, y, z, -1]; logical];
        let mut storage = Self {
            offsets: vec![0],
            free: None,
        };
        for capacity in capacities(grid, logical, allocation) {
            storage.push(capacity);
        }
        if allocation.is_full() {
            for (id, slot) in slots.iter_mut().enumerate() {
                slot[3] = id as i32;
            }
            return (storage, slots);
        }
        for (id, (at, _)) in grid.chunks.iter().enumerate() {
            let slot = &mut slots[modular_slot_idx(*at, grid.pool_dims)];
            assert_eq!(slot[3], -1, "compact grid has a modular collision");
            slot[3] = id as i32;
        }
        let spare = grid.chunks.len()..storage.bases().len();
        storage.free = Some(spare.rev().collect());
        (storage, slots)
    }

    fn push(&mut self, capacity: usize) {
        let end = self.total() + capacity;
        self.offsets
            .push(u32::try_from(end).expect("colour buffer fits GPU addressing"));
    }

    pub(super) fn bases(&self) -> &[u32] {
        &self.offsets[..self.offsets.len() - 1]
    }

    pub(super) fn total(&self) -> usize {
        *self.offsets.last().expect("initial offset") as usize
    }

    pub(super) fn colors(&self, id: usize) -> std::ops::Range<usize> {
        self.offsets[id] as usize..self.offsets[id + 1] as usize
    }

    pub(super) fn claim(&mut self, held: [i32; 4], at: [i32; 3], needed: usize) -> Option<usize> {
        let current = usize::try_from(held[3]).ok();
        let Some(free) = &self.free else {
            return current;
        };
        // A newly expanded static grid may wrap onto another live chunk.
        // Recompute its bounding box instead of replacing that chunk.
        if held[..3] != SLOT_EMPTY_SENTINEL && held[..3] != at {
            return None;
        }
        if current.is_some_and(|id| self.colors(id).len() >= needed) {
            return current;
        }
        let best = free
            .iter()
            .enumerate()
            .filter(|&(_, &id)| self.colors(id).len() >= needed)
            .min_by_key(|&(_, &id)| self.colors(id).len())
            .map(|(i, _)| i)?;
        let free = self.free.as_mut().expect("compact pool");
        let id = free.swap_remove(best);
        free.extend(current);
        Some(id)
    }

    pub(super) fn release(&mut self, id: i32) -> i32 {
        if let Some(free) = &mut self.free {
            free.push(usize::try_from(id).expect("resident payload"));
            -1
        } else {
            id
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_formats::vxl::Vxl;

    fn two_chunks() -> GridUpload {
        let vxl = Vxl::empty(16);
        let chunk = crate::decompress_chunk(&vxl);
        let mut dense = chunk.clone();
        for mip in &mut dense.mips {
            mip.colors.clear();
        }
        dense.mips[0].colors.resize(70_000, 0);
        dense.mips[1].colors.resize(30_000, 0);
        GridUpload {
            vsid: 16,
            origin_chunk: [-2, 0, 0],
            chunks_dims: [4, 1, 1],
            pool_dims: [4, 1, 1],
            chunks: vec![([-2, 0, 0], chunk), ([1, 0, 0], dense)],
        }
    }

    #[test]
    fn reserve_covers_empty_slots_without_shrinking_a_denser_payload() {
        let grid = two_chunks();
        for (min_words, stride) in [(160_000, 160_000), (72_000, 125_000)] {
            let allocation = GridAllocation::Reserved { min_words };
            let (mut store, slots) = Storage::plan(&grid, 4, allocation);
            assert_eq!(store.total(), 4 * stride);
            assert_eq!(store.release(0), 0);
            assert_eq!(store.claim(slots[3], [3, 0, 0], stride), Some(3));
        }
    }

    #[test]
    fn full_pool_keeps_modular_mapping_even_after_eviction() {
        let (mut store, slots) = Storage::plan(&two_chunks(), 4, GridAllocation::Full);
        assert_eq!(store.bases(), [0, 125_000, 250_000, 375_000]);
        assert_eq!(store.total(), 500_000);
        assert_eq!(slots.iter().map(|s| s[3]).collect::<Vec<_>>(), [0, 1, 2, 3]);
        assert_eq!(store.release(3), 3);
        assert_eq!(store.claim([1, 0, 0, 1], [5, 0, 0], 125_000), Some(1));
    }

    #[test]
    fn edits_move_to_a_fitting_spare_and_return_the_previous_range() {
        let (mut store, slots) =
            Storage::plan(&two_chunks(), 4, GridAllocation::Compact { spare: 1 });
        assert_eq!(store.bases(), [0, 4096, 129_096]);
        assert_eq!(store.total(), 254_096);
        assert_eq!(
            slots.iter().map(|s| s[3]).collect::<Vec<_>>(),
            [-1, 1, 0, -1]
        );
        let at = [-2, 0, 0];
        let held = [-2, 0, 0, 0];
        assert_eq!(store.claim(held, [2, 0, 0], 1), None);
        assert_eq!(store.claim(held, at, 125_001), None);
        assert_eq!(store.claim(held, at, 4096), Some(0));
        assert_eq!(store.claim(held, at, 125_000), Some(2));
        assert_eq!(store.claim(slots[0], [0; 3], 4097), None);
        assert_eq!(store.release(1), -1);
        assert_eq!(store.claim(slots[0], [0; 3], 4096), Some(0));
        assert_eq!(store.claim(slots[3], [-1, 0, 0], 125_000), Some(1));
        assert_eq!(store.claim(slots[0], [0; 3], 1), None);
    }

    #[test]
    fn compact_reservation_stops_at_the_logical_bound() {
        let (store, _) = Storage::plan(
            &two_chunks(),
            4,
            GridAllocation::Compact { spare: usize::MAX },
        );
        assert_eq!(store.bases(), [0, 4096, 129_096, 254_096]);
        assert_eq!(store.colors(3), 254_096..379_096);
    }
}
