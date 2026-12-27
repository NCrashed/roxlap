//! Each visible coordinate has a permanent backdrop and optionally a mip-zero
//! page. Pack both addresses into the existing identity word so all three
//! marchers observe the same transition without another shader binding.
use super::resident::Array;
use super::{
    GpuSceneResident, GridAllocation, GridStaticMeta, GridUpload, MAX_OCC_PAGES, MipLayout,
    modular_slot_idx,
};
use crate::decompress::MipUpload;

const SHIFT: usize = 20;
const MAX_PAGES: usize = (1 << (31 - SHIFT)) - 1;

pub(super) fn coarse_id(word: i32) -> i32 {
    if word < 0 {
        word
    } else {
        word & ((1 << SHIFT) - 1)
    }
}

#[derive(Default)]
pub(super) struct DetailPlan {
    count: usize,
    slots: usize,
    colors: usize,
    side: u32,
}

impl DetailPlan {
    pub(super) fn register(&mut self, policy: GridAllocation, grid: &GridUpload) -> bool {
        let GridAllocation::Streamed { slots, color_words } = policy else {
            return false;
        };
        assert!(grid.vsid >= 2 && (self.side == 0 || self.side == grid.vsid));
        assert!(grid.chunks.len() <= 1 << SHIFT);
        self.side = grid.vsid;
        self.count += grid.chunks.len();
        self.slots = self.slots.max(slots).min(MAX_PAGES);
        self.colors = self.colors.max(color_words).max(1);
        true
    }

    fn capacity(&self, limit: usize, align: usize, used: [usize; 3]) -> usize {
        let cols = self.side as usize * self.side as usize;
        let page = (limit / align) * align;
        self.slots
            .min(self.count)
            .min((MAX_OCC_PAGES * page).saturating_sub(used[0]) / (cols * 16))
            .min(limit.saturating_sub(used[1]) / (cols + 1))
            .min(limit.saturating_sub(used[2]) / self.colors)
    }

    // Mip zero uses absolute offsets into the shared tails. The other
    // five levels retain their original per-grid addressing.
    // `used` counts the words of the masks, offsets and colours so far.
    pub(super) fn reserve(
        &self,
        device: &wgpu::Device,
        meta: &mut [GridStaticMeta],
        used: [&mut usize; 3],
    ) -> usize {
        if self.side == 0 {
            return 0;
        }
        let limits = device.limits();
        let limit = (limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            / 4) as usize;
        let align = meta
            .iter()
            .map(|m| MipLayout::for_vsid(m.vsid).occ_words_per_slot as usize)
            .max()
            .unwrap_or(1);
        let [masks, offsets, colors] = used;
        let capacity = self.capacity(limit, align, [*masks, *offsets, *colors]);
        for m in meta.iter_mut().filter(|m| m.detail_stride != 0) {
            m.mip_count += 1;
            m.mip_occ_rel.rotate_right(1);
            m.mip_coff_rel.rotate_right(1);
            m.mip_occ_rel[0] = *masks as u32;
            m.mip_coff_rel[0] = *offsets as u32;
            m.detail_colors = *colors as u32;
            m.detail_stride = self.colors as u32;
        }
        let cols = (self.side * self.side) as usize;
        *masks += capacity * cols * 16;
        *offsets += capacity * (cols + 1);
        *colors += capacity * self.colors;
        capacity
    }
}

impl GpuSceneResident {
    /// Maximum number of simultaneous mip-zero pages across all streamed grids.
    #[must_use]
    pub fn detail_capacity(&self) -> usize {
        self.detail_owners.len()
    }

    /// Clear the previous mapping before a page can change hands.
    pub fn release_detail(&mut self, queue: &wgpu::Queue, page: usize) {
        let Some((g, i)) = self.detail_owners.get_mut(page).and_then(Option::take) else {
            return;
        };
        let [x, y, z, word] = self.grids[g].slots[i];
        if word >> SHIFT == (page + 1) as i32 {
            self.set_slot(queue, g, i, [x, y, z], coarse_id(word));
        }
    }

    /// Publish an independently decoded mip zero after its contents are queued.
    /// A rejected page leaves both the previous owner and the backdrop intact.
    #[must_use]
    pub fn install_detail(
        &mut self,
        queue: &wgpu::Queue,
        page: usize,
        g: usize,
        at: [i32; 3],
        mip: &MipUpload,
    ) -> bool {
        let Some(grid) = self.grids.get(g) else {
            return false;
        };
        let meta = self.static_meta[g];
        let idx = modular_slot_idx(at, meta.pool_dims);
        let held = grid.slots[idx];
        if page >= self.detail_capacity() || held[..3] != at || held[3] < 0 || !meta.accepts(mip) {
            return false;
        }
        self.release_detail(queue, page);
        let cols = (meta.vsid * meta.vsid) as usize;
        let masks = meta.mip_occ_rel[0] as usize + page * cols * 16;
        let offsets = meta.mip_coff_rel[0] as usize + page * (cols + 1);
        let colors = meta.detail_colors as usize + page * meta.detail_stride as usize;
        self.write(queue, Array::Masks, masks, &mip.occupancy);
        self.write(queue, Array::Masks, masks + cols * 8, &mip.solid_occupancy);
        self.write(queue, Array::Offsets, offsets, &mip.color_offsets);
        self.write(queue, Array::Colors, colors, &mip.colors);
        let word = coarse_id(held[3]) | (((page + 1) << SHIFT) as i32);
        self.set_slot(queue, g, idx, at, word);
        self.detail_owners[page] = Some((g, idx));
        true
    }
}

impl GridStaticMeta {
    fn accepts(&self, mip: &MipUpload) -> bool {
        let cols = (self.vsid * self.vsid) as usize;
        self.detail_stride > 0
            && self.vsid == mip.vsid
            && mip.occupancy.len() == cols * 8
            && mip.solid_occupancy.len() == cols * 8
            && mip.color_offsets.len() == cols + 1
            && mip.colors.len() <= self.detail_stride as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn device_caps_leave_room_for_the_permanent_buffers() {
        let plan = DetailPlan {
            count: 70,
            slots: 48,
            side: 128,
            colors: 1 << 18,
        };
        let mib = 1 << 18;
        assert_eq!(plan.capacity(128 * mib, mib, [0, 0, 110 * mib]), 18);
        assert_eq!(plan.capacity(128 * mib, mib, [510 * mib, 0, 0]), 2);
        assert_eq!(plan.capacity(128 * mib, mib, [0, 128 * mib, 0]), 0);
        // A column table needs the end sentinel after its last entry.
        let almost_two = 128 * mib - 2 * (128 * 128 + 1) + 1;
        assert_eq!(plan.capacity(128 * mib, mib, [0, almost_two, 0]), 1);
        assert_eq!(plan.capacity(128 * mib, mib, [0, 0, 0]), 48);
    }
}
