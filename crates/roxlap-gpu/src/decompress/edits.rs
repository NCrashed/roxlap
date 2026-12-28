//! Keep the CPU data for a few recently cut chunks. Rebuild dirty columns
//! only, even when a carve moves the packed colours of every later column.
use super::{
    ChunkUpload, GPU_MAX_MIPS, MipUpload, Vxl, decompress_chunk, decompress_column, solid_z_extent,
};

// Grid and modular slot. The resident invalidates on every other install,
// partial write or eviction, including collisions in a rolling pool.
type Slot = (usize, usize);

#[derive(Default)]
pub(crate) struct EditCache(Vec<(Slot, EditedChunk)>);

impl EditCache {
    pub(crate) fn take(&mut self, slot: Slot) -> Option<EditedChunk> {
        let i = self.0.iter().position(|(key, _)| *key == slot)?;
        Some(self.0.remove(i).1)
    }

    pub(crate) fn remember(&mut self, slot: Slot, chunk: EditedChunk) {
        // A demolition can touch both sides of several chunk seams per tick.
        // Bound the whole CPU cache, including decoded mips. A per-source
        // cutoff would discard the densest (and most expensive) cuts first.
        const MAX_SLOTS: usize = 12;
        const MAX_BYTES: usize = 32 * 1024 * 1024;
        let bytes = chunk.heap_bytes();
        if chunk.source.vsid > 128 || bytes > MAX_BYTES {
            return;
        }
        let mut total = bytes + self.0.iter().map(|(_, c)| c.heap_bytes()).sum::<usize>();
        while self.0.len() >= MAX_SLOTS || total > MAX_BYTES {
            total -= self.0.remove(0).1.heap_bytes();
        }
        self.0.push((slot, chunk));
    }
}

pub(crate) struct EditedChunk {
    source: Vxl,
    pub(crate) upload: ChunkUpload,
}

impl EditedChunk {
    fn heap_bytes(&self) -> usize {
        use std::mem::{size_of, size_of_val};
        let source = &self.source;
        let words = self
            .upload
            .mips
            .iter()
            .map(|m| {
                m.occupancy.capacity()
                    + m.solid_occupancy.capacity()
                    + m.color_offsets.capacity()
                    + m.colors.capacity()
            })
            .sum::<usize>();
        size_of_val(&*source.data)
            + size_of_val(&*source.column_offset)
            + size_of_val(&*source.mip_base_offsets)
            + size_of_val(&*source.vbit)
            + self.upload.mips.capacity() * size_of::<MipUpload>()
            + words * size_of::<u32>()
    }

    pub(crate) fn new(v: &Vxl) -> Self {
        let mut source = v.packed_base();
        source.generate_mips(GPU_MAX_MIPS);
        let upload = decompress_chunk(&source);
        Self { source, upload }
    }

    pub(crate) fn patch(&mut self, v: &Vxl, rect: [i32; 4]) {
        self.source = v.packed_remip(&self.source, rect, GPU_MAX_MIPS);
        let mut base = 0;
        for (level, mip) in self.upload.mips.iter_mut().enumerate() {
            base = patch_mip(mip, &self.source, level as u32, rect, base);
        }
        self.upload.source_z = solid_z_extent(&self.upload.mips[0]);
    }
}

fn patch_mip(mip: &mut MipUpload, source: &Vxl, level: u32, rect: [i32; 4], base: u32) -> u32 {
    let side = mip.vsid as usize;
    let [x0, y0, x1, y1] = rect.map(|v| (v >> level).max(0) as usize);
    let words = mip.occ_words_per_col as usize;
    let old_base = mip.color_offsets[0];
    let mut colors = Vec::with_capacity(mip.colors.len());
    for col in 0..side * side {
        let start = (mip.color_offsets[col] - old_base) as usize;
        mip.color_offsets[col] = base + colors.len() as u32;
        if (x0..=x1).contains(&(col % side)) && (y0..=y1).contains(&(col / side)) {
            let at = col * words;
            let occ = &mut mip.occupancy[at..at + words];
            let solid = &mut mip.solid_occupancy[at..at + words];
            occ.fill(0);
            solid.fill(0);
            decompress_column(
                source.column_data_for_mip(level, col),
                mip.cz,
                occ,
                solid,
                &mut colors,
            );
        } else {
            let end = (mip.color_offsets[col + 1] - old_base) as usize;
            colors.extend_from_slice(&mip.colors[start..end]);
        }
    }
    mip.colors = colors;
    let end = base + mip.colors.len() as u32;
    mip.color_offsets[side * side] = end;
    end
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_formats::{color::VoxColor, edit::set_cube};

    #[test]
    fn only_columns_inside_both_axes_are_decoded() {
        let v = Vxl::empty(8);
        let mut mip = super::super::decompress_detail(&v);
        let mut source = v.clone();
        for (x, y) in [(0, 2), (5, 2), (5, 7)] {
            set_cube(&mut source, x, y, 80, Some(VoxColor(0x8012_3456)));
        }
        let end = patch_mip(&mut mip, &source, 0, [4, 1, 6, 3], 0);
        assert_eq!(end, 1);
        assert_eq!(mip.colors, [0x8012_3456]);
        assert_eq!(mip.color_offsets[5 + 2 * 8 + 1], 1);
    }

    #[test]
    fn keeps_a_dense_cut_across_edits_to_neighbouring_slots() {
        let v = Vxl::empty(128);
        let mut dense = EditedChunk::new(&v);
        dense.source.data = vec![0; 1_200_000].into_boxed_slice();
        let mut cache = EditCache::default();
        cache.remember((2, 0), dense);
        for slot in 1..=7 {
            cache.remember((2, slot), EditedChunk::new(&v));
        }
        assert!(cache.take((1, 0)).is_none());
        assert!(cache.take((2, 0)).is_some());
        assert!(cache.take((2, 0)).is_none());
    }

    #[test]
    fn evicts_the_least_recently_patched_slot() {
        let v = Vxl::empty(8);
        let mut cache = EditCache::default();
        for slot in 0..12 {
            cache.remember((0, slot), EditedChunk::new(&v));
        }
        let first = cache.take((0, 0)).unwrap();
        cache.remember((0, 0), first);
        cache.remember((0, 12), EditedChunk::new(&v));
        assert!(cache.take((0, 1)).is_none());
        for slot in [0, 2, 12] {
            assert!(cache.take((0, slot)).is_some());
        }
    }

    #[test]
    fn limits_total_storage_including_spare_colour_capacity() {
        let v = Vxl::empty(8);
        let mut cache = EditCache::default();
        let chunk = |words| {
            let mut edit = EditedChunk::new(&v);
            edit.upload.mips[0].colors = Vec::with_capacity(words);
            edit
        };
        // Each entry includes the packed source and masks as well as colours.
        for slot in 0..2 {
            cache.remember((0, slot), chunk(4 * 1024 * 1024));
        }
        assert!(cache.take((0, 0)).is_none());
        cache.remember((0, 2), chunk(8 * 1024 * 1024));
        assert!(cache.take((0, 2)).is_none());
        assert!(cache.take((0, 1)).is_some());
        let mut oversized = EditedChunk::new(&v);
        oversized.source.vsid = 129;
        cache.remember((0, 3), oversized);
        assert!(cache.take((0, 3)).is_none());
    }

    #[test]
    fn exact_memory_budget_fits_for_one_or_multiple_entries() {
        let v = Vxl::empty(8);
        let mut cache = EditCache::default();
        for count in [1, 2] {
            for slot in 0..count {
                let mut edit = EditedChunk::new(&v);
                let other = edit.heap_bytes() - edit.source.data.len();
                edit.source.data = vec![0; 32 * 1024 * 1024 / count - other].into_boxed_slice();
                cache.remember((1, slot), edit);
            }
            for slot in 0..count {
                assert!(cache.take((1, slot)).is_some());
            }
        }
    }

    #[test]
    fn reflow_matches_a_fresh_decode_after_cuts_additions_and_emptying() {
        let mut v = Vxl::empty(32);
        let mut edit = EditedChunk::new(&v);
        let mut cells = vec![
            (0, 0, 31),
            (31, 31, 64),
            (13, 9, 33),
            (13, 9, 34),
            (11, 6, 254),
            (17, 15, 2),
        ];
        for add in [true, false] {
            for &(x, y, z) in &cells {
                set_cube(&mut v, x, y, z, add.then_some(VoxColor(0x8012_3456)));
                edit.patch(&v, [x - 1, y - 1, x + 1, y + 1]);
                let reference = super::super::decompress_chunk(&v);
                let actual = &edit.upload;
                assert_eq!(
                    actual.voxel_at(x as u32, y as u32, z as u32),
                    add.then_some(0x8012_3456)
                );
                assert_eq!(actual.source_z, reference.source_z);
                assert_eq!(actual.mips.len(), reference.mips.len());
                for (a, b) in actual.mips.iter().zip(&reference.mips) {
                    assert_eq!(a.colors, b.colors);
                    assert_eq!(a.occupancy, b.occupancy);
                    assert_eq!(a.solid_occupancy, b.solid_occupancy);
                    assert_eq!(a.color_offsets, b.color_offsets);
                }
            }
            cells.reverse();
        }
        assert_eq!(edit.upload.source_z, None);
    }
}
