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
        // Bound memory independently of the size of the map. Skip unusually
        // dense scenes and large nonstandard chunks.
        if chunk.source.vsid > 128 || chunk.source.data.len() > 1024 * 1024 {
            return;
        }
        if self.0.len() == 4 {
            self.0.remove(0);
        }
        self.0.push((slot, chunk));
    }
}

pub(crate) struct EditedChunk {
    source: Vxl,
    pub(crate) upload: ChunkUpload,
}

impl EditedChunk {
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
        let first = &self.upload.mips[0];
        self.upload.source_z = solid_z_extent(first);
        self.upload.occupancy.clone_from(&first.occupancy);
        self.upload.colors.clone_from(&first.colors);
        self.upload.color_offsets.clone_from(&first.color_offsets);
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
    fn cache_drops_the_oldest_slot_and_skips_oversized_sources() {
        let mut cache = EditCache::default();
        let v = Vxl::empty(8);
        for slot in 1..=5 {
            cache.remember((2, slot), EditedChunk::new(&v));
        }
        assert!(cache.take((2, 1)).is_none());
        for slot in 2..=5 {
            assert!(cache.take((1, slot)).is_none());
            assert!(cache.take((2, slot)).is_some());
        }
        for (side, bytes, accepted) in [
            (128, 1024 * 1024, true),
            (129, 64, false),
            (8, 1024 * 1024 + 1, false),
        ] {
            let mut chunk = EditedChunk::new(&v);
            chunk.source.vsid = side;
            chunk.source.data = vec![0; bytes].into_boxed_slice();
            cache.remember((0, 0), chunk);
            assert_eq!(cache.take((0, 0)).is_some(), accepted);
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
                assert_eq!(actual.occupancy, reference.occupancy);
                assert_eq!(actual.colors, reference.colors);
                assert_eq!(actual.color_offsets, reference.color_offsets);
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
