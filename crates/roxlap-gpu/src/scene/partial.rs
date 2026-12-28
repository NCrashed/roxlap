//! Decoding only the columns an edit touched.

use roxlap_formats::vxl::Vxl;

use super::resident::{Array, NO_VOXELS, union};
use super::{GpuSceneResident, MipLayout};
use crate::RefreshOutcome;
use crate::decompress::edits::EditedChunk;
use crate::decompress::{CHUNK_Z, decompress_column, occ_words_per_column_for_mip};

/// Part of one row of columns, with offsets into the chunk's slot.
struct RowRun {
    masks: usize,
    /// The solid mask follows this far after the textured one.
    solid_after: usize,
    textured: Vec<u32>,
    solid: Vec<u32>,
    colors_at: usize,
    colors: Vec<u32>,
}

/// Decode the columns in `rect` at every mip. Returns `None` if one of
/// them has another number of colours than in `offsets`, which would move
/// the colours of all columns after it. Also returns their solid range.
fn decode_rows(
    vxl: &Vxl,
    layout: &MipLayout,
    offsets: &[u32],
    color_capacity: usize,
    rect: [i32; 4],
) -> Option<(Vec<RowRun>, [i32; 2])> {
    let mut runs = Vec::new();
    let mut solid_z = NO_VOXELS;
    for mip in 0..layout.mip_count {
        let side = (vxl.vsid >> mip).max(1) as usize;
        let words = occ_words_per_column_for_mip(mip) as usize;
        let [x0, y0, x1, y1] = rect.map(|n| (n >> mip).clamp(0, side as i32 - 1) as usize);
        let offsets = &offsets[layout.mip_coff_rel[mip as usize] as usize..];
        for y in y0..=y1 {
            let columns = y * side + x0..=y * side + x1;
            let first = *columns.start();
            let mut run = RowRun {
                masks: layout.mip_occ_rel[mip as usize] as usize + first * words,
                solid_after: side * side * words,
                textured: vec![0; columns.clone().count() * words],
                solid: vec![0; columns.clone().count() * words],
                colors_at: offsets[first] as usize,
                colors: Vec::new(),
            };
            let masks = run.textured.chunks_exact_mut(words);
            for ((column, textured), solid) in
                columns.zip(masks).zip(run.solid.chunks_exact_mut(words))
            {
                let slab = vxl.column_data_for_mip(mip, column);
                decompress_column(slab, CHUNK_Z >> mip, textured, solid, &mut run.colors);
                if run.colors_at + run.colors.len() != offsets[column + 1] as usize {
                    return None;
                }
                if mip == 0 {
                    solid_z = union(solid_z, column_extent(solid));
                }
            }
            if run.colors_at + run.colors.len() > color_capacity {
                return None;
            }
            runs.push(run);
        }
    }
    Some((runs, solid_z))
}

fn column_extent(solid: &[u32]) -> [i32; 2] {
    (0..)
        .step_by(32)
        .zip(solid)
        .fold(NO_VOXELS, |z, (start, &word)| {
            if word == 0 {
                return z;
            }
            let first = start + word.trailing_zeros() as i32;
            union(z, [first, start + 31 - word.leading_zeros() as i32])
        })
}

impl GpuSceneResident {
    /// Upload only the columns in `rect`, given as inclusive
    /// `[x0, y0, x1, y1]` within the chunk at mip 0. The caller widens it
    /// by a column on each side, as an edit can expose its neighbours.
    ///
    /// This works if the chunk is resident and none of the columns changed
    /// its number of colours, as after recolouring or baking light. It then
    /// writes a few KB instead of the whole chunk. Otherwise it writes
    /// nothing and returns `false`, and the caller needs
    /// [`Self::refresh_chunk`].
    pub fn refresh_chunk_partial(
        &mut self,
        queue: &wgpu::Queue,
        scene_idx: usize,
        chunk_idx: [i32; 3],
        vxl: &Vxl,
        rect: [i32; 4],
    ) -> bool {
        let Some(grid) = self.grids.get(scene_idx) else {
            return false;
        };
        let meta = &self.static_meta[scene_idx];
        let slot = super::modular_slot_idx(chunk_idx, meta.pool_dims);
        if vxl.vsid != meta.vsid
            || vxl.mip_count() < grid.layout.mip_count
            || grid.slots[slot][..3] != chunk_idx
        {
            return false;
        }
        // Streamed grids keep no offsets here.
        let Some(offsets) = grid.offsets.get(&slot) else {
            return false;
        };
        let place = grid.place(meta, grid.slots[slot][3] as usize);
        let decoded = decode_rows(vxl, &grid.layout, offsets, place.colors.len(), rect);
        let Some((runs, solid_z)) = decoded else {
            return false;
        };
        for run in &runs {
            let masks = place.masks + run.masks;
            self.write(queue, Array::Masks, masks, &run.textured);
            self.write(queue, Array::Masks, masks + run.solid_after, &run.solid);
            let colors = place.colors.start + run.colors_at;
            self.write(queue, Array::Colors, colors, &run.colors);
        }
        self.edits.take((scene_idx, slot));
        // Columns outside the rect are unknown here, so the range can only
        // grow. The next full refresh tightens it.
        let held = &mut self.grids[scene_idx].solid_z[slot];
        let widened = union(*held, solid_z);
        if *held != widened {
            *held = widened;
            self.sync_bounds(queue, scene_idx);
        }
        true
    }

    /// Update a non-streamed chunk from editable mip-zero data. The inclusive
    /// local XY rectangle must cover all changed columns, including neighbours
    /// with newly exposed faces. Use [`Self::refresh_chunk`] for replacements.
    /// On a cache hit only the changed columns are decoded. If the payload
    /// stays in place, clean mask rows are reused. Colours and their offsets
    /// are always replaced together, since even a single cut can shift both.
    pub fn refresh_chunk_edit(
        &mut self,
        queue: &wgpu::Queue,
        scene_idx: usize,
        chunk_idx: [i32; 3],
        vxl: &Vxl,
        rect: [i32; 4],
    ) -> RefreshOutcome {
        let Some(meta) = self.static_meta.get(scene_idx) else {
            return RefreshOutcome::SceneIdxOob;
        };
        if meta.detail_stride != 0 || meta.vsid != vxl.vsid {
            return RefreshOutcome::ChunkOutOfBbox;
        }
        let slot = super::modular_slot_idx(chunk_idx, meta.pool_dims);
        let key = (scene_idx, slot);
        let (edit, dirty) = match self.edits.take(key) {
            Some(mut cached) if self.grids[scene_idx].slots[slot][..3] == chunk_idx => {
                cached.patch(vxl, rect);
                (cached, Some(rect))
            }
            _ => (EditedChunk::new(vxl), None),
        };
        let outcome = self.install_chunk(queue, scene_idx, chunk_idx, &edit.upload, dirty);
        if outcome == RefreshOutcome::Ok {
            self.edits.remember(key, edit);
        }
        outcome
    }
}
