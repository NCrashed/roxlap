//! Building and editing one sprite's voxel volume.

use glam::{UVec3, Vec3};
use roxlap_formats::Rgb;
use roxlap_formats::kv6::Kv6;
use roxlap_formats::material::material_for_color;
use roxlap_formats::voxel_clip::{DecodedClip, VoxelFrame};

#[cfg(doc)]
use super::{SpriteInstanceTransform, SpriteModelRegistry};

/// CPU-built voxel volume for one KV6 model.
#[derive(Debug, Clone)]
pub struct SpriteModel {
    /// Voxel extent `(mx, my, mz)`.
    pub dims: [u32; 3],
    /// `ceil(mz / 32)` — u32 words of occupancy per (x, y) column.
    pub occ_words_per_col: u32,
    /// KV6 pivot in model-local voxel space.
    pub pivot: [f32; 3],
    /// Per-column occupancy bitmask, `mx * my * occ_words_per_col`.
    pub occupancy: Vec<u32>,
    /// Voxel colours, ascending z within each column.
    pub colors: Vec<u32>,
    /// Per-voxel surface-normal index (`Kv6::Voxel::dir`, 0..256),
    /// parallel to [`colors`](Self::colors). The GPU sprite shader uses
    /// it to index the per-instance `kv6colmul` lighting table, matching
    /// the CPU rasteriser's normal-based shading.
    pub dirs: Vec<u32>,
    /// Prefix sums: `color_offsets[col]` is the first colour index of
    /// column `col`; length `mx * my + 1`.
    pub color_offsets: Vec<u32>,
    /// Per-voxel material id (TV.3), parallel to [`colors`](Self::colors).
    /// **Empty** means the model has no per-voxel materials — every voxel
    /// uses the instance's uniform material (the TV.1/TV.2 path). A non-empty
    /// array gives mixed-material models (opaque frame + glass). Built by
    /// [`build_sprite_model_with_materials`].
    pub materials: Vec<u8>,
    /// World-space size of one voxel of this model (GPU.10.4 LOD): 1.0
    /// at mip-0, doubling each [`SpriteModel::downsample`]. The shader
    /// divides the local ray by this so a coarse voxel spans the right
    /// world extent and the march `t` stays in world units.
    pub voxel_world_size: f32,
}

/// Build the DDA volume from a KV6. Columns are packed in
/// `x + y*mx` order; each column's voxels are sorted ascending by z
/// so the shader's popcount-rank colour lookup is correct.
///
/// # Panics
/// If the KV6's `ylen` counters disagree with `voxels.len()` (a
/// malformed model).
#[must_use]
pub fn build_sprite_model(kv6: &Kv6) -> SpriteModel {
    build_sprite_model_with_materials(kv6, &[])
}

/// [`build_sprite_model`], with a **material id** per voxel picked by
/// colour from `material_map` (see [`material_for_color`]). An empty map
/// gives a model without per-voxel materials.
///
/// # Panics
/// As [`build_sprite_model`].
#[must_use]
pub fn build_sprite_model_with_materials(kv6: &Kv6, material_map: &[(Rgb, u8)]) -> SpriteModel {
    let mut model = SpriteModel::blank([kv6.xsiz, kv6.ysiz, kv6.zsiz]);
    model.pivot = [kv6.xpiv, kv6.ypiv, kv6.zpiv];

    // KV6 stores columns x-outer, y-inner, and the model the other way.
    let mut columns = vec![&[][..]; model.color_offsets.len() - 1];
    let mut stored = kv6.voxels.as_slice();
    for (x, lengths) in kv6.ylen.iter().enumerate().take(kv6.xsiz as usize) {
        for (y, &len) in lengths.iter().enumerate().take(kv6.ysiz as usize) {
            (columns[x + y * kv6.xsiz as usize], stored) = stored
                .split_at_checked(len as usize)
                .expect("KV6 ylen / voxels.len mismatch");
        }
    }
    model.colors.reserve_exact(kv6.voxels.len());
    model.dirs.reserve_exact(kv6.voxels.len());
    let mut unsorted = Vec::new();
    for (col, mut column) in (0..).zip(columns) {
        if !column.is_sorted_by_key(|v| v.z) {
            unsorted.clear();
            unsorted.extend_from_slice(column);
            unsorted.sort_by_key(|v| v.z);
            column = &unsorted;
        }
        for (i, v) in column.iter().enumerate() {
            // Each solid cell has one colour. The last voxel of a cell wins,
            // as on the CPU, and those above the model are left out.
            let replaced = column.get(i + 1).is_some_and(|next| next.z == v.z);
            if !replaced && u32::from(v.z) < kv6.zsiz {
                model.push(col, v.z.into(), v.col, v.dir.into());
            }
        }
    }
    model.finish_columns();
    model.materials = classify(&model.colors, material_map);
    model
}

/// A material per colour, or nothing for an empty map.
fn classify(colors: &[u32], material_map: &[(Rgb, u8)]) -> Vec<u8> {
    if material_map.is_empty() {
        return Vec::new();
    }
    let material = |&c: &u32| material_for_color(material_map, c);
    colors.iter().map(material).collect()
}

/// Build a [`SpriteModel`] directly from a decoded voxel-clip frame
/// (VCL.2). The [`VoxelFrame`] dense-column layout is byte-for-byte the
/// [`SpriteModel`] layout that [`build_sprite_model`] produces, so this is
/// a field move — no per-column bucket-sort. `dirs` is the frame's
/// surface-normal LUT indices (from [`DecodedClip::dirs`]), parallel to
/// `frame.colors`.
///
/// # Panics
/// In debug, if `dirs.len() != frame.colors.len()` or the field shapes
/// don't match `dims` (the same invariants [`build_sprite_model`] upholds).
#[must_use]
pub fn sprite_model_from_voxel_frame(
    frame: &VoxelFrame,
    dirs: &[u32],
    dims: [u32; 3],
    pivot: [f32; 3],
    voxel_world_size: f32,
) -> SpriteModel {
    sprite_model_from_voxel_frame_with_materials(frame, dirs, dims, pivot, voxel_world_size, &[])
}

/// Like [`sprite_model_from_voxel_frame`] but classifies each voxel into a
/// per-voxel **material id** by colour (TV.3 mixed models) via `material_map`
/// (`(rgb, material_id)` pairs). An empty map produces a model with no
/// per-voxel materials (identical to [`sprite_model_from_voxel_frame`]).
///
/// # Panics
/// As [`sprite_model_from_voxel_frame`].
#[must_use]
pub fn sprite_model_from_voxel_frame_with_materials(
    frame: &VoxelFrame,
    dirs: &[u32],
    dims: [u32; 3],
    pivot: [f32; 3],
    voxel_world_size: f32,
    material_map: &[(Rgb, u8)],
) -> SpriteModel {
    let occ_words_per_col = words_per_column(dims[2]);
    let cols = (dims[0] * dims[1]) as usize;
    debug_assert_eq!(frame.occupancy.len(), cols * occ_words_per_col as usize);
    debug_assert_eq!(frame.color_offsets.len(), cols + 1);
    debug_assert_eq!(dirs.len(), frame.colors.len());
    SpriteModel {
        dims,
        occ_words_per_col,
        pivot,
        occupancy: frame.occupancy.clone(),
        colors: frame.colors.clone(),
        dirs: dirs.to_vec(),
        color_offsets: frame.color_offsets.clone(),
        materials: classify(&frame.colors, material_map),
        voxel_world_size,
    }
}

/// Build the [`SpriteModel`] for frame `frame` of a decoded clip — the
/// per-frame model uploaded into a flipbook chain (VCL.2).
///
/// # Panics
/// If `frame` is out of range, or the frame fails the layout invariants.
#[must_use]
pub fn sprite_model_from_clip_frame(clip: &DecodedClip, frame: usize) -> SpriteModel {
    sprite_model_from_clip_frame_with_materials(clip, frame, &[])
}

/// Like [`sprite_model_from_clip_frame`] but classifies the frame's voxels
/// into per-voxel material ids by colour (TV.3 mixed models) via
/// `material_map`. An empty map is identical to [`sprite_model_from_clip_frame`].
///
/// # Panics
/// If `frame` is out of range, or the frame fails the layout invariants.
#[must_use]
pub fn sprite_model_from_clip_frame_with_materials(
    clip: &DecodedClip,
    frame: usize,
    material_map: &[(Rgb, u8)],
) -> SpriteModel {
    sprite_model_from_voxel_frame_with_materials(
        &clip.frames[frame],
        &clip.dirs[frame],
        clip.dims,
        clip.pivot,
        clip.voxel_world_size,
        material_map,
    )
}

impl SpriteModel {
    /// An empty (zero-voxel, zero-extent) placeholder model. Used by
    /// [`SpriteModelRegistry::remove`] to free a removed chain's voxel
    /// data while keeping its entry slot, so ids stay stable. Carries no
    /// occupancy/colours; `color_offsets` is the single-element prefix
    /// `[0]` (`cols + 1` with `cols == 0`), keeping the structural
    /// invariant intact for any code that inspects it.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            dims: [0, 0, 0],
            occ_words_per_col: 1,
            pivot: [0.0, 0.0, 0.0],
            occupancy: Vec::new(),
            colors: Vec::new(),
            dirs: Vec::new(),
            color_offsets: vec![0],
            materials: Vec::new(),
            voxel_world_size: 1.0,
        }
    }

    /// Recolour every voxel via `f(old_rgba) -> new_rgba`. Structure
    /// (occupancy / offsets) is untouched, so this is a cheap in-place
    /// edit — handy on a [`SpriteModelRegistry::fork`] to make a tinted
    /// variant. For structural edits, mutate the public occupancy /
    /// colours / dims directly (via `model_mut`) then rebuild the LOD.
    pub fn recolor(&mut self, f: impl Fn(u32) -> u32) {
        for c in &mut self.colors {
            *c = f(*c);
        }
    }

    /// structural edit of a single voxel within the model's
    /// existing bounds. `Some(rgba)` sets/replaces the voxel at
    /// `(x, y, z)`; `None` clears it. Maintains the ascending-z colour
    /// invariant by inserting/removing at the voxel's popcount rank and
    /// shifting the affected columns' `color_offsets`. Returns `true`
    /// if the model changed. Out-of-bounds coordinates are ignored
    /// (returns `false`) — growing `dims` is a separate concern.
    ///
    /// After editing, call [`SpriteModelRegistry::rebuild_lod`] to
    /// refresh coarser mips, then re-upload via `set_sprite_instances`.
    pub fn set_voxel(&mut self, x: u32, y: u32, z: u32, color: Option<u32>) -> bool {
        if x >= self.dims[0] || y >= self.dims[1] || z >= self.dims[2] {
            return false;
        }
        let col = (x + y * self.dims[0]) as usize;
        let base = col * self.occ_words_per_col as usize;
        let word = base + (z / 32) as usize;
        let bit = 1u32 << (z % 32);
        // Colours are ordered by z, so count the voxels before this one.
        let below: u32 = self.occupancy[base..word]
            .iter()
            .map(|w| w.count_ones())
            .sum::<u32>()
            + (self.occupancy[word] & (bit - 1)).count_ones();
        let idx = (self.color_offsets[col] + below) as usize;
        let was_set = self.occupancy[word] & bit != 0;

        match (color, was_set) {
            (Some(rgba), true) => self.colors[idx] = rgba,
            (Some(rgba), false) => {
                self.occupancy[word] |= bit;
                self.colors.insert(idx, rgba);
                self.dirs.insert(idx, 0);
                if !self.materials.is_empty() {
                    self.materials.insert(idx, 0); // opaque
                }
                for offset in &mut self.color_offsets[col + 1..] {
                    *offset += 1;
                }
            }
            (None, true) => {
                self.occupancy[word] &= !bit;
                self.colors.remove(idx);
                self.dirs.remove(idx);
                if !self.materials.is_empty() {
                    self.materials.remove(idx);
                }
                for offset in &mut self.color_offsets[col + 1..] {
                    *offset -= 1;
                }
            }
            (None, false) => return false,
        }
        true
    }

    /// Radius of a bounding sphere centred at the instance position
    /// (the pivot maps there): the farthest bbox corner from the
    /// pivot, in **model units** (a unit basis). The cull multiplies
    /// it by each instance's longest basis column
    /// ([`SpriteInstanceTransform::max_scale`], PS.1), so scaled
    /// instances stay conservatively bounded.
    #[must_use]
    pub fn bound_radius(&self) -> f32 {
        let pivot = Vec3::from(self.pivot);
        let far = UVec3::from(self.dims).as_vec3() - pivot;
        pivot.abs().max(far.abs()).length()
    }

    /// The next LOD level, at half the resolution. A coarse voxel is solid
    /// if any of its 2×2×2 fine voxels is, with their average colour. The
    /// world box stays the same, aligned at the origin corner: the pivot
    /// halves and `voxel_world_size` doubles.
    #[must_use]
    pub fn downsample(&self) -> SpriteModel {
        /// The fine voxels merged into one coarse voxel so far.
        #[derive(Clone, Copy, Default)]
        struct Merged {
            count: u32,
            argb: [u32; 4],
            /// Normals and materials have no useful average. Keep those of
            /// the first fine voxel in `(z, y, x)` order.
            first_z: u32,
            dir: u32,
            material: u8,
        }

        let dims = self.dims.map(|n| n.div_ceil(2).max(1));
        let [nx, ny, nz] = dims.map(|n| n as usize);
        let mut merged = vec![Merged::default(); nx * ny * nz];
        for (index, [x, y, z]) in self.voxels() {
            let col = (x / 2) as usize + (y / 2) as usize * nx;
            let m = &mut merged[col * nz + (z / 2) as usize];
            // Columns arrive in `(y, x)` order, so only z can come late.
            if m.count == 0 || z < m.first_z {
                m.first_z = z;
                m.dir = self.dirs[index];
                m.material = self.materials.get(index).copied().unwrap_or(0);
            }
            for (sum, byte) in m.argb.iter_mut().zip(self.colors[index].to_be_bytes()) {
                *sum += u32::from(byte);
            }
            m.count += 1;
        }

        let mut coarse = SpriteModel::blank(dims);
        coarse.pivot = (Vec3::from(self.pivot) * 0.5).to_array();
        coarse.voxel_world_size = self.voxel_world_size * 2.0;
        for (i, m) in merged.iter().enumerate().filter(|(_, m)| m.count > 0) {
            let color = u32::from_be_bytes(m.argb.map(|sum| (sum / m.count) as u8));
            coarse.push((i / nz) as u32, (i % nz) as u32, color, m.dir);
            if !self.materials.is_empty() {
                coarse.materials.push(m.material);
            }
        }
        coarse.finish_columns();
        coarse
    }

    /// Index into [`Self::colors`] and position of the solid voxels.
    fn voxels(&self) -> impl Iterator<Item = (usize, [u32; 3])> + '_ {
        let [width, _, height] = self.dims;
        let columns = self.occupancy.chunks_exact(self.occ_words_per_col as usize);
        columns.zip(0..).flat_map(move |(words, col)| {
            let set = words.iter().zip(0..).filter(|(bits, _)| **bits != 0);
            let heights = set.flat_map(|(&bits, word)| {
                (0..32)
                    .filter(move |bit| bits >> bit & 1 == 1)
                    .map(move |bit| word * 32 + bit)
            });
            // Count from the column's own start, so that a stray bit can't
            // shift the colours of the columns after it.
            let first = self.color_offsets[col as usize] as usize;
            (first..)
                .zip(heights.take_while(move |&z| z < height))
                .map(move |(index, z)| (index, [col % width, col / width, z]))
        })
    }

    /// A volume of the given size without voxels, for [`Self::push`].
    fn blank(dims: [u32; 3]) -> Self {
        let cols = dims[0] as usize * dims[1] as usize;
        let occ_words_per_col = words_per_column(dims[2]);
        Self {
            dims,
            occ_words_per_col,
            occupancy: vec![0; cols * occ_words_per_col as usize],
            color_offsets: vec![0; cols + 1],
            ..Self::empty()
        }
    }

    /// Append a voxel. Columns must come in order, and ascend in z.
    /// Offsets hold the column's voxel count until [`Self::finish_columns`].
    fn push(&mut self, col: u32, z: u32, color: u32, dir: u32) {
        self.occupancy[(col * self.occ_words_per_col + z / 32) as usize] |= 1 << (z % 32);
        self.color_offsets[col as usize + 1] += 1;
        self.colors.push(color);
        self.dirs.push(dir);
    }

    fn finish_columns(&mut self) {
        let mut total = 0;
        for offset in &mut self.color_offsets {
            total += *offset;
            *offset = total;
        }
    }
}

fn words_per_column(height: u32) -> u32 {
    height.div_ceil(32).max(1)
}
