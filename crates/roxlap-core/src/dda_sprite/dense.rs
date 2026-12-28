//! A sprite's voxels in the form the raycaster walks.

use roxlap_formats::Rgb;
use roxlap_formats::kv6::Kv6;
use roxlap_formats::material::material_for_color;
use roxlap_formats::voxel_clip::VoxelFrame;

#[cfg(doc)]
use super::draw_sprite_dense_shaded;
use crate::color::full_bright;

// Accumulate the half-open occupied box while decoding. Large editable
// pages often contain just a couple of cells after a fracture.
#[derive(Clone, Copy)]
pub(super) struct Occupied {
    pub(super) min: [i32; 3],
    pub(super) max: [i32; 3],
}

impl Occupied {
    const EMPTY: Self = Self {
        min: [i32::MAX; 3],
        max: [0; 3],
    };

    fn include(&mut self, p: [i32; 3]) {
        for (i, v) in p.into_iter().enumerate() {
            self.min[i] = self.min[i].min(v);
            self.max[i] = self.max[i].max(v + 1);
        }
    }
}

/// Dense occupancy + colour grid for one sprite frame, plus its pivot —
/// the decoded form the per-pixel raycaster marches. Built once from a
/// [`Kv6`] ([`SpriteDense::from_kv6`]) or a voxel-clip [`VoxelFrame`]
/// ([`SpriteDense::from_voxel_frame`]); the latter lets an animated clip
/// cache every frame's grid up front instead of rebuilding per frame.
///
/// Both sources store only **surface** voxels (a from-air ray's first
/// hit is the visible surface), so the grid is the visible hull.
#[derive(Clone)]
pub struct SpriteDense {
    pub(super) occupied: Occupied,
    pub(super) dims: [i32; 3],
    pub(super) occ: Box<[bool]>,
    pub(super) col: Box<[u32]>,
    /// Per-voxel material id (TV stage), parallel to [`col`](Self::col) /
    /// [`occ`](Self::occ) (same dense index). **Empty** means every voxel
    /// uses the draw-time uniform material (the TV.1 path); a non-empty
    /// array gives mixed-material models (opaque frame + glass, TV.3). Only
    /// consulted on the [`draw_sprite_dense_shaded`] accumulate path.
    pub(super) mat: Box<[u8]>,
    pub(super) pivot: [f32; 3],
    /// World units per voxel (the clip's `voxel_world_size`; `1.0`
    /// for kv6 models). The draw + occluder entries scale the
    /// instance basis by it, mirroring the GPU shader's
    /// `(p - pivot) * voxel_world_size` — CPU/GPU parity for scaled
    /// clips.
    pub(super) voxel_world_size: f32,
}

impl SpriteDense {
    /// Decode a [`Kv6`]'s surface-voxel run tables into a dense grid.
    #[must_use]
    pub fn from_kv6(kv6: &Kv6) -> Self {
        let dims = [kv6.xsiz as i32, kv6.ysiz as i32, kv6.zsiz as i32];
        let n = (dims[0].max(0) * dims[1].max(0) * dims[2].max(0)) as usize;
        let mut occupied = Occupied::EMPTY;
        let mut occ = vec![false; n].into_boxed_slice();
        let mut col = vec![0u32; n].into_boxed_slice();
        let mut vi = 0usize;
        for x in 0..kv6.xsiz as usize {
            for y in 0..kv6.ysiz as usize {
                let cnt = usize::from(kv6.ylen[x][y]);
                for _ in 0..cnt {
                    let v = kv6.voxels[vi];
                    vi += 1;
                    let z = i32::from(v.z);
                    if z >= 0 && z < dims[2] {
                        let idx = ((x as i32 * dims[1] + y as i32) * dims[2] + z) as usize;
                        occupied.include([x as i32, y as i32, z]);
                        occ[idx] = true;
                        // The high byte is voxlap's shading slot here (often 0),
                        // not a brightness: draw the colour as authored.
                        col[idx] = full_bright(v.col);
                    }
                }
            }
        }
        Self {
            dims,
            occupied,
            occ,
            col,
            mat: Box::default(),
            pivot: [kv6.xpiv, kv6.ypiv, kv6.zpiv],
            voxel_world_size: 1.0,
        }
    }

    /// Like [`from_kv6`](Self::from_kv6) but classifies each voxel into a
    /// material id by colour (TV.3 mixed models) via `material_map`
    /// (`(rgb, material_id)` pairs; see
    /// [`material_for_color`]).
    /// The resulting per-voxel `mat` array is consulted by the
    /// [`draw_sprite_dense_shaded`] accumulate path. An empty map yields the
    /// same all-opaque (uniform) result as `from_kv6`.
    #[must_use]
    pub fn from_kv6_with_materials(kv6: &Kv6, material_map: &[(Rgb, u8)]) -> Self {
        Self::from_kv6(kv6).with_materials(material_map)
    }

    /// Decode a voxel-clip [`VoxelFrame`] (dense-column layout) into the
    /// dense grid, given the clip's `dims` + `pivot`. The frame's columns
    /// are `col = x + y*dims[0]`, each a per-column occupancy bitmask with
    /// an ascending-z colour run — walked here into the raycaster's
    /// `(x·my + y)·mz + z` grid.
    #[must_use]
    pub fn from_voxel_frame(frame: &VoxelFrame, dims: [u32; 3], pivot: [f32; 3]) -> Self {
        let [mx, my, mz] = dims;
        let owpc = mz.div_ceil(32).max(1) as usize;
        let n = (mx * my * mz) as usize;
        let mut occupied = Occupied::EMPTY;
        let mut occ = vec![false; n].into_boxed_slice();
        let mut col = vec![0u32; n].into_boxed_slice();
        for col_idx in 0..(mx * my) as usize {
            let x = col_idx as u32 % mx;
            let y = col_idx as u32 / mx;
            let run_start = frame.color_offsets[col_idx] as usize;
            let mut k = 0usize;
            for z in 0..mz {
                let word = frame.occupancy[col_idx * owpc + (z >> 5) as usize];
                if (word >> (z & 31)) & 1 != 0 {
                    let idx = (((x * my + y) * mz) + z) as usize;
                    occ[idx] = true;
                    occupied.include([x as i32, y as i32, z as i32]);
                    col[idx] = full_bright(frame.colors[run_start + k]);
                    k += 1;
                }
            }
        }
        Self {
            dims: dims.map(|d| d as i32),
            occupied,
            occ,
            col,
            mat: Box::default(),
            pivot,
            voxel_world_size: 1.0,
        }
    }

    /// Set the render scale (world units per voxel) — the clip's
    /// `voxel_world_size`. Chainable; the default is `1.0`.
    #[must_use]
    pub fn with_voxel_world_size(mut self, vws: f32) -> Self {
        self.voxel_world_size = vws;
        self
    }

    /// Like [`from_voxel_frame`](Self::from_voxel_frame) but classifies each
    /// voxel into a material id by colour (TV.3 mixed models) via
    /// `material_map` — the clip analogue of
    /// [`from_kv6_with_materials`](Self::from_kv6_with_materials). An empty
    /// map yields the same all-opaque (uniform) result as `from_voxel_frame`.
    #[must_use]
    pub fn from_voxel_frame_with_materials(
        frame: &VoxelFrame,
        dims: [u32; 3],
        pivot: [f32; 3],
        material_map: &[(Rgb, u8)],
    ) -> Self {
        Self::from_voxel_frame(frame, dims, pivot).with_materials(material_map)
    }

    /// Give each solid voxel the material `material_map` has for its colour.
    /// An empty map leaves the sprite without per-voxel materials.
    fn with_materials(self, material_map: &[(Rgb, u8)]) -> Self {
        if material_map.is_empty() {
            return self;
        }
        let voxels = self.occ.iter().zip(&self.col);
        let mat = voxels
            .map(|(&solid, &color)| {
                if solid {
                    material_for_color(material_map, color)
                } else {
                    0
                }
            })
            .collect();
        Self { mat, ..self }
    }

    #[inline]
    pub(super) fn idx_of(&self, c: [i32; 3]) -> usize {
        ((c[0] * self.dims[1] + c[1]) * self.dims[2] + c[2]) as usize
    }

    /// Upper bound on the cells one ray can visit.
    pub(super) fn max_steps(&self) -> usize {
        self.dims.iter().sum::<i32>() as usize + 8
    }
}
