//! Sparse solid cells for editable objects. Unlike a VXL chunk, the body's
//! coordinate frame extends in both directions along every axis.
use super::{Block, VoxelShape, runs};
use crate::{invalid, positive};
use glam::{DVec3, IVec3, UVec3};
use roxlap_core::GridView;
use roxlap_scene::{Grid, Solidity, VoxColor, voxel_global};
use std::{collections::BTreeMap, io};

/// An editable solid in signed, body-local voxel coordinates. Empty space
/// costs no cells. The rigid-body pivot and scale are supplied at bake time.
#[derive(Clone, Debug, Default)]
pub struct VoxelVolume {
    // Match the chunk traversal order so component ties remain deterministic.
    cells: BTreeMap<(i32, i32, i32), VoxColor>,
}

impl VoxelVolume {
    /// Import the local cells of a prop, including buried voxels and the last
    /// layer of each chunk. The grid's world transform is intentionally ignored.
    /// This visits all chunks, so use a prop grid, not a streamed level.
    #[must_use]
    pub fn from_grid(grid: &Grid) -> Self {
        let mut volume = Self::default();
        for &key in grid.chunk_indices() {
            if let Some(chunk) = grid.chunk(key) {
                let origin = voxel_global(key, UVec3::ZERO);
                let view = GridView::from_single_vxl(chunk);
                let policy = Solidity {
                    bedrock_blocks: true,
                    ..Solidity::default()
                };
                for b in runs(chunk, policy) {
                    for p in b.cells() {
                        let color = view
                            .surface_color(p.x as u32, p.y as u32, p.z as u32)
                            .unwrap_or(VoxColor::BEDROCK_FALLBACK);
                        volume.set_voxel(origin + p, Some(color));
                    }
                }
            }
        }
        volume
    }

    /// Set a solid cell, or carve with `None`. Returns whether the cell changed.
    /// The two extreme i32 values are reserved for neighbour and end coordinates.
    pub fn set_voxel(&mut self, p: IVec3, color: Option<VoxColor>) -> bool {
        let key = (p.y, p.x, p.z);
        match color {
            Some(c) if p.min_element() > i32::MIN && p.max_element() < i32::MAX => {
                self.cells.insert(key, c) != Some(c)
            }
            Some(_) => false,
            None => self.cells.remove(&key).is_some(),
        }
    }

    /// Colour of an occupied cell, including the interior.
    #[must_use]
    pub fn voxel_color(&self, p: IVec3) -> Option<VoxColor> {
        self.cells.get(&(p.y, p.x, p.z)).copied()
    }

    /// Whether this cell contributes to the collision volume.
    #[must_use]
    pub fn voxel_solid(&self, p: IVec3) -> bool {
        self.voxel_color(p).is_some()
    }

    /// All occupied cells in (y, x, z) order, independent of edit order.
    pub fn cells(&self) -> impl ExactSizeIterator<Item = (IVec3, VoxColor)> + '_ {
        self.cells
            .iter()
            .map(|(&(y, x, z), &c)| (IVec3::new(x, y, z), c))
    }

    pub(super) fn runs(&self) -> Vec<Block> {
        let mut blocks: Vec<Block> = Vec::new();
        for (p, _) in self.cells() {
            if let Some(last) = blocks.last_mut()
                && last.lo.truncate() == p.truncate()
                && last.hi.z == p.z
            {
                last.hi.z += 1;
            } else {
                blocks.push(Block {
                    lo: p,
                    hi: p + IVec3::ONE,
                });
            }
        }
        blocks
    }

    /// Bake one compound for picking or attaching with `PhysicsWorld::set_voxel_shape`.
    /// Use [`crate::PhysicsWorld::rebuild_volume`] to separate disconnected parts.
    ///
    /// # Errors
    /// Requires a finite pivot and positive finite scale.
    pub fn bake(&self, pivot: DVec3, scale: f64) -> io::Result<Option<VoxelShape>> {
        if !pivot.is_finite() || !positive(scale) {
            return Err(invalid("invalid voxel pivot or scale"));
        }
        Ok(VoxelShape::from_runs(self.runs(), pivot, scale))
    }
}
