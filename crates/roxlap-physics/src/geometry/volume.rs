//! Sparse solid cells for editable objects. Unlike a VXL chunk, the body's
//! coordinate frame extends in both directions along every axis.
use super::{VoxelShape, runs};
use crate::{invalid, positive};
use glam::{DVec3, IVec3, UVec3};
use roxlap_core::GridView;
use roxlap_scene::{Grid, Solidity, Texture3D, VoxColor, voxel_global};
use std::{collections::BTreeMap, io, sync::Arc};

#[derive(Clone, Copy, Debug)]
struct Cell {
    color: VoxColor,
    material: u8,
}

/// An editable solid in signed, body-local voxel coordinates. Empty space
/// costs no cells. The rigid-body pivot and scale are supplied at bake time.
/// Clones share a snapshot until a writer needs a private copy.
#[derive(Clone, Debug, Default)]
pub struct VoxelVolume {
    data: Arc<Storage>,
}

#[derive(Clone, Debug, Default)]
struct Storage {
    // Match the chunk traversal order so component ties remain deterministic.
    cells: BTreeMap<(i32, i32, i32), Cell>,
    pages: super::pages::Pages,
}

impl roxlap_scene::VoxelSource for VoxelVolume {
    fn cells(&self) -> impl Iterator<Item = (IVec3, VoxColor)> + '_ {
        self.cells()
    }

    fn cells_in_box(&self, lo: IVec3, hi: IVec3) -> impl Iterator<Item = (IVec3, VoxColor)> + '_ {
        self.cells_in_box(lo, hi)
    }
}

impl VoxelVolume {
    /// Import the local cells of a prop, including buried voxels and the last
    /// layer of each chunk. The grid's world transform is intentionally ignored.
    /// This visits all chunks, so use a prop grid, not a streamed level.
    #[must_use]
    pub fn from_grid(grid: &Grid) -> Self {
        Self::import(grid, None)
    }

    /// Import a prop as in [`Self::from_grid`], preserving its authored surfaces.
    /// Bake buried colours in prop-local coordinates once. Cells keep those
    /// colours through motion, later cuts, splitting and persistence.
    #[must_use]
    pub fn from_grid_with_interior(grid: &Grid, texture: &Texture3D) -> Self {
        Self::import(grid, Some(texture))
    }

    fn import(grid: &Grid, interior: Option<&Texture3D>) -> Self {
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
                        let [x, y, z] = p.as_uvec3().to_array();
                        // The renderer's surface_color also fills unpainted solids
                        // from the top of the run. Only use that for legacy imports.
                        let color = match interior {
                            Some(t) => view
                                .voxel_color(x, y, z)
                                .unwrap_or_else(|| t.sample(origin + p)),
                            None => view
                                .surface_color(x, y, z)
                                .unwrap_or(VoxColor::BEDROCK_FALLBACK),
                        };
                        volume.set_voxel(origin + p, Some(color));
                    }
                }
            }
        }
        volume
    }

    fn writable(p: IVec3) -> bool {
        p.min_element() > i32::MIN && p.max_element() < i32::MAX
    }

    /// Set a solid cell, or carve with `None`. Returns whether the cell changed.
    /// New cells start with material 0. Repainting preserves the material.
    /// The two extreme i32 values are reserved for neighbour and end coordinates.
    pub fn set_voxel(&mut self, p: IVec3, color: Option<VoxColor>) -> bool {
        use std::collections::btree_map::Entry;
        if self.shared() && self.voxel_color(p) == color {
            return false;
        }
        let key = (p.y, p.x, p.z);
        match color {
            Some(color) if Self::writable(p) => {
                let data = Arc::make_mut(&mut self.data);
                match data.cells.entry(key) {
                    Entry::Occupied(mut entry) => {
                        return std::mem::replace(&mut entry.get_mut().color, color) != color;
                    }
                    Entry::Vacant(entry) => {
                        entry.insert(Cell { color, material: 0 });
                    }
                }
                data.pages.set(p, true);
            }
            None => {
                let data = Arc::make_mut(&mut self.data);
                if data.cells.remove(&key).is_none() {
                    return false;
                }
                data.pages.set(p, false);
            }
            _ => return false,
        }
        true
    }

    /// Physical material ID, independent of colour, brightness and rendering.
    #[must_use]
    pub fn material(&self, p: IVec3) -> Option<u8> {
        self.data.cells.get(&(p.y, p.x, p.z)).map(|c| c.material)
    }

    /// Material under a contact in local voxel coordinates. A solver may
    /// place an anchor just outside a face. In air, search one cell in each
    /// direction and choose the nearest occupied centre. Larger gaps in
    /// simplified colliders have no local material.
    #[must_use]
    pub fn contact_material(&self, point: DVec3) -> Option<u8> {
        if !point.is_finite() {
            return None;
        }
        let cell = point.floor().as_ivec3();
        self.material(cell).or_else(|| {
            let distance = |p: IVec3| (p.as_dvec3() + DVec3::splat(0.5)).distance_squared(point);
            let lo = cell.saturating_sub(IVec3::ONE);
            let hi = cell.saturating_add(IVec3::ONE);
            let (p, _) = self
                .cells_in_box(lo, hi)
                .min_by(|(a, _), (b, _)| distance(*a).total_cmp(&distance(*b)))?;
            self.material(p)
        })
    }

    /// Assign a material to an occupied cell. False for air or an unchanged ID.
    pub fn set_material(&mut self, p: IVec3, material: u8) -> bool {
        if self.shared() && self.material(p).is_none_or(|id| id == material) {
            return false;
        }
        Arc::make_mut(&mut self.data)
            .cells
            .get_mut(&(p.y, p.x, p.z))
            .is_some_and(|c| std::mem::replace(&mut c.material, material) != material)
    }

    /// Assign one physical material to every occupied cell, including the interior.
    pub fn fill_material(&mut self, material: u8) {
        if self.shared()
            && self
                .data
                .cells
                .values()
                .all(|cell| cell.material == material)
        {
            return;
        }
        for cell in Arc::make_mut(&mut self.data).cells.values_mut() {
            cell.material = material;
        }
    }

    // Avoid copying a large tree and invalidating a pending cut on a no-op.
    fn shared(&self) -> bool {
        Arc::strong_count(&self.data) > 1
    }

    pub(crate) fn same_snapshot(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.data, &other.data)
    }

    pub(super) fn shapes(&self, pivot: DVec3, scale: f64) -> Vec<VoxelShape> {
        self.data.pages.shapes(pivot, scale)
    }

    pub(super) fn subset(&self, cells: impl Iterator<Item = IVec3>) -> Self {
        let mut data = Storage::default();
        for p in cells {
            let key = (p.y, p.x, p.z);
            if let Some(&cell) = self.data.cells.get(&key) {
                data.cells.insert(key, cell);
                data.pages.set(p, true);
            }
        }
        data.pages.inherit(&self.data.pages);
        Self {
            data: Arc::new(data),
        }
    }

    pub(crate) fn nearby(
        &self,
        cell: IVec3,
        radius: i32,
    ) -> impl Iterator<Item = (IVec3, u8)> + '_ {
        let start = (cell.y.saturating_sub(radius), i32::MIN, i32::MIN);
        let end = (cell.y.saturating_add(radius), i32::MAX, i32::MAX);
        self.data
            .cells
            .range(start..=end)
            .filter_map(move |(&(y, x, z), c)| {
                let at = IVec3::new(x, y, z);
                let d = at.as_i64vec3() - cell.as_i64vec3();
                (d.abs().max_element() <= i64::from(radius)).then_some((at, c.material))
            })
    }

    /// Colour of an occupied cell, including the interior.
    #[must_use]
    pub fn voxel_color(&self, p: IVec3) -> Option<VoxColor> {
        self.data.cells.get(&(p.y, p.x, p.z)).map(|c| c.color)
    }

    /// Whether this cell contributes to the collision volume.
    #[must_use]
    pub fn voxel_solid(&self, p: IVec3) -> bool {
        self.voxel_color(p).is_some()
    }

    /// All occupied cells in (y, x, z) order, independent of edit order.
    pub fn cells(&self) -> impl ExactSizeIterator<Item = (IVec3, VoxColor)> + '_ {
        self.data
            .cells
            .iter()
            .map(|(&(y, x, z), &c)| (IVec3::new(x, y, z), c.color))
    }

    /// Occupied cells in an inclusive local box, in the same order as
    /// [`Self::cells`]. Intended for small dirty regions such as render
    /// tiles. Performs one range lookup per XY column, regardless of depth.
    /// A box with any inverted axis is empty.
    pub fn cells_in_box(
        &self,
        min: IVec3,
        max: IVec3,
    ) -> impl Iterator<Item = (IVec3, VoxColor)> + '_ {
        let rows = min.cmple(max).all().then_some(min.y..=max.y);
        rows.into_iter().flatten().flat_map(move |y| {
            (min.x..=max.x).flat_map(move |x| {
                self.data
                    .cells
                    .range((y, x, min.z)..=(y, x, max.z))
                    .map(|(&(y, x, z), cell)| (IVec3::new(x, y, z), cell.color))
            })
        })
    }

    /// Bake a rigid snapshot for picking or attaching with `PhysicsWorld::set_voxel_shape`.
    /// Use [`crate::PhysicsWorld::rebuild_volume`] to separate disconnected parts.
    ///
    /// # Errors
    /// Requires a finite pivot and positive finite scale.
    pub fn bake(&self, pivot: DVec3, scale: f64) -> io::Result<Option<VoxelShape>> {
        if !pivot.is_finite() || !positive(scale) {
            return Err(invalid("invalid voxel pivot or scale"));
        }
        Ok(self.data.pages.rigid(pivot, scale))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn contact_material_prefers_the_cell_then_the_nearest_neighbour() {
        let mut v = VoxelVolume::default();
        for (x, id) in [(-1, 3), (1, 4)] {
            let at = IVec3::X * x;
            v.set_voxel(at, Some(VoxColor::rgb(9, 8, 7)));
            v.set_material(at, id);
        }
        let at = |x| v.contact_material(DVec3::new(x, 0.5, 0.5));
        assert_eq!(at(-0.2), Some(3));
        assert_eq!(at(0.1), Some(3));
        assert_eq!(at(0.9), Some(4));
        assert_eq!(at(3.), None);
        assert_eq!(at(f64::NAN), None);
        assert_eq!(at(f64::from(i32::MAX)), None);
    }
}
