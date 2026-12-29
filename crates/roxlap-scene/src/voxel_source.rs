use crate::VoxColor;
use glam::IVec3;

/// A finite solid in signed local coordinates. Yield each occupied cell
/// once, including buried cells. An empty iterator describes air.
pub trait VoxelSource {
    /// Enumerate the solid for initial construction or a full rebuild.
    fn cells(&self) -> impl Iterator<Item = (IVec3, VoxColor)> + '_;

    /// Occupied cells in an inclusive local box. Override this for
    /// indexed storage to keep small edits independent of total volume.
    fn cells_in_box(&self, lo: IVec3, hi: IVec3) -> impl Iterator<Item = (IVec3, VoxColor)> + '_ {
        self.cells()
            .filter(move |(p, _)| p.cmpge(lo).all() && p.cmple(hi).all())
    }
}

impl VoxelSource for [(IVec3, VoxColor)] {
    fn cells(&self) -> impl Iterator<Item = (IVec3, VoxColor)> + '_ {
        self.iter().copied()
    }
}
