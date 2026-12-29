//! A common local face for editing a picked body or terrain cell.
use crate::{GridTransform, RayHit};
use glam::{DVec3, IVec3};

#[cfg(test)]
mod tests;

/// Surface hit in the source grid or volume's local voxel coordinates.
#[derive(Debug, Clone, Copy)]
pub struct VoxelHit {
    /// Occupied cell to remove.
    pub cell: IVec3,
    /// Outward local face normal. Add this to `cell` to build on the face.
    pub normal: IVec3,
    /// Distance from the ray origin in world units.
    pub distance: f64,
}

impl VoxelHit {
    /// Recover the entry face of a terrain hit. Pass the original world ray
    /// direction and the transform of the grid that was hit. When starting
    /// inside a cell this selects its nearest face.
    #[must_use]
    pub fn from_ray(ray: RayHit, direction: DVec3, transform: GridTransform) -> Self {
        let local = transform.world_to_local(ray.world);
        let offset = local - ray.voxel.as_dvec3() - DVec3::splat(0.5);
        // Back up in cell units so a parallel plane cannot win an edge tie.
        let dir = transform.world_dir_to_local(direction).normalize_or_zero();
        let entry = offset - dir * 1e-7;
        let axis = entry.abs().max_position();
        Self {
            cell: ray.voxel,
            normal: IVec3::AXES[axis] * entry[axis].signum() as i32,
            distance: ray.t,
        }
    }

    fn axes(self) -> (IVec3, IVec3) {
        let u = if self.normal.x == 0 {
            IVec3::X
        } else {
            IVec3::Y
        };
        (u, self.normal.cross(u))
    }

    /// The four corners of the square brush in local cell units, wound
    /// around the outward normal. A radius of zero outlines a single face.
    #[must_use]
    pub fn outline(self, radius: i32) -> [DVec3; 4] {
        let (u, v) = self.axes();
        let center = self.cell.as_dvec3() + 0.5 + self.normal.as_dvec3() * 0.5;
        [-u - v, u - v, u + v, -u + v]
            .map(|d| center + d.as_dvec3() * (f64::from(radius.max(0)) + 0.5))
    }

    /// Cells to cut in the plane of the picked cell. The radius extends
    /// in both directions along each tangent. Negative radii act like zero.
    /// No occupancy filter is applied. Out-of-range coordinates are skipped.
    ///
    /// ```
    /// use roxlap_scene::VoxelHit;
    /// use glam::IVec3;
    /// let hit = VoxelHit { cell: IVec3::ZERO, normal: IVec3::X, distance: 1. };
    /// assert_eq!(hit.face_cells(1).count(), 9);
    /// assert_eq!(hit.adjacent_cells(0).next(), Some(IVec3::X));
    /// ```
    pub fn face_cells(self, radius: i32) -> impl Iterator<Item = IVec3> {
        self.cells(self.cell.as_i64vec3(), radius)
    }

    /// Cells to build on the outside of the same face. See [`Self::face_cells`].
    pub fn adjacent_cells(self, radius: i32) -> impl Iterator<Item = IVec3> {
        self.cells(self.cell.as_i64vec3() + self.normal.as_i64vec3(), radius)
    }

    fn cells(self, center: glam::I64Vec3, radius: i32) -> impl Iterator<Item = IVec3> {
        let (u, v) = self.axes();
        let r = i64::from(radius.max(0));
        (-r..=r).flat_map(move |i| {
            (-r..=r).filter_map(move |j| {
                let p = center + u.as_i64vec3() * i + v.as_i64vec3() * j;
                (p.as_ivec3().as_i64vec3() == p).then(|| p.as_ivec3())
            })
        })
    }
}
