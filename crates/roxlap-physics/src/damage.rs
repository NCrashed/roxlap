//! Host-defined material strength and voxel removal patterns.
mod preparation;
pub use preparation::AsyncFracture;
mod queue;
use crate::{BodyId, Impact, PhysicsWorld, VoxelPiece, VoxelShape, VoxelVolume, invalid, positive};
use glam::{DVec3, IVec3};
pub use queue::{FractureBudget, FractureQueue};
use std::io;

/// Rule for one voxel material. Leave a material out of the lookup to make it
/// unbreakable. The predicate may capture game data or a precomputed stencil.
#[derive(Clone, Copy)]
pub struct FractureMaterial<'a> {
    /// Minimum normal impulse at one contact point in N·s, inclusive.
    pub threshold: f64,
    /// Maximum reach along each axis, in cells around the struck voxel.
    pub radius: u16,
    /// True removes a voxel. The offset is measured from the hit cell in
    /// integer face coordinates, with +Z pointing into the solid.
    pub pattern: &'a dyn Fn(&Crack, IVec3) -> bool,
}

/// The winning contact and its location in the original voxel grid.
#[derive(Clone, Copy, Debug)]
pub struct Crack {
    /// Impact that crossed this material's threshold.
    pub hit: Impact,
    /// Struck voxel, including the volume pivot.
    pub cell: IVec3,
    /// Dominant outward face of the contact.
    pub normal: IVec3,
    /// ID of the material being fractured.
    pub material: u8,
    /// Threshold that was exceeded, in N·s.
    pub threshold: f64,
}

pub(crate) fn face_offset(normal: IVec3, d: IVec3) -> IVec3 {
    let w = -normal;
    let u = if w.x == 0 { IVec3::X } else { IVec3::Y };
    IVec3::new(d.dot(u), d.dot(w.cross(u)), d.dot(w))
}

/// A completed fracture. Each piece still uses the original pivot.
pub struct Fracture<T = VoxelPiece> {
    /// Source contact.
    pub crack: Crack,
    /// Removed cells in source coordinates, useful for rendering and particles.
    pub removed: Vec<IVec3>,
    /// Live bodies in descending size. For synchronous splits extract each
    /// piece with [`VoxelPiece::to_volume`] if more than one survived.
    /// Async splits return the live handle and prepared data for each piece.
    pub pieces: Vec<T>,
}

impl VoxelShape {
    pub(crate) fn surface_cell(
        &self,
        grid: &VoxelVolume,
        position: DVec3,
        normal: DVec3,
    ) -> Option<(IVec3, IVec3)> {
        let normal = normal.try_normalize()?;
        let axis = normal.abs().max_position();
        let face = IVec3::AXES[axis] * normal[axis].signum() as i32;
        let point = self.pivot + position / self.scale - normal * 1e-5;
        if !point.is_finite() {
            return None;
        }
        // Contacts on an outer edge can round into air on a tangential axis.
        let lo = (point - DVec3::splat(1e-7)).floor().as_ivec3();
        let hi = (point + DVec3::splat(1e-7)).floor().as_ivec3();
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                for z in lo.z..=hi.z {
                    let p = IVec3::new(x, y, z);
                    if grid.voxel_solid(p) {
                        return Some((p, face));
                    }
                }
            }
        }
        None
    }

    fn strike<'a>(
        &self,
        grid: &VoxelVolume,
        hit: Impact,
        lookup: &impl Fn(u8) -> Option<FractureMaterial<'a>>,
    ) -> Option<(Crack, FractureMaterial<'a>)> {
        let (cell, normal) = self.surface_cell(grid, hit.point, hit.normal)?;
        let material = grid.material(cell)?;
        let rule = lookup(material)?;
        let threshold = rule.threshold;
        (positive(threshold) && hit.impulse >= threshold).then_some((
            Crack {
                hit,
                cell,
                normal,
                material,
                threshold,
            },
            rule,
        ))
    }
}

impl VoxelVolume {
    fn carve(&mut self, crack: Crack, rule: FractureMaterial<'_>) -> Option<Vec<IVec3>> {
        let removed: Vec<_> = self
            .nearby(crack.cell, i32::from(rule.radius))
            .filter(|&(p, id)| {
                id == crack.material
                    && (rule.pattern)(&crack, face_offset(crack.normal, p - crack.cell))
            })
            .map(|(p, _)| p)
            .collect();
        if removed.is_empty() || removed.len() == self.cells().len() {
            return None;
        }
        for &p in &removed {
            self.set_voxel(p, None);
        }
        Some(removed)
    }
}

impl PhysicsWorld {
    fn validate_fracture(
        &self,
        body: BodyId,
        shape: &VoxelShape,
        kg_per_cell: f64,
    ) -> io::Result<()> {
        if self.body(body).is_none() || !positive(kg_per_cell * f64::from(shape.count())) {
            return Err(invalid("invalid fracture body or mass"));
        }
        Ok(())
    }

    /// Use the strongest qualifying contact on this body. Only cells with
    /// the struck material are cut. No matching hit, an empty mask or a
    /// mask erasing the entire body leaves the volume and collider alone.
    /// Use the current baked shape and the same density as [`Self::rebuild_volume`].
    /// The input volume retains all surviving cells so each piece can copy its share.
    ///
    /// # Errors
    /// An expired body or invalid density is rejected before editing.
    pub fn fracture_volume<'a>(
        &mut self,
        body: BodyId,
        grid: &mut VoxelVolume,
        shape: &VoxelShape,
        kg_per_cell: f64,
        hits: &[Impact],
        lookup: impl Fn(u8) -> Option<FractureMaterial<'a>>,
    ) -> io::Result<Option<Fracture>> {
        self.validate_fracture(body, shape, kg_per_cell)?;
        let best = hits
            .iter()
            .filter(|h| h.body == body && positive(h.impulse))
            .filter_map(|&hit| shape.strike(grid, hit, &lookup))
            .max_by(|(a, _), (b, _)| a.hit.impulse.total_cmp(&b.hit.impulse));
        let Some((crack, rule)) = best else {
            return Ok(None);
        };
        let Some(removed) = grid.carve(crack, rule) else {
            return Ok(None);
        };
        let pieces = self.rebuild_volume(body, grid, shape.pivot, shape.scale, kg_per_cell)?;
        Ok(Some(Fracture {
            crack,
            removed,
            pieces,
        }))
    }
}

/// Example masks. Supply any other predicate in [`FractureMaterial::pattern`].
pub mod patterns {
    use super::{Crack, IVec3};
    use crate::{FractureAction, TerrainImpact};

    /// A tapered stone flake with a crushed impact pit. The widest section
    /// opens onto the struck face. A one-cell rim, including diagonal
    /// neighbours, clears the exit. Use a radius of at least five.
    #[must_use]
    pub fn spall(_: &TerrainImpact, d: IVec3) -> FractureAction {
        use FractureAction::{Crush, Detach, Keep};
        if !(0..=2).contains(&d.z) {
            return Keep;
        }
        let xy = d.as_i64vec3().truncate().abs();
        let inner = (xy - glam::I64Vec2::ONE).max(glam::I64Vec2::ZERO);
        let radius2 = i64::from(4 - d.z).pow(2);
        if d.z == 0 && xy.length_squared() <= 1 {
            Crush
        } else if xy.length_squared() <= radius2 {
            Detach(0)
        } else if inner.length_squared() <= radius2 {
            Crush
        } else {
            Keep
        }
    }

    /// Eight radial cracks through a pane. Each integer line steps at most
    /// one voxel per row, separating face-connected wedges without gaps.
    #[must_use]
    pub fn glass(_: &Crack, d: IVec3) -> bool {
        let (x, y) = (d.x, d.y);
        x == y.div_euclid(5)
            || y == (-x).div_euclid(6)
            || x == (y * 3).div_euclid(4)
            || y == (-x * 2).div_euclid(3)
    }

    /// A wandering shear plane and a shorter branching fault through its
    /// thicker side. The steps depend on depth as well as face position.
    #[must_use]
    pub fn stone(_: &Crack, d: IVec3) -> bool {
        let bend = |i: i32| (i.rem_euclid(6) - 3).abs() - 3;
        let fault = (d.y + d.z + bend(d.y) - bend(d.z)).div_euclid(3);
        d.x == fault || (d.x > fault && d.y == (bend(d.x) - d.z).div_euclid(2))
    }
}
