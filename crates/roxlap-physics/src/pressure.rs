//! Normal reactions on dynamic voxel solids. No impact-speed filter.
use crate::{BodyId, DT, PhysicsWorld, VoxelShape, VoxelVolume, rp, vec};
use glam::{DQuat, DVec3, IVec3};

/// Approximate normal load over one solved contact patch on a voxel body.
#[derive(Clone, Copy, Debug)]
pub struct VoxelPressure {
    /// Occupied cell at the centre of pressure, in the source volume.
    pub cell: IVec3,
    /// Dominant outward face in local voxel coordinates.
    pub normal: IVec3,
    /// Sum of normal impulses divided by the fixed step, in newtons.
    pub force_n: f64,
    /// Approximate footprint in voxel faces, at least one.
    pub faces: f64,
}

impl VoxelPressure {
    /// Compare with [`crate::MasonryMaterial::compression_n`].
    #[must_use]
    pub fn newtons_per_face(self) -> f64 {
        self.force_n / self.faces
    }
}

struct Sample<'a> {
    id: BodyId,
    shape: &'a VoxelShape,
    grid: &'a VoxelVolume,
    center: DVec3,
    inverse: DQuat,
    impulse_unit: f64,
}

impl Sample<'_> {
    fn patch(&self, m: &rp::ContactManifold) -> Option<VoxelPressure> {
        let first = m.data.rigid_body1 == Some(self.id.0);
        let outward = self.inverse * vec(m.data.normal);
        let normal = if first { outward } else { -outward };
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = -min;
        let mut impulse = 0.;
        let mut moment = DVec3::ZERO;
        // A broad flat block can have just four solver points. Include
        // unloaded corners in its extent, but only real impulses in the load.
        for c in &m.data.solver_contacts {
            let arm = vec(if first { c.anchor1 } else { c.anchor2 });
            min = min.min(arm);
            max = max.max(arm);
            let weight = m.points[c.contact_indices()[0] as usize].data.impulse;
            impulse += weight;
            moment += arm * weight;
        }
        if impulse <= 0. {
            return None;
        }
        let point = self.center + moment / impulse;
        let (cell, normal) = self.shape.surface_cell(self.grid, point, normal)?;
        let axis = normal.abs().max_position();
        let size = ((max - min) / self.shape.scale).max(DVec3::ONE);
        Some(VoxelPressure {
            cell,
            normal,
            force_n: impulse / self.impulse_unit,
            faces: size[(axis + 1) % 3] * size[(axis + 2) % 3],
        })
    }
}

impl PhysicsWorld {
    /// Restart the sleep timer without applying an impulse. Useful while a
    /// small sustained overload is still accumulating. Expired handles are
    /// ignored. This does not reactivate bodies outside the simulation area.
    pub fn keep_awake(&mut self, id: BodyId) {
        self.sim.wake_up(id.0, true);
    }

    /// Read the most recent step's normal loads, including resting contacts.
    /// Call once per successful step before editing the body, using its current
    /// volume and shape. Sleeping, disabled and expired bodies have no fresh
    /// readings. The iterator allocates nothing and does not wake the body.
    ///
    /// Each solver manifold gets its own rectangular footprint on the dominant
    /// local face. This is an estimate, particularly for oblique or disconnected
    /// contacts. A patch whose centre falls in air is skipped. Average or
    /// accumulate overload over several ticks to distinguish it from impacts.
    pub fn voxel_pressures<'a>(
        &'a self,
        id: BodyId,
        grid: &'a VoxelVolume,
        shape: &'a VoxelShape,
    ) -> impl Iterator<Item = VoxelPressure> + 'a {
        let body = self
            .sim
            .bodies
            .get(id.0)
            .filter(|b| b.is_dynamic() && b.is_enabled() && !b.is_sleeping());
        body.into_iter().flat_map(move |b| {
            let sample = Sample {
                id,
                grid,
                shape,
                center: vec(b.local_center_of_mass()),
                inverse: DQuat::from_array(b.rotation().to_array()).conjugate(),
                impulse_unit: self.sim.integration_parameters.length_unit * DT,
            };
            b.colliders()
                .iter()
                .flat_map(|&h| self.sim.contact_pairs_with(h))
                .flat_map(rp::ContactPair::solver_manifolds)
                .filter_map(move |m| sample.patch(m))
        })
    }
}
