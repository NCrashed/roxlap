use super::{DVec3, IVec3, Site, StructureConfig, StructureId, Tick, io};
use crate::{
    AsyncDemolition, BodyId, ChipLimits, FractureAction, TerrainDemolition, TerrainPiece,
    TerrainVoxel, VoxelShape, VoxelVolume, invalid,
};
use roxlap_scene::GridTransform;

/// An editable rigid body. Ownership of the handle and geometry passes to the host.
pub struct Fallen {
    /// Handle in the world supplied to the step.
    pub body: BodyId,
    /// Original colours and material IDs, relative to the configured bake pivot.
    pub volume: VoxelVolume,
    /// Collision geometry in world units.
    pub shape: VoxelShape,
    /// Uniform density preserving the total mass of a mixed piece.
    pub kg_per_cell: f64,
}

/// One atomic grid edit and its newly created bodies.
pub struct Release {
    /// Source registration.
    pub structure: StructureId,
    /// Number of removed cells, including dust.
    pub cells: usize,
    /// Fractured contacts for a particle system.
    pub dust: Vec<TerrainVoxel>,
    /// Connected islands already installed in the world.
    pub bodies: Vec<Fallen>,
}

pub(super) struct Prepared {
    position: DVec3,
    volume: VoxelVolume,
    shape: VoxelShape,
    density: f64,
}

impl Prepared {
    fn bake(
        piece: &TerrainPiece,
        t: GridTransform,
        config: &StructureConfig,
        pivot: IVec3,
    ) -> io::Result<Self> {
        let (origin, volume) = piece.to_volume(pivot);
        let shape = volume
            .bake(pivot.as_dvec3(), t.voxel_world_size)?
            .ok_or_else(|| invalid("empty structural piece"))?;
        let mass = piece
            .cells
            .iter()
            .map(|v| config.material(v.material).mass_kg)
            .sum::<f64>();
        let density = mass / f64::from(shape.count());
        let position = t.origin + t.rotation * (origin.as_dvec3() * t.voxel_world_size);
        if !position.is_finite()
            || !t.rotation.is_normalized()
            || !crate::positive(density * f64::from(shape.count()))
        {
            return Err(invalid("invalid structural body"));
        }
        Ok(Self {
            position,
            volume,
            shape,
            density,
        })
    }
}

pub(super) type Cut = AsyncDemolition<Vec<Prepared>>;

impl Site {
    fn mask(
        &self,
        limit: usize,
        group: fn(IVec3) -> u16,
        simultaneous: bool,
    ) -> Vec<(IVec3, FractureAction)> {
        let model = self.model.as_ref().unwrap();
        if !model.loose().is_empty() {
            return model
                .loose()
                .iter()
                .take(limit)
                .map(|&p| (p, FractureAction::Detach(group(p))))
                .collect();
        }
        let failed = model.bearings().iter().filter(|b| b.damage() >= 1.);
        let mut mask = Vec::new();
        if simultaneous {
            for b in failed.rev() {
                self.crack(b, &mut mask, limit);
                if mask.len() == limit {
                    break;
                }
            }
        } else if let Some(b) = failed.max_by(|a, b| a.utilization.total_cmp(&b.utilization)) {
            self.crack(b, &mut mask, limit);
        }
        mask
    }

    fn crack(&self, b: &super::Bearing, mask: &mut Vec<(IVec3, FractureAction)>, limit: usize) {
        let cells = (self.config.crack)(b);
        let all = cells == b.contacts();
        mask.extend(
            cells
                .into_iter()
                .filter(|p| all || b.contacts().contains(p))
                .take(limit - mask.len())
                .map(|p| (p, FractureAction::Crush)),
        );
    }

    fn solve(&mut self, cx: &Tick) -> io::Result<()> {
        if cx.simultaneous && !self.forces.is_empty() {
            self.record_damage();
            self.staged_forces = self.forces.len();
        }
        let model = self.model.as_mut().unwrap();
        model.set_forces(
            cx.loads
                .iter()
                .filter(|h| h.grid == self.grid)
                .map(|h| (h.cell, DVec3::Z * h.force_n))
                .chain(self.forces.iter().copied()),
        )?;
        if cx.simultaneous {
            model.step_simultaneous(self.config.failure_seconds);
        } else {
            model.step(self.config.failure_seconds)?;
        }
        self.ongoing = model.bearings().iter().any(|b| b.utilization > 1.);
        Ok(())
    }

    fn commit_forces(&mut self) {
        self.forces.drain(..std::mem::take(&mut self.staged_forces));
    }

    pub(super) fn plan(&mut self, cx: &Tick) -> io::Result<()> {
        // Already loose bodies are published first. A transient load on
        // another pier must still reach the next supported snapshot.
        if !cx.simultaneous || self.model.as_ref().unwrap().loose().is_empty() {
            self.solve(cx)?;
            if !cx.simultaneous {
                self.forces.clear();
            }
        }
        let mask = self.mask(cx.budget.max_cut_cells, cx.fragment_group, cx.simultaneous);
        if mask.is_empty() {
            self.commit_forces();
            return Ok(());
        }
        self.ongoing = true;
        let config = self.config.clone();
        let pivot = cx.pivot;
        let limits = ChipLimits {
            cells: mask.len(),
            loose: 0,
            ..ChipLimits::default()
        };
        let plan = TerrainDemolition::new(cx.scene, self.grid, mask, limits)?;
        self.cut = Some(plan.prepare_async(move |cut, t| {
            cut.pieces
                .iter()
                .map(|p| Prepared::bake(p, t, &config, pivot))
                .collect()
        }));
        Ok(())
    }

    pub(super) fn publish(&mut self, cx: &mut Tick, id: StructureId) -> io::Result<()> {
        let Some((cut, prepared)) = self
            .cut
            .as_mut()
            .unwrap()
            .poll(cx.world, cx.scene, cx.paint, 2048)?
        else {
            return Ok(());
        };
        let mut release = Release {
            structure: id,
            cells: cut.dust.len(),
            dust: cut.dust,
            bodies: Vec::new(),
        };
        for p in prepared {
            let body = cx.world.spawn_voxels(
                p.position,
                self.transform.rotation,
                DVec3::ZERO,
                &p.shape,
                p.density,
            )?;
            release.cells += p.shape.count() as usize;
            release.bodies.push(Fallen {
                body,
                volume: p.volume,
                shape: p.shape,
                kg_per_cell: p.density,
            });
        }
        cx.out.push(release);
        self.commit_forces();
        self.clear();
        Ok(())
    }
}
