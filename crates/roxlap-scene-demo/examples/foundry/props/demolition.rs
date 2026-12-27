//! Fire all eight pre-placed charges as one structural edit.
use super::{
    DVec3, IVec3, PhysicsWorld, Works, io,
    stonework::{EAST, WEST},
};
use roxlap_physics::{ChipLimits, FractureAction, TerrainChipping, TerrainDemolition};
use roxlap_scene::{GridId, Scene};

const VISITS: usize = 2048;
const HEIGHT: i32 = 143;

// Centre and half-widths of the two stone columns, two bell uprights and
// four timber bridge posts. Cut the load-bearing core at each point.
const CHARGES: [(i32, i32, i32, i32); 8] = [
    (WEST, -56, 4, 3),
    (EAST, -56, 4, 3),
    (-80, -62, 2, 2),
    (-80, -26, 2, 2),
    (-54, -22, 3, 3),
    (-54, 22, 3, 3),
    (54, -22, 3, 3),
    (54, 22, 3, 3),
];

// Crush the top and bottom layer so splinters cannot prop up the beam.
// The narrower bell posts split into four long splinters.
fn split(x: i32, y: i32, z: i32, width: i32) -> FractureAction {
    if z.abs() == 5 || x == 0 || y == 0 || (width > 2 && z == 0) {
        FractureAction::Crush
    } else {
        FractureAction::Detach(0)
    }
}

fn mask() -> Vec<(IVec3, FractureAction)> {
    let mut cells = Vec::new();
    for (x, y, w, d) in CHARGES {
        for dx in -w..=w {
            for dy in -d..=d {
                for dz in -5_i32..=5 {
                    let action = split(dx, dy, dz, w);
                    cells.push((IVec3::new(x + dx, y + dy, HEIGHT + dz), action));
                }
            }
        }
    }
    cells
}

fn prepare(scene: &Scene, id: GridId, limits: ChipLimits) -> io::Result<TerrainDemolition> {
    let limits = ChipLimits {
        cells: 4096,
        search: 4 * limits.loose,
        ..limits
    };
    Ok(TerrainDemolition::new(scene, id, mask(), limits)?.with_support(|p| p.z >= 160))
}

fn nearest(p: IVec3) -> usize {
    CHARGES
        .iter()
        .enumerate()
        .min_by_key(|(_, (x, y, _, _))| (x - p.x).pow(2) + (y - p.y).pow(2))
        .unwrap()
        .0
}

fn center(index: usize) -> DVec3 {
    let (x, y, _, _) = CHARGES[index];
    IVec3::new(x, y, HEIGHT).as_dvec3() + DVec3::splat(0.5)
}

fn launch(at: IVec3) -> (DVec3, DVec3) {
    let from = center(nearest(at));
    let offset = at.as_dvec3() + DVec3::splat(0.5) - from;
    (from, offset.with_z(offset.z * 0.06).normalize_or_zero())
}

impl Works {
    fn blast_dust(
        &mut self,
        cells: Vec<roxlap_physics::TerrainVoxel>,
        transform: roxlap_scene::GridTransform,
    ) {
        if let Some(dust) = &mut self.dust {
            let mut clouds = [const { Vec::new() }; CHARGES.len()];
            for cell in cells {
                clouds[nearest(cell.at)].push(cell);
            }
            for (i, cells) in clouds.iter().enumerate() {
                dust.emit(cells, center(i), transform, false);
            }
        }
    }

    pub fn demolish(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        chips: &TerrainChipping,
        trigger: bool,
    ) -> io::Result<()> {
        if !trigger && self.demolition.is_none() {
            return Ok(());
        }
        let id = scene.grids().next().unwrap().0;
        // A shot or an edit during the countdown can change a support.
        // Re-evaluate the same charges against the new terrain.
        if self
            .demolition
            .as_ref()
            .is_none_or(|job| !job.is_current(scene))
        {
            let batch = self.chip_batch(self.backend);
            self.demolition = Some(
                prepare(scene, id, chips.limits)?
                    .prepare_async(move |cut, t| batch.prepare(&cut.pieces, t, 3.))
                    .prioritized(),
            );
        }
        let job = self.demolition.as_mut().unwrap();
        let Some((cut, prepared)) = job.poll(world, scene, &chips.materials, VISITS)? else {
            return Ok(());
        };
        self.demolition = None;
        let g = scene.grid(id).unwrap();
        self.blast_dust(cut.dust, g.transform);
        self.eject(world, g.transform, cut.pieces, prepared, launch)?;
        self.release_mounts(world, g);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn charge_leaves_clearance_but_keeps_thin_splinters_long() {
        for z in [-5, 5] {
            assert_eq!(split(1, 1, z, 2), FractureAction::Crush);
        }
        assert_eq!(split(1, 0, 2, 2), FractureAction::Crush);
        assert_eq!(split(0, 1, 1, 3), FractureAction::Crush);
        assert_eq!(split(1, 1, 0, 3), FractureAction::Crush);
        assert_eq!(split(1, 1, 0, 2), FractureAction::Detach(0));
        assert_eq!(split(1, 1, 4, 3), FractureAction::Detach(0));
    }
}
