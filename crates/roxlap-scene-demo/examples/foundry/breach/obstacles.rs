//! A single moving-solid transaction for the whole court. The worker
//! owns the last committed mask. Physics sends immutable poses and shapes.
mod raster;
use super::{FluidWorld, Pos, WaterJet, io, layout};
use glam::{DQuat, DVec3};
use roxlap_fluids::flow::{FULL, JetImpact, MoveFailure};
use roxlap_physics::{BodyId, PhysicsWorld, VoxelShape};
use std::{collections::BTreeSet, sync::Arc};

pub(super) type Cells = BTreeSet<Pos>;
pub(super) struct Push(BodyId, JetImpact);

impl Push {
    pub fn apply(self, world: &mut PhysicsWorld) -> io::Result<()> {
        let Self(id, hit) = self;
        let size = f64::from(layout::SIZE);
        let point = DVec3::from_array(layout::origin([0; 3]).map(f64::from))
            + DVec3::from_array(hit.point) * size;
        let velocity = DVec3::from_array(hit.velocity) * size;
        let mass = 1000. * (size / layout::UNITS_PER_METRE).powi(3) * f64::from(hit.water)
            / f64::from(FULL);
        world.strike_with_parcel(id, point, velocity, mass)?;
        Ok(())
    }
}

#[derive(Clone)]
pub(super) struct Solid {
    pub id: BodyId,
    pub position: DVec3,
    pub rotation: DQuat,
    pub shape: VoxelShape,
}

#[derive(Default)]
pub(super) struct Obstacles {
    pub mask: Arc<Cells>,
    raster: raster::Raster,
}

impl Obstacles {
    pub fn restore(w: &FluidWorld) -> Self {
        Self {
            mask: Arc::new(layout::domain().filter(|&p| w.is_solid(p)).collect()),
            ..Self::default()
        }
    }

    // Survey permanent tunnels with the transient occupancy lifted.
    // These cells were empty, so reapplying them cannot displace water.
    pub fn without_mask<T>(
        &self,
        w: &mut FluidWorld,
        f: impl FnOnce(&mut FluidWorld) -> io::Result<T>,
    ) -> io::Result<T> {
        let empty = Cells::new();
        w.move_solid(&self.mask, &empty, 0).map_err(invalid)?;
        let result = f(w);
        w.move_solid(&empty, &self.mask, 0).map_err(invalid)?;
        result
    }

    pub fn pushes(&self, hits: Vec<JetImpact>) -> Vec<Push> {
        hits.into_iter()
            .filter_map(|hit| Some(Push(*self.raster.owners.get(&hit.solid)?, hit)))
            .collect()
    }

    pub fn update(
        &mut self,
        w: &mut FluidWorld,
        bodies: &[Solid],
        jets: &mut Vec<WaterJet>,
    ) -> io::Result<Vec<JetImpact>> {
        let mut next = self.raster.capture(w, bodies, &self.mask);
        if next == *self.mask {
            return Ok(Vec::new());
        }
        let hits = intercept(w, jets, &mut next);
        if let Err(e) = w.move_solid(&self.mask, &next, raster::CAPACITY) {
            match e.reason {
                MoveFailure::SearchLimit | MoveFailure::NoRoom => {
                    // Rapier has already moved. Drop stale cells now and
                    // retry the rejected additions from the next snapshot.
                    next.retain(|p| self.mask.contains(p));
                    w.move_solid(&self.mask, &next, 0).map_err(invalid)?;
                }
                _ => return Err(invalid(e)),
            }
        }
        self.mask = Arc::new(next);
        Ok(hits)
    }
}

fn invalid(e: roxlap_fluids::flow::RejectedMove) -> io::Error {
    io::Error::other(format!("inconsistent dam occupancy: {:?}", e.reason))
}

fn intercept(w: &mut FluidWorld, jets: &mut Vec<WaterJet>, next: &mut Cells) -> Vec<JetImpact> {
    let mut hits = Vec::new();
    for jet in jets.iter_mut() {
        let at = jet.segment()[1].map(|x| x.floor() as i32);
        if next.contains(&at) {
            hits.extend(jet.land(w));
        }
    }
    jets.retain(|jet| jet.water() > 0);
    // Keep an incompletely deposited parcel's landing cell accessible.
    for jet in jets {
        next.remove(&jet.segment()[1].map(|x| x.floor() as i32));
    }
    hits
}

#[cfg(test)]
mod tests;
