//! Fractional storage at the boundary of an ambient-temperature fluid world.
use super::{FluidWorld, Pos, Species};

/// A single open surface. Heights increase upwards from a shared local
/// datum, in [super::FULL] quanta per cell. The floor can move between
/// transfers. The 3D domain owns only the water still on its side of a port.
#[derive(Clone, Debug)]
pub struct WaterColumn {
    floor: u32,
    ceiling: u32,
    depth: u32,
}

impl WaterColumn {
    /// Start empty. The ceiling can also be the underside of a sealed lid.
    #[must_use]
    pub fn new(floor: u32, ceiling: u32) -> Option<Self> {
        (floor <= ceiling).then_some(Self {
            floor,
            ceiling,
            depth: 0,
        })
    }
    /// Elevation of the solid bed.
    #[must_use]
    pub fn floor(&self) -> u32 {
        self.floor
    }
    /// Absolute surface elevation.
    #[must_use]
    pub fn level(&self) -> u32 {
        self.floor + self.depth
    }
    /// Mobile volume per unit area.
    #[must_use]
    pub fn depth(&self) -> u32 {
        self.depth
    }
    /// Remaining capacity including fractional cells.
    #[must_use]
    pub fn room(&self) -> u32 {
        self.ceiling - self.level()
    }
    /// Reject a squeeze until its owner has routed the displaced volume.
    pub fn set_floor(&mut self, floor: u32) -> bool {
        if floor > self.ceiling - self.depth {
            return false;
        }
        self.floor = floor;
        true
    }
    /// Add up to the available capacity and return the accepted volume.
    pub fn pour(&mut self, budget: u32) -> u32 {
        let q = budget.min(self.room());
        self.depth += q;
        q
    }
    /// Export up to the mobile volume.
    pub fn take(&mut self, budget: u32) -> u32 {
        let q = budget.min(self.depth);
        self.depth -= q;
        q
    }
    /// Accepted volume for one downhill face before moving either endpoint.
    #[must_use]
    pub fn discharge(&self, to: &Self, budget: u32) -> u32 {
        let head = self.level().saturating_sub(to.level());
        (head / 2).min(self.depth).min(to.room()).min(budget)
    }
    /// Equalize towards a lower surface, respecting both boundaries.
    pub fn flow_to(&mut self, to: &mut Self, budget: u32) -> u32 {
        let q = self.discharge(to, budget);
        to.pour(self.take(q))
    }
    /// Feed from one aligned 3D port. Reject hot imports to preserve heat.
    pub fn feed(&mut self, world: &mut FluidWorld, p: Pos, budget: u32) -> u32 {
        if world.temperature_c(p) != Some(20.) {
            return 0;
        }
        self.pour(world.take(p, Species::Water, budget.min(self.room())))
    }
    /// Return ambient water. A closed or full port takes nothing.
    pub fn release(&mut self, world: &mut FluidWorld, p: Pos, budget: u32) -> u32 {
        self.take(world.add(p, Species::Water, budget.min(self.depth)))
    }
}
