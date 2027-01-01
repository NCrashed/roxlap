//! Local isothermal bank. Packed grains, pore water and the moving
//! suspension have separate owners, even in a partly filled layer.
mod current;
pub use current::{BankFlow, Outfall};

use super::FULL;
use crate::flow::{FULL as CELL, FluidWorld, Pos, Species, WaterColumn};

/// Per-tick gameplay rates in volume quanta. Choose one pitch and tick
/// rate for the entire patch.
#[derive(Clone, Copy, Debug)]
pub struct Soil {
    /// Maximum infiltration per site and seepage per face.
    pub permeability: u32,
    /// Maximum surface discharge per face.
    pub discharge: u32,
    /// Minimum accepted discharge that can detach grains.
    pub shear: u32,
    /// Maximum grains settling per calm tick.
    pub settling: u32,
}
impl Default for Soil {
    fn default() -> Self {
        Self {
            permeability: CELL / 128,
            discharge: CELL / 3,
            shear: CELL / 32,
            settling: FULL / 128,
        }
    }
}

/// A metered export. Both fields are volumes in 1/65,536 cell units.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Runoff {
    /// Liquid only.
    pub water: u32,
    /// Solid grain volume carried by the liquid.
    pub sediment: u32,
}

fn packed(volume: u32) -> u32 {
    (u64::from(volume) * 5 / 8) as u32
}
fn bulk(solid: u32) -> u32 {
    (u64::from(solid) * 8).div_ceil(5) as u32
}

/// A unit-area patch over impermeable rock. Use one face pass (seepage,
/// runoff, slumping) and then [Self::finish] once per bank per tick.
/// Visit each face in the downhill direction for that process. An omitted
/// face is sealed. Elevations increase upwards.
#[derive(Clone, Debug)]
pub struct Bank {
    surface: WaterColumn,
    sand: u32,
    pores: u32,
    silt: u32,
    traffic: u32,
}
impl Bank {
    /// Empty patch between a fixed base and an upper capacity limit.
    #[must_use]
    pub fn new(rock: u32, ceiling: u32) -> Option<Self> {
        Some(Self {
            surface: WaterColumn::new(rock, ceiling)?,
            sand: 0,
            pores: 0,
            silt: 0,
            traffic: 0,
        })
    }
    /// Surface elevation, bed elevation and total mobile depth (including silt).
    #[must_use]
    pub fn surface(&self) -> &WaterColumn {
        &self.surface
    }
    /// Solid volume in the bed.
    #[must_use]
    pub fn sand(&self) -> u32 {
        self.sand
    }
    /// Solid volume in suspension.
    #[must_use]
    pub fn suspended(&self) -> u32 {
        self.silt
    }
    /// Water stored between grains.
    #[must_use]
    pub fn pores(&self) -> u32 {
        self.pores
    }
    /// Water above the bed, excluding suspended solids.
    #[must_use]
    pub fn water(&self) -> u32 {
        self.surface.depth() - self.silt
    }
    fn capacity(&self) -> u32 {
        bulk(self.sand) - self.sand
    }
    /// Fraction of connected pore volume filled with water.
    #[must_use]
    pub fn saturation(&self) -> f32 {
        self.pores as f32 / self.capacity().max(1) as f32
    }
    fn rock(&self) -> u32 {
        self.surface.floor() - bulk(self.sand)
    }
    /// Hydraulic head of the wetted portion of the bed.
    #[must_use]
    pub fn table(&self) -> u32 {
        if self.pores == self.capacity() {
            return self.surface.level();
        }
        self.rock() + (u64::from(self.pores) * 8 / 3) as u32
    }
    /// Add clear surface water.
    pub fn pour(&mut self, q: u32) -> u32 {
        self.surface.pour(q)
    }
    /// Capped transfer from a 3D cistern.
    pub fn feed(&mut self, world: &mut FluidWorld, p: Pos, limit: u32) -> u32 {
        self.surface.feed(world, p, limit)
    }
    /// Filtered drain to a 3D port. Grains stay behind.
    pub fn drain_to(&mut self, world: &mut FluidWorld, p: Pos, limit: u32) -> u32 {
        let free = self.surface.release(world, p, limit.min(self.water()));
        let pore = world.add(p, Species::Water, (limit - free).min(self.pores));
        self.pores -= pore;
        self.stranded();
        free + pore
    }
    /// Place dry solid volume, rejecting any excess at a sealed ceiling.
    pub fn deposit(&mut self, q: u32) -> u32 {
        let room = packed(bulk(self.sand) + self.surface.room()) - self.sand;
        let n = room.min(q);
        let floor = self.rock() + bulk(self.sand + n);
        assert!(self.surface.set_floor(floor));
        self.sand += n;
        n
    }
    /// Excavate solid volume. Any water denied pore space resurfaces.
    pub fn dig(&mut self, q: u32) -> u32 {
        let n = self.sand.min(q);
        let floor = self.rock() + bulk(self.sand - n);
        self.sand -= n;
        assert!(self.surface.set_floor(floor));
        let expelled = self.pores.saturating_sub(self.capacity());
        self.pores -= expelled;
        self.pour(expelled);
        n
    }
    // A capillary bridge is strongest at intermediate saturation.
    fn cohesion(&self) -> u32 {
        let x = self.saturation();
        (4. * x * (1. - x) * CELL as f32) as u32
    }
    /// Relax a steep bank. Returns the solid volume that actually slid.
    pub fn slump_to(&mut self, to: &mut Self) -> u32 {
        let drop = self.surface.floor().saturating_sub(to.surface.floor());
        let excess = drop.saturating_sub(CELL * 2 / 3 + self.cohesion() / 2);
        self.dig(to.deposit(self.sand.min(packed(excess / 2))))
    }
    /// Seep through connected pores, or emerge at an exposed lower face.
    /// No suspended grains pass through this filter.
    pub fn seep_to(&mut self, to: &mut Self, limit: u32) -> u32 {
        let head = self.table().saturating_sub(to.table());
        let q = (head / 8).min(limit).min(self.pores);
        let space = to.capacity() - to.pores;
        let n = if space > 0 {
            to.pores += q.min(space);
            q.min(space)
        } else {
            to.pour(q)
        };
        self.pores -= n;
        n
    }
    /// Remove a mixed outfall, carrying only its fraction of the suspension.
    pub fn withdraw(&mut self, limit: u32) -> Runoff {
        let depth = self.surface.depth();
        let q = self.surface.take(limit);
        let sediment = (u64::from(q) * u64::from(self.silt) / u64::from(depth.max(1))) as u32;
        self.silt -= sediment;
        self.stranded();
        Runoff {
            water: q - sediment,
            sediment,
        }
    }
    fn entrain(&mut self, flux: u32, soil: Soil) {
        let shear = soil.shear.saturating_add(self.cohesion() / 32);
        let load = (self.water() / 5).saturating_sub(self.silt);
        let grains = self.dig(load.min(flux.saturating_sub(shear) / 12));
        self.silt += self.pour(grains);
    }
    /// Sweep one downhill face. Only accepted flow can lift sand. The
    /// available head changes as unsaturated pores open, so recheck it.
    pub fn runoff_to(&mut self, to: &mut Self, soil: Soil) -> Runoff {
        let q = self.surface.discharge(&to.surface, soil.discharge);
        if q == 0 {
            return Runoff::default();
        }
        self.entrain(q, soil);
        let flux = self.withdraw(self.surface.discharge(&to.surface, q));
        let moved = flux.water + flux.sediment;
        to.pour(moved);
        to.silt += flux.sediment;
        self.traffic = self.traffic.max(moved);
        to.traffic = to.traffic.max(moved);
        flux
    }
    fn settle(&mut self, n: u32) {
        let floor = self.rock() + bulk(self.sand + n);
        let pores = floor - self.surface.floor() - n;
        let absorbed = pores.min(self.water());
        self.surface.take(n + absorbed);
        self.pores += absorbed;
        self.silt -= n;
        self.sand += n;
        assert!(self.surface.set_floor(floor));
    }
    fn stranded(&mut self) {
        // At least one volume of carrier per solid volume in transit.
        // This leaves room to re-pack all of it even beneath a lid.
        if self.silt > self.water() {
            self.settle(self.silt);
        }
    }
    /// Infiltrate once per tick, then settle the load as the current dies.
    pub fn finish(&mut self, soil: Soil) {
        let n = soil
            .permeability
            .min(self.capacity() - self.pores)
            .min(self.water());
        self.pores += self.surface.take(n);
        self.stranded();
        if self.traffic <= soil.shear {
            self.settle(self.silt.min(soil.settling));
        }
        self.traffic = 0;
    }
}
