//! Low-pressure saturated boiler with a regulated steam main. The vessel,
//! steam chest and engine exchange measured parcels at 120 Hz.
use crate::{
    Saturation, saturated_water,
    water::{BOIL, FEED, HOT},
};

const SPACE: f64 = 0.0004; // fixed steam space in m³, neglecting liquid displacement
const WALL: f64 = 12.; // shell heat capacity, J/K
const RESERVE: f64 = 0.002;
const RESTART: f64 = 0.005;
const CAPACITY: f64 = 0.018;
const DELIVERY: f64 = 0.94; // fraction still vapour after the line trap
const MAX_K: f64 = 383.15;

/// Boundary transfers in one [`SteamSupply::tick`]. All amounts are positive.
/// Feed enters at 20 °C. Delivered steam and line condensate leave at 105 °C.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SteamFlow {
    /// Cold make-up water received, kg.
    pub feed_kg: f64,
    /// Burner heat actually accepted by the vessel, J.
    pub heat_j: f64,
    /// Steam available to the consumer, kg.
    pub delivered_kg: f64,
    /// Condensate discharged by the steam line trap, kg.
    pub drain_kg: f64,
    /// Heat rejected by the regulator and the line, J.
    pub line_loss_j: f64,
    /// Steam discharged by the safety valve, kg.
    pub relief_kg: f64,
    /// Steam lost downstream of the main valve, kg.
    pub leak_kg: f64,
    /// Combined enthalpy of both atmospheric discharges, J.
    pub vent_j: f64,
}

// U = H - pV, plus the shell. The headspace contains saturated water vapour
// even at a cold start. Feedwater and the exit ports carry enthalpy.
fn energy(mass: f64, w: Saturation) -> f64 {
    let vapour = SPACE * w.vapour_kg_m3;
    WALL * (w.kelvin - FEED.kelvin)
        + mass * w.liquid_j_kg
        + vapour * (w.vapour_j_kg - w.liquid_j_kg)
        - w.pressure_pa * SPACE
}

// Independent latches. Closing the main never disables the relief port.
#[derive(Clone, Debug, Default)]
struct Protection {
    relieving: bool,
    low: bool,
}

/// A finite, well-mixed steam drum. Use standalone or via [`crate::Newcomen::continuous`].
/// The fixed steam space assumes a wet boiler. A low-water trip protects
/// the last 2 g of the 18 g charge. Automatic feed is an external cold header.
#[derive(Clone, Debug)]
pub struct SteamSupply {
    /// Enable the rate-limited automatic make-up valve.
    pub feed_open: bool,
    /// Open the stop valve between the drum and the steam main.
    pub valve_open: bool,
    /// A broken main vents instead of feeding the consumer.
    pub ruptured: bool,
    mass: f64,
    energy: f64,
    water: Saturation,
    protection: Protection,
    last: SteamFlow,
}

impl Default for SteamSupply {
    fn default() -> Self {
        Self {
            feed_open: true,
            valve_open: true,
            ruptured: false,
            mass: CAPACITY,
            energy: energy(CAPACITY, FEED),
            water: FEED,
            protection: Protection::default(),
            last: SteamFlow::default(),
        }
    }
}

impl SteamSupply {
    /// Fixed duration of one step, seconds.
    pub const STEP: f64 = 1. / 120.;

    /// Total vessel inventory including saturated vapour, kg.
    #[must_use]
    pub fn mass_kg(&self) -> f64 {
        self.mass
    }
    /// Liquid in the sight glass, kg.
    #[must_use]
    pub fn liquid_kg(&self) -> f64 {
        self.mass - SPACE * self.water.vapour_kg_m3
    }
    /// Sight glass reading as a fraction of the full 18 g charge.
    #[must_use]
    pub fn level(&self) -> f64 {
        self.liquid_kg() / CAPACITY
    }
    /// Internal energy including the metal shell, J.
    #[must_use]
    pub fn energy_j(&self) -> f64 {
        self.energy
    }
    /// Equilibrium temperature of the water and steam, K.
    #[must_use]
    pub fn kelvin(&self) -> f64 {
        self.water.kelvin
    }
    /// Absolute pressure of the saturated steam, Pa.
    #[must_use]
    pub fn pressure_pa(&self) -> f64 {
        self.water.pressure_pa
    }
    /// True while the low-water trip inhibits the burner and main.
    #[must_use]
    pub fn low_water(&self) -> bool {
        self.protection.low
    }
    /// The most recent step's transfers, also available on a connected pump.
    #[must_use]
    pub fn last(&self) -> SteamFlow {
        self.last
    }

    fn equilibrate(&mut self) {
        self.water = crate::water::equilibrium(MAX_K, self.energy, |w| energy(self.mass, w));
    }

    fn charge(&mut self, firing: bool, flow: &mut SteamFlow) {
        if self.feed_open {
            flow.feed_kg = (CAPACITY - self.mass).min(0.0008 * Self::STEP);
            self.mass += flow.feed_kg;
            self.energy += flow.feed_kg * FEED.liquid_j_kg;
        }
        if self.mass >= RESTART {
            self.protection.low = false;
        }
        if firing && !self.protection.low {
            let room = energy(self.mass, saturated_water(MAX_K).unwrap()) - self.energy;
            flow.heat_j = room.clamp(0., 1650. * Self::STEP);
            self.energy += flow.heat_j;
        }
        if flow.heat_j != 0. || flow.feed_kg != 0. {
            self.equilibrate();
        }
    }

    // At a fixed final pressure, U is affine in the remaining mass. Solve
    // U - dm*h_out >= U_floor(m - dm) before touching either ledger.
    fn draw(&mut self, request: f64, floor: Saturation) -> f64 {
        let available = (self.energy - energy(self.mass, floor)).max(0.);
        let cost = self.water.vapour_j_kg - floor.liquid_j_kg;
        let drawn = request.min(available / cost).min(self.mass - RESERVE);
        self.mass -= drawn;
        self.energy -= drawn * self.water.vapour_j_kg;
        drawn
    }

    fn main(&mut self, demand: f64, f: &mut SteamFlow) {
        if !self.valve_open || self.protection.low {
            return;
        }
        if self.ruptured {
            f.leak_kg = self.draw(0.002 * Self::STEP, HOT);
        } else if demand.is_finite() && demand > 0. {
            let requested = (demand / DELIVERY).min(0.0016 * Self::STEP);
            let parcel = self.draw(requested, BOIL);
            f.delivered_kg = (parcel * DELIVERY).min(demand);
            f.drain_kg = parcel - f.delivered_kg;
            f.line_loss_j = parcel * (self.water.vapour_j_kg - BOIL.vapour_j_kg)
                + f.drain_kg * (BOIL.vapour_j_kg - BOIL.liquid_j_kg);
        }
    }

    /// Advance the drum, including during idle strokes. Request up to
    /// `demand_kg` of regulated steam this step. Invalid demand closes
    /// the consumer port. A rupture and the safety valve remain independent.
    pub fn tick(&mut self, firing: bool, demand_kg: f64) -> SteamFlow {
        let mut f = SteamFlow::default();
        self.charge(firing, &mut f);
        // Safety lift at 108 °C and reseat at 105 °C, before the main.
        if self.water.kelvin >= 381.15 {
            self.protection.relieving = true;
        }
        if self.protection.relieving {
            f.relief_kg = self.draw(0.0015 * Self::STEP, BOIL);
        }
        self.main(demand_kg, &mut f);
        f.vent_j = (f.leak_kg + f.relief_kg) * self.water.vapour_j_kg;
        if f.vent_j != 0. || f.delivered_kg != 0. {
            self.equilibrate();
        }
        self.protection.relieving &= self.energy > energy(self.mass, BOIL);
        self.protection.low |= self.mass <= RESERVE;
        self.last = f;
        f
    }
}

#[cfg(test)]
mod tests;
