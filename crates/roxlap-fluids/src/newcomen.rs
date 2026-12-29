//! Atmospheric beam pump with a batch boiler and direct water injection.
//! See docs/porting/PORTING-THERMAL-MACHINES.md for the control volumes.
use crate::{
    Saturation, saturated_water,
    water::{BOIL, FEED, HOT},
};

#[cfg(test)]
mod tests;

const ATM: f64 = 101_325.;
const DEAD: f64 = 0.0002;
const FULL: f64 = 0.0012;
const AIR: f64 = 0.004; // trapped air nR, J/K
const CAPACITY: f64 = 22. + 2.5 * AIR; // wall and trapped air, J/K
const COUNTERWEIGHT: f64 = 7500.; // all loads referred to the piston, Pa
const SPRAY: f64 = 0.015; // kg per charge

/// The boiler and the two cylinder valves run in sequence.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Phase {
    /// Heat a finite feed charge to saturation and boil it.
    Boiler,
    /// Admit steam and let the descending pump rod lift the piston.
    Return,
    /// Isolate the boiler and spray cold water into the cylinder.
    Inject,
    /// Atmospheric pressure drives the piston down against the pump.
    Power,
}

/// Integrated transfers for one complete bottom-to-bottom stroke.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct Stroke {
    /// Feedwater consumed by the boiler, kg.
    pub feed_kg: f64,
    /// Spray admitted from the cold header, kg.
    pub injected_kg: f64,
    /// Liquid discharged by the cylinder trap, kg.
    pub drained_kg: f64,
    /// Enthalpy leaving through the trap, J.
    pub drain_j: f64,
    /// Heat delivered to the boiler including feed preheating, J.
    pub heat_j: f64,
    /// Work against the hydraulic load, J.
    pub useful_j: f64,
    /// Net work dissipated in the dashpot and linkage, J.
    pub loss_j: f64,
}

impl Stroke {
    fn charge(cylinder: Cylinder) -> Self {
        Self {
            feed_kg: cylinder.feed(),
            injected_kg: 0.,
            drained_kg: 0.,
            drain_j: 0.,
            heat_j: 0.,
            useful_j: 0.,
            loss_j: 0.,
        }
    }

    /// Hydraulic work divided by heat delivered to the boiler.
    #[must_use]
    pub fn efficiency(self) -> f64 {
        self.useful_j / self.heat_j
    }

    fn drain(&mut self, mass: f64, state: Saturation) {
        self.drained_kg += mass;
        self.drain_j += mass * state.liquid_j_kg;
    }
}

#[derive(Clone, Copy, Debug)]
struct Cylinder {
    water: Saturation,
    volume: f64,
    mass: f64,
}

impl Cylinder {
    fn dry(water: Saturation, volume: f64) -> Self {
        Self {
            water,
            volume,
            mass: volume * water.vapour_kg_m3,
        }
    }

    // U = H - pV for vapour. The small liquid volume is neglected.
    fn energy(self) -> f64 {
        let w = self.water;
        let steam = self.volume * w.vapour_kg_m3;
        CAPACITY * w.kelvin + self.mass * w.liquid_j_kg + steam * (w.vapour_j_kg - w.liquid_j_kg)
            - w.pressure_pa * self.volume
    }

    fn pressure(self) -> f64 {
        self.water.pressure_pa + AIR * self.water.kelvin / self.volume
    }

    // Work done by saturated steam and trapped ideal air at the current
    // temperature. The gas re-equilibrates after each displacement.
    fn work(self, volume: f64) -> f64 {
        self.water.pressure_pa * (volume - self.volume)
            + AIR * self.water.kelvin * (volume / self.volume).ln()
    }

    fn equilibrate(&mut self, energy: f64) {
        let (mut lo, mut hi) = (FEED.kelvin, HOT.kelvin);
        for _ in 0..44 {
            let mid = lo.midpoint(hi);
            self.water = saturated_water(mid).unwrap();
            match self.energy().total_cmp(&energy) {
                std::cmp::Ordering::Less => lo = mid,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => break,
            }
        }
        debug_assert!((self.energy() - energy).abs() < 1e-7);
    }

    // Solve the open-system first law for the required steam charge.
    // Extra steam condenses while reheating the wet cylinder wall.
    fn feed(self) -> f64 {
        let hot = Self::dry(HOT, FULL);
        let returning = Self::dry(HOT, DEAD).work(FULL);
        let delta = hot.mass - self.mass;
        (hot.energy() - self.energy() + returning - delta * HOT.liquid_j_kg)
            / (BOIL.vapour_j_kg - HOT.liquid_j_kg)
    }
}

/// One-litre Newcomen reference pump. Advance at a fixed 120 Hz.
/// The piston is overdamped. The boiler, spray and load can stall independently.
#[derive(Clone, Debug)]
pub struct Newcomen {
    /// Supply heat from the firebox during the boiler phase.
    pub firing: bool,
    /// Permit water injection when the inlet closes.
    pub spraying: bool,
    /// Lock the beam, preventing motion in either direction.
    pub held: bool,
    /// Hydraulic load referred to piston area, Pa. Excess head stalls the stroke.
    pub load_pa: u32,
    phase: Phase,
    cylinder: Cylinder,
    stroke: Stroke,
}

impl Default for Newcomen {
    fn default() -> Self {
        let cylinder = Cylinder::dry(FEED, DEAD);
        Self {
            firing: true,
            spraying: true,
            held: false,
            load_pa: 45_000,
            phase: Phase::Boiler,
            cylinder,
            stroke: Stroke::charge(cylinder),
        }
    }
}

impl Newcomen {
    /// Duration of one tick, seconds.
    pub const STEP: f64 = 1. / 120.;

    /// Current boiler or cylinder operation.
    #[must_use]
    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Normalized piston height, zero at bottom dead centre.
    #[must_use]
    pub fn piston(&self) -> f64 {
        (self.cylinder.volume - DEAD) / (FULL - DEAD)
    }

    /// Absolute pressure below the piston including residual air, Pa.
    #[must_use]
    pub fn pressure_pa(&self) -> f64 {
        self.cylinder.pressure()
    }

    /// Feed temperature with constant mean liquid heat capacity, K.
    #[must_use]
    pub fn boiler_kelvin(&self) -> f64 {
        let sensible = self.stroke.feed_kg * (BOIL.liquid_j_kg - FEED.liquid_j_kg);
        FEED.kelvin + (BOIL.kelvin - FEED.kelvin) * (self.stroke.heat_j / sensible).min(1.)
    }

    /// Progress of boiling after preheat, from liquid (0) to vapour (1).
    #[must_use]
    pub fn boiled(&self) -> f64 {
        let specific = self.stroke.heat_j / self.stroke.feed_kg;
        let latent = specific - (BOIL.liquid_j_kg - FEED.liquid_j_kg);
        (latent / (BOIL.vapour_j_kg - BOIL.liquid_j_kg)).clamp(0., 1.)
    }

    /// Advance one tick. Only a completed power stroke publishes a ledger.
    pub fn tick(&mut self) -> Option<Stroke> {
        match self.phase {
            Phase::Boiler if self.firing => self.boil(),
            Phase::Return if !self.held => self.admit(),
            Phase::Inject if self.spraying => self.inject(),
            Phase::Power if !self.held => return self.pump(),
            _ => {}
        }
        None
    }

    fn boil(&mut self) {
        let required = self.stroke.feed_kg * (BOIL.vapour_j_kg - FEED.liquid_j_kg);
        let heat = (700. - self.boiler_kelvin()) * 7.5 * Self::STEP;
        self.stroke.heat_j = (self.stroke.heat_j + heat).min(required);
        if self.stroke.heat_j == required {
            let added = Cylinder::dry(HOT, FULL).mass - self.cylinder.mass;
            self.stroke.drain(self.stroke.feed_kg - added, HOT);
            self.cylinder = Cylinder::dry(HOT, DEAD);
            self.phase = Phase::Return;
        }
    }

    // Linear hydraulic resistance, flow in m³/s per pascal.
    fn displacement(pressure: f64) -> f64 {
        pressure.max(0.) * 1.0e-7 * Self::STEP
    }

    fn admit(&mut self) {
        let rise = Self::displacement(self.pressure_pa() - ATM + COUNTERWEIGHT);
        let v = (self.cylinder.volume + rise).min(FULL);
        self.stroke.loss_j +=
            self.cylinder.work(v) - (ATM - COUNTERWEIGHT) * (v - self.cylinder.volume);
        self.cylinder = Cylinder::dry(HOT, v);
        if v == FULL {
            self.phase = Phase::Inject;
        }
    }

    fn inject(&mut self) {
        let dose = (0.03 * Self::STEP).min(SPRAY - self.stroke.injected_kg);
        let energy = self.cylinder.energy() + dose * FEED.liquid_j_kg;
        self.stroke.injected_kg += dose;
        self.cylinder.mass += dose;
        self.cylinder.equilibrate(energy);
        if self.stroke.injected_kg == SPRAY {
            self.phase = Phase::Power;
        }
    }

    fn pump(&mut self) -> Option<Stroke> {
        let load = f64::from(self.load_pa);
        let head = ATM - COUNTERWEIGHT - load;
        let drop = Self::displacement(head - self.pressure_pa());
        let v = (self.cylinder.volume - drop).max(DEAD);
        let swept = self.cylinder.volume - v;
        if swept == 0. {
            return None;
        }
        let work = self.cylinder.work(v);
        self.stroke.useful_j += load * swept;
        self.stroke.loss_j += head * swept + work;
        let energy = self.cylinder.energy() - work;
        self.cylinder.volume = v;
        self.cylinder.equilibrate(energy);
        if v > DEAD {
            return None;
        }

        let residual = Cylinder::dry(self.cylinder.water, DEAD);
        self.stroke
            .drain(self.cylinder.mass - residual.mass, residual.water);
        self.cylinder = residual;
        let next = Stroke::charge(residual);
        self.phase = Phase::Boiler;
        Some(std::mem::replace(&mut self.stroke, next))
    }
}
