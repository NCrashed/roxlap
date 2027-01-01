//! Voxel flow and thermal machines. The machines use SI units and absolute
//! temperatures and pressures. The flow grid uses fixed-point cell volumes.
//!
//! The first model is a sealed alpha Stirling machine. A crank angle of zero
//! gives maximum volume at the hot end. The cold piston lags by a quarter turn.
//! See the Thermae demo for finite heat stores and a driven flywheel.

use std::f64::consts::TAU;
pub mod flow;
pub mod granular;
mod newcomen;
mod supply;
pub mod surge;
mod water;
pub use newcomen::{Newcomen, Phase, Stroke};
pub use supply::{SteamFlow, SteamSupply};
pub use water::{Saturation, saturated_water};

#[cfg(test)]
mod tests;

/// Equal cylinders, sinusoidal piston motion and an ideal regenerator.
#[derive(Clone, Copy, Debug)]
pub struct Stirling {
    mean: f64,
    amplitude: f64,
    regenerator: f64,
    charge: f64,
}

/// Instantaneous pressure law and cycle-averaged energy transfer at fixed
/// plate temperatures. Multiply the heat and work terms by signed revolutions.
/// Reverse rotation reverses all three transfers.
#[derive(Clone, Copy, Debug)]
pub struct Cycle {
    offset: f64,
    cosine: f64,
    sine: f64,
    hot: f64,
    cold: f64,
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.
}

impl Stirling {
    /// Cylinder minimum and maximum volumes and regenerator void in m³.
    /// The fixed gas charge is nR in J/K, e.g. reference pressure × volume / temperature.
    /// Returns None for non-positive or non-finite inputs or a non-positive stroke.
    #[must_use]
    pub fn new(min: f64, max: f64, regenerator: f64, charge: f64) -> Option<Self> {
        if min >= max || ![min, max, regenerator, charge].into_iter().all(positive) {
            return None;
        }
        let amplitude = (max - min) * 0.5;
        Some(Self {
            mean: min + amplitude,
            amplitude,
            regenerator,
            charge,
        })
    }

    /// Evaluate the ideal isothermal Schmidt cycle. Temperatures in kelvin.
    /// Returns None for invalid temperatures or a numerically singular cycle.
    #[must_use]
    pub fn cycle(self, hot: f64, cold: f64) -> Option<Cycle> {
        if ![hot, cold].into_iter().all(positive) {
            return None;
        }
        // Inverse log-mean regenerator temperature for a linear thermal profile.
        let inverse = if hot == cold {
            hot.recip()
        } else {
            ((hot - cold) / cold).ln_1p() / (hot - cold)
        };
        // 1/p = (Vh/Th + Vc/Tc + Vr/Tr) / nR.
        let offset =
            (self.mean * (hot.recip() + cold.recip()) + self.regenerator * inverse) / self.charge;
        let cosine = self.amplitude / (hot * self.charge);
        let sine = self.amplitude / (cold * self.charge);
        // Integrate p dV over a turn analytically. Each end transfers the
        // same entropy, so the shaft sees exactly the heat difference.
        let root = (offset * offset - cosine * cosine - sine * sine).sqrt();
        let entropy = TAU * self.charge * cosine * sine / (root * (offset + root));
        let cycle = Cycle {
            offset,
            cosine,
            sine,
            hot: entropy * hot,
            cold: entropy * cold,
        };
        [cycle.hot, cycle.cold]
            .into_iter()
            .all(positive)
            .then_some(cycle)
    }
}

impl Cycle {
    /// Absolute pressure in Pa at the given crank angle in radians.
    #[must_use]
    pub fn pressure_pa(self, angle: f64) -> f64 {
        let (s, c) = angle.sin_cos();
        (self.offset + self.cosine * c + self.sine * s).recip()
    }

    /// Heat drawn from the hot plate per forward revolution (J).
    #[must_use]
    pub fn hot_j(self) -> f64 {
        self.hot
    }

    /// Heat deposited at the cold plate per forward revolution (J).
    #[must_use]
    pub fn cold_j(self) -> f64 {
        self.cold
    }

    /// Net shaft work produced per forward revolution (J).
    #[must_use]
    pub fn work_j(self) -> f64 {
        self.hot - self.cold
    }
}
