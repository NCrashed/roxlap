//! Two finite heat stores coupled by an ideal machine and a damped flywheel.
use roxlap_fluids::{Cycle, Stirling};
use std::f64::consts::TAU;

#[cfg(test)]
mod tests;

pub const STEP: f64 = roxlap_fluids::Newcomen::STEP;
pub const MELT: f64 = 273.15;
const ROOM: f64 = 300.;
const CAPACITY: f64 = 7.; // hot plate, J/K
const INERTIA: f64 = 0.32; // kg m²
const FUSION: f64 = 334.; // joules to melt the one-gram sample

/// Joules relative to one gram of liquid at the melting point.
pub struct Sample(f64);

impl Sample {
    pub fn kelvin(&self) -> f64 {
        MELT + self.0.max(0.) / 4.18 + (self.0 + FUSION).min(0.) / 2.1
    }
    pub fn frozen(&self) -> f64 {
        (-self.0 / FUSION).clamp(0., 1.)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Heat,
    Coast,
    Cool,
}

/// Net change in the sample and positive drive work since engaging the cooler.
#[derive(Default)]
pub struct Cooling {
    net: f64,
    motor: f64,
}

impl Cooling {
    pub fn cop(&self) -> Option<f64> {
        if self.motor > 0. && self.net > 0. {
            Some(self.net / self.motor)
        } else {
            None
        }
    }
}

pub struct Bench {
    pub cooling: Cooling,
    machine: Stirling,
    pub mode: Mode,
    pub brake: bool,
    pub hot: f64,
    pub sample: Sample,
    pub speed: f64,
    pub angle: f64,
}

impl Default for Bench {
    fn default() -> Self {
        Self {
            cooling: Cooling::default(),
            machine: Stirling::new(1e-4, 5e-4, 1e-4, 70. / ROOM).unwrap(),
            mode: Mode::Heat,
            brake: false,
            hot: 450.,
            sample: Sample((ROOM - MELT) * 4.18),
            speed: 0.,
            angle: 0.,
        }
    }
}

impl Bench {
    pub fn cycle(&self) -> Cycle {
        self.machine
            .cycle(self.hot, self.sample.kelvin())
            .expect("positive finite plate temperatures")
    }

    /// The implicit midpoint speed gives the exact kinetic energy change
    /// for the work of the gas, motor and viscous load on this step.
    pub fn step(&mut self) -> f64 {
        let c = self.cycle();
        let motor = if self.mode == Mode::Cool { -2.15 } else { 0. };
        let drag = if self.brake { 1.5 } else { 0.27 };
        let torque = c.work_j() / TAU + motor;
        let mid = (INERTIA * self.speed + 0.5 * STEP * torque) / (INERTIA + 0.5 * STEP * drag);
        let turn = mid * STEP;
        self.angle = (self.angle + turn).rem_euclid(TAU);
        self.speed = 2. * mid - self.speed;

        let source = if self.mode == Mode::Heat { 450. } else { ROOM };
        let conductance = if self.mode == Mode::Cool { 0.16 } else { 2.5 };
        let heat = (source - self.hot) * 4. * STEP;
        let leak = (ROOM - self.sample.kelvin()) * conductance * STEP;
        self.hot += (heat - c.hot_j() * turn / TAU) / CAPACITY;
        let into_sample = leak + c.cold_j() * turn / TAU;
        self.sample.0 += into_sample;
        if self.mode == Mode::Cool {
            self.cooling.motor += (motor * turn).max(0.);
            self.cooling.net -= into_sample;
        } else {
            self.cooling = Cooling::default();
        }
        heat + leak + (motor - drag * mid) * turn
    }
}
