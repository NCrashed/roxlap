//! A local approximation of impact-induced jamming in a dense suspension.
//! Motion builds a temporary load-bearing network. A static weight cannot
//! maintain that network. The same state restricts lateral transport.
use super::Bearing;
use crate::flow::{FULL, WaterColumn};

/// Gameplay parameters for a shear-thickening mixture at one grid resolution.
/// The defaults illustrate starch in water and are not laboratory measurements.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dilatant {
    /// Relative contact speed in m/s at which jamming starts. Fully locked at twice this speed.
    pub onset_m_s: f32,
    /// Time in seconds for unforced locking to decay by a factor of e.
    pub relaxation_s: f32,
    /// Maximum compressive support in kPa.
    pub locked_kpa: f32,
    /// Rate in inverse seconds at which two free columns approach equal levels.
    pub leveling_rate: f32,
}

impl Default for Dilatant {
    fn default() -> Self {
        Self {
            onset_m_s: 0.9,
            relaxation_s: 0.65,
            locked_kpa: 90.,
            leveling_rate: 48.,
        }
    }
}

impl Dilatant {
    pub(super) fn response(self, locked: f32, speed: f32, seconds: f32) -> f32 {
        let excitation = (speed / self.onset_m_s - 1.).clamp(0., 1.);
        excitation.max(locked * (-seconds / self.relaxation_s).exp())
    }
}

/// One free-surface column. Store one per site and visit each open face
/// once per tick. The lock is local, not a second volume or a transported
/// species. Use the same mixture and horizontal cell area on both sides.
#[derive(Clone, Debug)]
pub struct Suspension {
    column: WaterColumn,
    pub(super) material: Dilatant,
    locked: f32,
}

impl Suspension {
    /// Adopt an existing volume without changing its level or capacity.
    /// # Panics
    /// All four material parameters must be finite and positive.
    #[must_use]
    pub fn new(column: WaterColumn, material: Dilatant) -> Self {
        assert!(
            [
                material.onset_m_s,
                material.relaxation_s,
                material.locked_kpa,
                material.leveling_rate
            ]
            .into_iter()
            .all(|v| v.is_finite() && v > 0.)
        );
        Self {
            column,
            material,
            locked: 0.,
        }
    }

    /// Move the effective bed, for example to represent a plunger displacing
    /// part of this column. Reject insufficient headroom without changing
    /// the volume, level or lock. The caller owns the physical bottom.
    pub fn set_floor(&mut self, height: u32) -> bool {
        self.column.set_floor(height)
    }

    /// Read the volume ledger in [crate::flow::FULL] quanta per cell.
    #[must_use]
    pub fn column(&self) -> &WaterColumn {
        &self.column
    }

    /// Fraction of peak bearing strength currently available.
    #[must_use]
    pub fn locked(&self) -> f32 {
        self.locked
    }

    /// Add up to the remaining capacity and return the amount accepted.
    pub fn pour(&mut self, amount: u32) -> u32 {
        self.column.pour(amount)
    }

    /// Withdraw up to the available amount. An empty site loses all support.
    pub fn take(&mut self, amount: u32) -> u32 {
        let q = self.column.take(amount);
        if self.column.depth() == 0 {
            self.locked = 0.;
        }
        q
    }

    /// Supply the peak local contact or shear speed over this interval.
    /// Use zero at rest, including when a load remains on the surface.
    /// A fast impact takes effect immediately, before solving the contact.
    /// # Panics
    /// Speed and time must be finite and nonnegative.
    pub fn advance(&mut self, speed_m_s: f32, seconds: f32) {
        assert!(seconds.is_finite() && seconds >= 0.);
        assert!(speed_m_s.is_finite() && speed_m_s >= 0.);
        if self.column.depth() == 0 || seconds == 0. {
            return;
        }
        self.locked = self.material.response(self.locked, speed_m_s, seconds);
    }

    /// Local support and depth for [super::Footing::settle_in].
    /// # Panics
    /// Cell pitch must be positive and finite.
    #[must_use]
    pub fn support(&self, pitch_m: f32) -> Bearing {
        assert!(pitch_m.is_finite() && pitch_m > 0.);
        Bearing {
            strength_kpa: self.material.locked_kpa * self.locked,
            depth_m: self.column.depth() as f32 / FULL as f32 * pitch_m,
        }
    }

    /// Move downhill in either direction. A locked column restricts both
    /// inflow and outflow. Return the unsigned number of quanta moved.
    /// # Panics
    /// The elapsed time must be finite and nonnegative.
    pub fn exchange(&mut self, other: &mut Self, seconds: f32) -> u32 {
        assert!(seconds.is_finite() && seconds >= 0.);
        let (hi, lo) = if self.column.level() > other.column.level() {
            (self, other)
        } else {
            (other, self)
        };
        let capacity = hi.column.discharge(&lo.column, u32::MAX);
        if capacity == 0 {
            return 0;
        }
        let mobile = 1. - hi.locked.max(lo.locked);
        let rate = hi.material.leveling_rate.min(lo.material.leveling_rate) * mobile.powi(3);
        // Round up so an isolated shallow film can still level to one quantum.
        let fraction = -(-rate * seconds).exp_m1();
        let request = (capacity as f32 * fraction).ceil() as u32;
        let q = hi.take(request.min(capacity));
        lo.pour(q)
    }
}
