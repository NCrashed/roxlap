//! A measured batch can temporarily leave the surface solver as a cohesive body.
use super::{Dilatant, Suspension};

const GRAVITY: f32 = 9.81;

/// A vertical drop above a fixed plane. Squeezing a batch gives it an initial
/// lock. Free flight retains the batch, even at the apex. A sharp impact
/// renews the lock and returns part of the normal speed. After the last
/// impact, relaxation makes the batch available to the column solver again.
///
/// Volumes use [crate::flow::FULL] quanta per cubic cell. Use the same cell
/// pitch and mixture for pickup and deposition. The caller chooses the wet
/// footprint and owns the grid. A blocked outlet never discards material.
#[derive(Debug)]
pub struct SuspensionBall {
    material: Dilatant,
    initial: u32,
    volume: u32,
    gap: f32,
    velocity: f32,
    restitution: f32,
    lock: f32,
}

impl SuspensionBall {
    /// Squeeze all the supplied columns into a ball with its bottom at
    /// `clearance_m` above the floor, then let go. Restitution is the
    /// fraction of speed recovered under full lock, from zero through 0.95.
    /// Return `None` without withdrawal for an empty, mixed or oversized
    /// batch, negative clearance, or invalid drop parameters.
    pub fn gather(cells: &mut [Suspension], clearance_m: f32, restitution: f32) -> Option<Self> {
        if !(0. ..=0.95).contains(&restitution) || !(0. ..=f32::MAX).contains(&clearance_m) {
            return None;
        }
        let material = cells.first()?.material;
        let volume = cells.iter().try_fold(0_u32, |n, cell| {
            (cell.material == material).then_some(())?;
            n.checked_add(cell.column().depth())
        })?;
        if volume == 0 {
            return None;
        }
        for cell in cells {
            cell.take(u32::MAX);
        }
        Some(Self {
            material,
            initial: volume,
            volume,
            gap: clearance_m,
            velocity: 0.,
            restitution,
            lock: 1.,
        })
    }

    /// Height in metres of the bottom of the ball above the contact plane.
    #[must_use]
    pub fn clearance_m(&self) -> f32 {
        self.gap
    }

    /// Normal speed in m/s, positive on the way up.
    #[must_use]
    pub fn velocity_m_s(&self) -> f32 {
        self.velocity
    }

    /// Fraction of peak lock, with the same response as [Suspension::locked].
    #[must_use]
    pub fn locked(&self) -> f32 {
        self.lock
    }

    /// Quanta still owned by this body, including any waiting for an outlet.
    #[must_use]
    pub fn volume(&self) -> u32 {
        self.volume
    }

    /// True only when the ball is resting on the plane.
    #[must_use]
    pub fn at_rest(&self) -> bool {
        self.gap == 0. && self.velocity == 0.
    }

    /// Resolve the time of each impact before integrating the remaining flight.
    /// # Panics
    /// The duration must be finite and nonnegative.
    pub fn advance(&mut self, mut seconds: f32) {
        assert!(seconds.is_finite() && seconds >= 0.);
        while seconds > 0. && !self.at_rest() {
            // Combine the energy terms before taking a single square root.
            // Wider intermediates also keep finite drop heights in range.
            let v = f64::from(self.velocity);
            let g = f64::from(GRAVITY);
            let impact = (v * v + 2. * g * f64::from(self.gap)).sqrt();
            let until = ((v + impact) / g) as f32;
            let impact = impact as f32;
            if seconds < until {
                self.gap = (self.gap + seconds * (self.velocity - 0.5 * GRAVITY * seconds)).max(0.);
                self.velocity -= GRAVITY * seconds;
                self.lock = self.material.response(self.lock, 0., seconds);
                return;
            }
            self.lock = self.material.response(self.lock, impact, until);
            self.gap = 0.;
            let rebound = impact * self.restitution * self.lock;
            // Even with a subnormal onset, each bounce must lose speed after rounding.
            self.velocity = if rebound >= self.material.onset_m_s && rebound < impact {
                rebound
            } else {
                0.
            };
            seconds -= until;
        }
        self.lock = self.material.response(self.lock, 0., seconds);
    }

    /// Quanta available for immediate deposition. At rest the cohesive core
    /// shrinks smoothly between 57.5% and 7.5% lock. Below the lower bound
    /// even the last quantum can flow, without an exponential tail.
    #[must_use]
    pub fn mobile(&self) -> u32 {
        if !self.at_rest() {
            return 0;
        }
        let t = ((self.lock - 0.075) * 2.).clamp(0., 1.);
        let bound = t * t * (3. - 2. * t);
        let core = (f64::from(self.initial) * f64::from(bound)).round() as u32;
        self.volume.saturating_sub(core)
    }

    /// Transfer up to `budget` softened quanta. Debit only what the receiver
    /// actually accepts. A different mixture is treated as a closed outlet.
    pub fn pour_into(&mut self, cell: &mut Suspension, budget: u32) -> u32 {
        if cell.material != self.material {
            return 0;
        }
        let accepted = cell.pour(self.mobile().min(budget));
        self.volume -= accepted;
        accepted
    }
}
