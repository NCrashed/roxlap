//! Optional, drained vertical contact model over a [Bank]. SI units.
//! A contact displaces a fraction of its volume for buoyancy. It does
//! not edit the bank or double as an open-water swimming controller.
use super::{Bank, FULL};

/// State of one bed column. Keep across ticks, resetting when the
/// material is replaced. Pressure and compaction do not store water.
#[derive(Clone, Copy, Debug)]
pub struct Quicksand {
    loose: f32,
    drainage: f32,
    pressure: f32,
    compaction: f32,
}

/// Support available to a load at one instant.
#[derive(Clone, Copy, Debug)]
pub struct Bearing {
    /// Compressive stress the soil can carry before yielding, in kPa.
    pub strength_kpa: f32,
    /// Maximum penetration before reaching rock, in metres.
    pub depth_m: f32,
}

impl Quicksand {
    /// Initial looseness (0 dense, 1 loose) and drainage rate in inverse
    /// seconds. An undrained patch retains pressure while saturated.
    /// # Panics
    /// Looseness must be in [0, 1] and drainage finite and nonnegative.
    #[must_use]
    pub fn new(looseness: f32, drainage: f32) -> Self {
        assert!((0. ..=1.).contains(&looseness));
        assert!(drainage.is_finite() && drainage >= 0.);
        Self {
            loose: looseness,
            drainage,
            pressure: 0.,
            compaction: 0.,
        }
    }

    /// Excess pore pressure as a fraction of the original effective stress.
    #[must_use]
    pub fn pressure(&self) -> f32 {
        self.pressure
    }

    /// Irreversible loss of susceptibility to repeated shear. This is a
    /// strength history variable. Packing in the volume ledger stays fixed.
    #[must_use]
    pub fn compaction(&self) -> f32 {
        self.compaction
    }

    /// Advance once per column after water exchange. Combine disturbances
    /// from all contacts first. Both shear and upward hydraulic forcing
    /// are normalized intensities, clamped to [0, 1].
    /// # Panics
    /// Inputs must be finite and elapsed seconds nonnegative.
    pub fn advance(&mut self, bank: &Bank, shear: f32, upflow: f32, seconds: f32) {
        assert!(shear.is_finite() && upflow.is_finite());
        assert!(seconds.is_finite() && seconds >= 0.);
        if bank.sand() == 0 {
            self.compaction = 0.;
        }
        let shear = shear.clamp(0., 1.);
        let source = 3. * shear + 4. * upflow.clamp(0., 1.);
        let rate = source + self.drainage;
        let capacity = self.loose * (1. - self.compaction) * bank.saturation().powi(4);
        // Exact relaxation for fixed forcing. A draining or excavated
        // column cannot hold a pressure above its remaining capacity.
        let target = capacity * (source / rate.max(f32::MIN_POSITIVE));
        self.pressure += (target - self.pressure) * release(rate * seconds);
        self.pressure = self.pressure.min(capacity);
        self.compaction +=
            (0.24 - self.compaction) * release(0.12 * shear * self.pressure * seconds);
    }

    /// Read the bearing strength and the thickness of the sand layer.
    /// # Panics
    /// The cell pitch must be finite and positive.
    #[must_use]
    pub fn support(&self, bank: &Bank, pitch_m: f32) -> Bearing {
        assert!(pitch_m.is_finite() && pitch_m > 0.);
        Bearing {
            strength_kpa: 1.8 + 48. * (1. - self.pressure).powi(2),
            depth_m: bank.sand() as f32 / FULL as f32 * pitch_m,
        }
    }
}

fn release(exposure: f32) -> f32 {
    -(-exposure).exp_m1()
}

/// A vertical load with a separate contact area and displaced volume.
/// A supporting board can increase the first without changing the second.
#[derive(Clone, Copy, Debug)]
pub struct Footing {
    /// Total supported mass.
    pub mass_kg: f32,
    /// Area distributing the load across the bed.
    pub area_m2: f32,
    /// Volume displaced at complete immersion.
    pub volume_m3: f32,
    /// Height over which displacement increases linearly.
    pub height_m: f32,
}

impl Footing {
    /// Advance penetration in metres, positive down. Supply the previous
    /// depth, local support, upward force in newtons and elapsed seconds.
    /// Resistance acts against motion. Recovered bearing strength alone
    /// cannot eject a trapped load. Clamp to rock or complete immersion.
    ///
    /// # Panics
    /// Load dimensions and mass must be positive and finite. Depth,
    /// support, force and elapsed time must be finite and nonnegative.
    #[must_use]
    pub fn settle(self, depth: f32, bed: Bearing, lift_n: f32, seconds: f32) -> f32 {
        self.settle_in(depth, bed, lift_n, seconds, 1900.)
    }

    /// Like [Self::settle], using the bulk density of a different suspension
    /// for the displaced mass. The contact is overdamped and stores no velocity.
    /// # Panics
    /// As for [Self::settle]. Density must also be positive and finite.
    #[must_use]
    pub fn settle_in(
        self,
        depth: f32,
        bed: Bearing,
        lift_n: f32,
        seconds: f32,
        density_kg_m3: f32,
    ) -> f32 {
        assert!(
            [
                density_kg_m3,
                self.mass_kg,
                self.area_m2,
                self.volume_m3,
                self.height_m
            ]
            .into_iter()
            .all(|v| v.is_finite() && v > 0.)
        );
        assert!(
            [depth, bed.depth_m, bed.strength_kpa, lift_n, seconds]
                .into_iter()
                .all(|v| v.is_finite() && v >= 0.)
        );
        let limit = bed.depth_m.min(self.height_m);
        let z = depth.min(limit);
        let buoyancy = density_kg_m3 * 9.81 * self.volume_m3 / self.height_m;
        let net = self.mass_kg * 9.81 - lift_n - buoyancy * z;
        let yield_n = bed.strength_kpa * 1000. * self.area_m2;
        let drive = net.min(0.) + (net - yield_n).max(0.);
        // Solve linear + quadratic drag for speed. Implicit buoyancy
        // prevents overshooting the displaced-volume equilibrium.
        let linear = 12. * self.mass_kg + seconds * buoyancy;
        let drag = if drive < 0. { 180. } else { 30. };
        let quadratic = drag * self.mass_kg * (z / self.height_m);
        let speed = 2. * drive / (linear + (linear * linear + 4. * quadratic * drive.abs()).sqrt());
        (z + speed * seconds).clamp(0., limit)
    }
}
