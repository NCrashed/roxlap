//! Static loads for a rectangular bin with a level free surface.

/// Dry material presets. Each chamber contains one material.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bulk {
    /// Dry angular sand.
    Sand,
    /// Free flowing cereal kernels.
    Wheat,
}

/// Reactions in newtons. Front is one wall along the first footprint axis.
#[derive(Default, Debug, Clone, Copy, PartialEq)]
pub struct Loads {
    /// Vertical load on the base.
    pub floor_n: f64,
    /// Vertical load taken by all four walls combined.
    pub friction_n: f64,
    /// Outward normal force on the front wall. Subtract the opposing
    /// compartment's force for a shared partition.
    pub front_n: f64,
}

impl Bulk {
    fn density(self) -> f64 {
        match self {
            Self::Sand => 1600.,
            Self::Wheat => 760.,
        }
    }

    pub(super) fn gradients(self) -> [u32; 2] {
        match self {
            Self::Sand => [67, 55],
            Self::Wheat => [51, 42],
        }
    }

    /// Mass at packed bulk density. The voxel pitch is in metres.
    #[must_use]
    pub fn kg(self, quanta: u64, pitch: f64) -> f64 {
        quanta as f64 / super::FULL as f64 * pitch.max(0.).powi(3) * self.density()
    }

    /// Janssen approximation with a constant lateral stress ratio. The
    /// footprint is [width, depth] in metres. Only count supported mass.
    #[must_use]
    pub fn loads(self, [w, d]: [f64; 2], kg: f64) -> Loads {
        if ![w, d, kg].into_iter().all(|v| v.is_finite() && v > 0.) {
            return Loads::default();
        }
        let (k, mu) = match self {
            Self::Sand => (0.43, 0.5),
            Self::Wheat => (0.5, 0.35),
        };
        let area = w * d;
        let height = kg / (self.density() * area);
        let length = area / (2. * (w + d) * k * mu);
        let effective = -length * (-height / length).exp_m1();
        let floor_n = (self.density() * 9.81 * area * effective).min(kg * 9.81);
        Loads {
            floor_n,
            friction_n: kg * 9.81 - floor_n,
            front_n: k * self.density() * 9.81 * w * length * (height - effective).max(0.),
        }
    }
}
