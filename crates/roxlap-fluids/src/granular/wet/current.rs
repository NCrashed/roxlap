//! Advect bank water and suspended sediment with a shallow-water current.
use super::{Bank, CELL, Runoff, Soil};
use crate::surge::{FaceFlux, Floodplain, West};

/// Volume discharged to the exterior in one tick, in [crate::flow::FULL]
/// quanta per cubic cell. These quantities have already left the banks.
#[derive(Default, Debug)]
pub struct Outfall {
    /// Water alone.
    pub water: u64,
    /// Solid volume in suspension.
    pub sediment: u64,
}

#[derive(Default, Clone, Copy)]
struct Site {
    velocity: [f64; 2],
    depth: u32,
    incoming: Runoff,
    sent: u32,
    received: u32,
    east: f64,
    south: f64,
    west: f64,
}

/// Horizontal momentum and fractional face transfers for a row-major patch
/// of [Bank]s. Keep this object across ticks. The banks own all the material,
/// including water in pores. A projected [Floodplain] only predicts currents.
///
/// Use a single free surface per site with headroom above it. A low ceiling
/// limits accepted volume but does not model pressure in a sealed pipe.
pub struct BankFlow {
    width: usize,
    plane: Floodplain,
    bed: Vec<f64>,
    sites: Vec<Site>,
}

impl BankFlow {
    /// Unit-width cells. Supply gravity in cells per second squared.
    /// # Panics
    /// As for [Floodplain::new].
    #[must_use]
    pub fn new(size: [usize; 2], gravity: f64) -> Self {
        let plane = Floodplain::new(size, 1., gravity);
        let len = size[0] * size[1];
        Self {
            width: size[0],
            plane,
            bed: vec![0.; len],
            sites: vec![Site::default(); len],
        }
    }

    /// Horizontal current in cells per second at a row-major site.
    #[must_use]
    pub fn velocity(&self, index: usize) -> [f64; 2] {
        self.sites[index].velocity
    }

    /// Advance one soil tick, including erosion, infiltration and settling.
    /// Apply ports, seepage and slumping before this call. Skip local
    /// [Bank::runoff_to] and [Bank::finish] on these same sites.
    /// The current determines discharge. [Soil::discharge] limits the
    /// throughput used for erosion, not wave propagation.
    ///
    /// # Panics
    /// The patch must match the configured dimensions. The interval must
    /// be finite and positive and satisfy [Floodplain::advance].
    pub fn advance(&mut self, banks: &mut [Bank], seconds: f64, soil: Soil, west: West) -> Outfall {
        assert_eq!(banks.len(), self.sites.len());
        assert!(seconds.is_finite() && seconds > 0.);
        self.project(banks);
        let mut transport = Transport {
            banks,
            sites: &mut self.sites,
            step: 0,
            out: Outfall::default(),
        };
        self.plane
            .advance_over_with_flux(seconds, &self.bed, west, |f| transport.cross(f));
        transport.deliver();
        let out = transport.out;
        self.finish(banks, soil);
        out
    }

    fn project(&mut self, banks: &[Bank]) {
        for (i, b) in banks.iter().enumerate() {
            self.bed[i] = f64::from(b.surface.floor()) / f64::from(CELL);
            let depth = b.surface.depth();
            if depth == 0 {
                continue;
            }
            // Fresh inflow from a port or newly exposed pores starts at rest.
            let site = &self.sites[i];
            let share = f64::from(site.depth.min(depth)) / f64::from(depth);
            let velocity = site.velocity.map(|v| v * share);
            let at = [i % self.width, i / self.width];
            assert!(
                self.plane
                    .pour(at, f64::from(depth) / f64::from(CELL), velocity)
            );
        }
    }

    fn finish(&mut self, banks: &mut [Bank], soil: Soil) {
        for (i, (b, s)) in banks.iter_mut().zip(&mut self.sites).enumerate() {
            let at = [i % self.width, i / self.width];
            let (_, velocity) = self.plane.sample(at);
            self.plane.withdraw(at, f64::MAX);
            // Rates apply once per soil tick, independent of the number of
            // Courant steps. Newly lifted grains travel from the next tick.
            b.traffic = s.sent.max(s.received);
            b.entrain(s.sent.min(soil.discharge), soil);
            b.finish(soil);
            let depth = b.surface.depth();
            s.depth = depth;
            s.velocity = if depth == 0 { [0.; 2] } else { velocity };
            s.sent = 0;
            s.received = 0;
        }
    }
}

struct Transport<'a> {
    banks: &'a mut [Bank],
    sites: &'a mut [Site],
    step: usize,
    out: Outfall,
}

impl Transport<'_> {
    // One signed remainder per east/south face, plus one per west outlet.
    // Reversal cancels a fraction. Never carry a rejected whole parcel.
    fn parcel(&mut self, f: FaceFlux) -> (usize, Option<usize>, u32) {
        let carry = match f.lower {
            Some(lo) if f.upper == lo + 1 => &mut self.sites[lo].east,
            Some(lo) => &mut self.sites[lo].south,
            None => &mut self.sites[f.upper].west,
        };
        let q = *carry + f.volume * f64::from(CELL);
        *carry = q.fract();
        let n = q.abs() as u32;
        match f.lower {
            Some(lo) if q > 0. => (lo, Some(f.upper), n),
            lo => (f.upper, lo, n),
        }
    }

    fn cross(&mut self, f: FaceFlux) {
        if self.step != f.step {
            self.deliver();
            self.step = f.step;
        }
        let (from, to, mut n) = self.parcel(f);
        if let Some(i) = to {
            let p = self.sites[i].incoming;
            n = n.min(self.banks[i].surface.room() - p.water - p.sediment);
        }
        if n == 0 {
            return;
        }
        let moved = self.banks[from].withdraw(n);
        let q = moved.water + moved.sediment;
        self.sites[from].sent = self.sites[from].sent.saturating_add(q);
        if let Some(i) = to {
            let s = &mut self.sites[i];
            s.incoming.water += moved.water;
            s.incoming.sediment += moved.sediment;
            s.received = s.received.saturating_add(q);
        } else {
            self.out.water += u64::from(moved.water);
            self.out.sediment += u64::from(moved.sediment);
        }
    }

    // Only water present at the beginning of a substep can leave a donor.
    fn deliver(&mut self) {
        for (b, s) in self.banks.iter_mut().zip(&mut *self.sites) {
            let p = std::mem::take(&mut s.incoming);
            let q = p.water + p.sediment;
            assert_eq!(b.pour(q), q);
            b.silt += p.sediment;
        }
    }
}

#[cfg(test)]
mod tests;
