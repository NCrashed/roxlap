//! Optional, integral heat ledger. A quantum of any carrier stores one unit
//! per degree above ambient. Steam also carries its implicit latent energy.
use super::{Fill, FluidPage, FluidWorld, LEN, Pos, Species, address};

/// Energy units per quantum of water converted to steam, in the gameplay model.
pub const LATENT: u32 = 540;
const AMBIENT: u32 = 20;
const BOIL: u32 = 100 - AMBIENT;
const DEW: u32 = 90 - AMBIENT;
pub(super) const MAX_RISE: u32 = 512;

impl Fill {
    pub(super) fn mass(self) -> u32 {
        self.water + self.steam + self.smoke
    }
    fn leaving(self, after: Self) -> u32 {
        self.water.saturating_sub(after.water)
            + self.steam.saturating_sub(after.steam)
            + self.smoke.saturating_sub(after.smoke)
    }
}

/// A finite solid reservoir with a fixed heat capacity. Store its capacity
/// and exact energy alongside the world's checkpoint for lossless replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeatStore {
    capacity: u32,
    energy: u64,
}
impl HeatStore {
    /// Capacity is measured in equivalent carrier quanta. Supports 20–532 °C.
    #[must_use]
    pub fn at(capacity: u32, celsius: u32) -> Option<Self> {
        let rise = celsius.checked_sub(AMBIENT)?;
        Self::from_energy(capacity, u64::from(capacity) * u64::from(rise))
    }
    /// Recreate a nonempty reservoir from integral sensible energy.
    #[must_use]
    pub fn from_energy(capacity: u32, energy: u64) -> Option<Self> {
        (capacity != 0 && energy <= u64::from(capacity) * u64::from(MAX_RISE))
            .then_some(Self { capacity, energy })
    }
    /// Exact stored energy, relative to 20 °C.
    #[must_use]
    pub fn energy(self) -> u64 {
        self.energy
    }
    /// Temperature in degrees Celsius.
    #[must_use]
    pub fn temperature_c(self) -> f64 {
        f64::from(AMBIENT) + self.energy as f64 / f64::from(self.capacity)
    }
}

// Signed energy from a to b at equilibrium. Truncation leaves the remainder
// with the donor. The larger operand can be a whole solid reservoir.
fn equalize(a: u64, ma: u32, b: u32, mb: u32) -> i64 {
    let gradient = i128::from(a) * i128::from(mb) - i128::from(b) * i128::from(ma);
    (gradient / (i128::from(ma) + i128::from(mb))) as i64
}

pub(super) fn share(heat: u64, mass: u64, moved: u32) -> u32 {
    if moved == 0 {
        return 0;
    }
    (u128::from(heat) * u128::from(moved) / u128::from(mass)) as u32
}

// Account for counterflow too, e.g. sinking water displacing hot gas.
// A conductive exchange of 1/8 the equilibrium amount cannot overshoot.
pub(super) fn exchange(
    before: (Fill, Fill),
    after: (Fill, Fill),
    [mut a, mut b]: [u32; 2],
) -> [u32; 2] {
    if a | b == 0 {
        return [0, 0];
    }
    if before != after {
        let ab = share(a.into(), before.0.mass().into(), before.0.leaving(after.0));
        let ba = share(b.into(), before.1.mass().into(), before.1.leaving(after.1));
        a = a - ab + ba;
        b = b - ba + ab;
    }
    let q = equalize(a.into(), after.0.mass(), b, after.1.mass()) / 8;
    [(i64::from(a) - q) as u32, (i64::from(b) + q) as u32]
}

impl FluidPage {
    pub(super) fn sensible(&self, i: usize) -> u32 {
        self.heat.as_ref().map_or(0, |h| h[i])
    }
    pub(super) fn put_warm(&mut self, i: usize, f: Fill, heat: u32) {
        self.put(i, f);
        self.put_heat(i, heat);
    }
    pub(super) fn put_heat(&mut self, i: usize, heat: u32) {
        if heat != 0 || self.heat.is_some() {
            self.heat
                .get_or_insert_with(|| vec![0; LEN].into_boxed_slice())[i] = heat;
        }
    }
    pub(super) fn valid_heat(&self) -> bool {
        self.heat.as_ref().is_none_or(|h| {
            h.len() == LEN
                && h.iter()
                    .enumerate()
                    .all(|(i, &q)| q <= MAX_RISE * self.get(i).mass())
        })
    }
    /// Exact sensible and latent energy on this page.
    #[must_use]
    pub fn energy(&self) -> u64 {
        let sensible = self
            .heat
            .iter()
            .flatten()
            .map(|&q| u64::from(q))
            .sum::<u64>();
        sensible + self.inventory().steam * u64::from(LATENT)
    }
    /// Temperature of a nonempty cell in this snapshot, in degrees Celsius.
    #[must_use]
    pub fn temperature_c(&self, p: Pos) -> Option<f64> {
        let m = self.sample(p)?.mass();
        (m > 0).then(|| f64::from(AMBIENT) + f64::from(self.sensible(address(p).1)) / f64::from(m))
    }
}

impl FluidWorld {
    /// Exact sensible and latent energy, including sleeping and parked pages.
    #[must_use]
    pub fn total_energy(&self) -> u64 {
        self.pages.values().map(FluidPage::energy).sum::<u64>()
            + self.parked.values().map(|p| p.energy).sum::<u64>()
    }
    /// Temperature in degrees Celsius. Missing, blocked and empty cells have none.
    #[must_use]
    pub fn temperature_c(&self, p: Pos) -> Option<f64> {
        self.pages.get(&address(p).0)?.temperature_c(p)
    }
    pub(super) fn sensible(&self, p: Pos) -> u32 {
        let (key, i) = address(p);
        self.pages[&key].sensible(i)
    }
    pub(super) fn set_heat(&mut self, p: Pos, heat: u32) {
        let (key, i) = address(p);
        let page = self.pages.get_mut(&key).unwrap();
        if page.sensible(i) == heat {
            return;
        }
        page.put_heat(i, heat);
        self.wake(key);
    }
    /// Bring the fluid into thermal contact with a finite plate. Return
    /// signed energy delivered to the fluid, capped by rate and equilibrium.
    pub fn contact(&mut self, p: Pos, plate: &mut HeatStore, limit: u32) -> i64 {
        let Some(f) = self.sample(p) else {
            return 0;
        };
        let heat = self.sensible(p);
        let max = i64::from(limit);
        let q = equalize(plate.energy, plate.capacity, heat, f.mass()).clamp(-max, max);
        if q != 0 {
            self.set_heat(p, (i64::from(heat) + q) as u32);
            plate.energy = (plate.energy as i64 - q) as u64;
        }
        q
    }
    /// Spend only sensible heat above 100 °C. Returns vaporised quanta.
    pub fn boil(&mut self, p: Pos, limit: u32) -> u32 {
        let Some(f) = self.sample(p) else {
            return 0;
        };
        let heat = self.sensible(p);
        let excess = heat.saturating_sub(f.mass() * BOIL);
        let n = self.evaporate(p, limit.min(excess / LATENT));
        self.set_heat(p, heat - n * LATENT);
        n
    }
    /// Below or at 90 °C, deposit condensate into the same cell. The plate
    /// must be able to accept its latent heat without exceeding 90 °C.
    pub fn condense_into(&mut self, p: Pos, plate: &mut HeatStore, limit: u32) -> u32 {
        let Some(f) = self.sample(p) else {
            return 0;
        };
        if self.sensible(p) > f.mass() * DEW {
            return 0;
        }
        let room = (u64::from(plate.capacity) * u64::from(DEW)).saturating_sub(plate.energy);
        let n = self.condense(p, u64::from(limit).min(room / u64::from(LATENT)) as u32);
        plate.energy += u64::from(n * LATENT);
        n
    }
    /// Remove up to the requested amount and report exported energy,
    /// including the latent part for steam.
    pub fn withdraw(&mut self, p: Pos, s: Species, amount: u32) -> (u32, u64) {
        let Some(f) = self.sample(p) else {
            return (0, 0);
        };
        let n = self.edit(p, |f| {
            let field = f.field(s);
            let n = amount.min(*field);
            *field -= n;
            n
        });
        let heat = self.sensible(p);
        let q = share(heat.into(), f.mass().into(), n);
        self.set_heat(p, heat - q);
        (n, u64::from(q + latent(s, n)))
    }
    /// Transfer mass and its heat through an external pump or pressure path.
    /// The caller checks the route. No transfer occurs into a full destination.
    pub fn transfer(&mut self, from: Pos, to: Pos, s: Species, amount: u32) -> u32 {
        if from == to {
            return 0;
        }
        let Some(mut f) = self.sample(from) else {
            return 0;
        };
        let n = self.add(to, s, amount.min(*f.field(s)));
        if n != 0 {
            let (_, energy) = self.withdraw(from, s, n);
            let q = energy as u32 - latent(s, n);
            self.set_heat(to, self.sensible(to) + q);
        }
        n
    }
}

fn latent(s: Species, n: u32) -> u32 {
    if matches!(s, Species::Steam) {
        n * LATENT
    } else {
        0
    }
}
