//! Optional open-air convection. Estimate pressure from the temperature
//! of the gas mixture and the paths available for replacement air.
//! Air is implicit. Only smoke, vapour and their heat leave via vents.
use super::{BTreeMap, BTreeSet, FULL, Fill, FluidWorld, Pos, Species, offset};

/// Actual exports during one tick, including latent heat in the vapour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Exhaust {
    /// Smoke quanta.
    pub smoke: u64,
    /// Water quanta leaving as steam.
    pub steam: u64,
    /// Energy carried by both species.
    pub energy: u64,
}

#[derive(Default)]
struct Cell {
    fill: Fill,
    free: f32,
    lift: f32,
    outside: Option<f32>,
    air: f32,
    exhaust: Exhaust,
    links: Vec<Link>,
    weight: f32,
    drive: f32,
}
struct Link {
    to: usize,
    area: f32,
    rise: f32,
}

/// Local ventilation domain for a [FluidWorld]. Build once for a fixed
/// set of candidate air cells. Gates, water and solid masks are sampled
/// each tick. Include the whole gas domain in the candidate set.
#[derive(Default)]
pub struct Draft {
    index: BTreeMap<Pos, usize>,
    positions: Vec<Pos>,
    faces: Vec<(usize, usize, usize)>,
    cells: Vec<Cell>,
    pressure: Vec<f32>,
    seen: Vec<bool>,
    region: Vec<usize>,
}

impl Draft {
    /// Collect unique addresses in deterministic order. Missing or
    /// submerged cells block air until they become available again.
    pub fn new(domain: impl IntoIterator<Item = Pos>) -> Self {
        let positions: Vec<_> = domain
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let n = positions.len();
        let index: BTreeMap<_, _> = positions
            .iter()
            .copied()
            .enumerate()
            .map(|(i, p)| (p, i))
            .collect();
        let mut faces = Vec::new();
        for (i, &p) in positions.iter().enumerate() {
            for axis in 0..3 {
                if let Some(q) = offset(p, axis, 1)
                    && let Some(&j) = index.get(&q)
                {
                    faces.push((i, j, axis));
                }
            }
        }
        Self {
            index,
            positions,
            faces,
            cells: (0..n).map(|_| Cell::default()).collect(),
            pressure: vec![0.; n],
            seen: vec![false; n],
            region: Vec::new(),
        }
    }

    /// Connect a cell to outdoor air. Zero is still air. Positive pressure
    /// pushes air in, negative draws gas out. Units are cell volumes per
    /// tick across a clear face. None seals the vent. Returns false for
    /// unknown addresses and pressures outside the range −4 to 4.
    pub fn vent(&mut self, p: Pos, pressure: Option<f32>) -> bool {
        let Some(&i) = self.index.get(&p) else {
            return false;
        };
        if pressure.is_some_and(|v| !(-4.0..=4.0).contains(&v)) {
            return false;
        }
        self.cells[i].outside = pressure;
        true
    }

    /// Signed air flux at the exterior port last tick. Positive is out.
    #[must_use]
    pub fn airflow(&self, p: Pos) -> f32 {
        self.index.get(&p).map_or(0., |&i| self.cells[i].air)
    }

    /// Actual mass and energy leaving via this port last tick.
    #[must_use]
    pub fn exhaust(&self, p: Pos) -> Exhaust {
        self.index
            .get(&p)
            .map_or_else(Exhaust::default, |&i| self.cells[i].exhaust)
    }

    /// Advance one complete fixed tick, including gravity, diffusion and
    /// pressure pipes. Replaces [FluidWorld::tick] for this world. Gas
    /// diffusion is unbiased along Z. Local convection supplies the lift.
    pub fn tick(&mut self, w: &mut FluidWorld) -> Exhaust {
        self.sample(w);
        self.solve();
        self.balance();
        let out = self.transport(w);
        w.sweep::<true>(&mut |_, _, _| {}, &mut || {}, None);
        out
    }

    fn sample(&mut self, w: &FluidWorld) {
        for (cell, &p) in self.cells.iter_mut().zip(&self.positions) {
            cell.prepare(w, p);
        }
        for &(i, j, axis) in &self.faces {
            let area = self.cells[i].free.min(self.cells[j].free);
            if area == 0. || !w.connected(self.positions[i], self.positions[j]) {
                continue;
            }
            let lift = if axis == 2 {
                f32::midpoint(self.cells[i].lift, self.cells[j].lift)
            } else {
                0.
            };
            self.cells[i].connect(j, area, -lift);
            self.cells[j].connect(i, area, lift);
        }
    }

    // Relax the pressure that balances incoming and outgoing volume.
    // Reuse the previous estimate. Reverse each pass to limit axis bias.
    fn solve(&mut self) {
        for pass in 0..10 {
            for j in 0..self.cells.len() {
                let i = if pass % 2 == 0 {
                    j
                } else {
                    self.cells.len() - 1 - j
                };
                let c = &self.cells[i];
                if c.weight == 0. {
                    self.pressure[i] = 0.;
                    continue;
                }
                let sum = c
                    .links
                    .iter()
                    .fold(c.drive, |s, l| s + self.pressure[l.to] * l.area);
                self.pressure[i] += 1.55 * (sum / c.weight - self.pressure[i]);
            }
        }
    }

    // A finite number of relaxation passes can leave a pressure offset
    // after a valve switches. Shift the gauge of each connected room
    // without changing any pressure difference between its cells.
    fn balance(&mut self) {
        self.seen.fill(false);
        for i in 0..self.cells.len() {
            if self.seen[i] || self.cells[i].outside.is_none() {
                continue;
            }
            let (area, imbalance) = self.measure_region(i);
            if area > 0. {
                for &k in &self.region {
                    self.pressure[k] -= imbalance / area;
                }
            }
        }
    }

    fn measure_region(&mut self, i: usize) -> (f32, f32) {
        self.region.clear();
        self.region.push(i);
        self.seen[i] = true;
        let (mut area, mut imbalance) = (0., 0.);
        let mut j = 0;
        while j < self.region.len() {
            let k = self.region[j];
            let cell = &self.cells[k];
            if let Some(ext) = cell.outside {
                area += cell.free;
                imbalance += cell.free * (self.pressure[k] - ext);
            }
            for link in &cell.links {
                if !self.seen[link.to] {
                    self.seen[link.to] = true;
                    self.region.push(link.to);
                }
            }
            j += 1;
        }
        (area, imbalance)
    }
    fn transport(&mut self, w: &mut FluidWorld) -> Exhaust {
        let mut total = Exhaust::default();
        for (i, c) in self.cells.iter_mut().enumerate() {
            let p = self.positions[i];
            let flux = |l: &Link| (self.pressure[i] - self.pressure[l.to] + l.rise) * l.area;
            c.air = c.outside.map_or(0., |v| (self.pressure[i] - v) * c.free);
            let sum = c
                .links
                .iter()
                .fold(c.air.max(0.), |q, l| q + flux(l).max(0.));
            // Meter every outgoing face from the same pre-transport fill.
            let scale = 1. / sum.max(1.);
            c.exhaust = export(w, p, c.fill, c.air.max(0.) * scale);
            total.smoke += c.exhaust.smoke;
            total.steam += c.exhaust.steam;
            total.energy += c.exhaust.energy;
            for l in &c.links {
                let f = flux(l) * scale;
                if f > 0. {
                    advect(w, p, self.positions[l.to], c.fill, f);
                }
            }
        }
        total
    }
}

impl Cell {
    fn prepare(&mut self, w: &FluidWorld, p: Pos) {
        let fill = w.sample(p);
        self.fill = fill.unwrap_or_default();
        self.free = fill.map_or(0., |f| 1. - f.water as f32 / FULL as f32);
        let gas = self.fill.smoke + self.fill.steam;
        self.lift = if gas == 0 {
            0.
        } else {
            // Trace amounts in otherwise cool air produce little lift.
            let rise = w.temperature_c(p).unwrap() as f32 - 20.;
            (rise / 120.).min(1.) * (gas as f32 / (FULL / 8) as f32).min(1.).sqrt()
        };
        self.links.clear();
        self.weight = if self.outside.is_some() {
            self.free
        } else {
            0.
        };
        self.drive = self.outside.unwrap_or_default() * self.weight;
    }
    fn connect(&mut self, to: usize, area: f32, rise: f32) {
        self.weight += area;
        self.drive -= area * rise;
        self.links.push(Link { to, area, rise });
    }
}

fn advect(w: &mut FluidWorld, p: Pos, q: Pos, f: Fill, part: f32) {
    for (s, m) in [(Species::Smoke, f.smoke), (Species::Steam, f.steam)] {
        let n = (m as f32 * part) as u32;
        if n > 0 {
            w.transfer(p, q, s, n);
        }
    }
}

fn export(w: &mut FluidWorld, p: Pos, f: Fill, part: f32) -> Exhaust {
    if part == 0. {
        return Exhaust::default();
    }
    let (a, h) = w.withdraw(p, Species::Smoke, (f.smoke as f32 * part) as u32);
    let (b, g) = w.withdraw(p, Species::Steam, (f.steam as f32 * part) as u32);
    Exhaust {
        smoke: a.into(),
        steam: b.into(),
        energy: h + g,
    }
}
