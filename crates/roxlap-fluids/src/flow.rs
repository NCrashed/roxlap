//! Sparse, upright voxel domains. Coordinates are signed, +Z points down.
//! Only explicitly opened cells admit flow. All three species share one cell
//! capacity. Use finite heat stores or meter phase changes externally.

use std::collections::{BTreeMap, BTreeSet};
mod checkpoint;
mod column;
pub use column::WaterColumn;
mod thermal;
pub use thermal::{HeatStore, LATENT};
mod displacement;
pub use displacement::{Displacement, MoveFailure, RejectedMove};
mod terrain;
pub use terrain::TerrainPage;
mod cuts;
mod draft;
pub use draft::{Draft, Exhaust};
mod fall;
mod flux;
mod jet;
pub use cuts::{CutCells, CutWater};
pub use jet::{JetImpact, WaterJet};
mod network;
mod passage;
pub use passage::PassageStats;
mod pipe;
mod sweep;
mod worker;
pub use worker::{FlowFrame, FlowWorker};
#[cfg(test)]
mod tests;

/// One fluid cell in grid coordinates.
pub type Pos = [i32; 3];
/// Water or tracer quanta in a full cell.
pub const FULL: u32 = 1 << 16;
/// Page edge in cells.
pub const SIDE: i32 = 16;
const LEN: usize = 4096;
const STRIDE: [usize; 3] = [1, 16, 256];

/// Conserved fields. Unoccupied volume is implicit ambient air.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Fill {
    /// Liquid water in quanta.
    pub water: u32,
    /// Water vapour in quanta, at gameplay scale.
    pub steam: u32,
    /// Smoke tracer in quanta.
    pub smoke: u32,
}

/// A component of a fill.
#[derive(Clone, Copy, Debug)]
pub enum Species {
    /// Liquid water.
    Water,
    /// Water vapour.
    Steam,
    /// Smoke tracer.
    Smoke,
}

impl Fill {
    fn free(self) -> u32 {
        FULL - self.water - self.steam - self.smoke
    }
    fn field(&mut self, species: Species) -> &mut u32 {
        match species {
            Species::Water => &mut self.water,
            Species::Steam => &mut self.steam,
            Species::Smoke => &mut self.smoke,
        }
    }
}

/// Sum across cells. Include evicted pages separately when auditing a stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Inventory {
    /// Liquid quanta.
    pub water: u64,
    /// Vapour quanta.
    pub steam: u64,
    /// Smoke quanta.
    pub smoke: u64,
}

impl Inventory {
    fn include(&mut self, f: Fill) {
        self.water += u64::from(f.water);
        self.steam += u64::from(f.steam);
        self.smoke += u64::from(f.smoke);
    }
}

/// Work performed by one complete tick. An idle domain returns all zeros.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlowStats {
    /// Open neighbouring pairs visited.
    pub faces: usize,
    /// Local pairs which exchanged any component.
    pub changed: usize,
    /// Quanta moved by pressure, including priming.
    pub pressure: u64,
}

fn address(p: Pos) -> (Pos, usize) {
    let [x, y, z] = p.map(|v| v.rem_euclid(SIDE) as usize);
    (p.map(|v| v.div_euclid(SIDE)), x + 16 * y + 256 * z)
}

fn offset(mut p: Pos, axis: usize, delta: i32) -> Option<Pos> {
    p[axis] = p[axis].checked_add(delta)?;
    Some(p)
}

fn edge(a: Pos, b: Pos) -> Option<(Pos, usize)> {
    let axis = (0..3).find(|&i| a[i] != b[i])?;
    let mut lo = a.min(b);
    let origin = lo;
    lo[axis] = lo[axis].checked_add(1)?;
    (lo == a.max(b)).then_some((origin, axis))
}

/// A movable 16³ page. The lower-coordinate cell owns each shared valve.
/// Dry pages need only an occupancy mask until a valve or fluid arrives.
#[derive(Clone, Debug)]
pub struct FluidPage {
    key: Pos,
    open: [u64; 64],
    gates: Option<Box<[u8]>>,
    cells: Option<Box<[Fill]>>,
    heat: Option<Box<[u32]>>,
    quiet: u8,
    revision: Option<(u64, u64)>,
}

impl FluidPage {
    fn new(key: Pos) -> Self {
        Self {
            key,
            open: [0; 64],
            gates: None,
            cells: None,
            heat: None,
            quiet: 0,
            revision: None,
        }
    }
    fn contains(&self, i: usize) -> bool {
        self.open[i / 64] & (1 << (i % 64)) != 0 && !self.solid(i)
    }
    fn permits(&self, i: usize, axis: usize) -> bool {
        self.gates.as_ref().is_none_or(|g| g[i] & (1 << axis) == 0)
    }
    fn get(&self, i: usize) -> Fill {
        self.cells.as_ref().map_or_else(Fill::default, |c| c[i])
    }
    fn put(&mut self, i: usize, f: Fill) {
        self.cells
            .get_or_insert_with(|| vec![Fill::default(); LEN].into_boxed_slice())[i] = f;
    }
    /// Page coordinates (not a cell address).
    #[must_use]
    pub fn key(&self) -> Pos {
        self.key
    }

    /// Read a global cell from a page snapshot.
    #[must_use]
    pub fn sample(&self, p: Pos) -> Option<Fill> {
        let (key, i) = address(p);
        (key == self.key && self.contains(i)).then(|| self.get(i))
    }

    /// Total contents, including when outside the live domain.
    #[must_use]
    pub fn inventory(&self) -> Inventory {
        let mut m = Inventory::default();
        for f in self.cells.as_deref().unwrap_or_default() {
            m.include(*f);
        }
        m
    }
}

/// One deterministic simulation owner. Clone at a tick boundary for an
/// in-memory checkpoint including sweep parity, sleep and authored pipes.
#[derive(Default)]
pub struct FluidWorld {
    pages: BTreeMap<Pos, FluidPage>,
    awake: BTreeSet<Pos>,
    pipes: Vec<Vec<Pos>>,
    networks: Vec<network::Network>,
    free_fall: bool,
    tick: u64,
    grid: u64,
    parked: BTreeMap<Pos, checkpoint::Cold>,
    cache: Option<std::path::PathBuf>,
    // Opt in only with a delta consumer. Standalone worlds do not accumulate edits.
    dirty: Option<BTreeSet<Pos>>,
}

impl Clone for FluidWorld {
    fn clone(&self) -> Self {
        Self {
            pages: self.pages.clone(),
            awake: self.awake.clone(),
            pipes: self.pipes.clone(),
            networks: self.networks.clone(),
            free_fall: self.free_fall,
            tick: self.tick,
            grid: self.grid,
            parked: self.parked.clone(),
            cache: self.cache.clone(),
            // The delta cursor belongs to one reader, never to the saved state.
            dirty: None,
        }
    }
}

impl FluidWorld {
    /// Nominal duration per tick, seconds.
    pub const STEP: f64 = 1. / 30.;

    /// Number of completed steps, including idle ticks. Also determines sweep order.
    #[must_use]
    pub fn tick_number(&self) -> u64 {
        self.tick
    }

    fn changed(&mut self, key: Pos) {
        if let Some(keys) = &mut self.dirty {
            keys.insert(key);
        }
    }

    fn wake(&mut self, key: Pos) {
        self.changed(key);
        self.pages.get_mut(&key).unwrap().quiet = 0;
        self.awake.insert(key);
    }

    /// Open or seal a cell. Refuses to bury fluid or edit a moving solid.
    /// Opening a cell in unknown space creates an otherwise sealed page.
    pub fn set_open(&mut self, p: Pos, open: bool) -> bool {
        let (key, i) = address(p);
        if self.parked.contains_key(&key) {
            return false;
        }
        if !open && !self.pages.contains_key(&key) {
            return true;
        }
        let page = self.pages.entry(key).or_insert_with(|| FluidPage::new(key));
        if page.solid(i) {
            return false;
        }
        if page.contains(i) == open {
            return true;
        }
        if page.get(i) != Fill::default() {
            return false;
        }
        page.open[i / 64] ^= 1 << (i % 64);
        self.wake(key);
        true
    }

    /// Set a bidirectional valve. Both cells must be open and face adjacent.
    pub fn set_gate(&mut self, a: Pos, b: Pos, open: bool) -> bool {
        let Some((p, axis)) = edge(a, b) else {
            return false;
        };
        if self.sample(a).is_none() || self.sample(b).is_none() {
            return false;
        }
        let (key, i) = address(p);
        let page = self.pages.get_mut(&key).unwrap();
        if page.permits(i, axis) != open {
            page.gates
                .get_or_insert_with(|| vec![0; LEN].into_boxed_slice())[i] ^= 1 << axis;
            self.wake(key);
        }
        true
    }

    /// Returns None outside the resident, open volume. Dry cells return zero fill.
    #[must_use]
    pub fn sample(&self, p: Pos) -> Option<Fill> {
        let (key, i) = address(p);
        let page = self.pages.get(&key)?;
        page.contains(i).then(|| page.get(i))
    }

    fn edit(&mut self, p: Pos, change: impl FnOnce(&mut Fill) -> u32) -> u32 {
        let Some(mut f) = self.sample(p) else {
            return 0;
        };
        let moved = change(&mut f);
        if moved != 0 {
            let (key, i) = address(p);
            self.pages.get_mut(&key).unwrap().put(i, f);
            self.wake(key);
        }
        moved
    }

    /// Add at 20 °C up to the available space. Steam imports latent heat.
    pub fn add(&mut self, p: Pos, s: Species, amount: u32) -> u32 {
        self.edit(p, |f| {
            let n = amount.min(f.free());
            *f.field(s) += n;
            n
        })
    }
    /// Remove mass and its heat. Use [Self::withdraw] to meter the export.
    pub fn take(&mut self, p: Pos, s: Species, amount: u32) -> u32 {
        self.withdraw(p, s, amount).0
    }
    /// Spend an external heat budget expressed in water quanta. Debit heat
    /// only for the returned quantity. No automatic heat source is assumed.
    pub fn evaporate(&mut self, p: Pos, budget: u32) -> u32 {
        self.change_phase(p, Species::Water, Species::Steam, budget)
    }
    /// Convert vapour to water in place. Credit the sink for the returned quanta.
    pub fn condense(&mut self, p: Pos, budget: u32) -> u32 {
        self.change_phase(p, Species::Steam, Species::Water, budget)
    }

    fn change_phase(&mut self, p: Pos, from: Species, to: Species, budget: u32) -> u32 {
        self.edit(p, |f| {
            let n = budget.min(*f.field(from));
            *f.field(from) -= n;
            *f.field(to) += n;
            n
        })
    }

    /// Remove the whole page containing this cell. All exposed seams seal.
    pub fn evict(&mut self, p: Pos) -> Option<FluidPage> {
        let key = address(p).0;
        self.changed(key);
        self.awake.remove(&key);
        self.pages.remove(&key)
    }

    /// Reinstall a page at its original address.
    ///
    /// # Errors
    /// Returns the page intact if its original address is occupied.
    pub fn restore(&mut self, page: FluidPage) -> Result<(), Box<FluidPage>> {
        let key = page.key;
        if self.pages.contains_key(&key) || self.parked.contains_key(&key) {
            return Err(Box::new(page));
        }
        self.pages.insert(key, page);
        self.wake(key);
        Ok(())
    }

    /// Audit all resident pages including sleeping fluid.
    #[must_use]
    pub fn inventory(&self) -> Inventory {
        self.pages
            .values()
            .map(FluidPage::inventory)
            .fold(Inventory::default(), |a, b| Inventory {
                water: a.water + b.water,
                steam: a.steam + b.steam,
                smoke: a.smoke + b.smoke,
            })
    }
}

/// Resultant force and moment on a vertical rectangular panel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WaterLoad {
    /// Newtons, positive from side A to B.
    pub force: f64,
    /// Newton-metres about the bottom edge, with the same sign convention.
    /// Divide by nonzero force for the centre of pressure above the sill.
    pub moment: f64,
}

/// Integrate hydrostatic pressure on both sides of a vertical rectangle.
/// All lengths are metres. Heads measure water levels above its sill.
/// Uses fresh water at 1,000 kg/m³ and gravity of 9.81 m/s². Sum loads
/// on strips with the same sill for a nonuniform waterline.
#[must_use]
pub fn water_load(width: f64, height: f64, head_a: f64, head_b: f64) -> WaterLoad {
    let side = |head: f64| {
        let wet = head.min(height).max(0.);
        let weight = 9810. * width.max(0.) * wet;
        WaterLoad {
            force: weight * (head - 0.5 * wet),
            moment: weight * wet * (head * 0.5 - wet / 3.),
        }
    };
    let a = side(head_a);
    let b = side(head_b);
    WaterLoad {
        force: a.force - b.force,
        moment: a.moment - b.moment,
    }
}

#[cfg(test)]
mod worker_tests;

#[cfg(test)]
mod stream_tests;

#[cfg(test)]
mod displacement_tests;

#[cfg(test)]
mod thermal_tests;

#[cfg(test)]
mod network_tests;

#[cfg(test)]
mod jet_tests;

#[cfg(test)]
mod cuts_tests;

#[cfg(test)]
mod draft_tests;
