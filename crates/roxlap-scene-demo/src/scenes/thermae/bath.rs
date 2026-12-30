//! A finite cistern, seven steps, two basins and a separate smoke flue.
//! Coordinates in this module use height above the bottom of the U.
use roxlap_fluids::flow::{FULL, FlowStats, FluidWorld, HeatStore, Inventory, Pos, Species};
mod checkpoint;
#[cfg(test)]
mod tests;

const GRID: u64 = 0x4241_5448;
const HOT_CAPACITY: u32 = FULL * 700;
const COLD_CAPACITY: u32 = FULL * 512;
const SMOKE_RATE: u32 = FULL / 6;
const RAIN_RATE: u32 = FULL / 12;
const HOT_START: u32 = 220;
const INITIAL_ENERGY: u64 = HOT_CAPACITY as u64 * (HOT_START - 20) as u64;

pub const WATER: u64 = 7 * 3 * 9 * FULL as u64;
pub const TOP: i32 = 20;
pub const LEFT: i32 = 1;
pub const RIGHT: i32 = 13;
pub const fn cell(x: i32, y: i32, h: i32) -> Pos {
    [x, y, TOP - h]
}
pub const fn floor(x: i32) -> i32 {
    match x {
        -18..=-12 => 8,
        -11..=-5 => -x - 4,
        _ => 0,
    }
}

#[derive(Clone)]
pub struct Bath {
    pub world: FluidWorld,
    pub stats: FlowStats,
    pub inventory: Inventory,
    pub pump: bool,
    pub fire: bool,
    pub cool: bool,
    pub hot: HeatStore,
    pub roof: HeatStore,
    pub vent_heat: u64,
    pub drops: u64,
    pub exhaust: u64,
    pub revision: u64,
}

fn gallery(w: &mut FluidWorld, y: i32) {
    for x in -18..=18 {
        let start = match x {
            5..=9 => 5,
            2..=12 => continue,
            _ => floor(x) + 1,
        };
        for h in start..=TOP {
            let at = cell(x, y, h);
            w.set_open(at, true);
            if x <= -12 && h <= 17 {
                w.add(at, Species::Water, FULL);
            }
        }
    }
}

impl Default for Bath {
    fn default() -> Self {
        let mut world = FluidWorld::for_grid(GRID);
        for y in -1..=1 {
            gallery(&mut world, y);
        }
        let pipe: Vec<_> = (LEFT..=RIGHT).map(|x| cell(x, 0, 1)).collect();
        for &p in &pipe {
            world.set_open(p, true);
        }
        assert!(world.add_pipe(&pipe));
        let mut b = Self {
            inventory: world.inventory(),
            world,
            stats: FlowStats::default(),
            fire: false,
            pump: false,
            cool: false,
            hot: HeatStore::at(HOT_CAPACITY, HOT_START).unwrap(),
            roof: HeatStore::at(COLD_CAPACITY, 20).unwrap(),
            vent_heat: 0,
            drops: 0,
            exhaust: 0,
            revision: 0,
        };
        b.toggle_gate();
        b
    }
}

impl Bath {
    pub fn start_circulation(&mut self) {
        if !self.gate() {
            self.toggle_gate();
        }
        self.fire = true;
        self.cool = true;
        self.pump = true;
    }

    pub fn gate(&self) -> bool {
        self.world.connected(cell(-12, 0, 9), cell(-11, 0, 9))
    }
    pub fn valve(&self) -> bool {
        self.world.connected(cell(7, 0, 1), cell(8, 0, 1))
    }
    pub fn flue(&self) -> bool {
        self.world.connected(cell(7, 0, 15), cell(7, 0, 16))
    }
    pub fn toggle_gate(&mut self) {
        let open = !self.gate();
        for y in -1..=1 {
            for h in 9..=17 {
                self.world.set_gate(cell(-12, y, h), cell(-11, y, h), open);
            }
        }
    }
    pub fn toggle_valve(&mut self) {
        let open = !self.valve();
        self.world.set_gate(cell(7, 0, 1), cell(8, 0, 1), open);
    }
    pub fn toggle_flue(&mut self) {
        let open = !self.flue();
        for x in 5..=9 {
            for y in -1..=1 {
                self.world.set_gate(cell(x, y, 15), cell(x, y, 16), open);
            }
        }
    }

    pub fn water_total(&self) -> u64 {
        self.inventory.water + self.inventory.steam
    }
    pub fn level(&self, x: i32) -> f64 {
        let column: u32 = ((floor(x) + 1)..=TOP)
            .map_while(|h| self.world.sample(cell(x, 0, h)))
            .map(|f| f.water)
            .take_while(|&n| n > 0)
            .sum();
        f64::from(column) / f64::from(FULL)
    }

    pub fn energy(&self) -> u64 {
        (self.world.total_energy() + self.hot.energy() + self.roof.energy())
            .saturating_add(self.vent_heat)
    }
    pub fn burning(&self) -> bool {
        self.fire && self.hot.temperature_c() > 100.
    }
    fn firebox(&mut self, y: i32) {
        for x in -18..=-12 {
            let at = cell(x, y, 9);
            self.world.contact(at, &mut self.hot, 12 * FULL);
            self.world.boil(at, FULL / 48);
        }
        let flue = cell(7, y, 5);
        self.world.add(flue, Species::Smoke, SMOKE_RATE);
        self.world.contact(flue, &mut self.hot, 8 * FULL);
    }

    fn collect(&mut self, y: i32) {
        for x in -11..=-4 {
            let at = cell(x, y, TOP);
            self.world.contact(at, &mut self.roof, 16 * FULL);
            self.drops += u64::from(self.world.condense_into(at, &mut self.roof, RAIN_RATE));
        }
    }

    fn recirculate(&mut self, y: i32) {
        self.world
            .transfer(cell(17, y, 1), cell(-17, y, TOP), Species::Water, FULL / 4);
    }

    pub fn tick(&mut self) {
        for y in -1..=1 {
            if self.burning() {
                self.firebox(y);
            }
            if self.cool {
                self.collect(y);
            }
            if self.pump {
                self.recirculate(y);
            }
            for x in 5..=9 {
                let (smoke, heat) = self.world.withdraw(cell(x, y, TOP), Species::Smoke, FULL);
                self.exhaust += u64::from(smoke);
                self.vent_heat += heat;
            }
        }
        self.stats = self.world.tick();
        if self.stats != FlowStats::default() {
            self.inventory = self.world.inventory();
            self.revision += 1;
            debug_assert_eq!(self.water_total(), WATER);
            debug_assert_eq!(self.energy(), INITIAL_ENERGY);
        }
    }
}
