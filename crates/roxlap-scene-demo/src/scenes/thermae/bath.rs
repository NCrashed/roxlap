//! A finite cistern, seven steps, two basins and a separate smoke flue.
//! Coordinates in this module use height above the bottom of the U.
use roxlap_fluids::flow::{FULL, FlowStats, FluidWorld, Inventory, Pos, Species};
#[cfg(test)]
mod tests;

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

pub struct Bath {
    pub world: FluidWorld,
    pub stats: FlowStats,
    pub inventory: Inventory,
    pub pump: bool,
    pub fire: bool,
    pub cool: bool,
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
        let mut world = FluidWorld::default();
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

    // Heat and cold plate budgets are specified in latent quanta per tick.
    fn firebox(&mut self, y: i32) {
        for x in -18..=-12 {
            self.world.evaporate(cell(x, y, 9), FULL / 48);
        }
        self.world.add(cell(7, y, 5), Species::Smoke, FULL / 6);
    }

    fn collect(&mut self, y: i32) {
        for x in -11..=-4 {
            self.drops += u64::from(self.world.condense(cell(x, y, TOP), FULL / 12));
        }
    }

    fn recirculate(&mut self, y: i32) {
        let intake = cell(17, y, 1);
        let n = self.world.take(intake, Species::Water, FULL / 4);
        let delivered = self.world.add(cell(-17, y, TOP), Species::Water, n);
        self.world.add(intake, Species::Water, n - delivered);
    }

    pub fn tick(&mut self) {
        for y in -1..=1 {
            if self.fire {
                self.firebox(y);
            }
            if self.cool {
                self.collect(y);
            }
            if self.pump {
                self.recirculate(y);
            }
            for x in 5..=9 {
                self.exhaust += u64::from(self.world.take(cell(x, y, TOP), Species::Smoke, FULL));
            }
        }
        self.stats = self.world.tick();
        if self.stats != FlowStats::default() {
            self.inventory = self.world.inventory();
            self.revision += 1;
            debug_assert_eq!(self.water_total(), WATER);
        }
    }
}
