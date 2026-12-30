//! Keep the thermal circuit and every fluid page on the same tick.
use super::{
    Bath, COLD_CAPACITY, FlowStats, FluidWorld, GRID, HOT_CAPACITY, HeatStore, INITIAL_ENERGY,
    RAIN_RATE, SMOKE_RATE, WATER,
};
use bincode::Options;
use serde::{Deserialize, Serialize};
use std::{io, path::Path};

const VERSION: u64 = 1;

#[derive(Serialize, Deserialize)]
struct Circuit {
    hot: u64,
    roof: u64,
    drops: u64,
    exhaust: u64,
    vent_heat: u64,
    pump: bool,
    fire: bool,
    cool: bool,
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid steam room checkpoint")
}

impl Bath {
    pub fn save(&self, path: &Path) -> io::Result<()> {
        let circuit = Circuit {
            hot: self.hot.energy(),
            roof: self.roof.energy(),
            drops: self.drops,
            exhaust: self.exhaust,
            vent_heat: self.vent_heat,
            pump: self.pump,
            fire: self.fire,
            cool: self.cool,
        };
        let bytes = bincode::options()
            .serialize(&circuit)
            .map_err(|_| invalid())?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        self.world.checkpoint(path, VERSION, &bytes)
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let (world, bytes) = FluidWorld::load(path, GRID, VERSION)?;
        let c: Circuit = bincode::options()
            .reject_trailing_bytes()
            .deserialize(&bytes)
            .map_err(|_| invalid())?;
        let bath = Self {
            hot: HeatStore::from_energy(HOT_CAPACITY, c.hot).ok_or_else(invalid)?,
            roof: HeatStore::from_energy(COLD_CAPACITY, c.roof).ok_or_else(invalid)?,
            drops: c.drops,
            exhaust: c.exhaust,
            vent_heat: c.vent_heat,
            pump: c.pump,
            fire: c.fire,
            cool: c.cool,
            stats: FlowStats::default(),
            inventory: world.inventory(),
            revision: 0,
            world,
        };
        bath.validate()?;
        Ok(bath)
    }

    fn validate(&self) -> io::Result<()> {
        let ticks = self.world.tick_number();
        let smoke = ticks.saturating_mul(3 * u64::from(SMOKE_RATE));
        let rain = ticks.saturating_mul(24 * u64::from(RAIN_RATE));
        if self.world.parked_pages() != 0
            || self.water_total() != WATER
            || self.drops > rain
            || self.exhaust.saturating_add(self.inventory.smoke) > smoke
            || self.energy() != INITIAL_ENERGY
        {
            return Err(invalid());
        }
        Ok(())
    }
}
