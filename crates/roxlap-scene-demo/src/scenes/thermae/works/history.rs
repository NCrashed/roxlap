//! One previous completed tick, independent of render cadence. Opposite
//! sweeps can alternately empty and refill a layer of rising bubbles.
use super::{Bath, TOP, cell};

type Column = [Layer; TOP as usize];

#[derive(Default, Copy, Clone)]
pub(super) struct Layer {
    // All water of a connected span belongs to its lowest layer.
    pub water: u32,
    pub steam: u32,
    pub smoke: u32,
}

#[derive(Default)]
pub(super) struct History {
    columns: Vec<Column>,
    pub revision: Option<u64>,
}

fn project(b: &Bath, x: i32, y: i32) -> Column {
    let mut layers = Column::default();
    let water: [u32; TOP as usize] = std::array::from_fn(|i| {
        let f = b.world.sample(cell(x, y, i as i32 + 1)).unwrap_or_default();
        layers[i].steam = f.steam;
        layers[i].smoke = f.smoke;
        f.water
    });
    // Project before averaging. Two alternating rows of falling drops
    // would otherwise form a contiguous column down to the pool.
    super::wet_runs(&water, 128, |i, volume| layers[i].water = volume);
    layers
}

impl History {
    // A checkpoint has no preceding render sample. Pair it with a private
    // preview, keeping the live tick intact even if the player is paused.
    pub fn restored(b: &Bath) -> Self {
        let mut next = b.clone();
        next.tick();
        let mut history = Self::default();
        history.capture(&next);
        history
    }

    pub fn capture(&mut self, b: &Bath) {
        if self.revision == Some(b.revision) {
            return;
        }
        self.columns.clear();
        for x in -18..=18 {
            for y in -1..=1 {
                self.columns.push(project(b, x, y));
            }
        }
        self.revision = Some(b.revision);
    }

    pub fn column(&self, b: &Bath, x: i32, y: i32) -> Column {
        let mut current = project(b, x, y);
        let index = ((x + 18) * 3 + y + 1) as usize;
        if let Some(previous) = self.columns.get(index) {
            for (now, old) in current.iter_mut().zip(previous) {
                now.water = old.water.midpoint(now.water);
                now.steam = old.steam.midpoint(now.steam);
                now.smoke = old.smoke.midpoint(now.smoke);
            }
        }
        current
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_paused_reload_shows_the_same_bubbles_as_the_first_live_step() {
        let mut b = Bath {
            fire: true,
            cool: true,
            ..Bath::default()
        };
        for _ in 0..150 {
            b.tick();
        }
        let mut h = History::restored(&b);
        let before = h.column(&b, -16, 1)[11].steam;
        assert_eq!(b.world.tick_number(), 150);
        h.capture(&b);
        b.tick();
        let after = h.column(&b, -16, 1)[11].steam;
        assert!(after > 0);
        assert_eq!(before, after);
    }

    #[test]
    fn successive_drops_cannot_bridge_dry_air_to_a_puddle() {
        use roxlap_fluids::flow::{FULL, Species};
        let mut b = Bath::default();
        let mut history = History::default();
        let at = |h| cell(18, 1, h);
        let rain = FULL / 32;
        b.world.add(at(1), Species::Water, FULL / 2);
        b.world.add(at(3), Species::Water, rain);
        b.world.add(at(5), Species::Water, rain);
        history.capture(&b);
        b.world.transfer(at(5), at(4), Species::Water, rain);
        b.world.transfer(at(3), at(2), Species::Water, rain);
        let layers = history.column(&b, 18, 1);
        assert_eq!(layers[0].water, FULL / 2 + rain / 2);
        assert_eq!(layers[1].water, 0);
        for layer in &layers[2..5] {
            assert_eq!(layer.water, rain / 2);
        }
    }

    #[test]
    fn a_drop_is_visible_on_both_sides_of_a_sweep_then_clears() {
        use roxlap_fluids::flow::{FULL, Species};
        let mut b = Bath::default();
        let mut history = History::default();
        let at = cell(18, 1, TOP);
        let drop = |h: &History, b: &Bath| h.column(b, 18, 1)[TOP as usize - 1].water;
        b.world.add(at, Species::Water, FULL);
        assert_eq!(drop(&history, &b), FULL);
        history.capture(&b);
        b.world.take(at, Species::Water, FULL);
        b.revision += 1;
        assert_eq!(drop(&history, &b), FULL / 2);
        assert_eq!(history.column(&b, 18, 0)[TOP as usize - 1].water, 0);
        history.capture(&b);
        assert_eq!(drop(&history, &b), 0);
        b.world.add(at, Species::Water, FULL);
        assert_eq!(drop(&history, &b), FULL / 2);
    }

    #[test]
    fn alternating_gas_bands_do_not_flash_through_the_boiling_column() {
        let mut b = Bath {
            fire: true,
            cool: true,
            ..Bath::default()
        };
        let mut history = History::default();
        let mut last = None;
        let mut swings = [0; 3];
        for tick in 0..180 {
            history.capture(&b);
            b.tick();
            if tick < 60 {
                continue;
            }
            let sampled = [
                history.column(&b, -16, 1)[17].steam,
                history.column(&b, -16, 1)[11].steam,
                history.column(&b, 7, 1)[11].smoke,
            ]
            .map(|m| (m as f32).sqrt() as i32);
            if let Some(old) = last {
                let old: [i32; 3] = old;
                for i in 0..3 {
                    swings[i] = swings[i].max((old[i] - sampled[i]).abs());
                }
            }
            last = Some(sampled);
        }
        assert!(swings.iter().all(|&delta| delta <= 3), "{swings:?}");
        assert!(last.unwrap().iter().all(|&v| v > 30));
    }
}
