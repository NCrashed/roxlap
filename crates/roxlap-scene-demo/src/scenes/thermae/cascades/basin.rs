//! A finite catchment. Elevations count cells upwards from the lower pool.
use roxlap_fluids::flow::{FULL, FluidWorld, Species};

pub const EDGE: i32 = 14;
pub const BACK: i32 = -18;
pub const DAM: i32 = -9;
pub const FRONT: i32 = 13;
pub const TOP: i32 = 21;
pub const CREST: i32 = 12;
pub const BAYS: [i32; 3] = [-9, 0, 9];

pub fn bed(x: i32, y: i32) -> i32 {
    if y < DAM {
        return CREST;
    }
    if y == DAM {
        return if x.abs() == 9 { 18 } else { TOP };
    }
    if rock(x, y) {
        return TOP;
    }
    match y {
        ..=-6 => 11,
        -5..=0 => 7,
        1..=5 => 4,
        _ => 0,
    }
}

fn rock(x: i32, y: i32) -> bool {
    let a = x.abs();
    ((-4..=4).contains(&y) && a * 2 + y.abs() <= 8)
        || ((-8..=5).contains(&y) && a > 12 + y.abs() / 4)
}

fn cell(x: i32, y: i32, h: i32) -> [i32; 3] {
    [x, y, TOP - 1 - h]
}

pub fn columns() -> impl Iterator<Item = (i32, i32)> {
    (BACK..=FRONT).flat_map(|y| (-EDGE..=EDGE).map(move |x| (x, y)))
}

const WIDTH: usize = (2 * EDGE + 1) as usize;
const LENGTH: usize = (FRONT - BACK + 1) as usize;
fn index(x: i32, y: i32) -> usize {
    (y - BACK) as usize * WIDTH + (x + EDGE) as usize
}

pub struct Basin {
    current: [f32; WIDTH * LENGTH],
    amounts: [u32; WIDTH * LENGTH],
    world: FluidWorld,
    floor: [i32; WIDTH],
    pub pump: bool,
}
impl Default for Basin {
    fn default() -> Self {
        let mut world = FluidWorld::default();
        let mut amounts = [0; WIDTH * LENGTH];
        for (x, y) in columns() {
            for h in bed(x, y)..TOP {
                let p = cell(x, y, h);
                world.set_open(p, true);
                if (y < DAM && h < 20) || (y >= 6 && h == 0) {
                    amounts[index(x, y)] += world.add(p, Species::Water, FULL);
                }
            }
        }
        Self {
            world,
            amounts,
            floor: std::array::from_fn(|i| bed(i as i32 - EDGE, DAM)),
            pump: false,
            current: [0.; WIDTH * LENGTH],
        }
    }
}
impl Basin {
    pub fn tick(&mut self) {
        if self.pump {
            for y in 6..=FRONT {
                for x in -EDGE..=EDGE {
                    self.return_water(x, y);
                }
            }
        }
        // Smooth the alternating face sweeps over a few ticks. Only the
        // display reads this meter, never the transport rule.
        for f in &mut self.current {
            *f *= 0.75;
        }
        self.world.tick_with_flow(|[x, y, _], [u, v, _], n| {
            self.amounts[index(x, y)] -= n;
            self.amounts[index(u, v)] += n;
            if y != v {
                self.current[index(x, y.min(v))] += 0.25 * (v - y) as f32 * n as f32 / FULL as f32;
            }
        });
    }
    fn return_water(&mut self, x: i32, y: i32) {
        let n = self.amount(x, y, 1).min(FULL / 24);
        if n > 0 {
            let accepted = self
                .world
                .add(cell(x, BACK + y - 6, TOP - 1), Species::Water, n);
            self.world.take(cell(x, y, 1), Species::Water, accepted);
            self.amounts[index(x, y)] -= accepted;
            self.amounts[index(x, BACK + y - 6)] += accepted;
        }
    }
    pub fn bottom(&self, x: i32, y: i32) -> i32 {
        if y == DAM {
            self.floor[(x + EDGE) as usize]
        } else {
            bed(x, y)
        }
    }
    // A cut only exposes previously sealed cells, never buries a wet one.
    // Probe the edited terrain, stopping at the first remaining stone.
    pub fn expose(&mut self, x: i32, solid: impl Fn(i32) -> bool) -> usize {
        let bottom = &mut self.floor[(x + EDGE) as usize];
        let before = *bottom;
        while *bottom > CREST && !solid(*bottom - 1) {
            *bottom -= 1;
            self.world.set_open(cell(x, DAM, *bottom), true);
        }
        (before - *bottom) as usize
    }
    pub fn depth(&self, x: i32, y: i32) -> f32 {
        self.amounts[index(x, y)] as f32 / FULL as f32
    }
    pub fn current(&self, x: i32, y: i32) -> f32 {
        self.current[index(x, y)].max(0.)
    }
    pub fn water(&self) -> u64 {
        self.world.inventory().water
    }
    pub fn stored(&self) -> u64 {
        self.amounts[..index(-EDGE, DAM)]
            .iter()
            .map(|&n| u64::from(n))
            .sum()
    }
    fn amount(&self, x: i32, y: i32, h: i32) -> u32 {
        self.world.sample(cell(x, y, h)).unwrap_or_default().water
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn opening_the_same_cut_twice_exposes_only_new_cells() {
        let mut b = Basin::default();
        assert_eq!(b.expose(0, |h| h < 16), 5);
        assert!(b.world.sample(cell(0, DAM, 15)).is_none());
        assert_eq!(b.expose(0, |h| h < 16), 0);
        assert_eq!(b.expose(0, |_| false), 4);
        assert_eq!(b.bottom(0, DAM), CREST);
        assert!(b.world.sample(cell(0, DAM, CREST)).is_some());
        assert_eq!(b.bottom(1, DAM), TOP);
    }
    #[test]
    fn current_meter_reads_a_half_cell_entering_an_empty_corner_then_coasts() {
        let mut b = Basin::default();
        let corner = cell(EDGE, FRONT, 0);
        b.world.set_gate(corner, cell(EDGE - 1, FRONT, 0), false);
        assert_eq!(b.world.take(corner, Species::Water, FULL), FULL);
        b.amounts[index(EDGE, FRONT)] = 0;
        b.tick();
        assert_eq!(b.depth(EDGE, FRONT), 0.5);
        assert_eq!(b.current(EDGE, FRONT - 1), 0.125);
        b.world.set_gate(corner, cell(EDGE, FRONT - 1, 0), false);
        b.tick();
        assert_eq!(b.current(EDGE, FRONT - 1), 0.125 * 0.75);
    }

    #[test]
    fn pump_returns_even_the_last_quantum_above_the_intake() {
        let mut b = Basin::default();
        b.world.add(cell(0, 6, 1), Species::Water, 1);
        b.amounts[index(0, 6)] += 1;
        b.return_water(0, 6);
        assert_eq!(b.amount(0, 6, 1), 0);
        assert_eq!(b.amount(0, BACK, TOP - 1), 1);
        assert_eq!(b.depth(0, 6), 1.);
    }

    #[test]
    fn branching_flow_keeps_display_and_solver_in_sync() {
        let mut b = Basin::default();
        for x in -12..=-6 {
            b.expose(x, |_| false);
        }
        let total = b.water();
        for n in 1..=240 {
            b.pump = n >= 120;
            b.tick();
            if n == 60 {
                assert!(b.current(-10, 0) > b.current(10, 0));
            }
            if n % 30 == 0 {
                for (x, y) in columns() {
                    let actual: u32 = (0..TOP).map(|h| b.amount(x, y, h)).sum();
                    assert_eq!(b.depth(x, y), actual as f32 / FULL as f32);
                }
                assert_eq!(b.water(), total);
            }
        }
    }
    fn breach(b: &mut Basin) {
        for x in -3..=3 {
            b.expose(x, |_| false);
        }
    }
    #[test]
    fn only_a_real_breach_can_drain_the_reservoir_below_the_overflows() {
        let mut b = Basin::default();
        let initial = b.world.inventory();
        for _ in 0..180 {
            b.tick();
        }
        let lip = 29 * 9 * 6 * u64::from(FULL);
        assert!(b.stored() >= lip);
        assert!(b.world.sample(cell(0, DAM, CREST)).is_none());
        breach(&mut b);
        for _ in 0..180 {
            b.tick();
        }
        assert!(b.stored() < lip);
        for _ in 0..600 {
            b.tick();
        }
        assert!(b.stored() < lip / 2);
        assert_eq!(b.world.inventory(), initial);
    }
    #[test]
    fn pump_returns_only_available_water_and_cannot_overfill_the_lake() {
        let mut b = Basin::default();
        let initial = b.world.inventory();
        for _ in 0..200 {
            b.tick();
        }
        let before = b.stored();
        assert!(b.depth(8, 7) > 1.);
        b.pump = true;
        for _ in 0..200 {
            b.tick();
        }
        assert!(b.stored() > before);
        assert_eq!(b.world.inventory(), initial);
    }
}
