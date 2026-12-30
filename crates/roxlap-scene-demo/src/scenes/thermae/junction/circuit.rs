//! Three nine-column reservoirs. The floor is shared by the physics
//! and the masonry so a valve always straddles the face it controls.
use roxlap_fluids::flow::{FULL, FluidWorld, Pos, Species};
use std::collections::BTreeMap;

pub const TAPS: [Pos; 3] = [[0, -6, 0], [-10, 0, 0], [10, 0, 0]];
pub const VALVES: [[Pos; 2]; 4] = [
    [[-3, 0, 0], [-4, 0, 0]],
    [[3, 0, 0], [4, 0, 0]],
    [[0, 5, 0], [1, 5, 0]],
    [[0, -3, 0], [0, -2, 0]],
];
pub const HEIGHT: i32 = 14;

pub fn bed() -> impl Iterator<Item = Pos> {
    (-10..=10)
        .map(|x| [x, 0, 0])
        .chain((-6..0).map(|y| [0, y, 0]))
        .chain((-7..=7).map(|x| [x, 5, 0]))
        .chain(
            [-7, 7]
                .into_iter()
                .flat_map(|x| (1..5).map(move |y| [x, y, 0])),
        )
}

fn columns([x, y, _]: Pos) -> impl Iterator<Item = [i32; 2]> {
    (-1..=1).flat_map(move |i| (-1..=1).map(move |j| [x + i, y + j]))
}

pub struct Circuit {
    pub world: FluidWorld,
    pub pump: bool,
    pub returned: [u32; 2],
    flow: BTreeMap<(Pos, Pos), i64>,
}
impl Default for Circuit {
    fn default() -> Self {
        let mut world = FluidWorld::default();
        for p in bed() {
            world.set_open(p, true);
            world.add(p, Species::Water, FULL);
        }
        for (tap, level) in TAPS.into_iter().zip([12, 2, 2]) {
            for [x, y] in columns(tap) {
                for h in 1..=HEIGHT {
                    world.set_open([x, y, -h], true);
                    if h <= level {
                        world.add([x, y, -h], Species::Water, FULL);
                    }
                }
            }
        }
        assert!(world.add_pressure_network([-10, -6, 0], [10, 5, 0], &TAPS));
        let mut c = Self {
            world,
            pump: true,
            returned: [0; 2],
            flow: BTreeMap::new(),
        };
        c.toggle(2);
        c
    }
}

impl Circuit {
    pub fn open(&self, i: usize) -> bool {
        let [a, b] = VALVES[i];
        self.world.connected(a, b)
    }
    pub fn toggle(&mut self, i: usize) {
        let [a, b] = VALVES[i];
        self.world.set_gate(a, b, !self.open(i));
    }
    pub fn levels(&self) -> [f64; 3] {
        TAPS.map(|tap| {
            // The pump can leave a partly filled layer below a full one.
            // Hydrostatic head stops there, but the gauge counts all water.
            let water: u32 = columns(tap)
                .flat_map(|[x, y]| (1..=HEIGHT).map(move |h| [x, y, -h]))
                .map(|p| self.world.sample(p).unwrap().water)
                .sum();
            f64::from(water) / (9. * f64::from(FULL))
        })
    }
    pub fn flux(&self, a: Pos, b: Pos) -> i64 {
        let sent = |p, q| self.flow.get(&(p, q)).copied().unwrap_or(0);
        sent(a, b) - sent(b, a)
    }
    /// Switch the same valves as the keyboard during a deterministic capture.
    pub fn tour(&mut self) {
        match self.world.tick_number() {
            45 | 225 => self.toggle(0),
            100 | 260 => self.toggle(2),
            170 | 305 => self.toggle(1),
            330 => self.pump = false,
            _ => {}
        }
    }
    pub fn step(&mut self) {
        self.returned = [0; 2];
        if self.pump {
            for (i, side) in [-1, 1].into_iter().enumerate() {
                self.returned[i] = self.world.transfer(
                    [11 * side, 0, -1],
                    [side, -6, -HEIGHT],
                    Species::Water,
                    FULL / 8,
                );
            }
        }
        self.flow.clear();
        self.world
            .tick_with_pressure(|a, b, n| *self.flow.entry((a, b)).or_default() += i64::from(n));
    }
}
