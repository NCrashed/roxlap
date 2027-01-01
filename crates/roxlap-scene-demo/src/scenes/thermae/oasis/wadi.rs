//! A finite cistern, an erodible hillside and a settling basin.
//! Same quarter-metre pitch in the tank and on the bank.
use roxlap_fluids::{
    flow::{FULL as V, FluidWorld, Species},
    granular::{Bank, FULL as S, Soil},
};

pub const W: usize = 56;
pub const H: usize = 76;
pub const TANK: [i32; 3] = [20, 12, 6];
pub const THROAT: usize = 4;
const MOUTH: usize = (W - THROAT) / 2;
const LAKE: u32 = 6 * V;
pub const RATE: f64 = 30.;

#[derive(Default, Debug)]
pub struct Inventory {
    pub tank: u64,
    pub free: u64,
    pub pores: u64,
    pub sand: u64,
    pub silt: u64,
    pub bag: u32,
}
impl Inventory {
    pub fn total(&self) -> [u64; 2] {
        [
            self.tank + self.free + self.pores,
            self.sand + self.silt + u64::from(self.bag),
        ]
    }
}
pub struct Wadi {
    pub cells: Vec<Bank>,
    pub tank: FluidWorld,
    pub gate: bool,
    pub pump: bool,
    pub bag: u32,
    pub tick: u64,
    pub feed: u32,
    faces: [Vec<(usize, usize)>; 4],
}

fn bank(x: f32, y: f32) -> Bank {
    let r = ((x - 29.) * 0.88).hypot(y - 55.);
    let side = (x - 27.5 + 5. * (y * 0.154).sin()).abs();
    let up = (43. - y).max(0.);
    let slope = up * 0.235 + side * 0.225 * (up / 14.).min(1.);
    let ripple = 0.16 * (0.62 * x + 0.38 * y).sin() * (0.46 * y).cos();
    let ridge = (6. - (x - 28.).hypot(y - 22.)).max(0.) * 0.255;
    let h = 6.9 + slope + ridge - 0.34 * (16. - r).max(0.) + ripple;
    let sand = ((h - 1.).min(3.5) * S as f32) as u32;
    let rock = (h * V as f32) as u32 - (sand * 8).div_ceil(5);
    let mut b = Bank::new(rock, V * 32).unwrap();
    b.deposit(sand);
    // Set the initial water table before admitting surface water. A wet
    // shoreline in hydrostatic equilibrium should stay put with the gate shut.
    let wet = LAKE.saturating_sub(rock);
    b.pour((wet * 3 / 8).min((sand * 3).div_ceil(5)));
    b.finish(Soil {
        permeability: V * 4,
        ..Soil::default()
    });
    b.pour(LAKE.saturating_sub(b.surface().floor()));
    b
}
fn cistern() -> FluidWorld {
    let mut w = FluidWorld::default();
    let [width, length, height] = TANK;
    for z in 0..height {
        for y in 0..length {
            for x in 0..width {
                let p = [x, y, z];
                w.set_open(p, true);
                w.add(p, Species::Water, V);
            }
        }
    }
    w
}

fn faces() -> [Vec<(usize, usize)>; 4] {
    let mut out: [Vec<_>; 4] = std::array::from_fn(|_| Vec::new());
    for i in 0..W * H {
        if i % W != W - 1 {
            out[i % 2].push((i, i + 1));
        }
        if i + W < W * H {
            out[2 + i / W % 2].push((i, i + W));
        }
    }
    out
}

fn exchange(a: &mut Bank, b: &mut Bank, soil: Soil) {
    let (hi, lo) = if a.table() > b.table() {
        (&mut *a, &mut *b)
    } else {
        (&mut *b, &mut *a)
    };
    hi.seep_to(lo, soil.permeability);
    let (hi, lo) = if a.surface().level() > b.surface().level() {
        (&mut *a, &mut *b)
    } else {
        (&mut *b, &mut *a)
    };
    // A donor can participate in four batches. Leaving a share for
    // later faces prevents alternating empty sites in shallow runoff.
    let budget = hi.surface().depth().div_ceil(2);
    hi.runoff_to(
        lo,
        Soil {
            discharge: soil.discharge.min(budget),
            ..soil
        },
    );
    let (hi, lo) = if a.surface().floor() > b.surface().floor() {
        (a, b)
    } else {
        (b, a)
    };
    hi.slump_to(lo);
}

impl Wadi {
    pub fn new() -> Self {
        Self {
            cells: (0..W * H)
                .map(|i| bank((i % W) as f32, (i / W) as f32))
                .collect(),
            tank: cistern(),
            gate: false,
            pump: false,
            bag: 0,
            tick: 0,
            feed: 0,
            faces: faces(),
        }
    }
    pub fn inventory(&self) -> Inventory {
        let mut m = Inventory {
            tank: self.tank.inventory().water,
            bag: self.bag,
            ..Inventory::default()
        };
        for b in &self.cells {
            m.free += u64::from(b.water());
            m.sand += u64::from(b.sand());
            m.pores += u64::from(b.pores());
            m.silt += u64::from(b.suspended());
        }
        m
    }
    fn ports(&mut self) {
        self.feed = 0;
        let [width, length, height] = TANK;
        for i in 0..THROAT {
            let x = (width - THROAT as i32) / 2 + i as i32;
            if self.gate {
                self.feed +=
                    self.cells[MOUTH + i].feed(&mut self.tank, [x, length - 1, height - 1], V / 3);
            }
            if self.pump {
                self.cells[55 * W + MOUTH + i].drain_to(&mut self.tank, [x, 0, 0], V / 3);
            }
        }
        self.tank.tick();
    }
    pub fn step(&mut self) {
        self.ports();
        let soil = Soil {
            permeability: 96,
            settling: 220,
            shear: V / 48,
            ..Soil::default()
        };
        // Alternate both the preferred axis and the parity of disjoint faces.
        for batch in 0..4 {
            for &(i, j) in &self.faces[batch ^ (self.tick as usize & 3)] {
                let (lo, hi) = self.cells.split_at_mut(j);
                exchange(&mut lo[i], &mut hi[0], soil);
            }
        }
        for b in &mut self.cells {
            b.finish(soil);
        }
        self.tick += 1;
    }
    pub fn shovel(&mut self, [x, y]: [usize; 2], take: bool) {
        for v in y.saturating_sub(2)..=(y + 2).min(H - 1) {
            for u in x.saturating_sub(2)..=(x + 2).min(W - 1) {
                let b = &mut self.cells[v * W + u];
                if take {
                    self.bag += b.dig(2 * S);
                } else {
                    self.bag -= b.deposit(self.bag.min(2 * S));
                }
            }
        }
    }
}
