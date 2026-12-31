//! Open-air cutaway. Height zero is the first air cell above the paving.
//! Each duct terminates at the same grid face as its visible opening.
use roxlap_fluids::flow::{Draft, Exhaust, FULL, FluidWorld, HeatStore, Pos, Species};

pub const CEILING: i32 = 7;
pub const TOP: i32 = 13;
pub const PITCH: i32 = 6;
pub const BASE: i32 = 4;
pub const BATH: [Pos; 4] = [[5, 1, -1], [6, 1, -1], [5, 2, -1], [6, 2, -1]];
const IRON_CAPACITY: u32 = FULL * 5;
pub const TRAVEL: u32 = 18;
pub const DIP: u32 = 42;
pub const CYCLE: u32 = 2 * TRAVEL + DIP;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Outlet {
    Door,
    Flue,
    Roof,
    Wall,
}
use Outlet::{Door, Flue, Roof, Wall};
pub const PORTS: [Outlet; 4] = [Door, Flue, Roof, Wall];

impl Outlet {
    pub fn cells(self) -> impl Iterator<Item = Pos> {
        let (xs, ys, hs) = match self {
            Door => (4..=6, -3..=-3, 0..=3),
            Flue => (-4..=-2, -2..=-1, TOP..=TOP),
            Roof => (0..=3, -2..=1, CEILING..=CEILING),
            Wall => (-9..=-9, -1..=1, 4..=6),
        };
        xs.flat_map(move |x| {
            let hs = hs.clone();
            ys.clone()
                .flat_map(move |y| hs.clone().map(move |h| [x, y, -h]))
        })
    }
}

fn stack(x: i32, y: i32) -> bool {
    (-4..=-2).contains(&x) && (-2..=-1).contains(&y)
}
fn stove(x: i32, y: i32) -> bool {
    (-4..=-2).contains(&x) && (-2..=0).contains(&y)
}

pub fn domain() -> impl Iterator<Item = Pos> {
    (-9..=9).flat_map(|x| {
        (-3..=3).flat_map(move |y| {
            let lo = if stove(x, y) {
                2
            } else {
                i32::from(BATH.contains(&[x, y, -1]))
            };
            let hi = if stack(x, y) { TOP } else { CEILING };
            (lo..=hi).map(move |h| [x, y, -h])
        })
    })
}

pub struct Forge {
    pub world: FluidWorld,
    draft: Draft,
    open: [bool; 4],
    pub fire: bool,
    pub wind: bool,
    pub tiles: HeatStore,
    pub lost: Exhaust,
    pub poured: u64,
    pub fuel: u64,
    pub supplied: u64,
    pub condensed: u64,
    pub rain: Vec<(Pos, u32)>,
    pub iron: HeatStore,
    pub motion: Option<u32>,
}

impl Default for Forge {
    fn default() -> Self {
        let mut world = FluidWorld::default();
        for p in domain() {
            world.set_open(p, true);
        }
        world.set_free_fall(true);
        let mut f = Self {
            world,
            draft: Draft::new(domain()),
            open: [true, true, false, false],
            fire: true,
            wind: false,
            tiles: HeatStore::at(FULL * 1200, 20).unwrap(),
            lost: Exhaust::default(),
            poured: 0,
            fuel: 0,
            supplied: 0,
            condensed: 0,
            rain: Vec::new(),
            iron: HeatStore::at(IRON_CAPACITY, 20).unwrap(),
            motion: None,
        };
        for p in BATH {
            for [dx, dy] in [[1, 0], [-1, 0], [0, 1], [0, -1]] {
                let q = [p[0] + dx, p[1] + dy, p[2]];
                if !BATH.contains(&q) {
                    f.world.set_gate(p, q, false);
                }
            }
        }
        f.refill();
        f.sync();
        f
    }
}

impl Forge {
    pub fn open(&self, p: Outlet) -> bool {
        self.open[p as usize]
    }
    pub fn change(&mut self, p: Outlet) {
        self.open[p as usize] = matches!(p, Roof | Wall) || !self.open(p);
        self.sync();
    }
    pub fn gust(&mut self) {
        self.wind = !self.wind;
        self.sync();
    }
    fn sync(&mut self) {
        for port in PORTS {
            let outside = if port == Door && self.wind { 1.8 } else { 0. };
            for p in port.cells() {
                self.draft.vent(p, self.open(port).then_some(outside));
            }
        }
        for [x, y, _] in Flue.cells() {
            self.world
                .set_gate([x, y, -CEILING], [x, y, -CEILING - 1], self.open(Flue));
        }
    }

    pub fn air(&self, port: Outlet) -> f32 {
        port.cells().map(|p| self.draft.airflow(p)).sum()
    }
    pub fn stream(&self, port: Outlet) -> Exhaust {
        let mut e = Exhaust::default();
        for p in port.cells() {
            accumulate(&mut e, self.draft.exhaust(p));
        }
        e
    }

    fn refill(&mut self) {
        for p in BATH {
            let room = (FULL * 3 / 4).saturating_sub(self.world.sample(p).unwrap().water);
            self.poured += u64::from(self.world.add(p, Species::Water, room));
        }
    }

    pub fn quench(&mut self) {
        if self.motion.is_none() {
            self.refill();
            self.motion = Some(0);
        }
    }

    // The tongs carry a finite reservoir. The only external heat input
    // to the iron is at the grate, never while submerged in the bath.
    fn billet(&mut self) {
        if let Some(t) = self.motion {
            if (TRAVEL..TRAVEL + DIP).contains(&t) {
                for p in BATH {
                    self.world.contact(p, &mut self.iron, FULL * 18);
                    self.world.boil(p, FULL / 14);
                }
            }
            self.motion = (t + 1 < CYCLE).then_some(t + 1);
        } else if self.fire {
            let energy = self.iron.energy();
            let target = u64::from(IRON_CAPACITY) * 410;
            let heat = target.saturating_sub(energy).min(u64::from(FULL) * 38);
            self.iron = HeatStore::from_energy(IRON_CAPACITY, energy + heat).unwrap();
            self.supplied += heat;
        }
    }

    fn firebox(&mut self) {
        if !self.fire {
            return;
        }
        let mut coals = HeatStore::at(12 * FULL, 430).unwrap();
        let initial = coals.energy();
        for x in -4..=-2 {
            let p = [x, -1, -2];
            self.fuel += u64::from(self.world.add(p, Species::Smoke, FULL / 28));
            self.world.contact(p, &mut coals, FULL * 48);
            self.world.boil(p, FULL / 8);
        }
        self.supplied += initial - coals.energy();
    }

    fn ceiling(&mut self) {
        self.rain.clear();
        for x in -9..=9 {
            for y in -3..=3 {
                if stack(x, y) && self.open(Flue) {
                    continue;
                }
                if self.open(Roof) && (0..=3).contains(&x) && (-2..=1).contains(&y) {
                    continue;
                }
                let p = [x, y, -CEILING];
                self.world.contact(p, &mut self.tiles, FULL * 2);
                let n = self.world.condense_into(p, &mut self.tiles, FULL / 16);
                if n > 0 {
                    self.condensed += u64::from(n);
                    self.rain.push((p, n));
                }
            }
        }
    }

    pub fn step(&mut self) {
        self.billet();
        self.firebox();
        self.ceiling();
        accumulate(&mut self.lost, self.draft.tick(&mut self.world));
    }
}

fn accumulate(sum: &mut Exhaust, e: Exhaust) {
    sum.smoke += e.smoke;
    sum.steam += e.steam;
    sum.energy += e.energy;
}
