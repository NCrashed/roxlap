//! Shared cell footprint for the architectural shell, tools and dry sand.
//! Lengths below are in 1/4 metre cells. The pavement is at z=0.
use roxlap_fluids::granular::{Drift, DriftFrame, FULL, Pos, Transfer};
use roxlap_physics::checkpoint::{Reader, Writer};
use serde::{Deserialize, Serialize};
use std::{io, path::Path};

pub const LO: [i32; 2] = [-42, -36];
pub const DIMS: [u16; 2] = [84, 92];
pub const FRONT: i32 = -7;
pub const BACK: i32 = -29;
pub const LEFT: i32 = -19;
pub const RIGHT: i32 = 13;
pub const ROOF: i32 = 15;
pub const PITCH: i32 = 4;
pub const CENTRE: i32 = -4;
pub const RATE: f64 = 30.;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edit {
    Door,
    Breach,
    Roof,
}

#[derive(Default, Clone, Copy, Serialize, Deserialize)]
pub struct Shell {
    pub open: bool,
    pub breach: bool,
    pub roof_hole: bool,
}

pub fn opening(x: i32) -> i32 {
    8 + (16 - (x - CENTRE).pow(2)).max(0).isqrt()
}
fn front_opening(x: i32, h: i32) -> Option<Edit> {
    if (x - CENTRE).abs() <= 4 && h <= opening(x) {
        return Some(Edit::Door);
    }
    if (x - 6).abs() <= 3 && h <= 9 - (x - 6).abs() {
        return Some(Edit::Breach);
    }
    None
}
fn cut([x, y, z]: Pos) -> Option<Edit> {
    if y == FRONT {
        return front_opening(x, -z);
    }
    if z == -ROOF && (-5..=5).contains(&x) && (-23..=-14).contains(&y) {
        return Some(Edit::Roof);
    }
    None
}

impl Shell {
    pub fn missing(self, p: Pos) -> bool {
        match cut(p) {
            Some(Edit::Door) => self.open,
            Some(Edit::Breach) => self.breach,
            Some(Edit::Roof) => self.roof_hole,
            None => false,
        }
    }
    fn change(&mut self, edit: Edit) {
        match edit {
            Edit::Door => self.open = !self.open,
            Edit::Breach => self.breach = true,
            Edit::Roof => self.roof_hole = true,
        }
    }
}

pub fn house() -> impl Iterator<Item = Pos> {
    (BACK..=FRONT).flat_map(|y| {
        (LEFT..=RIGHT).flat_map(move |x| {
            let wall = y == BACK || y == FRONT || x == LEFT || x == RIGHT;
            let low = if wall { 1 } else { ROOF };
            (low..=ROOF).map(move |h| [x, y, -h])
        })
    })
}

pub fn stairs() -> impl Iterator<Item = (i32, i32)> {
    (-23..=5).map(|y| (y, ((6 - y) / 2 + 1).min(ROOF)))
}

fn shell(plan: Shell) -> Drift {
    let mut d = Drift::new(LO, DIMS);
    for p in house().filter(|&p| !plan.missing(p)) {
        d.wall(p, true);
    }
    for (y, rise) in stairs() {
        for x in RIGHT + 1..=RIGHT + 7 {
            for h in 1..=rise {
                d.wall([x, y, -h], true);
            }
        }
    }
    for (x, y) in PALMS {
        for h in 1..=19 {
            d.wall([x, y, -h], true);
        }
    }
    d
}
pub const PALMS: [(i32, i32); 3] = [(-27, -3), (27, 1), (-36, 17)];

// The roof parapet slows pickup. Stagger gusts across the paving too,
// otherwise identical thin layers travel across the yard in lockstep.
pub(super) fn sheltered([x, y, z]: Pos, tick: u64) -> bool {
    let roof = (LEFT..=RIGHT).contains(&x) && (BACK..=FRONT).contains(&y) && z < -ROOF;
    let exposure = if roof { 90 } else { 250 };
    let hash = (tick as u32).wrapping_mul(0x9e37_79b9)
        ^ (x as u32).wrapping_mul(0x85eb_ca6b)
        ^ (y as u32).wrapping_mul(0xc2b2_ae35);
    (hash ^ (hash >> 16)).wrapping_mul(0x7feb_352d) >> 24 >= exposure
}

#[derive(Clone)]
pub struct Plot {
    pub sand: Drift,
    pub transfers: Vec<Transfer>,
    pub shell: Shell,
    pub wind: i32,
    pub bag: u64,
    pub tick: u64,
}
impl Plot {
    pub fn new() -> Self {
        let shell_plan = Shell::default();
        let mut sand = shell(shell_plan);
        for x in -38..=38 {
            for y in 7..56 {
                let crest = 36. + 4. * (x as f64 * 0.12).sin();
                let taper = 1. - (x as f64 / 39.).powi(2);
                let height = (14.5 * taper - (f64::from(y) - crest).abs() * 0.54).max(0.);
                let mut q = (height * f64::from(FULL)) as u32;
                for h in 1..=q.div_ceil(FULL) as i32 {
                    q -= sand.pour([x, y, -h], q);
                }
            }
        }
        Self {
            sand,
            transfers: Vec::new(),
            shell: shell_plan,
            bag: 0,
            tick: 0,
            wind: 0,
        }
    }
    pub fn stock(&self) -> u64 {
        self.bag + self.sand.inventory()
    }
    pub fn inside(&self) -> u64 {
        self.sand
            .occupied()
            .filter(|([x, y, z], _)| {
                *x > LEFT && *x < RIGHT && *y > BACK && *y < FRONT && *z > -ROOF
            })
            .map(|(_, q)| u64::from(q))
            .sum()
    }
    pub fn focus(&mut self, [cx, cy]: [i32; 2]) {
        self.sand
            .refine(|[x, y]| x.abs_diff(cx) < 9 && y.abs_diff(cy) < 9);
    }
    pub fn step(&mut self) -> bool {
        let gust = if self.tick.is_multiple_of(3) {
            self.wind
        } else {
            0
        };
        self.transfers.clear();
        let m = self.sand.tick_traced(
            [0, gust],
            |p| sheltered(p, self.tick),
            |m| self.transfers.push(m),
        );
        self.tick = self.tick.wrapping_add(1);
        m.fallen + m.slid != 0
    }

    pub fn change(&mut self, edit: Edit) -> bool {
        let area = || house().filter(|&p| cut(p) == Some(edit));
        let close = edit == Edit::Door && self.shell.open;
        if close && area().any(|p| self.sand.sample(p) != Some(0)) {
            return false;
        }
        self.shell.change(edit);
        for p in area() {
            self.sand.wall(p, close);
        }
        true
    }
    pub fn scoop(&mut self, p: Pos) {
        for q in brush(&self.sand, p) {
            self.bag += u64::from(self.sand.take(q, FULL));
        }
    }
    pub fn drop(&mut self, p: Pos) {
        for q in brush(&self.sand, p) {
            let accepted = self.sand.pour(q, self.bag.min(u64::from(FULL)) as u32);
            self.bag -= u64::from(accepted);
            if self.bag == 0 {
                return;
            }
        }
    }
    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut w = Writer::create(path)?;
        w.write(&(*b"RXCORT01", self.shell, self.wind, self.bag, self.tick))?;
        w.write(&self.sand.snapshot())?;
        w.commit()
    }
    pub fn load(path: &Path) -> io::Result<Self> {
        let mut r = Reader::open(path)?;
        let (magic, plan, wind, bag, tick): ([u8; 8], Shell, i32, u64, u64) = r.read()?;
        let frame: DriftFrame = r.read()?;
        r.finish()?;
        let mut sand = shell(plan);
        let invalid = || io::Error::new(io::ErrorKind::InvalidData, "bad courtyard checkpoint");
        if magic != *b"RXCORT01" || wind.abs_diff(0) > 1 || !sand.restore(frame) {
            return Err(invalid());
        }
        if bag.checked_add(sand.inventory()) != Some(Self::new().stock()) {
            return Err(invalid());
        }
        Ok(Self {
            sand,
            transfers: Vec::new(),
            shell: plan,
            wind,
            bag,
            tick,
        })
    }
}
// Flood only face-connected cells. A scoop beside a door must not
// pick up the sand on the other side of a closed wall.
fn brush(field: &Drift, start: Pos) -> Vec<Pos> {
    let mut found = Vec::new();
    if field.sample(start).is_none() {
        return found;
    }
    found.push(start);
    let mut i = 0;
    while i < found.len() {
        for axis in 0..3 {
            for sign in [-1, 1] {
                let mut p = found[i];
                p[axis] += sign;
                let distance = (0..3).map(|k| (p[k] - start[k]).pow(2)).sum::<i32>();
                if distance <= 6 && !found.contains(&p) && field.sample(p).is_some() {
                    found.push(p);
                }
            }
        }
        i += 1;
    }
    found
}
