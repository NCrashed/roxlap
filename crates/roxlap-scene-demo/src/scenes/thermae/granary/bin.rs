//! Lattice coordinates are local to one bay. Z=0 is the paving.
//! Every board that can move occupies real cells of the same chamber.
use roxlap_fluids::granular::{Bed, Bulk, FULL, Loads, Pos};
use std::collections::BTreeSet;

pub const PITCH: f64 = 0.125;
pub const FRONT: i32 = 7;
pub const TOP: i32 = -40;
pub const SILL: i32 = -20;
pub const R: i32 = 9;
pub const HALF: i32 = 15;
pub const BACK: i32 = -9;
pub const END: i32 = 24;
pub const WIDTH: i32 = 5;
pub const TILT: i32 = 12;

pub fn panel() -> impl Iterator<Item = Pos> {
    (TOP..SILL).flat_map(|z| (-R..=R).map(move |x| [x, FRONT, z]))
}

fn strip(i: i32) -> impl Iterator<Item = Pos> {
    (-1..=1).map(move |y| [i - 2, y, SILL])
}

fn domain() -> impl Iterator<Item = Pos> {
    let store =
        (TOP..SILL).flat_map(|z| (-6..=FRONT).flat_map(move |y| (-R..=R).map(move |x| [x, y, z])));
    let apron = (TOP..=SILL)
        .flat_map(|z| (FRONT + 1..=FRONT + 2).flat_map(move |y| (-R..=R).map(move |x| [x, y, z])));
    let yard = (SILL + 1..0)
        .flat_map(|z| (BACK..=END).flat_map(move |y| (-HALF..=HALF).map(move |x| [x, y, z])));
    store
        .chain(apron)
        .chain((0..WIDTH).flat_map(strip))
        .chain(yard)
}

pub fn deck(y: i32, tip: i32) -> i32 {
    -4 - (6 - y) * tip / TILT
}

fn surface(x: i32, y: i32, tip: i32) -> i32 {
    let rail = x.abs() == 8 || y == -6 || (y == 6 && tip == 0);
    deck(y, tip) - if rail { 3 } else { 0 }
}

// A fixed apron under the hinge deflects the discharged pile. Its ends
// wrap back to the front wheels. The rest of the undercarriage stays open.
fn apron() -> impl Iterator<Item = Pos> {
    let front = (-8..=8).map(|x| (x, 6));
    let sides = [-8, 8]
        .into_iter()
        .flat_map(|x| (3..6).map(move |y| (x, y)));
    front
        .chain(sides)
        .flat_map(|(x, y)| (deck(6, 0) + 1..0).map(move |z| [x, y, z]))
}

pub fn wagon(tip: i32) -> BTreeSet<Pos> {
    let mut cells: BTreeSet<_> = apron().collect();
    for y in -6..=6 {
        let z = deck(y, tip);
        for x in -8i32..=8 {
            cells.extend((surface(x, y, tip)..=z).map(|h| [x, y, h]));
        }
    }
    cells
}

#[derive(Default, Debug)]
pub struct Reading {
    pub bin: u64,
    pub cart: u64,
    pub loose: u64,
    pub ground: u64,
    pub loads: Loads,
}

fn on_cart([x, y, z]: Pos, tip: i32, support: Option<Pos>) -> bool {
    x.abs() <= 8 && y.abs() <= 6 && (z == surface(x, y, tip) - 1 || support == Some([x, y, z]))
}

impl Reading {
    fn measure(bed: &Bed, bulk: Bulk, tip: i32) -> Self {
        let mut r = Self::default();
        // In reverse coordinate order each column arrives bottom first.
        // Weigh only contiguous material bearing on the deck, never the jet.
        let mut support = None;
        let mut pile = None;
        for ([x, y, z], q) in bed.occupied().rev() {
            let amount = u64::from(q);
            if z < SILL && y < FRONT {
                r.bin += amount;
            } else if on_cart([x, y, z], tip, support) {
                r.cart += amount;
                if q == FULL {
                    support = Some([x, y, z - 1]);
                }
            } else {
                r.loose += amount;
                if z == -1 || pile == Some([x, y, z]) {
                    r.ground += amount;
                    if q == FULL {
                        pile = Some([x, y, z - 1]);
                    }
                }
            }
        }
        let size = [(2 * R + 1) as f64 * PITCH, 13. * PITCH];
        r.loads = bulk.loads(size, bulk.kg(r.bin, PITCH));
        r
    }
}

/// Positive changes in supported inventory during one fixed step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Flow {
    pub out: u64,
    pub tray: u64,
    pub floor: u64,
}

pub struct Bin {
    pub flow: Flow,
    pub cut_at: [f32; 2],
    pub bulk: Bulk,
    pub bed: Bed,
    pub read: Reading,
    pub initial: u64,
    pub gate: i32,
    pub tip: i32,
    pub jammed: bool,
    pub tick: u32,
    pub revision: u32,
    pub face: u32,
    pub broken: bool,
    gate_target: i32,
    tip_target: i32,
}

impl Bin {
    pub fn new(bulk: Bulk) -> Self {
        let mut bed = Bed::new(domain());
        bed.set_material(bulk);
        bed.move_solid(
            [],
            panel().chain((0..WIDTH).flat_map(strip)).chain(wagon(0)),
            0,
        )
        .unwrap();
        for p in domain().filter(|&[_, y, z]| (-35..SILL).contains(&z) && y < FRONT) {
            bed.pour(p, FULL);
        }
        let initial = bed.inventory();
        let read = Reading::measure(&bed, bulk, 0);
        Self {
            flow: Flow::default(),
            cut_at: [0., 0.],
            bulk,
            bed,
            read,
            initial,
            gate: 0,
            tip: 0,
            jammed: false,
            tick: 0,
            revision: 0,
            face: 0,
            broken: false,
            gate_target: 0,
            tip_target: 0,
        }
    }

    pub fn kg(&self, q: u64) -> f64 {
        self.bulk.kg(q, PITCH)
    }

    pub fn toggle_gate(&mut self) {
        self.gate_target = WIDTH - self.gate_target;
    }
    pub fn toggle_tip(&mut self) {
        self.tip_target = TILT - self.tip_target;
    }

    fn cut(&mut self, select: impl Fn(i32, i32) -> bool) {
        let cut = panel().filter(|&p| select(p[0], p[2]) && self.bed.sample(p).is_none());
        let cells: Vec<_> = cut.collect();
        if cells.is_empty() {
            return;
        }
        let centre =
            |axis: usize| cells.iter().map(|p| p[axis] as f32).sum::<f32>() / cells.len() as f32;
        self.cut_at = [2. * centre(0), -2. * centre(2) - 1.];
        self.bed.move_solid(cells, [], 0).unwrap();
        self.face += 1;
    }

    pub fn drill(&mut self, x: i32, z: i32) {
        self.cut(|u, h| (u - x).pow(2) + (h - z).pow(2) <= 5);
    }

    pub fn fail(&mut self) {
        self.broken = true;
        self.cut(|x, z| x.abs() <= 6 && z >= -30);
    }

    fn slide(&mut self) -> bool {
        let next = self.gate + (self.gate_target - self.gate).signum();
        let moved = if next > self.gate {
            self.bed.move_solid(strip(self.gate), [], 0)
        } else {
            self.bed.move_solid([], strip(next), 256)
        };
        if moved.is_ok() {
            self.gate = next;
        }
        moved.is_ok()
    }

    fn tilt(&mut self) -> bool {
        let next = self.tip + (self.tip_target - self.tip).signum();
        let a = wagon(self.tip);
        let b = wagon(next);
        let result =
            self.bed
                .move_solid(a.difference(&b).copied(), b.difference(&a).copied(), 4096);
        if result.is_ok() {
            self.tip = next;
        }
        result.is_ok()
    }

    fn actuate(&mut self) {
        if self.tick.is_multiple_of(3) {
            let gate_ok = self.gate == self.gate_target || self.slide();
            let cart_ok = self.tip == self.tip_target || self.tilt();
            self.jammed = !(gate_ok && cart_ok);
        }
    }

    pub fn step(&mut self) {
        self.tick = self.tick.wrapping_add(1);
        self.flow = Flow::default();
        self.actuate();
        if self.bed.is_sleeping() {
            return;
        }
        self.bed.tick();
        self.revision += 1;
        let next = Reading::measure(&self.bed, self.bulk, self.tip);
        self.flow = Flow {
            out: self.read.bin.saturating_sub(next.bin),
            tray: next.cart.saturating_sub(self.read.cart),
            floor: next.ground.saturating_sub(self.read.ground),
        };
        self.read = next;
    }
}
