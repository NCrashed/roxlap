//! Quarter-metre columns. The deck is a metre above the bottom.
//! Both stamps touch down after 0.6 s, one lowered and one released.
use super::super::pit::{DT, METRE, Person};
use roxlap_fluids::{
    flow::{FULL, WaterColumn},
    granular::{Dilatant, Footing, Suspension},
};

pub const W: usize = 40;
pub const H: usize = 20;
pub const CELL: f32 = 4.;
const PITCH: f32 = CELL / METRE;
const DENSITY: f32 = 1250.;
pub const POSTS: [[f32; 2]; 2] = [[-42., -6.], [42., -6.]];
const STAMP: Footing = Footing {
    mass_kg: 740.,
    area_m2: 0.64,
    volume_m3: 0.46,
    height_m: 1.2,
};
const FEET: Footing = Footing {
    mass_kg: 78.,
    area_m2: 0.043,
    volume_m3: 0.078,
    height_m: 1.7,
};

#[derive(Default, Clone, Copy)]
pub struct Command {
    pub wish: [f32; 2],
    pub run: bool,
    pub stomp: bool,
}

pub fn centre(i: usize) -> [f32; 2] {
    [
        ((i % W) as f32 + 0.5 - W as f32 * 0.5) * CELL,
        ((i / W) as f32 + 0.5 - H as f32 * 0.5) * CELL,
    ]
}
pub(super) fn index([x, y]: [f32; 2]) -> Option<usize> {
    let u = (x / CELL + W as f32 * 0.5).floor() as i32;
    let v = (y / CELL + H as f32 * 0.5).floor() as i32;
    ((0..W as i32).contains(&u) && (0..H as i32).contains(&v)).then(|| v as usize * W + u as usize)
}

pub(super) fn free([x, y]: [f32; 2]) -> bool {
    x.abs() <= 75.
        && y.abs() <= 55.
        && POSTS
            .iter()
            .all(|[a, b]| (x - a).abs() > 16. || (y - b).abs() > 12.)
}

fn stride(p: &mut Person, cmd: Command) -> f32 {
    let [x, y] = cmd.wish;
    let moving = cmd.wish != [0.; 2];
    let running = cmd.run && moving;
    let pace = if running { 60. } else { 23. };
    let old = p.pos;
    if moving {
        p.yaw = x.atan2(-y);
        p.slide(cmd.wish, pace / (1. + p.depth * 2.), free);
    }
    let speed = (old[0] - p.pos[0]).hypot(old[1] - p.pos[1]) / (DT * METRE);
    p.phase += DT * if running || cmd.stomp { 17. } else { 9. };
    p.action += (f32::from(moving || cmd.stomp) - p.action) * 0.22;
    p.reach += (f32::from(running) - p.reach) * 0.14;
    // Transfer the foot's downward speed during the loaded part of a stride.
    let landing = (1. - p.phase.sin().abs()).max(0.);
    (0.53 * speed * landing).max(if cmd.stomp { 3. } else { 0. })
}

fn local([x, y]: [f32; 2], [a, b]: [f32; 2], speed: f32) -> f32 {
    speed * (1. - ((x - a).powi(2) + (y - b).powi(2)) / 225.).max(0.)
}

const FALL: f32 = 0.6;
const LOWER: f32 = 0.36;
const G: f32 = 9.81;
const START: [f32; 2] = [LOWER * FALL, 0.5 * G * FALL * FALL];

pub struct Bath {
    pub cells: Vec<Suspension>,
    pub person: Person,
    pub tick: u32,
    pub clearance: [f32; 2],
    drop_age: Option<u32>,
    depth: [f32; 2],
}

impl Bath {
    pub fn new() -> Self {
        let mut column = WaterColumn::new(0, 12 * FULL).unwrap();
        column.pour(4 * FULL);
        Self {
            cells: vec![Suspension::new(column, Dilatant::default()); W * H],
            person: Person::default(),
            tick: 0,
            clearance: START,
            drop_age: None,
            depth: [0.; 2],
        }
    }
    // A dam-break initial condition. Concentrate the same batch in the
    // middle half and remove the partitions at time zero.
    pub fn release(&mut self) {
        *self = Self::new();
        for (i, c) in self.cells.iter_mut().enumerate() {
            if (H / 4..3 * H / 4).contains(&(i / W)) {
                c.pour(4 * FULL);
            } else {
                c.take(4 * FULL);
            }
        }
    }
    pub fn drop_pair(&mut self) {
        self.drop_age = Some(0);
        self.clearance = START;
        self.depth = [0.; 2];
    }
    pub fn depths(&self) -> [f32; 2] {
        self.depth
    }
    pub fn at(&self, pos: [f32; 2]) -> Option<&Suspension> {
        index(pos).map(|i| &self.cells[i])
    }
    pub fn locked(&self) -> f32 {
        self.at(self.person.pos).map_or(0., Suspension::locked)
    }
    fn fall(&mut self) -> [f32; 2] {
        let Some(age) = self.drop_age.as_mut() else {
            return [0.; 2];
        };
        *age += 1;
        let t = (*age as f32 * DT).min(FALL);
        self.clearance = [LOWER * (FALL - t), 0.5 * G * (FALL * FALL - t * t)];
        if t == FALL {
            self.drop_age = None;
            [LOWER, G * FALL]
        } else {
            [0.; 2]
        }
    }
    // Spread the submerged volume over the nine columns under each
    // plunger. The physical bottom stays one metre below the deck.
    fn displace(&mut self, post: [f32; 2], depth: f32) {
        let middle = index(post).unwrap();
        let volume = STAMP.volume_m3 * depth / STAMP.height_m;
        let floor = (volume / (9. * PITCH.powi(3)) * FULL as f32).round() as u32;
        for row in [middle - W, middle, middle + W] {
            for cell in &mut self.cells[row - 1..=row + 1] {
                assert!(cell.set_floor(floor));
            }
        }
    }

    fn contacts(&mut self) {
        for (k, post) in POSTS.into_iter().enumerate() {
            if self.clearance[k] == 0. {
                let site = self.at(post).unwrap();
                let mut bed = site.support(PITCH);
                bed.depth_m = site.column().level() as f32 / FULL as f32 * PITCH;
                self.depth[k] = STAMP.settle_in(self.depth[k], bed, 0., DT, DENSITY);
            }
            self.displace(post, self.depth[k]);
        }
        let p = &mut self.person;
        p.depth = match index(p.pos) {
            Some(i) => {
                let to_deck = H as f32 * CELL * 0.5 - p.pos[1].abs();
                let support = self.cells[i].support(PITCH);
                FEET.settle_in(p.depth, support, 0., DT, DENSITY)
                    .min(to_deck / 10.)
            }
            None => 0.,
        };
    }
    pub fn step(&mut self, cmd: Command) {
        let speed = stride(&mut self.person, cmd);
        let feet = if index(self.person.pos).is_some() {
            speed
        } else {
            0.
        };
        let hit = self.fall();
        for (i, cell) in self.cells.iter_mut().enumerate() {
            let pos = centre(i);
            let mut speed = local(pos, self.person.pos, feet);
            for (post, strike) in POSTS.into_iter().zip(hit) {
                speed = speed.max(local(pos, post, strike));
            }
            cell.advance(speed, DT);
        }
        self.level();
        self.contacts();
        self.tick += 1;
    }

    fn level(&mut self) {
        // Reverse both sweeps each tick so a release has no preferred bank.
        for n in 0..self.cells.len() {
            let i = if self.tick % 2 == 0 {
                n
            } else {
                self.cells.len() - 1 - n
            };
            let (before, after) = self.cells.split_at_mut(i);
            if i >= W {
                after[0].exchange(&mut before[i - W], DT);
            }
            if i % W != 0 {
                after[0].exchange(&mut before[i - 1], DT);
            }
        }
    }
}
