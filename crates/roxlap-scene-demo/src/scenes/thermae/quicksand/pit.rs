//! Same quarter-metre pitch and vertical datum as Oasis. The spring
//! drives pore pressure inside a wet lens without adding surface water.
use roxlap_fluids::{
    flow,
    granular::{Bank, Bearing, FULL, Footing, Quicksand, Soil},
};

pub const DT: f32 = 1. / 60.;
pub const METRE: f32 = 16.;
const CELL: i32 = 4;
pub const W: usize = 40;
pub const H: usize = 30;
pub const CARGO: [[f32; 2]; 3] = [[-36., -1.], [36., -1.], [13., -24.]];
const BOX: Footing = Footing {
    mass_kg: 450.,
    area_m2: 0.64,
    volume_m3: 0.64,
    height_m: 1.,
};
const LOADS: [Footing; 3] = [
    BOX,
    Footing {
        area_m2: 3.2,
        ..BOX
    },
    Footing {
        mass_kg: 1450.,
        height_m: 1.3,
        ..BOX
    },
];

#[derive(Default, Clone, Copy)]
pub struct Controls {
    pub wish: [f32; 2],
    pub struggle: bool,
    pub spread: bool,
    pub winch: bool,
}

#[derive(Debug)]
pub struct Person {
    pub pos: [f32; 2],
    pub depth: f32,
    pub yaw: f32,
    pub phase: f32,
    pub action: f32,
    pub reach: f32,
}

pub struct Site {
    bank: Bank,
    pub sand: Quicksand,
    pub pos: [f32; 2],
    pub wet: f32,
}

// The same wet lens is sampled at bed centres and at terrain resolution.
pub fn profile(x: f32, y: f32) -> (f32, f32) {
    let r = (x / 63.).hypot((y + 1.) / 40.) + 0.052 * (x * 0.17 + y * 0.11).sin();
    (
        ((1.16 - r) * 4.).clamp(0., 1.),
        ((1. - r) * 5.).clamp(0., 1.),
    )
}
const HALF_X: i32 = W as i32 * CELL / 2;
const HALF_Y: i32 = H as i32 * CELL / 2;

impl Site {
    fn new(i: usize) -> Self {
        let x = ((i % W) as i32 * CELL + CELL / 2 - HALF_X) as f32;
        let y = ((i / W) as i32 * CELL + CELL / 2 - HALF_Y) as f32;
        let (wet, loose) = profile(x, y);
        let mut bank = Bank::new(0, 8 * flow::FULL).unwrap();
        bank.deposit(4 * FULL);
        bank.pour((1.5 * flow::FULL as f32 * wet) as u32);
        bank.finish(Soil {
            permeability: u32::MAX,
            ..Soil::default()
        });
        Self {
            bank,
            sand: Quicksand::new(loose, 0.42),
            pos: [x, y],
            wet,
        }
    }
    fn support(&self) -> Bearing {
        self.sand.support(&self.bank, CELL as f32 / METRE)
    }
}

pub struct Pit {
    pub sites: Vec<Site>,
    pub person: Person,
    pub spring: bool,
    pub sunk: [f32; 3],
    pub tick: u32,
}

pub(super) fn index([x, y]: [f32; 2]) -> usize {
    ((y + HALF_Y as f32) as usize / CELL as usize) * W
        + (x + HALF_X as f32) as usize / CELL as usize
}

pub(super) fn clear([x, y]: [f32; 2]) -> bool {
    if x.abs() > 75. || y.abs() > 55. {
        return false;
    }
    // Stay clear of the hoist, the loaded board and the monument.
    CARGO
        .iter()
        .zip([[16., 12.], [19., 12.], [11., 11.]])
        .all(|(&[a, b], [w, h])| (x - a).abs() > w || (y - b).abs() > h)
}

impl Default for Person {
    fn default() -> Self {
        Self {
            pos: [0., 50.],
            depth: 0.,
            yaw: 0.,
            phase: 0.,
            action: 0.,
            reach: 0.,
        }
    }
}

impl Person {
    fn walk(&mut self, c: Controls) -> f32 {
        let [x, y] = c.wish;
        let moving = x.hypot(y) > 0.;
        let spread = c.spread && !c.struggle;
        self.reach += (f32::from(spread) - self.reach) * 0.12;
        self.action += (f32::from(moving || c.struggle) - self.action) * 0.22;
        if moving {
            self.travel(c.wish, spread);
        }
        self.phase += DT * if c.struggle { 18. } else { 9. };
        if c.struggle {
            1.
        } else if moving && !spread {
            0.58
        } else {
            0.
        }
    }
    fn travel(&mut self, wish: [f32; 2], spread: bool) {
        self.yaw = wish[0].atan2(-wish[1]);
        let pace = if spread { 13. } else { 28. };
        let speed = pace / (1. + self.depth * if spread { 1.8 } else { 15. });
        self.slide(wish, speed, clear);
    }
    pub fn slide(&mut self, wish: [f32; 2], speed: f32, free: impl Fn([f32; 2]) -> bool) {
        for axis in 0..2 {
            let mut next = self.pos;
            next[axis] += wish[axis] * speed * DT;
            if free(next) {
                self.pos = next;
            }
        }
    }
    fn contact(&mut self, site: &Site, walking: bool) {
        let feet = Footing {
            mass_kg: 78.,
            area_m2: 0.043 + 0.42 * self.reach,
            volume_m3: 0.078,
            height_m: 1.7,
        };
        // A slow, braced pull becomes effective after excess pressure drains.
        // Ordinary steps can also pull boots clear once back on dry ground.
        let brace = self.reach.max(f32::from(walking) * (1. - site.wet));
        let lift = 1050. * brace * (1. - 0.68 * site.sand.pressure());
        self.depth = feet.settle(self.depth, site.support(), lift, DT);
    }
}

impl Pit {
    pub fn new() -> Self {
        Self {
            sites: (0..W * H).map(Site::new).collect(),
            person: Person::default(),
            spring: false,
            sunk: [0.; 3],
            tick: 0,
        }
    }
    pub fn pressure(&self) -> f32 {
        self.sites[index(self.person.pos)].sand.pressure()
    }
    pub fn step(&mut self, c: Controls) {
        let stir = self.person.walk(c);
        let [x, y] = self.person.pos;
        for s in &mut self.sites {
            let [u, v] = s.pos;
            let near = (1. - ((x - u).powi(2) + (y - v).powi(2)) / 144.).max(0.);
            s.sand
                .advance(&s.bank, stir * near, f32::from(self.spring), DT);
        }
        self.person
            .contact(&self.sites[index(self.person.pos)], c.wish != [0.; 2]);
        for (i, &pos) in CARGO.iter().enumerate() {
            let bed = self.sites[index(pos)].support();
            let lift = if c.winch && i == 0 { 6200. } else { 0. };
            self.sunk[i] = LOADS[i].settle(self.sunk[i], bed, lift, DT);
        }
        self.tick += 1;
    }
}

#[test]
fn all_water_fits_in_the_pores_of_a_level_bed() {
    let pit = Pit::new();
    let centre = &pit.sites[index([0., 0.])];
    assert_eq!(centre.bank.saturation(), 1.);
    for site in &pit.sites {
        assert_eq!(site.bank.water(), 0);
        assert_eq!(site.bank.surface().floor(), 4 * flow::FULL);
        assert!((site.bank.saturation() - site.wet).abs() < 0.00002);
    }
}
#[test]
fn the_fringe_is_damp_and_firmer_than_the_saturated_centre() {
    for (pos, wet, loose) in [
        ([-18., -38.], 0.94, 0.37),
        ([10., 38.], 0.77, 0.16),
        ([-54., -18.], 0.61, 0.),
    ] {
        let (w, l) = profile(pos[0], pos[1]);
        assert!((w - wet).abs() < 0.01 && (l - loose).abs() < 0.01);
    }
}
