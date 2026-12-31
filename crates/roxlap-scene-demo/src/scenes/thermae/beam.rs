//! Cutaway steam cylinder, walking beam, lift pump and receiving basin.
use super::{
    Steam, boiler,
    hall::{BRASS, COPPER, GOLD, IRON, TEAL, block, drum},
    parts::{Layer, model, pose, spawn},
};
use roxlap_fluids::Phase;
use roxlap_render::{SceneRenderer, SpriteInstanceId as Part};
use roxlap_scene::Grid;

const WATER: u32 = 0x1e_b5_e7;
const FOAM: u32 = 0x9d_f9_fa;
const IVORY: u32 = 0xff_e5_a7;
const OAK: u32 = 0x83_37_21;

pub fn build(g: &mut Grid) {
    // Cast-iron A-frame behind the dial.
    for side in [-1, 1] {
        for h in 14..=88 {
            let x = side * (88 - h) / 4;
            block(g, [x - 3, 1, h], [x + 3, 8, h], IRON);
            block(g, [x, 9, h], [x + 1, 9, h], BRASS);
        }
        let x = side * 18;
        block(g, [x - 6, -1, 14], [x + 6, 10, 18], BRASS);
        cylinder(g, side * 38, if side < 0 { COPPER } else { TEAL });
    }
    block(g, [-6, 0, 83], [6, 14, 90], BRASS);
    block(g, [-3, 5, 55], [3, 15, 61], IRON);
    boiler(g);
    outlet(g);
}

fn cylinder(g: &mut Grid, x: i32, tint: u32) {
    for dx in -11i32..=11 {
        let y = 13 - ((121 - dx * dx) as u32).isqrt() as i32;
        block(g, [x + dx, y, 20], [x + dx, y + 1, 60], tint);
    }
    for dx in [-11, 11] {
        block(g, [x + dx - 1, 13, 19], [x + dx + 1, 17, 60], BRASS);
        for h in (24..58).step_by(6) {
            block(g, [x + dx, 18, h], [x + dx, 18, h + 1], GOLD);
        }
    }
    for (r, lo, hi, rgb) in [
        (14, 14, 16, IRON),
        (13, 17, 19, BRASS),
        (11, 20, 21, tint),
        (12, 57, 59, BRASS),
        (11, 60, 61, tint),
    ] {
        drum(g, (x, 13), r, lo, hi, rgb);
    }
}

fn boiler(g: &mut Grid) {
    for (r, lo, hi, c) in [
        (14, 14, 19, IRON),
        (14, 20, 22, BRASS),
        (13, 40, 44, IRON),
        (12, 45, 63, COPPER),
        (13, 46, 48, BRASS),
        (13, 60, 62, BRASS),
        (10, 64, 66, COPPER),
        (7, 67, 68, GOLD),
        (3, 69, 72, COPPER),
    ] {
        drum(g, (-69, 13), r, lo, hi, c);
    }
    for x in [-80, -58] {
        block(g, [x - 1, 10, 23], [x + 1, 16, 39], IRON);
    }
    // Steam main and the blue injection line.
    block(g, [-70, 10, 69], [-54, 15, 73], COPPER);
    block(g, [-57, 10, 23], [-53, 15, 72], COPPER);
    block(g, [-56, 10, 22], [-47, 15, 26], COPPER);
    for h in [31, 57, 66] {
        drum(g, (-55, 13), 4, h, h + 2, BRASS);
    }
    block(g, [-72, 25, 48], [-66, 26, 61], IRON);
    block(g, [-27, 10, 23], [-17, 14, 26], TEAL);
    drum(g, (-18, 12), 2, 17, 32, BRASS);
    drum(g, (-18, 12), 5, 32, 34, TEAL);
    drum(g, (-18, 12), 2, 35, 36, FOAM);
}

fn outlet(g: &mut Grid) {
    block(g, [48, 10, 44], [71, 16, 50], TEAL);
    for x in [53, 62] {
        block(g, [x, 9, 43], [x + 1, 17, 51], BRASS);
    }
    drum(g, (69, 13), 3, 39, 46, TEAL);
    drum(g, (69, 13), 4, 38, 40, GOLD);
    for (r, lo, hi, c) in [
        (11, 14, 16, IRON),
        (13, 17, 21, TEAL),
        (14, 22, 24, BRASS),
        (12, 25, 25, WATER),
    ] {
        drum(g, (69, 13), r, lo, hi, c);
    }
}

pub struct Beam {
    arm: Part,
    rods: [Part; 2],
    steam: Layer,
    water: Layer,
    jet: Layer,
    level: Layer,
    spray: Layer,
    fittings: Option<Box<boiler::Fittings>>,
}

fn arm_color(x: i32, y: i32, z: i32) -> Option<u32> {
    let rim = (x.abs() - 38).pow(2) + z * z;
    match (x * x + z * z, rim) {
        (0..=10, _) | (_, 0..=5) => Some(GOLD),
        (11..=42, _) | (_, 6..=21) => Some(IRON),
        _ if x.abs() > 38 || z.abs() > 4 => None,
        _ if x % 9 == 0 || z.abs() == 4 => Some(BRASS),
        _ => Some(if y == 3 { OAK } else { COPPER }),
    }
}

impl Beam {
    pub fn install(r: &mut SceneRenderer, live: bool) -> Self {
        let arm = model([87, 7, 15], arm_color);
        let head = model([19, 13, 51], |x, y, z| {
            let rr = x * x + y * y;
            match z {
                -25..=-21 if rr <= 81 => Some(if z == -23 { IRON } else { GOLD }),
                19.. if rr <= 10 => Some(BRASS),
                _ if rr <= 4 => Some(if x == -1 { IVORY } else { IRON }),
                _ => None,
            }
        });
        let rod = r.add_sprite_model(&head);
        let mut layer =
            |size, rgb| Layer::new(r.add_sprite_model(&model(size, |_, _, _| Some(rgb))));
        Self {
            level: layer([5, 1, 13], WATER),
            jet: layer([4, 4, 13], FOAM),
            water: layer([17, 11, 31], WATER),
            steam: layer([17, 11, 31], 0xb6_d6_dc),
            spray: layer([15, 1, 3], FOAM),
            fittings: live.then(|| Box::new(boiler::Fittings::install(r))),
            arm: spawn(r, &arm, pose(0., 13., 88., 0.)),
            rods: std::array::from_fn(|_| {
                r.add_sprite_instance_posed(rod, pose(0., 13., 65., 0.))
                    .unwrap()
            }),
        }
    }

    pub fn update(&mut self, r: &mut SceneRenderer, s: &Steam) {
        let p = &s.pump;
        let lift = 24. * p.piston() as f32;
        let tilt = ((12. - lift) / 38.).asin();
        r.set_sprite_instance_transform(self.arm, pose(0., 13., 88., tilt));
        for (i, side) in [-1., 1.].into_iter().enumerate() {
            let center = 88. + side * (12. - lift) - 23.;
            r.set_sprite_instance_transform(self.rods[i], pose(38. * side, 13., center, 0.));
        }
        let mut fill =
            |layer: &mut Layer, x, h| layer.place(r, pose(x, 13., 21.5 + h * 0.5, 0.), h / 31.);
        fill(&mut self.water, 38., 27. - lift);
        let density = (p.pressure_pa() / 100_000.).min(1.) as f32;
        fill(&mut self.steam, -38., (3. + lift) * density);
        let level = if let (Some(b), Some(parts)) = (p.supply(), &mut self.fittings) {
            parts.update(r, b, &s.exhaust);
            13. * b.level() as f32
        } else {
            13. * (1. - p.boiled() as f32)
        };
        self.level
            .place(r, pose(-69., 27., 48. + level * 0.5, 0.), level / 13.);
        self.jet
            .place(r, pose(69., 13., 31.5, 0.), f32::from(s.delivering));
        let spray = p.phase() == Phase::Inject && p.spraying;
        self.spray.place(
            r,
            pose(-38., 20., 25. + lift * density, 0.),
            f32::from(spray),
        );
    }
}
