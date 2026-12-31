//! Two slotted yokes share a crankshaft. The artwork uses the actual shaft phase.
use super::{
    Steam, beam,
    hall::{BRASS, COPPER, CYLINDERS, FLOOR, GOLD, IRON, TEAL, paint},
    plant::Bench,
};
use roxlap_render::{
    DynSpriteTransform as Pose, Kv6, SceneRenderer, SpriteInstanceId as Part, SpriteModelId,
};
use std::f32::consts::FRAC_PI_2;

pub(super) fn pose(x: f32, y: f32, h: f32, angle: f32) -> Pose {
    let (s, c) = angle.sin_cos();
    Pose {
        pos: [x, y, FLOOR as f32 - h],
        right: [c, 0., -s],
        forward: [s, 0., c],
        ..Pose::default()
    }
}

pub(super) fn model([w, d, h]: [u32; 3], f: impl Fn(i32, i32, i32) -> Option<u32>) -> Kv6 {
    Kv6::from_fn(w, d, h, |x, y, z| {
        f(
            x as i32 - (w / 2) as i32,
            y as i32 - (d / 2) as i32,
            (h / 2) as i32 - z as i32,
        )
        .map(paint)
    })
}

pub(super) fn spawn(r: &mut SceneRenderer, kv: &Kv6, xf: Pose) -> Part {
    let id = r.add_sprite_model(kv);
    r.add_sprite_instance_posed(id, xf).unwrap()
}

fn spoke_color(x: i32, y: i32, z: i32) -> Option<u32> {
    let spoke = x.abs().min(z.abs()).min((x.abs() - z.abs()).abs());
    (spoke <= 1).then_some(if y == 2 { BRASS } else { TEAL })
}

fn rim_bolt(x: i32, z: i32) -> bool {
    x == 0 || z == 0 || x.abs() == z.abs()
}

pub(super) fn wheel() -> Kv6 {
    model([53, 7, 53], |x, y, z| {
        let rr = x * x + z * z;
        let color = match rr {
            0..=17 => GOLD,
            18..=49 => COPPER,
            _ if y.abs() == 3 => return None,
            50..=439 => return spoke_color(x, y, z),
            440..=490 | 601..=677 => GOLD,
            491..=600 if rim_bolt(x, z) => BRASS,
            491..=600 => TEAL,
            _ => return None,
        };
        Some(color)
    })
}

fn gauge() -> Kv6 {
    model([25, 5, 25], |x, y, z| {
        let r = x * x + z * z;
        let tick = ((x as f32).atan2(z as f32) * 6.).sin().abs();
        match r {
            0..=80 => Some(0xff_ed_bf),
            81..=111 if tick < 0.36 => Some(if x > 5 { COPPER } else { IRON }),
            81..=111 => Some(0xf7_df_ab),
            112..=128 => Some(IRON),
            129..=148 => Some(if y == 2 { GOLD } else { BRASS }),
            _ => None,
        }
    })
}

struct Piston {
    head: Part,
    yoke: Part,
    pin: Part,
    x: f32,
    depth: f32,
}

impl Piston {
    fn head() -> Kv6 {
        model([17, 17, 29], |x, y, z| {
            let rr = x * x + y * y;
            match z {
                10..=14 if rr <= 68 => Some(if z == 12 { IRON } else { GOLD }),
                _ if rr <= 5 => Some(0xe4_dd_bb),
                _ => None,
            }
        })
    }

    fn new(r: &mut SceneRenderer, x: i32, depth: i32) -> Self {
        let side = x.signum();
        let yoke = model([53, 3, 9], |x, _, z| {
            let along = x * side + 14;
            match (along, z.abs()) {
                (-10..=10, 0..=2) => None,
                (-12..=12, _) => Some(0xff_bd_66),
                (_, 0..=1) => Some(BRASS),
                _ => None,
            }
        });
        let pin = model([5, 11, 5], |x, y, z| {
            (x * x + z * z <= 6).then_some(if y == 5 { GOLD } else { COPPER })
        });
        Self {
            head: spawn(r, &Self::head(), Pose::default()),
            yoke: spawn(r, &yoke, Pose::default()),
            pin: spawn(r, &pin, Pose::default()),
            x: x as f32,
            depth: depth as f32,
        }
    }

    fn set(&self, r: &mut SceneRenderer, phase: f32) {
        let h = 41. - 8. * phase.cos();
        r.set_sprite_instance_transform(
            self.pin,
            pose(8. * phase.sin(), self.depth + self.x.signum() * 2., h, 0.),
        );
        r.set_sprite_instance_transform(self.yoke, pose(14. * self.x.signum(), self.depth, h, 0.));
        r.set_sprite_instance_transform(self.head, pose(self.x, self.depth, h + 12., 0.));
    }
}

// Keep meshes resident, but release instances when a phase disappears.
// This also removes the hidden parts from shadow and opaque passes.
pub(super) struct Layer {
    model: SpriteModelId,
    instance: Option<Part>,
}

impl Layer {
    pub(super) fn new(model: SpriteModelId) -> Self {
        Self {
            model,
            instance: None,
        }
    }
    pub(super) fn place(&mut self, r: &mut SceneRenderer, mut xf: Pose, scale: f32) {
        if scale <= 0. {
            if let Some(id) = self.instance.take() {
                r.remove_sprite_instance(id);
            }
            return;
        }
        xf.forward[2] = scale;
        let id = self
            .instance
            .get_or_insert_with(|| r.add_sprite_instance_posed(self.model, xf).unwrap());
        r.set_sprite_instance_transform(*id, xf);
    }
}

pub struct Parts {
    motion: Motion,
    dial: Part,
    flames: [Layer; 7],
}

enum Motion {
    Stirling(StirlingParts),
    Steam(beam::Beam),
}

struct StirlingParts {
    wheel: Part,
    pistons: [Piston; 2],
    water: Layer,
    ice: Layer,
}

impl Parts {
    pub fn install(r: &mut SceneRenderer, steam: Option<&Steam>) -> Self {
        let needle = model([3, 1, 19], |x, _, h| match h {
            -1..=1 => Some(IRON),
            2.. if x == 0 => Some(0xad_24_20),
            _ => None,
        });
        let h = if steam.is_some() { 58. } else { 79. };
        spawn(r, &gauge(), pose(0., 14., h, 0.));
        let flame = model([5, 5, 13], |x, y, h| {
            let width = (7 - h) / 5;
            (x * x + y * y <= width * width).then_some(if h < 1 { 0xff_dd_52 } else { 0xff_68_18 })
        });
        let burner = r.add_sprite_model(&flame);
        let motion = if let Some(s) = steam {
            Motion::Steam(beam::Beam::install(r, s.pump.supply().is_some()))
        } else {
            Motion::Stirling(StirlingParts::install(r))
        };
        Self {
            motion,
            dial: spawn(r, &needle, pose(0., 17., h, 0.)),
            flames: std::array::from_fn(|_| Layer::new(burner)),
        }
    }

    pub(super) fn update(
        &mut self,
        r: &mut SceneRenderer,
        b: &Bench,
        steam: Option<&Steam>,
        firing: bool,
        time: f32,
    ) {
        let (height, tilt) = match &mut self.motion {
            Motion::Steam(beam) => {
                let s = steam.unwrap();
                beam.update(r, s);
                (58., (65_000. - s.pump.pressure_pa() as f32) / 29_000.)
            }
            Motion::Stirling(parts) => {
                parts.update(r, b);
                (
                    79.,
                    (130_000. - b.cycle().pressure_pa(b.angle) as f32) / 44_000.,
                )
            }
        };
        r.set_sprite_instance_transform(self.dial, pose(0., 17., height, tilt.clamp(-2.2, 2.2)));
        for (i, flame) in self.flames.iter_mut().enumerate() {
            let t = i as f32;
            let height = 0.82 + 0.29 * (time * 11. + t * 13.7).sin();
            let xf = pose(
                -75. + 2. * t,
                13. + (t * 4.).sin() * 3.,
                24. + height * 6.,
                0.,
            );
            flame.place(r, xf, if firing { height } else { 0. });
        }
    }
}

impl StirlingParts {
    fn install(r: &mut SceneRenderer) -> Self {
        let sample = model([19, 19, 17], |x, y, h| {
            (x * x + y * y < 81).then_some(if h == 8 { 0x62_da_e1 } else { 0x23_a4_d1 })
        });
        let ice = model([19, 19, 17], |x, y, h| {
            (x * x + y * y <= 86).then_some(if (x + 2 * y + h).rem_euclid(5) == 0 {
                0x9b_dd_e6
            } else {
                0xe4_ff_ff
            })
        });
        Self {
            wheel: spawn(r, &wheel(), pose(0., 13., 41., 0.)),
            pistons: CYLINDERS.map(|(x, y)| Piston::new(r, x, y)),
            water: Layer::new(r.add_sprite_model(&sample)),
            ice: Layer::new(r.add_sprite_model(&ice)),
        }
    }

    fn update(&mut self, r: &mut SceneRenderer, b: &Bench) {
        let a = b.angle as f32;
        r.set_sprite_instance_transform(self.wheel, pose(0., 13., 41., a));
        self.pistons[0].set(r, a);
        self.pistons[1].set(r, a - FRAC_PI_2);
        let fraction = b.sample.frozen() as f32;
        // The ice grows down from the top. The two layers never overlap.
        let depth = 16. / 17.;
        self.ice.place(
            r,
            pose(69., 13., 39.5 - 8. * fraction, 0.),
            fraction * depth,
        );
        self.water.place(
            r,
            pose(69., 13., 31.5 - 8. * fraction, 0.),
            (1. - fraction) * depth,
        );
    }
}
