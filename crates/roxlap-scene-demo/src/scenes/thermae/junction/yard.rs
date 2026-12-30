//! Cutaway castellum aquae. The open channel tops are inspection windows
//! into the flooded bed, so changing pressure need not change their depth.
use super::super::{
    hall::{self, BRASS, COPPER, GOLD, IRON, TEAL, block, drum},
    parts::{pose, wheel},
    pool::Pool,
};
use super::circuit::{Circuit, HEIGHT, TAPS, VALVES, bed};
use roxlap_fluids::flow::{FULL, Pos};
use roxlap_render::{DynSpriteTransform as Pose, Rgb, SceneRenderer};
use roxlap_scene::{Grid, Scene};

const PITCH: i32 = 7;
const BASE: i32 = 10;
const STEP: i32 = 5;
const LIME: u32 = 0xff_e8_b6;
const TILE: u32 = 0x9a_46_33;

fn xy([x, y, _]: Pos) -> [i32; 2] {
    [x * PITCH, y * PITCH]
}

pub fn build() -> Scene {
    let mut scene = hall::courtyard();
    let id = scene.grids().next().unwrap().0;
    let g = scene.grid_mut(id).unwrap();
    // Two copper return lines leave the sides, behind the inspection bed.
    for side in [-1, 1] {
        let x = side * 70;
        block(g, [x - 2, -42, 2], [x + 2, 0, 6], COPPER);
        for y in (-40..-10).step_by(7) {
            block(g, [x - 3, y, 1], [x + 3, y + 1, 7], BRASS);
        }
    }
    block(g, [-72, -44, 2], [72, -40, 6], COPPER);
    for x in [-42, 42] {
        block(g, [x - 12, -48, 1], [x + 12, -33, 3], IRON);
        block(g, [x - 11, -47, 4], [x + 11, -34, 5], BRASS);
        block(g, [x - 3, -45, 6], [x + 3, -40, 20], COPPER);
        block(g, [x - 1, -40, 14], [x + 1, -36, 16], BRASS);
    }
    for p in bed() {
        let [x, y] = xy(p);
        block(g, [x - 5, y - 5, 0], [x + 5, y + 5, 3], IRON);
        block(g, [x - 4, y - 4, 4], [x + 4, y + 4, 7], BRASS);
    }
    for p in bed() {
        let [x, y] = xy(p);
        block(g, [x - 3, y - 3, 5], [x + 3, y + 3, 7], TEAL);
    }
    for p in TAPS {
        tower(g, xy(p));
    }
    scene
}

fn tower(g: &mut Grid, [x, y]: [i32; 2]) {
    let top = BASE + HEIGHT * STEP;
    for (half, lo, hi, rgb) in [
        (16, 0, 2, IRON),
        (15, 3, 4, BRASS),
        (14, 5, 8, TILE),
        (15, 9, 10, GOLD),
        (14, top, top + 2, BRASS),
        (16, top + 3, top + 4, LIME),
        (17, top + 5, top + 6, COPPER),
    ] {
        block(g, [x - half, y - half, lo], [x + half, y + half, hi], rgb);
    }
    for h in (BASE + 1..top).step_by(5) {
        block(g, [x - 11, y - 13, h], [x + 11, y - 11, h + 4], TEAL);
        block(g, [x - 10, y - 10, h], [x + 10, y - 10, h], 0x18_87_91);
        let width = if h % 10 == 1 { 3 } else { 1 };
        block(g, [x - 11, y + 14, h], [x - 11 + width, y + 14, h], GOLD);
    }
    for dx in [-12, 12] {
        for dy in [-12, 12] {
            let at = (x + dx, y + dy);
            drum(g, at, 2, BASE + 1, top - 1, LIME);
            for h in [BASE + 1, BASE + 4, top - 5, top - 2] {
                drum(g, at, 3, h, h + 1, BRASS);
            }
        }
    }
    for i in 0..6 {
        let r = 16 - 2 * i;
        block(
            g,
            [x - r, y - r, top + 7 + 2 * i],
            [x + r, y + r, top + 8 + 2 * i],
            if i % 2 == 0 { TILE } else { COPPER },
        );
    }
    drum(g, (x, y), 3, top + 19, top + 21, BRASS);
    drum(g, (x, y), 1, top + 22, top + 25, GOLD);
}

fn slab(x: f32, y: f32, h: f32, [w, d, z]: [f32; 3]) -> Pose {
    let mut xf = pose(x, y, h, 0.);
    xf.right[0] = w;
    xf.up[1] = d;
    xf.forward[2] = z;
    xf
}

pub struct Display {
    fluid: Pool,
    foam: Pool,
    brass: Pool,
    signal: Pool,
    paths: Vec<(Pos, Pos, f32)>,
    wheels: [roxlap_render::SpriteInstanceId; 2],
    angles: [f32; 2],
}
impl Display {
    pub fn new(r: &mut SceneRenderer) -> Self {
        let cells: Vec<_> = bed().collect();
        let mut paths = Vec::new();
        for &p in &cells {
            for axis in 0..2 {
                let mut q = p;
                q[axis] += 1;
                if cells.contains(&q) {
                    paths.push((p, q, 0.));
                }
            }
        }
        let rotor = r.add_sprite_model(&wheel());
        let wheels =
            std::array::from_fn(|_| r.add_sprite_instance_posed(rotor, Pose::default()).unwrap());
        Self {
            wheels,
            angles: [0.; 2],
            fluid: Pool::medium(r, 0x0b_98_cc, 3, 58),
            foam: Pool::new(r, [1; 3], 0x60_e9_fc),
            brass: Pool::new(r, [1; 3], GOLD),
            signal: Pool::new(r, [1; 3], 0xff_ff_ff),
            paths,
        }
    }
    pub fn reset(&mut self) {
        self.angles = [0.; 2];
        for edge in &mut self.paths {
            edge.2 = 0.;
        }
    }
    pub fn advance(&mut self, c: &Circuit) {
        for (angle, sent) in self.angles.iter_mut().zip(c.returned) {
            *angle = (*angle + sent as f32 / FULL as f32).rem_euclid(std::f32::consts::TAU);
        }
        for &mut (a, b, ref mut rate) in &mut self.paths {
            *rate = 0.76 * *rate + 0.24 * c.flux(a, b) as f32 / FULL as f32;
        }
    }
    pub fn draw(&mut self, r: &mut SceneRenderer, c: &Circuit, levels: [f64; 3], clock: f32) {
        for (tap, h) in TAPS.into_iter().zip(levels) {
            let [x, y] = xy(tap).map(|k| k as f32);
            let z = h as f32 * STEP as f32;
            if z > 0.01 {
                self.fluid
                    .put(r, slab(x, y, BASE as f32 + z / 2., [21., 21., z]), 212);
                self.foam
                    .put(r, slab(x, y, BASE as f32 + z, [21., 21., 0.52]), 255);
            }
        }
        for ((wheel, angle), side) in self.wheels.into_iter().zip(self.angles).zip([-1., 1.]) {
            let mut rotor = pose(42. * side, -35., 15., side * angle);
            for axis in [&mut rotor.right, &mut rotor.forward, &mut rotor.up] {
                for v in axis {
                    *v *= 0.36;
                }
            }
            r.set_sprite_instance_transform(wheel, rotor);
        }
        self.channels(r, clock);
        for (i, [a, b]) in VALVES.into_iter().enumerate() {
            let [x, y] = std::array::from_fn(|j| (a[j] + b[j]) as f32 * PITCH as f32 * 0.5);
            self.valve(r, x, y, i, c.open(i));
        }
        self.signal.finish(r);
        self.fluid.finish(r);
        self.foam.finish(r);
        self.brass.finish(r);
    }
    fn channels(&mut self, r: &mut SceneRenderer, clock: f32) {
        for &(a, b, rate) in &self.paths {
            let [x, y] = xy(a).map(|v| v as f32);
            let [dx, dy] = [(b[0] - a[0]) as f32, (b[1] - a[1]) as f32];
            let mid = slab(
                x + 3.5 * dx,
                y + 3.5 * dy,
                7.8,
                [5. + 2. * dx, 5. + 2. * dy, 1.3],
            );
            let id = self.signal.put(r, mid, 255);
            let strength = (rate.abs() * 4.).min(1.);
            let tint = 0x00_51_72 + ((strength * 100.) as u32) * 256 + (strength * 110.) as u32;
            r.set_sprite_instance_tint(id, Rgb(tint));
            if strength > 0.04 {
                let t = (clock * 0.16 * rate.signum()).rem_euclid(1.);
                let streak = slab(
                    x + 7. * dx * t,
                    y + 7. * dy * t,
                    8.7,
                    [1. + 2. * dy, 1. + 2. * dx, 0.45],
                );
                self.foam.put(r, streak, 255);
            }
        }
    }
    fn valve(&mut self, r: &mut SceneRenderer, x: f32, y: f32, i: usize, open: bool) {
        self.brass.put(r, slab(x, y, 13., [2., 2., 10.]), 255);
        self.brass.put(r, slab(x, y, 16., [5., 5., 1.]), 255);
        self.brass.put(r, slab(x, y, 19.5, [2., 2., 1.]), 255);
        let size = if open { [9., 3., 2.] } else { [3., 9., 2.] };
        let id = self.signal.put(r, slab(x, y, 18., size), 255);
        r.set_sprite_instance_tint(id, Rgb(if open { 0x49_ea_92 } else { 0xff_43_29 }));
        if !open {
            let size = if i == 3 { [7., 2., 6.] } else { [2., 7., 6.] };
            let gate = self.signal.put(r, slab(x, y, 10., size), 255);
            r.set_sprite_instance_tint(gate, Rgb(0xb9_39_25));
        }
        if i < 3 {
            self.brass.put(r, slab(x, y + 5.5, 5., [10., 1., 7.]), 255);
            for j in 0..=i {
                let mark = self.signal.put(
                    r,
                    slab(x + (2 * j) as f32 - i as f32, y + 6.4, 5., [1., 0.6, 4.]),
                    255,
                );
                r.set_sprite_instance_tint(mark, Rgb(IRON));
            }
        }
    }
}
