//! An immutable sheet for the presentation thread. Average only adjoining
//! wet cells at each vertex so piers do not punch craters in the water.
use super::super::coast::grain;
use super::{BED, BRANCH, DX, SIZE, SOUTH, TANK, TROUGH, WEST, Water, river::Jet};
use roxlap_render::{DynSpriteTransform as Pose, Material, Rgb, SceneRenderer};
use roxlap_scene_demo::{
    pond::{FLOOR, Patch},
    pool::Pool,
};

use std::sync::{Arc, Weak};
mod eye;
pub(crate) use eye::Immersion;

pub(crate) struct Sheet {
    time: f32,
    water: Vec<(Pose, u32)>,
    foam: Vec<(Pose, u8)>,
}

pub(crate) struct View {
    last: Weak<Sheet>,
    submerged: bool,
    water: Pool,
    foam: Pool,
}
impl View {
    pub fn new(r: &mut SceneRenderer) -> Self {
        Self {
            last: Weak::new(),
            submerged: false,
            water: Pool::new(r, [1; 3], 0xff_ff_ff),
            foam: Pool::layered(r, 0xdf_ff_ff, 7, Material::alpha_blend(255)),
        }
    }
    pub fn project(
        &mut self,
        r: &mut SceneRenderer,
        s: &Arc<Sheet>,
        eye: [f64; 3],
    ) -> Option<Immersion> {
        let water = s.immersion(eye);
        if self.submerged != water.is_some() || self.last.as_ptr() != Arc::as_ptr(s) {
            self.last = Arc::downgrade(s);
            self.submerged = water.is_some();
            self.draw(r, s);
        }
        water
    }

    fn draw(&mut self, r: &mut SceneRenderer, s: &Sheet) {
        for &(mut pose, mut tint) in &s.water {
            if self.submerged {
                pose = eye::ceiling(pose);
                tint = eye::sunlit(tint);
            }
            let id = self.water.put(r, pose, 255);
            r.set_sprite_instance_tint(id, Rgb(tint));
        }
        self.water.finish(r);
        self.draw_foam(r, s);
    }

    fn draw_foam(&mut self, r: &mut SceneRenderer, s: &Sheet) {
        for &(pose, alpha) in &s.foam {
            self.foam.put(r, pose, alpha);
        }
        self.foam.finish(r);
    }
}

fn slab(x: f32, y: f32, top: f32, w: f32, d: f32, h: f32) -> Pose {
    Pose {
        pos: [x, y, top + h * 0.5],
        right: [w, 0., 0.],
        up: [0., d, 0.],
        forward: [0., 0., h],
    }
}

const STRIDE: usize = SIZE[0] + 1;
fn corners(w: &Water) -> Vec<f32> {
    let mut field = vec![(0f32, 0f32); STRIDE * (SIZE[1] + 1)];
    for j in 0..SIZE[1] {
        for i in 0..SIZE[0] {
            let h = w.street.sample([i, j]).0 as f32;
            if h < 0.08 {
                continue;
            }
            for k in [0, 1, STRIDE, STRIDE + 1] {
                let v = &mut field[i + j * STRIDE + k];
                v.0 += h + w.elevation([i, j]) as f32;
                v.1 += 1.;
            }
        }
    }
    field.into_iter().map(|(h, n)| h / n.max(1.)).collect()
}

fn water_colour(depth: f32, slope: f32, v: f32) -> u32 {
    let light = (0.44 + 0.38 * slope.tanh() + 0.40 / (1. + depth * 0.09) + 0.001 * v).clamp(0., 1.);
    let rgb = [7. + 33. * light, 85. + 119. * light, 157. + 60. * light];
    u32::from_be_bytes([0, rgb[0] as u8, rgb[1] as u8, rgb[2] as u8])
}

impl Sheet {
    pub(super) fn new(w: &Water) -> Self {
        let mut s = Self {
            time: w.clock as f32 / 60.,
            water: Vec::new(),
            foam: Vec::new(),
        };
        s.upper(w);
        s.streams(w);
        s.street(w);
        s
    }

    fn upper(&mut self, w: &Water) {
        let t = w.clock as f32 / 60.;
        let level = w.level() as f32;
        if level < BED as f32 {
            self.water.push((
                slab(358., 0., level, 244., 384., BED as f32 - level),
                0x0b_87_b6,
            ));
            for i in 0..163 {
                let x = 238. + f32::from(grain(i, 2) as u8) * 0.92;
                let y = 1.44 * grain(3, i) as f32 - 180.;
                let n = (x * 0.4 + y * 0.2 + t).sin();
                self.foam.push((
                    slab(x, y, level - 0.18, 7. + 4. * n, 0.85, 0.22),
                    (95. + 60. * n) as u8,
                ));
            }
        }
        for (i, y) in BRANCH.into_iter().enumerate() {
            let depth = (w.tanks[i] / TANK * 18.) as f32;
            if depth > 0.01 {
                self.water.push((
                    slab(-16.5, y as f32 + 0.5, 88. - depth, 41., 41., depth),
                    0x16_b1_cd,
                ));
            }
            let h = (w.pipes[i] / TROUGH * 8.) as f32;
            let start = w.channel_start(i) as f32;
            if h > 0.01 {
                self.water.push((
                    slab(
                        start.midpoint(219.),
                        y as f32 + 0.5,
                        78. - h,
                        219. - start,
                        12.,
                        h,
                    ),
                    0x12_9f_c8,
                ));
            }
        }
    }

    fn streams(&mut self, w: &Water) {
        for run in w
            .jets
            .chunk_by(|a, b| b.y == a.y + 1 && (a.top, a.bottom) == (b.top, b.bottom))
        {
            let mut jet = run[0];
            jet.width = run.len() as f64;
            self.jet(jet, w);
        }
        for &(p, rate) in &w.falls {
            let x = p.x as f32;
            let y = p.y as f32;
            let width = (rate as f32 / 130.).sqrt();
            let z = p.z as f32;
            self.water
                .push((slab(x, y, z, width, width, BED as f32 - z), 0x38_bc_d3));
            self.foam.push((
                slab(x - width * 0.49, y, z, 1., width * 0.65, BED as f32 - z),
                163,
            ));
        }
    }

    fn jet(&mut self, jet: Jet, w: &Water) {
        let top = jet.top as f32;
        let h = (jet.bottom - jet.top) as f32;
        let width = jet.width as f32;
        let y = jet.y as f32 + 0.5 * width;
        self.water
            .push((slab(227.5, y, top, 17., width, h), 0x1b_9e_c5));
        // A narrow spout falls ballistically. A breach spanning most of
        // the depth rolls down into the moving sheet immediately below it.
        let fall = (BED as f32 - top).max(0.);
        let length = (jet.speed as f32 * (2. * fall / super::GRAVITY as f32).sqrt()).clamp(5., 68.);
        let at = super::river::cell((219. - length) as i32, y as i32);
        let drop = (fall - w.street.sample(at).0 as f32 + 1.).max(0.);
        for n in 0..5 {
            let t = n as f32 / 5.;
            let next = t + 0.2;
            let (lo, hi) = (drop * t * t, drop * next * next);
            let mut flow = slab(
                219. - length * (t + 0.1),
                y,
                top + lo.midpoint(hi),
                length * 0.2 + 0.04,
                width,
                h,
            );
            flow.right[2] = lo - hi;
            self.water.push((flow, 0x1b_9e_c5 + n * 0x03_06_03));
        }
        let time = w.clock as f32 / 60.;
        for n in 0..(width * 1.4).ceil() as i32 {
            let phase = (time * 1.52 + grain(n, jet.y) as f32 / 256.).fract();
            let side = jet.y as f32 + width * (grain(jet.y + 5, n) as f32 + 0.5) / 256.;
            let x = 219. - length * phase;
            let z = top + drop * phase * phase;
            let size = 0.6 + grain(n, 41) as f32 * 0.006;
            let mut foam = slab(x, side, z - 0.8, 4. * size, size, 1.3);
            foam.right[2] = -2. * drop * phase * foam.right[0] / length;
            self.foam.push((foam, (75. + phase * 150.) as u8));
            if width > 3. {
                let arc = phase * (1. - phase) * size;
                let mist = slab(
                    219. - length - 12. * phase,
                    side,
                    top + drop - 19. * arc,
                    size * 1.3,
                    size,
                    2.7,
                );
                self.foam.push((mist, (arc * 410.) as u8));
            }
        }
    }

    fn street(&mut self, w: &Water) {
        let heights = corners(w);
        for j in 0..SIZE[1] {
            for i in 0..SIZE[0] {
                let (h, [vx, vy]) = w.street.sample([i, j]);
                if h < 0.08 {
                    continue;
                }
                let k = i + j * STRIDE;
                let [a, b, c, d] = [k, k + 1, k + STRIDE, k + STRIDE + 1].map(|n| heights[n]);
                let x = (WEST + i as i32 * DX + DX / 2) as f32;
                let y = (SOUTH + j as i32 * DX + DX / 2) as f32;
                let p =
                    Patch::from_corners([x, y, (FLOOR - BED) as f32], DX as f32, [[a, b], [c, d]]);
                let speed = vx.hypot(vy) as f32;
                let colour = water_colour(
                    h as f32,
                    (a + c - b - d) * 0.18 + (a + b - c - d) * 0.09,
                    speed,
                );
                let height = (a + b + c + d) * 0.25;
                for face in p.skins(a.max(b).max(c).max(d) + 0.5) {
                    self.water.push((face, colour));
                }
                let head = BED as f32 - height;
                if i == 0 {
                    self.water.push((
                        slab(x - 4., y, head + 0.3, 3., DX as f32, 207. - head),
                        colour,
                    ));
                }
                let gradient = [(a + c - b - d) * 0.5, (a + b - c - d) * 0.5];
                self.whitewater([x, y, head], gradient, speed, w.clock);
            }
        }
    }

    fn whitewater(&mut self, [x, y, head]: [f32; 3], [gx, gy]: [f32; 2], speed: f32, clock: u64) {
        let crest = gx.abs() + 0.65 * gy.abs();
        let noise = |k| grain(x as i32 + k, y as i32) as f32 / 256.;
        let phase = (noise(31) * std::f32::consts::TAU + clock as f32 * 0.044).sin();
        let strength =
            (crest * 0.38 + speed * 0.007 + phase * 0.18 - noise(43) * 0.65).clamp(0., 1.);
        if strength < 0.17 {
            return;
        }
        let u = (noise(5) - 0.5) * 5. - 1.4 * phase;
        let v = (noise(21) - 0.5) * 5.;
        let z = head + (gx * u + gy * v) / DX as f32;
        let mut foam = slab(
            x + u,
            y + v,
            z - 0.53,
            0.8 + noise(17) * 2.1,
            1.6 + noise(12) * 4.8,
            0.8,
        );
        foam.up[2] = gy * foam.up[1] / DX as f32;
        foam.right[2] = gx * foam.right[0] / DX as f32;
        self.foam.push((foam, (214. * strength) as u8));
    }
}
