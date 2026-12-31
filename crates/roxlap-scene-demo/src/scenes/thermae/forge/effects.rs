//! Draw the air inside the solver and a short, visual-only trail of
//! what has already left the domain. Both run on the simulation clock.
use super::{
    super::{parts::pose, pool::Pool},
    gas::{self, Gas},
    house::{CLAY, OAK, STONE},
    model::{BASE, BATH, CYCLE, Forge, Outlet, PITCH, PORTS, TRAVEL, domain},
};
use roxlap_fluids::flow::{Exhaust, FULL, Pos};
use roxlap_render::{DynSpriteTransform as Pose, Rgb, SceneRenderer};
use std::collections::VecDeque;

pub struct Effects {
    gas: Option<Gas>,
    smoke: Pool,
    mist: Pool,
    water: Pool,
    solid: Pool,
    samples: Vec<Sample>,
    trail: VecDeque<([Exhaust; 4], f32)>,
    drops: Vec<Drop>,
    breaks: Vec<(Outlet, f32)>,
}
struct Sample {
    p: Pos,
    prev: [f32; 3],
    now: [f32; 3],
}
impl Sample {
    fn update(&mut self, f: &Forge) {
        let s = f.world.sample(self.p).unwrap_or_default();
        self.prev = self.now;
        for (v, n) in self.now.iter_mut().zip([s.smoke, s.steam, s.water]) {
            *v += 0.36 * (n as f32 / FULL as f32 - *v);
        }
    }
    fn at(&self, a: f32) -> [f32; 3] {
        std::array::from_fn(|i| self.prev[i] + a * (self.now[i] - self.prev[i]))
    }
}

fn shape([x, y, h]: [f32; 3], [w, d, t]: [f32; 3], angle: f32) -> Pose {
    let mut m = pose(x, y, h, angle);
    m.right = m.right.map(|v| v * w);
    m.up[1] = d;
    m.forward = m.forward.map(|v| v * t);
    m
}
fn part(pool: &mut Pool, r: &mut SceneRenderer, m: Pose, color: u32) {
    let id = pool.put(r, m, 255);
    r.set_sprite_instance_tint(id, Rgb(color));
}
const LIFETIME: usize = 78;

impl Effects {
    pub fn new(r: &mut SceneRenderer) -> Self {
        Self {
            gas: r
                .supports(roxlap_render::Feature::DensityField)
                .then(Gas::new),
            smoke: Pool::medium(r, gas::SMOKE, 4, gas::SOOT_ALPHA),
            mist: Pool::medium(r, gas::MIST, 5, gas::MIST_ALPHA),
            water: Pool::medium(r, 0x24_a8_bf, 6, 118),
            solid: Pool::new(r, [1; 3], 0xff_ff_ff),
            samples: domain()
                .map(|p| Sample {
                    p,
                    prev: [0.; 3],
                    now: [0.; 3],
                })
                .collect(),
            trail: VecDeque::with_capacity(LIFETIME),
            breaks: Vec::new(),
            drops: Vec::new(),
        }
    }
    pub fn advance(&mut self, f: &Forge) {
        for s in &mut self.samples {
            s.update(f);
        }
        if self.trail.len() == LIFETIME {
            self.trail.pop_back();
        }
        let speed = if f.wind { 1.6 } else { 0.55 };
        self.trail.push_front((PORTS.map(|p| f.stream(p)), speed));
        self.drops.retain_mut(|d| {
            d.age += 1.;
            d.age < 10.
        });
        for &(p, n) in &f.rain {
            if let Some(drop) = Drop::new(p, n, f.world.tick_number()) {
                self.drops.push(drop);
            }
        }
    }
    pub fn fracture(&mut self, p: Outlet, t: f32) {
        self.breaks.push((p, t));
    }
    pub fn draw(&mut self, r: &mut SceneRenderer, f: &Forge, a: f32) {
        let t = f.world.tick_number() as f32 + a;
        self.inside(r, t, a);
        self.outside(r, f.world.tick_number(), a);
        for d in &self.drops {
            d.draw(r, &mut self.solid, a);
        }
        if f.fire {
            fire(&mut self.solid, r, t);
        }
        billet(&mut self.solid, r, f, a);
        let damper = if f.open(Outlet::Flue) { 0.9 } else { 0. };
        part(
            &mut self.solid,
            r,
            shape([-7., 1., 42.], [11., 2., 1.5], damper),
            0xfa_b5_34,
        );
        for &(port, start) in &self.breaks {
            rubble(&mut self.solid, r, port, (t - start) / 30.);
        }
        for pool in [
            &mut self.smoke,
            &mut self.mist,
            &mut self.water,
            &mut self.solid,
        ] {
            pool.finish(r);
        }
    }
    fn inside(&mut self, r: &mut SceneRenderer, t: f32, a: f32) {
        if let Some(gas) = &mut self.gas {
            for s in &self.samples {
                let [smoke, steam, _] = s.at(a);
                gas.write(s.p, smoke, steam);
            }
            if !r.set_density_field(Some(gas.field())) {
                self.gas = None;
            }
        }
        if self.gas.is_none() {
            self.gas_sprites(r, t, a);
        }
        for s in &self.samples {
            let water = s.at(a)[2];
            if water <= 0.0004 || (s.p[2] != 0 && !BATH.contains(&s.p)) {
                continue;
            }
            let [x, y, z] = s.p.map(|n| (n * PITCH) as f32);
            let h = BASE as f32 - z;
            let height = PITCH as f32 * water;
            let m = shape([x + 0.5, y + 0.5, h + height * 0.5], [6., 6., height], 0.);
            self.water.put(r, m, 255);
        }
    }

    fn gas_sprites(&mut self, r: &mut SceneRenderer, t: f32, a: f32) {
        for s in &self.samples {
            let [smoke, steam, _] = s.at(a);
            let [x, y, z] = s.p.map(|n| (n * PITCH) as f32);
            let h = BASE as f32 - z;
            let phase = x * 0.4 + y * 1.1 + h + t * 0.047;
            let m = shape(
                [x + phase.sin(), y, h + 3.],
                [7., 6.5, 7.],
                phase.cos() * 0.32,
            );
            let [soot, mist] = gas::strength(smoke, steam);
            if smoke > 0.0004 {
                self.smoke.put(r, m, soot as u8);
            }
            if steam > 0.0001 {
                self.mist.put(r, m, mist as u8);
            }
        }
    }

    fn outside(&mut self, r: &mut SceneRenderer, tick: u64, a: f32) {
        let mut travel = 0.;
        for (i, (samples, speed)) in self.trail.iter().enumerate() {
            let drift = travel + a * speed;
            travel += speed;
            let age = i as f32 + a;
            let born = tick - i as u64;
            if !born.is_multiple_of(3) {
                continue;
            }
            for (p, e) in PORTS.into_iter().zip(samples) {
                if e.smoke + e.steam == 0 {
                    continue;
                }
                let m = plume(p, age, born as f32, drift);
                let fade = (1. - age / LIFETIME as f32).powi(2);
                for (n, pool) in [(e.smoke, &mut self.smoke), (e.steam, &mut self.mist)] {
                    let alpha = (n as f32 / 4700.).sqrt().min(1.) * fade;
                    if alpha > 0.005 {
                        pool.put(r, m, (alpha * 72.) as u8);
                    }
                }
            }
        }
    }
}

// The solver owns the liquid. Sample a small number of falling streaks
// from that tick's actual condensation before they reach the floor.
struct Drop {
    x: f32,
    y: f32,
    age: f32,
}
impl Drop {
    fn new([x, y, _]: Pos, n: u32, tick: u64) -> Option<Self> {
        let id = (x * 107 + y * 233) as u32;
        let seed = id.wrapping_add(tick as u32).wrapping_mul(0x9e37_79b9);
        if (seed >> 22) >= n {
            return None;
        }
        let jitter = |v: u32| (v & 255) as f32 / 50. - 2.5;
        Some(Self {
            x: (x * PITCH) as f32 + jitter(seed),
            y: (y * PITCH) as f32 + jitter(seed >> 8),
            age: jitter(seed >> 16) * 0.18,
        })
    }
    fn draw(&self, r: &mut SceneRenderer, pool: &mut Pool, a: f32) {
        let age = self.age + a;
        let h = 46. - 0.45 * age * age;
        if h > 5. {
            let m = shape([self.x, self.y, h], [0.38, 0.38, 0.45 + age * 0.17], 0.);
            part(pool, r, m, 0xad_eb_ff);
        }
    }
}

fn plume(p: Outlet, age: f32, born: f32, drift: f32) -> Pose {
    let [x, y, h] = match p {
        Outlet::Flue => [-18., -9., 88.],
        Outlet::Door => [30., -28. - age, 22.],
        Outlet::Roof => [9., -3., 56.],
        Outlet::Wall => [-64. - age * 0.85, 0., 37.],
    };
    let phase = born * 0.19 + age * 0.06;
    let dx = drift * (1. - (-age / 25.).exp());
    let w = 10. + 0.26 * age + 2. * phase.cos();
    shape(
        [
            x - dx + phase.sin() * 3.,
            y + 3. * (born * 0.15).cos(),
            h + age * 0.73,
        ],
        [w, w * 0.88, w * 0.8],
        phase,
    )
}

fn fire(pool: &mut Pool, r: &mut SceneRenderer, t: f32) {
    for i in 0..28 {
        let q = i as f32;
        let x = -25. + (i % 7) as f32 * 2.2;
        let y = -10. + (i / 7) as f32 * 3.;
        let beat = q * 5.2 + t * 0.27;
        let h = 7. + 2.6 * beat.sin() + 2. * (q + 0.46 * t).cos() - (x + 18.).abs() * 0.45;
        let c = [0xff_48_0b, 0xff_92_0b, 0xff_d8_38, 0xff_f2_8c];
        for (j, &color) in c.iter().enumerate() {
            let height = h * (1.6 - 0.38 * j as f32);
            let m = shape(
                [x, y + j as f32 * 0.65, 16. + height * 0.46],
                [2.5, 2., height],
                0.19 * beat.cos(),
            );
            part(pool, r, m, color);
        }
        let u = (q * 0.617 + t * 0.045).fract();
        let m = shape(
            [x + 1.6 * (beat * 0.4).sin(), y + 0.8, 18. + u * 20.],
            [0.44, 0.44, 1.3 - u],
            0.,
        );
        part(pool, r, m, c[i % 3]);
    }
}
fn billet(pool: &mut Pool, r: &mut SceneRenderer, f: &Forge, a: f32) {
    let v = f.motion.map_or(0., |tick| {
        let t = tick as f32 + a;
        (t.min(CYCLE as f32 - t) / TRAVEL as f32).clamp(0., 1.)
    });
    let x = -18. + v * 51.;
    let y = v * 9.;
    let h = 19. - v * 7. + 14. * (std::f32::consts::PI * v).sin();
    let heat = ((f.iron.temperature_c() - 60.) / 350.).clamp(0., 1.);
    let color = (((80. + 175. * heat) as u32) << 16)
        | (((91. + 79. * heat.powi(3)) as u32) << 8)
        | (118. - 103. * heat) as u32;
    part(pool, r, shape([x, y, h], [11., 2.5, 2.], 0.), color);
    for sign in [-1., 1.] {
        part(
            pool,
            r,
            shape([x - 7., y + sign, h + 2.], [10., 0.8, 0.8], -0.48),
            0x51_57_62,
        );
    }
    part(
        pool,
        r,
        shape([x - 13., y, h + 5.], [5., 2.7, 1.4], -0.48),
        0x85_49_2c,
    );
}
fn rubble(pool: &mut Pool, r: &mut SceneRenderer, p: Outlet, seconds: f32) {
    if seconds > 2. {
        return;
    }
    let roof = p == Outlet::Roof;
    for i in 0..40 {
        let q = i as f32;
        let t = (seconds - q * 0.003).max(0.);
        let [x, y, h] = if roof { [9., 0., 56.] } else { [-60., 0., 36.] };
        let dx = if roof {
            q.sin() * 31.
        } else {
            -26. + q.sin() * 14.
        };
        let pos = [
            x + dx * (t + 0.3),
            y + (q * 7.).sin() * 24. * (t + 0.3),
            h + (1. - q.cos()) * 26. * t - 70. * t * t,
        ];
        if pos[2] > 2. {
            let m = shape(pos, [2. + q.sin(), 2., 3. + q.cos()], q + 4. * t);
            part(
                pool,
                r,
                m,
                [if roof { CLAY } else { STONE }, OAK, STONE][i % 3],
            );
        }
    }
}
