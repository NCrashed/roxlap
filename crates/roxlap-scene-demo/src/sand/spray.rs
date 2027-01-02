//! Sample the solver's actual crossings. Flights are cosmetic, bounded and
//! independent of the current wind, including during a reversal or pause.
#[cfg(test)]
mod tests;
use super::skin::{hash, noise};
use crate::pool::Pool;
use glam::Vec3;
use roxlap_fluids::granular::{FULL, Transfer, Transport};
use roxlap_render::{DynSpriteTransform as Pose, Material, Rgb, SceneRenderer};
use std::sync::Arc;

const MAX_FLIGHTS: usize = 2048;
const VISIBLE: usize = 240;

#[derive(Clone, Copy)]
struct Flight {
    start: Vec3,
    delta: Vec3,
    pitch: f32,
    age: f32,
    life: f32,
    rise: f32,
    seed: u32,
    wind: bool,
}
impl Flight {
    fn launch(m: Transfer, pitch: f32, floor: f32, seed: u32) -> Self {
        let start = Vec3::from_array(m.from.map(|v| v as f32));
        let end = Vec3::from_array(m.to.map(|v| v as f32));
        let delta = end - start;
        let long = delta.length_squared() > 2.;
        let (life, rise) = match m.kind {
            Transport::Fall => (1.5, 0.),
            Transport::Wind if long => (
                7. + noise(seed ^ 0x10b) * 5.,
                0.38 + noise(seed ^ 0xb) * 0.87,
            ),
            _ => (
                3. + noise(seed ^ 0x14b) * 3.,
                0.08 + noise(seed ^ 0xb) * 0.23,
            ),
        };
        Self {
            start: (start + Vec3::new(0.5, 0.5, 0.25)) * pitch + Vec3::Z * floor,
            delta: delta * pitch,
            pitch,
            seed,
            life,
            rise: rise * pitch,
            wind: m.kind == Transport::Wind,
            age: -noise(seed ^ 0x4a) * life.min(2.5),
        }
    }

    fn visible(self, eye: Vec3) -> bool {
        let d2 = self.start.distance_squared(eye);
        d2 < 500. * 500. && noise(self.seed ^ 0x305) * (1. + d2 / (180. * 180.)) < 1.
    }

    fn draw(self, eye: Vec3, phase: f32, emit: &mut impl FnMut(Fleck)) {
        for n in 0..if self.wind { 4 } else { 3 } {
            let t = (self.age + phase - n as f32 * 0.49) / self.life;
            if (0.0..1.0).contains(&t) {
                self.grain(n, t, eye, emit);
            }
        }
    }
    fn grain(self, n: u32, t: f32, eye: Vec3, emit: &mut impl FnMut(Fleck)) {
        let key = hash(self.seed ^ (n * 915));
        let jitter =
            Vec3::new(noise(key ^ 0x4f) - 0.5, noise(key ^ 0x1ca) - 0.5, 0.) * (0.74 * self.pitch);
        let rise = self.rise * (0.66 + noise(key ^ 0x3a5) * 0.6);
        let arc = 4. * t * (1. - t);
        let pos = self.start + jitter + self.delta * t - Vec3::Z * (arc * rise);
        let dist = pos.distance(eye);
        let size = (0.31 + 0.002 * dist).min(0.93)
            * (0.6 + noise(self.seed ^ 0xe1) * 0.46)
            * (0.6 + noise(key ^ 0xe7) * 0.88)
            * arc.sqrt()
            * (self.pitch / 8.).sqrt();
        if dist < self.pitch * 2. || size < 0.13 {
            return;
        }
        let head = self.wind && n == 0;
        let length = if head { 4. } else { 1.5 };
        let tangent = self.delta - Vec3::Z * ((4. - 8. * t) * rise);
        let (right, up) = axes(tangent, length * size, size);
        emit(Fleck {
            key,
            pose: Pose {
                pos: pos.to_array(),
                right,
                up,
                forward: [0., 0., size],
            },
            alpha: 255,
        });
        if head && self.seed % 5 < 3 {
            self.trail(key, t, jitter, rise, emit);
        }
    }
    fn trail(self, key: u32, t: f32, jitter: Vec3, rise: f32, emit: &mut impl FnMut(Fleck)) {
        for j in 0..2 {
            let f = j as f32 * 0.5;
            let b = t - (0.26 + noise(self.seed ^ 0x357) * 0.15) * f;
            let alpha = (4. * t * (1. - t) * (1. - f) * 58.) as u8;
            if b <= 0.01 || alpha == 0 {
                break;
            }
            let pos =
                self.start + jitter + self.delta * b - Vec3::Z * (4. * b * (1. - b) * rise - 0.3);
            let slope = self.delta - Vec3::Z * ((4. - 8. * b) * rise);
            let width = (0.19 + noise(self.seed ^ 0xc) * 0.22) * self.pitch * (1. + f * 0.8);
            let (right, up) = axes(slope, self.delta.truncate().length() * 0.245, width * 1.35);
            emit(Fleck {
                key: key.wrapping_add(j + 1),
                pose: Pose {
                    pos: pos.to_array(),
                    right,
                    up,
                    forward: [0., 0., width * 0.47],
                },
                alpha,
            });
        }
    }
}

fn axes(tangent: Vec3, length: f32, width: f32) -> ([f32; 3], [f32; 3]) {
    let flat = tangent.truncate();
    let dir = flat.normalize_or(glam::Vec2::X);
    let slope = (tangent.z / flat.length().max(1.)).clamp(-1.35, 1.35);
    (
        (dir.extend(slope) * length).to_array(),
        (dir.perp().extend(0.) * width).to_array(),
    )
}

pub(super) struct Fleck {
    pub key: u32,
    pub pose: Pose,
    pub alpha: u8,
}

/// Immutable between simulation steps. Cheap to clone into a renderer snapshot.
#[derive(Clone, Default)]
pub struct Spray {
    flights: Arc<Vec<Flight>>,
    tick: u32,
}
impl Spray {
    /// Whether a frame can omit the airborne layer.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.flights.is_empty()
    }

    pub(super) fn step(&mut self, moves: &[Transfer], pitch: i32, floor: i32) {
        self.tick = self.tick.wrapping_add(1);
        if moves.is_empty() && self.is_empty() {
            return;
        }
        let flights = Arc::make_mut(&mut self.flights);
        flights.retain_mut(|p| {
            p.age += 1.;
            p.age < p.life + 1.5
        });
        let start = flights.len();
        let salt = self.tick.wrapping_mul(157_871);
        for (i, &m) in moves.iter().enumerate() {
            let seed = hash(i as u32 ^ salt);
            if sample(m, seed, moves.len()) {
                flights.push(Flight::launch(m, pitch as f32, floor as f32, seed));
            }
        }
        // Solver iteration is spatial. Shuffle before clipping so the last
        // street has the same chance as the first one during a large gust.
        flights[start..].sort_unstable_by_key(|p| p.seed);
        flights.truncate(MAX_FLIGHTS.min(start + 480));
    }
    pub(super) fn visit(&self, eye: [f64; 3], phase: f32, mut emit: impl FnMut(Fleck)) {
        let eye = Vec3::from_array(eye.map(|v| v as f32));
        for p in self.flights.iter().filter(|p| p.visible(eye)).take(VISIBLE) {
            p.draw(eye, phase, &mut emit);
        }
    }
}
fn sample(m: Transfer, seed: u32, n: usize) -> bool {
    let mass = m.amount as f32 / FULL as f32;
    let rate = match m.kind {
        Transport::Wind => 0.23,
        Transport::Slide => 0.03,
        Transport::Fall => 0.045,
    };
    mass >= 0.035 && (n < 48 || noise(seed) < rate * (0.6 + mass.sqrt()))
}

/// Pooled opaque grains and translucent wind streaks, owned by the renderer.
#[derive(Default)]
pub struct SprayView(Option<(Pool, Pool)>);
impl SprayView {
    /// Draw at a fractional 30 Hz drift step. An empty frame retires old sprites.
    pub fn draw(&mut self, r: &mut SceneRenderer, spray: &Spray, phase: f32, eye: [f64; 3]) {
        let (grain, trail) = self.0.get_or_insert_with(|| {
            (
                Pool::new(r, [1; 3], 0xff_ffff),
                Pool::layered(r, 0xff_db94, 8, Material::alpha_blend(255)),
            )
        });
        spray.visit(eye, phase, |p| p.put(r, grain, trail));
        grain.finish(r);
        trail.finish(r);
    }
}

impl Fleck {
    fn put(self, r: &mut SceneRenderer, grain: &mut Pool, trail: &mut Pool) {
        if self.alpha == 255 {
            let id = grain.put(r, self.pose, 255);
            let color = [
                0xdb_9239, 0xe3_9143, 0xff_df8f, 0xff_b655, 0xff_cf76, 0xff_cf76,
            ];
            r.set_sprite_instance_tint(id, Rgb(color[self.key as usize % 6]));
        } else {
            trail.put(r, self.pose, self.alpha);
        }
    }
}
