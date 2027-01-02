//! A display column has four samples per drift cell along each axis.
//! Only the exposed run can ease. A roof keeps all lower spans separate.
mod batch;
#[cfg(test)]
mod tests;
use super::Surface;
use glam::IVec3;
use roxlap_fluids::granular::{Drift, FULL};
use roxlap_scene::{GridId, GridTransform, Scene, VoxColor};

const BASE: i32 = 160;
fn below(n: u32) -> u128 {
    u128::MAX.checked_shr(128 - n.min(128)).unwrap_or(0)
}

pub(super) fn hash(mut k: u32) -> u32 {
    k ^= k >> 16;
    k = k.wrapping_mul(0x7feb_352d);
    k ^= k >> 15;
    k = k.wrapping_mul(0x846c_a68b);
    k ^ (k >> 16)
}
pub(super) fn noise(k: u32) -> f32 {
    (hash(k) & 65535) as f32 / 65536.
}

pub(super) fn tint(p: IVec3) -> VoxColor {
    let [x, y, z] = p.to_array();
    let ridge = (x as f32 * 0.32
        + (y as f32 * 0.078).sin() * 0.8
        + (y as f32 * 0.031).cos() * 2.9
        + z as f32 * 0.08)
        .cos();
    let fleck = hash((x + y * 1201 + z * 47971) as u32) % 89;
    VoxColor(
        0x8000_0000
            | match fleck {
                0 => 0xff_ce75,
                1 => 0xe3_9a41,
                _ if ridge > 0.90 => 0xff_bd62,
                _ if ridge < -0.85 => 0xe6_973f,
                _ if ridge < -0.62 => 0xef_a446,
                _ => 0xf2_ab50,
            },
    )
}

#[derive(Clone, Copy, Default, PartialEq)]
struct Stack {
    floor: u32,
    top: f32,
    lower: u128,
    limit: u32,
}
impl Stack {
    fn span(self, height: u32) -> u128 {
        self.lower | (below(height.min(self.limit)) & !below(4 * self.floor))
    }
    fn push(&mut self, field: &Drift, [x, y, z]: [i32; 3], q: u32) {
        let h = (!z) as u32;
        // Airborne material is drawn in flight, not as a solid bridge.
        if h > 0 && field.sample([x, y, z + 1]).is_none() {
            self.lower = self.span((self.top * 4.).round() as u32);
            self.floor = h;
            self.top = h as f32;
        }
        if self.top == h as f32 {
            self.top += q as f32 / FULL as f32;
            self.limit = 4 * (h + 1);
        }
    }
    fn ease(mut self, previous: Self) -> Self {
        let diff = self.top - previous.top;
        if self.floor == previous.floor && (0.003..=2.2).contains(&diff.abs()) {
            self.top -= (diff * 0.845).clamp(-0.81, 0.81);
            // Keep a receding lip visible until it has fallen past the
            // quarter-layer thresholds. Never delay a change of support.
            if self.top > self.limit as f32 * 0.25 {
                self.limit = (4. * self.top).ceil() as u32;
            }
        }
        self
    }
    fn mask(self, value: f32, old: u128, snap: bool) -> u128 {
        if self.top <= self.floor as f32 + 0.013 {
            return self.lower;
        }
        let was = 128 - old.leading_zeros();
        let top = if !snap && (value - was as f32).abs() < 0.78 {
            was
        } else {
            value.round() as u32
        };
        self.span(top)
    }
}

struct Patch {
    center: Stack,
    neighbours: [[f32; 3]; 3],
    mean: f32,
}
impl Patch {
    fn new(bed: &Skin, i: usize) -> Self {
        let center = bed.live[i];
        let mut sum = 0.;
        let neighbours = std::array::from_fn(|y| {
            std::array::from_fn(|x| {
                let h = bed.neighbour(i, x, y);
                sum += h * if x == 1 || y == 1 { 1. } else { 0.6 };
                h
            })
        });
        Self {
            center,
            neighbours,
            mean: sum / 7.4,
        }
    }
    fn height(&self, u: usize, v: usize) -> f32 {
        let x = u / 2 * 2;
        let y = v / 2 * 2;
        let tx = (u as f32 - 1.5).abs() * 0.25;
        let ty = (v as f32 - 1.5).abs() * 0.25;
        let n = &self.neighbours;
        let h = (1. - tx) * (1. - ty) * self.center.top
            + tx * (1. - ty) * n[1][x]
            + ty * (1. - tx) * n[y][1]
            + tx * ty * n[y][x];
        4. * (h * 0.69 + self.mean * 0.24 + self.center.top * 0.07)
    }
}

pub(super) struct Skin {
    id: GridId,
    lo: [i32; 2],
    width: usize,
    live: Vec<Stack>,
    target: Vec<Stack>,
    masks: Vec<u128>,
    changed: Vec<bool>,
    settling: bool,
    batch: batch::Batch,
}

impl Skin {
    pub fn new(s: &Surface, scene: &mut Scene) -> Self {
        let support = scene.grid_mut(s.id).unwrap();
        support.render_excluded = true;
        let origin = support.transform.origin;
        let id = scene.add_grid(GridTransform::at_scale(origin, f64::from(s.pitch) * 0.25));
        let g = scene.grid_mut(id).unwrap();
        g.presentation_only = true;
        let n = s.piles.len();
        let width = s.width / 2;
        super::reserve(g, width * 4, n / width * 4);
        Self {
            id,
            lo: s.lo,
            width,
            live: vec![Stack::default(); n],
            target: vec![Stack::default(); n],
            masks: vec![0; n * 16],
            changed: vec![false; n],
            settling: false,
            batch: batch::Batch::new(width * 4, n / width * 4),
        }
    }

    fn neighbour(&self, i: usize, u: usize, v: usize) -> f32 {
        let a = self.live[i];
        let x = (i % self.width + u).wrapping_sub(1);
        let y = (i / self.width + v).wrapping_sub(1);
        if x >= self.width || y >= self.live.len() / self.width {
            return a.top;
        }
        let b = self.live[y * self.width + x];
        if b.floor != a.floor || (b.top - a.top).abs() > 1.85 {
            a.top
        } else {
            b.top
        }
    }

    fn profile(&mut self, field: &Drift) {
        self.target.fill(Stack::default());
        for (p @ [x, y, _], q) in field.occupied() {
            let i = (x - self.lo[0]) as usize + self.width * (y - self.lo[1]) as usize;
            self.target[i].push(field, p, q);
        }
    }

    fn advance(&mut self, snap: bool) {
        self.changed.fill(false);
        self.settling = false;
        for (i, (&target, live)) in self.target.iter().zip(&mut self.live).enumerate() {
            let next = if snap { target } else { target.ease(*live) };
            if !snap && *live == next {
                continue;
            }
            *live = next;
            self.settling |= next != target;
            mark(&mut self.changed, self.width, i);
        }
    }

    pub fn edit(&mut self, scene: &mut Scene, field: &Drift) {
        let previous = self.target.clone();
        self.profile(field);
        self.changed.fill(false);
        for (i, (a, b)) in previous.iter().zip(&self.target).enumerate() {
            if a != b {
                self.live[i] = *b;
                mark(&mut self.changed, self.width, i);
            }
        }
        self.flush(scene, true);
    }

    fn paint(&mut self, i: usize, snap: bool) {
        let patch = Patch::new(self, i);
        for v in 0..4 {
            for u in 0..4 {
                let x = (i % self.width) * 4 + u;
                let y = (i / self.width) * 4 + v;
                let at = x + self.width * 4 * y;
                let old = self.masks[at];
                let value = patch.height(u, v) + (noise(at as u32) - 0.5) * 0.12;
                let now = patch.center.mask(value, old, snap);
                if old != now {
                    self.masks[at] = now;
                    self.batch.mark(x, y, old ^ now);
                }
            }
        }
    }

    pub fn update(&mut self, scene: &mut Scene, field: &Drift, dirty: bool, snap: bool) {
        if dirty {
            self.profile(field);
        }
        if !dirty && !self.settling {
            return;
        }
        self.advance(snap);
        self.flush(scene, snap);
    }
    fn flush(&mut self, scene: &mut Scene, snap: bool) {
        for i in 0..self.live.len() {
            if self.changed[i] {
                self.paint(i, snap);
            }
        }
        let g = scene.grid_mut(self.id).unwrap();
        self.batch.flush(g, &self.masks);
    }
}

// The interpolation stencil reads one neighbouring ring, including diagonals.
fn mark(changed: &mut [bool], w: usize, i: usize) {
    let x = i % w;
    let y = i / w;
    for row in y.saturating_sub(1)..=(y + 1).min(changed.len() / w - 1) {
        changed[row * w + x.saturating_sub(1)..=row * w + (x + 1).min(w - 1)].fill(true);
    }
}
