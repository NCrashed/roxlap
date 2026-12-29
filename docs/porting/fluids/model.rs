//! Dense reference kernels for an experiment, with +Z down. One cell = FULL quanta.
pub const FULL: u32 = 1 << 16;
const EXTRA: u32 = FULL / 512;

// Index by axis and coordinate parity. Each colour is a matching, including
// when the box has odd dimensions. The benchmark precomputes this schedule.
#[derive(Default)]
pub struct Faces([Vec<[u32; 2]>; 6]);

impl Faces {
    pub fn new(size: [u32; 3], open: impl Fn([u32; 3], usize) -> bool) -> Self {
        let [nx, ny, nz] = size;
        let mut faces = Self::default();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let p = [x, y, z];
                    let i = (z * ny + y) * nx + x;
                    for (axis, stride) in [1, nx, nx * ny].into_iter().enumerate() {
                        if p[axis] + 1 < size[axis] && open(p, axis) {
                            let colour = 2 * axis + (p[axis] % 2) as usize;
                            faces.0[colour].push([i, i + stride]);
                        }
                    }
                }
            }
        }
        faces
    }

    pub fn len(&self) -> usize {
        self.0.iter().map(Vec::len).sum()
    }

    pub fn step<T: Copy>(&self, cells: &mut [T], tick: usize, pair: impl Fn(T, T, bool) -> (T, T)) {
        let first = tick % 2;
        for axis in [2, first, 1 - first] {
            for parity in [first, 1 - first] {
                for &[i, j] in &self.0[2 * axis + parity] {
                    let (i, j) = (i as usize, j as usize);
                    (cells[i], cells[j]) = pair(cells[i], cells[j], axis == 2);
                }
            }
        }
    }
}

fn level(a: u32, b: u32) -> (u32, u32) {
    // When the sum is odd the heavier cell keeps the last quantum.
    let upper = (a + b + u32::from(a > b)) / 2;
    (upper, a + b - upper)
}

pub fn gravity(a: u32, b: u32, vertical: bool) -> (u32, u32) {
    if !vertical {
        return level(a, b);
    }
    let lower = (a + b).min(FULL);
    (a + b - lower, lower)
}

pub fn local(a: u32, b: u32, vertical: bool) -> (u32, u32) {
    if !vertical {
        return level(a, b);
    }
    let total = a + b;
    // At equilibrium a full cell can carry EXTRA per cell of head.
    let lower = if total <= FULL {
        total
    } else if total < 2 * FULL + EXTRA {
        FULL + (total - FULL) * EXTRA / (FULL + EXTRA)
    } else {
        (total + EXTRA) / 2
    };
    (total - lower, lower)
}

// Dilute tracers in open air. Each species has its own concentration cap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Air {
    pub steam: u32,
    pub smoke: u32,
}

const SAT: u32 = FULL / 16;

fn transport(a: u32, b: u32, vertical: bool) -> (u32, u32) {
    let up = if vertical { 3 * b } else { b };
    let sent = (up.saturating_sub(a) / 8).min(SAT - a);
    let returned = a.saturating_sub(up) / 8;
    (a + sent - returned, b + returned - sent)
}

pub fn drift(mut a: Air, mut b: Air, vertical: bool) -> (Air, Air) {
    (a.steam, b.steam) = transport(a.steam, b.steam, vertical);
    (a.smoke, b.smoke) = transport(a.smoke, b.smoke, vertical);
    (a, b)
}

// Fixed heat capacity of a plate in contact with an adjacent air cell.
// Artificial units. Only latent heat travels with steam in this experiment.
pub const HOT: u32 = 100 * 4096;
const COLD: u32 = 80 * 4096;
pub const LATENT: u32 = 32;
const RATE: u32 = 256;

pub struct Surface {
    pub water: u32,
    pub heat: u32,
}

impl Surface {
    pub fn exchange(&mut self, air: &mut Air) {
        let boil = (self.heat.saturating_sub(HOT) / LATENT)
            .min(self.water)
            .min(SAT - air.steam)
            .min(RATE);
        let condense = (COLD.saturating_sub(self.heat) / LATENT)
            .min(FULL - self.water)
            .min(air.steam)
            .min(RATE);
        self.water = self.water + condense - boil;
        self.heat = self.heat + condense * LATENT - boil * LATENT;
        air.steam = air.steam + boil - condense;
    }
}
