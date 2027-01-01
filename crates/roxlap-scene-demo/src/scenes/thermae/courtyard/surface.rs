//! A separate 2x grid keeps loose sand walkable and diggable. Updating
//! just changed spans preserves the paving and paint beneath every drift.
#[cfg(test)]
mod tests;

use super::{
    super::hall::{FLOOR, paint},
    plot::*,
};
use glam::{DVec3, IVec3};
use roxlap_fluids::granular::{Drift, FULL};
use roxlap_scene::{ColumnSpan, GridId, GridTransform, Scene, VoxColor};

const W: usize = DIMS[0] as usize * 2;
const H: usize = DIMS[1] as usize * 2;
const N: usize = W * H;
const BASE: i32 = 80;

fn shade(p: IVec3) -> VoxColor {
    let [x, y, z] = p.to_array();
    let t = (x as f32 * 0.27 + (y as f32 * 0.17).cos() * 1.7).sin();
    let band = (y + z * 2 + (t * 3.) as i32).rem_euclid(17);
    let speck = (x * 41 + y * 73 + z * 127).rem_euclid(29);
    paint(match (band, speck) {
        (_, 0) => 0xff_d1_7b,
        (_, 1) => 0xd7_78_2f,
        (0..=2, _) => 0xe3_86_36,
        (3, _) => 0xff_b6_4e,
        _ => 0xf2_9c_40,
    })
}

#[derive(Clone, Copy, Default)]
struct Pile {
    layers: u32,
    mass: u32,
}
impl Pile {
    // A disconnected column must retain its separate runs.
    fn push(&mut self, h: u32, q: u32) {
        if self.layers == h {
            self.layers += 1;
            self.mass += q;
        } else {
            // The input is ordered from the ground up. A higher layer
            // can never start a fresh run at the floor.
            *self = Self::default();
        }
    }
    fn mask(self, height: u32, old: u64) -> u64 {
        // Height is a weighted sum with weight four. A render voxel
        // spans half a sand cell. Allow 3/16 of a cell on either side
        // of a rounding threshold before changing the shadow caster.
        let was = old.trailing_ones();
        let lower = (height + FULL / 4) / (2 * FULL);
        let upper = (height + FULL * 7 / 4) / (2 * FULL);
        let top = was.clamp(lower, upper).min(2 * self.layers);
        u64::MAX.checked_shr(64 - top).unwrap_or(0)
    }
}

pub struct Surface {
    pub id: GridId,
    pub lifted: Vec<[f32; 3]>,
    old: Vec<u64>,
    piles: Vec<Pile>,
    next: Vec<u64>,
}
impl Surface {
    pub fn new(scene: &mut Scene) -> Self {
        let origin = DVec3::new(
            f64::from(LO[0] * PITCH),
            f64::from(LO[1] * PITCH),
            f64::from(FLOOR - 2 * BASE),
        );
        let id = scene.add_grid(GridTransform::at_scale(origin, 2.));
        // A sparse corner can become a full drift. Size its GPU slots for
        // the whole patch up front to avoid repacking the town as sand spreads.
        let chunks = |n: usize| (n as u32).div_ceil(roxlap_scene::CHUNK_SIZE_XY);
        scene.grid_mut(id).unwrap().gpu_residency_hint = Some(([0; 3], [chunks(W), chunks(H), 1]));
        Self {
            id,
            lifted: Vec::new(),
            old: vec![0; N],
            piles: vec![Pile::default(); N / 4],
            next: vec![0; N],
        }
    }
    fn raster(&mut self, field: &Drift) {
        self.next.fill(0);
        // Record even disconnected runs exactly where they are. Only
        // piles continuous from the floor can replace this initial mask.
        self.piles.fill(Pile::default());
        for ([x, y, z], q) in field.occupied() {
            let i = (x - LO[0]) as usize + (W / 2) * (y - LO[1]) as usize;
            let h = !z;
            let layers = (2 * q + FULL / 2) / FULL;
            let mask = ((1u64 << layers) - 1) << (2 * h);
            let at = 2 * ((i % (W / 2)) + W * (i / (W / 2)));
            for k in [0, 1, W, W + 1] {
                self.next[at + k] |= mask;
            }
            self.piles[i].push(h as u32, q);
        }
        self.smooth_crests();
    }
    fn smooth_crests(&mut self) {
        for (i, &pile) in self.piles.iter().enumerate() {
            let height = pile.mass;
            if height == 0 {
                continue;
            }
            let col = i % (W / 2);
            let at = 2 * (col + W * (i / (W / 2)));

            let adjacent = |j: usize| {
                self.piles
                    .get(j)
                    .map(|p| p.mass)
                    .filter(|&v| v > 0 && v.abs_diff(height) <= FULL * 3 / 2)
                    .unwrap_or(height)
            };
            let xs = [
                if col == 0 { height } else { adjacent(i - 1) },
                if col == W / 2 - 1 {
                    height
                } else {
                    adjacent(i + 1)
                },
            ];
            let ys = [adjacent(i.wrapping_sub(W / 2)), adjacent(i + W / 2)];
            for (v, b) in ys.into_iter().enumerate() {
                for (u, a) in xs.into_iter().enumerate() {
                    let index = at + u + W * v;
                    self.next[index] = pile.mask(2 * height + a + b, self.old[index]);
                }
            }
        }
    }
    pub fn sync(&mut self, scene: &mut Scene, field: &Drift) {
        self.raster(field);
        self.lifted.clear();
        let mut dig = Vec::new();
        let mut pile = Vec::new();
        for (i, (&was, &now)) in self.old.iter().zip(&self.next).enumerate() {
            if was == now {
                continue;
            }
            let x = (i % W) as i32;
            let y = (i / W) as i32;
            let mut lost = was & !now;
            if was.leading_zeros() < now.leading_zeros() {
                let z = FLOOR - 2 * (64 - was.leading_zeros() as i32);
                self.lifted.push([
                    (LO[0] * PITCH + 2 * x + 1) as f32,
                    (LO[1] * PITCH + 2 * y + 1) as f32,
                    (z - 2) as f32,
                ]);
            }
            while lost != 0 {
                dig.push(IVec3::new(x, y, BASE - 1 - lost.trailing_zeros() as i32));
                lost &= lost - 1;
            }
            insert(&mut pile, x, y, now & !was);
        }
        let g = scene.grid_mut(self.id).unwrap();
        g.carve_cells_with_colfunc(&dig, shade);
        g.set_columns(&pile);
        std::mem::swap(&mut self.old, &mut self.next);
    }
}
fn insert(pile: &mut Vec<ColumnSpan>, x: i32, y: i32, mut mask: u64) {
    while mask != 0 {
        let low = mask.trailing_zeros();
        let size = (mask >> low).trailing_ones();
        let z0 = BASE - (low + size) as i32;
        let z1 = BASE - 1 - low as i32;
        pile.push(ColumnSpan {
            x,
            y,
            z0,
            z1,
            color: shade(IVec3::new(x, y, z0)),
        });
        mask &= u64::MAX.checked_shl(low + size).unwrap_or(0);
    }
}
