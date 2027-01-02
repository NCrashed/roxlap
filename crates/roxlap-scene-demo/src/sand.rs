//! A separate 2x grid keeps loose sand walkable and diggable. Updating
//! just changed spans preserves the paving and paint beneath every drift.
mod skin;
mod spray;
pub use spray::{Spray, SprayView};
#[cfg(test)]
mod tests;

use glam::{DVec3, IVec3};
use roxlap_fluids::granular::{Drift, FULL, Transfer};
use roxlap_scene::{ColumnSpan, GridId, GridTransform, Scene, VoxColor};

const BASE: i32 = 80;

fn shade(p: IVec3) -> VoxColor {
    let [x, y, z] = p.to_array();
    let t = (x as f32 * 0.27 + (y as f32 * 0.17).cos() * 1.7).sin();
    let band = (y + z * 2 + (t * 3.) as i32).rem_euclid(17);
    let speck = (x * 41 + y * 73 + z * 127).rem_euclid(29);
    VoxColor(
        0x8000_0000
            | match (band, speck) {
                (_, 0) => 0xff_d1_7b,
                (_, 1) => 0xd7_78_2f,
                (0..=2, _) => 0xe3_86_36,
                (3, _) => 0xff_b6_4e,
                _ => 0xf2_9c_40,
            },
    )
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

/// A walkable grid with two draw voxels per simulation cell.
pub struct Surface {
    lo: [i32; 2],
    width: usize,
    floor: i32,
    pitch: i32,
    /// Loose grains are separate from the architectural grid.
    pub id: GridId,
    /// World positions where the visible surface fell during the last sync.
    pub lifted: Vec<[f32; 3]>,
    spray: Spray,
    skin: Option<Box<skin::Skin>>,
    old: Vec<u64>,
    piles: Vec<Pile>,
    next: Vec<u64>,
}
impl Surface {
    /// Attach an empty surface over a drift with the same origin and dimensions.
    /// # Panics
    /// Unless the pitch is a positive even number of world voxels.
    pub fn new(scene: &mut Scene, lo: [i32; 2], dims: [u16; 2], floor: i32, pitch: i32) -> Self {
        assert!(pitch > 0 && pitch % 2 == 0);
        let [width, height] = dims.map(|n| 2 * usize::from(n));
        let n = width * height;
        let origin = DVec3::new(
            f64::from(lo[0] * pitch),
            f64::from(lo[1] * pitch),
            f64::from(floor - pitch / 2 * BASE),
        );
        let id = scene.add_grid(GridTransform::at_scale(origin, f64::from(pitch / 2)));
        reserve(scene.grid_mut(id).unwrap(), width, height);
        Self {
            lo,
            width,
            pitch,
            floor,
            id,
            lifted: Vec::new(),
            skin: None,
            spray: Spray::default(),
            old: vec![0; n],
            piles: vec![Pile::default(); n / 4],
            next: vec![0; n],
        }
    }
    /// Add a quarter-pitch, render-only surface. The original grid still
    /// answers all raycasts and collision queries. Call before the first sync.
    #[must_use]
    pub fn with_motion(mut self, scene: &mut Scene) -> Self {
        if self.skin.is_none() {
            self.skin = Some(Box::new(skin::Skin::new(&self, scene)));
        }
        self
    }
    fn raster(&mut self, field: &Drift) {
        let lo = self.lo;
        self.next.fill(0);
        // Record even disconnected runs exactly where they are. Only
        // piles continuous from the floor can replace this initial mask.
        self.piles.fill(Pile::default());
        for ([x, y, z], q) in field.occupied() {
            let i = (x - lo[0]) as usize + (self.width / 2) * (y - lo[1]) as usize;
            let h = !z;
            let layers = (2 * q + FULL / 2) / FULL;
            let mask = ((1u64 << layers) - 1) << (2 * h);
            let at = 2 * ((i % (self.width / 2)) + self.width * (i / (self.width / 2)));
            for k in [0, 1, self.width, self.width + 1] {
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
            let col = i % (self.width / 2);
            let at = 2 * (col + self.width * (i / (self.width / 2)));

            let adjacent = |j: usize| {
                self.piles
                    .get(j)
                    .map(|p| p.mass)
                    .filter(|&v| v > 0 && v.abs_diff(height) <= FULL * 3 / 2)
                    .unwrap_or(height)
            };
            let xs = [
                if col == 0 { height } else { adjacent(i - 1) },
                if col == self.width / 2 - 1 {
                    height
                } else {
                    adjacent(i + 1)
                },
            ];
            let ys = [
                adjacent(i.wrapping_sub(self.width / 2)),
                adjacent(i + self.width / 2),
            ];
            for (v, b) in ys.into_iter().enumerate() {
                for (u, a) in xs.into_iter().enumerate() {
                    let index = at + u + self.width * v;
                    self.next[index] = pile.mask(2 * height + a + b, self.old[index]);
                }
            }
        }
    }
    /// Bit zero is the first visible half-layer over the floor.
    #[must_use]
    pub fn masks(&self) -> &[u64] {
        &self.old
    }
    /// Current sampled trajectories, independent of the gameplay grid.
    #[must_use]
    pub fn spray(&self) -> &Spray {
        &self.spray
    }

    /// Snap both grids to a new or loaded bed.
    pub fn sync(&mut self, scene: &mut Scene, field: &Drift) {
        self.spray = Spray::default();
        self.publish(scene, field);
        if let Some(skin) = &mut self.skin {
            skin.update(scene, field, true, true);
        }
    }
    /// Apply a shovel edit immediately, preserving flight and settling
    /// elsewhere in the scene. The host can edit between drift ticks.
    pub fn edit(&mut self, scene: &mut Scene, field: &Drift) {
        self.publish(scene, field);
        if let Some(skin) = &mut self.skin {
            skin.edit(scene, field);
        }
    }

    /// Advance the visual surface once per drift tick. Publish the walkable
    /// grid at the host's normal cadence, even if the last tick was quiet.
    pub fn step(&mut self, scene: &mut Scene, field: &Drift, moves: &[Transfer], publish: bool) {
        if publish {
            self.publish(scene, field);
        }
        if let Some(skin) = &mut self.skin {
            self.spray.step(moves, self.pitch, self.floor);
            skin.update(scene, field, publish || !moves.is_empty(), false);
        }
    }
    fn publish(&mut self, scene: &mut Scene, field: &Drift) {
        let Self {
            lo, pitch, floor, ..
        } = *self;
        self.raster(field);
        self.lifted.clear();
        let mut dig = Vec::new();
        let mut pile = Vec::new();
        for (i, (&was, &now)) in self.old.iter().zip(&self.next).enumerate() {
            if was == now {
                continue;
            }
            let x = (i % self.width) as i32;
            let y = (i / self.width) as i32;
            let mut lost = was & !now;
            if was.leading_zeros() < now.leading_zeros() {
                let z = floor - pitch / 2 * (64 - was.leading_zeros() as i32);
                self.lifted.push([
                    (lo[0] * pitch + pitch / 2 * x + pitch / 4) as f32,
                    (lo[1] * pitch + pitch / 2 * y + pitch / 4) as f32,
                    (z - pitch / 2) as f32,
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
fn reserve(grid: &mut roxlap_scene::Grid, width: usize, height: usize) {
    // A sparse corner can become a full drift. Size its GPU slots for
    // the whole patch up front to avoid repacking the town as sand spreads.
    let chunks = |n: usize| (n as u32).div_ceil(roxlap_scene::CHUNK_SIZE_XY);
    grid.gpu_residency_hint = Some(([0; 3], [chunks(width), chunks(height), 1]));
    // A buried town has both roof and street surfaces, plus steep
    // banks. Four colours per column overflowed halfway through Tanit.
    grid.gpu_color_words_per_chunk = 8 * roxlap_scene::CHUNK_SIZE_XY.pow(2);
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
