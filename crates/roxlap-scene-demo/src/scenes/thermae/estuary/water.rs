//! Keep wet runs only. A changed border invalidates its neighbouring skins,
//! including diagonal neighbours sharing the same corner.
use super::super::{
    hall::FLOOR,
    pond::{MIN, Patch, Pond},
    works::water_spans,
};
use roxlap_fluids::flow::{FlowFrame, FluidPage, Pos, SIDE};
use roxlap_render::SceneRenderer;
use std::collections::{BTreeMap, BTreeSet};

pub(super) type Runs = Vec<(Pos, f32)>;
pub(super) fn project(page: &FluidPage) -> Runs {
    let key = page.key();
    let mut runs = Vec::new();
    let [a, b, z] = key.map(|i| i * SIDE);
    let bottom = z + SIDE - 1;
    for x in a..a + SIDE {
        for y in b..b + SIDE {
            let water: [u32; 16] = std::array::from_fn(|i| {
                page.sample([x, y, bottom - i as i32])
                    .unwrap_or_default()
                    .water
            });
            // A sub-visible film still contributes to the next sweep pair.
            water_spans(&water, 1., 1, |low, high| {
                let p = [x, y, bottom - low as i32];
                runs.push((p, high - low));
            });
        }
    }
    runs
}

// One presentation slice for the editable strip, plus a dry one-cell rim.
// Fixed dimensions cost 480 KiB even when the per-column topology changes.
const STRIDE: usize = 224 + 2;
const PLANE: usize = STRIDE * (32 + 2);
fn index([x, y, z]: Pos) -> usize {
    ((z - 144) as usize) * PLANE + (y + 1) as usize * STRIDE + (x + 65) as usize
}
pub(super) struct Columns {
    depths: Vec<f32>,
    // Raw previous runs and displayed depths have different lifetimes.
    runs: BTreeMap<Pos, Runs>,
    settling: BTreeSet<Pos>,
    tick: u64,
}
impl Default for Columns {
    fn default() -> Self {
        Self {
            depths: vec![0.; PLANE * 16],
            runs: BTreeMap::new(),
            settling: BTreeSet::new(),
            tick: 0,
        }
    }
}
impl Columns {
    // Horizontal face order alternates each tick. Average two complete
    // sweeps before applying any visibility threshold. Never smooth through
    // a terrain command, a page fault or a checkpoint replacement.
    pub(super) fn update(
        &mut self,
        tick: u64,
        reset: bool,
        pages: Vec<(Pos, Option<Runs>)>,
    ) -> BTreeSet<Pos> {
        let mut dirty = BTreeSet::new();
        if reset {
            dirty.extend(self.runs.keys().copied());
            *self = Self::default();
        }
        let step = tick != self.tick;
        self.tick = tick;
        let mut pending = if step {
            std::mem::take(&mut self.settling)
        } else {
            BTreeSet::new()
        };
        for (key, page) in pages {
            pending.remove(&key);
            self.settling.remove(&key);
            self.replace(key, page, step);
            dirty.insert(key);
        }
        // A sleeping page sends no final repeat. On the next real tick,
        // settle its last pair once, then leave its sprites alone.
        for key in pending {
            for &(p, h) in &self.runs[&key] {
                self.depths[index(p)] = h;
            }
            dirty.insert(key);
        }
        dirty
    }

    fn replace(&mut self, key: Pos, page: Option<Runs>, step: bool) {
        let old = self.runs.remove(&key);
        for &(p, _) in old.iter().flatten() {
            self.depths[index(p)] = 0.;
        }
        let Some(now) = page else {
            return;
        };
        let pair = step && old.is_some();
        for &(p, h) in &now {
            self.depths[index(p)] = if pair { h * 0.5 } else { h };
        }
        if pair {
            for (p, h) in old.unwrap_or_default() {
                let depth = &mut self.depths[index(p)];
                // Once completely dry, never leave a suspended layer behind.
                if *depth > 0. {
                    *depth += h * 0.5;
                }
            }
            self.settling.insert(key);
        }
        self.runs.insert(key, now);
    }

    pub(super) fn corner(&self, p: Pos, dx: i32, dy: i32) -> f32 {
        let [x, y, z] = p;
        let a = self.depths[index([x + dx, y, z])];
        let b = self.depths[index([x, y + dy, z])];
        let mut sum = self.depths[index(p)];
        if a == 0. && b == 0. {
            return sum;
        }
        let mut count = 1.;
        for depth in [a, b, self.depths[index([x + dx, y + dy, z])]] {
            if depth > 0. {
                sum += depth;
                count += 1.;
            }
        }
        sum / count
    }

    fn draw(&self, key: Pos, pond: &mut Pond, r: &mut SceneRenderer) {
        for &(p, _) in &self.runs[&key] {
            if self.depths[index(p)] < MIN {
                continue;
            }
            let [x, y, z] = p;
            let corners = [-1, 1].map(|dy| [-1, 1].map(|dx| self.corner(p, dx, dy)));
            let center = [x as f32 + 0.5, y as f32 + 0.5, (FLOOR - z - 1) as f32];
            let patch = Patch::from_corners(center, 1., corners);
            let phase = (x * 3 + y * 5) as f32 * 0.19;
            pond.draw(r, &patch, phase, ((phase.cos() - 0.94) * 14.).max(0.));
        }
    }
}

pub(super) struct Water {
    columns: Columns,
    template: Pond,
    tiles: BTreeMap<Pos, Pond>,
}
impl Water {
    pub(super) fn new(r: &mut SceneRenderer) -> Self {
        Self {
            columns: Columns::default(),
            template: Pond::new(r),
            tiles: BTreeMap::new(),
        }
    }
    pub(super) fn count(&self) -> usize {
        self.tiles.len()
    }

    pub(super) fn present<R>(&mut self, r: &mut SceneRenderer, frame: FlowFrame<R, Runs>) -> R {
        let mut dirty = BTreeSet::new();
        for key in self.columns.update(frame.tick, frame.reset, frame.pages) {
            let [x, y, z] = key;
            for i in x - 1..=x + 1 {
                for j in y - 1..=y + 1 {
                    dirty.insert([i, j, z]);
                }
            }
        }
        for key in dirty {
            self.redraw(r, key);
        }
        frame.reply
    }

    fn redraw(&mut self, r: &mut SceneRenderer, key: Pos) {
        if self.columns.runs.contains_key(&key) {
            let pond = self
                .tiles
                .entry(key)
                .or_insert_with(|| self.template.empty_like());
            self.columns.draw(key, pond, r);
            pond.finish(r);
        } else if let Some(mut old) = self.tiles.remove(&key) {
            old.finish(r);
        }
    }
}
