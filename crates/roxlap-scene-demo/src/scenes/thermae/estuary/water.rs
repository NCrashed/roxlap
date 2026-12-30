//! Keep wet runs only. A changed border invalidates its neighbouring skins,
//! including diagonal neighbours sharing the same corner.
use super::super::{
    hall::FLOOR,
    pond::{Patch, Pond},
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
            water_spans(&water, 1., |low, high| {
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
    runs: BTreeMap<Pos, Runs>,
}
impl Default for Columns {
    fn default() -> Self {
        Self {
            depths: vec![0.; PLANE * 16],
            runs: BTreeMap::new(),
        }
    }
}
impl Columns {
    pub(super) fn remove(&mut self, key: Pos) {
        for (p, _) in self.runs.remove(&key).unwrap_or_default() {
            self.depths[index(p)] = 0.;
        }
    }
    pub(super) fn replace(&mut self, key: Pos, runs: Runs) {
        self.remove(key);
        for &(p, depth) in &runs {
            self.depths[index(p)] = depth;
        }
        self.runs.insert(key, runs);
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
        if frame.reset {
            self.columns = Columns::default();
            dirty.extend(self.tiles.keys().copied());
        }
        for (key, page) in frame.pages {
            if let Some(page) = page {
                self.columns.replace(key, page);
            } else {
                self.columns.remove(key);
            }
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
