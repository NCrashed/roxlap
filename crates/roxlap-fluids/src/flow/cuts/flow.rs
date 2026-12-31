//! Prime one voxel at a time through real faces. Each successful path
//! reserves its entire cross section until the next tick.
use super::{CAPACITY, CutCells, FULL, FluidWorld, NONE, Port, Pos, Species, WaterJet};
use crate::flow::pipe::rise;

#[derive(Default)]
pub(super) struct Search {
    parent: Vec<usize>,
    queue: Vec<usize>,
    taken: Vec<bool>,
    remaining: usize,
}

impl Search {
    fn reset(&mut self, n: usize) {
        self.parent.resize(n, NONE);
        self.taken.clear();
        self.taken.resize(n, false);
        self.remaining = n.saturating_mul(16);
    }

    fn begin(&mut self, root: usize) {
        for i in self.queue.drain(..) {
            self.parent[i] = NONE;
        }
        self.parent[root] = root;
        self.queue.push(root);
    }

    fn reserve(&mut self, mut i: usize) {
        loop {
            self.taken[i] = true;
            let prev = self.parent[i];
            if prev == i {
                break;
            }
            i = prev;
        }
    }
}

struct Transport<'a> {
    world: &'a mut FluidWorld,
    gravity: f64,
    jets: &'a mut Vec<WaterJet>,
    limit: usize,
}

mod drain;

fn height(p: Pos) -> f64 {
    (f64::from(p[2]) + 0.5) * 0.25
}

fn surface(p: Pos, depth: f64) -> f64 {
    f64::from(p[2]) + 1. - depth
}

impl CutCells {
    /// Advance one water tick. A horizontal free outlet produces a parcel
    /// at the exposed voxel. Pass gravity in coarse cells/s² and a cap on
    /// the total live parcel count. Advance the returned jets as usual.
    /// Use zero gravity for grid-only transfer. Work is bounded by the
    /// number of refined voxels, with rotating priority between inlets.
    pub fn step(
        &mut self,
        w: &mut FluidWorld,
        gravity: f64,
        jets: &mut Vec<WaterJet>,
        limit: usize,
    ) {
        let n = self.boundary.len();
        if n == 0 {
            return;
        }
        self.scratch.reset(self.nodes.len());
        let start = w.tick_number() as usize % n;
        let mut t = Transport {
            world: w,
            gravity,
            jets,
            limit,
        };
        for j in 0..n {
            if self.scratch.remaining == 0 {
                break;
            }
            let i = self.boundary[(start + j) % n];
            self.supply(i, &mut t);
        }
        self.drain(t.world);
    }

    fn supply(&mut self, i: usize, t: &mut Transport<'_>) {
        if self.scratch.taken[i] {
            return;
        }
        for k in 0..self.nodes[i].ports.len() {
            let from = self.nodes[i].ports[k].cell;
            let Some(depth) = t.world.depth(from) else {
                continue;
            };
            let level = surface(from, depth);
            if depth > 0. && level < height(self.positions[i]) && self.trace(i, from, level, t) {
                break;
            }
        }
    }

    fn trace(&mut self, root: usize, from: Pos, level: f64, t: &mut Transport<'_>) -> bool {
        self.scratch.begin(root);
        let mut cursor = 0;
        while cursor < self.scratch.queue.len() && self.scratch.remaining > 0 {
            self.scratch.remaining -= 1;
            let i = self.scratch.queue[cursor];
            cursor += 1;
            if self.nodes[i].water < CAPACITY {
                self.prime(i, from, t.world);
                self.scratch.reserve(i);
                return true;
            }
            if self.nodes[i]
                .ports
                .iter()
                .any(|&port| t.outlet(from, level, self.positions[i], port))
            {
                self.scratch.reserve(i);
                return true;
            }
            self.expand(i, level);
        }
        false
    }

    fn expand(&mut self, i: usize, level: f64) {
        for &j in &self.nodes[i].links {
            if self.scratch.parent[j] == NONE
                && !self.scratch.taken[j]
                && height(self.positions[j]) > level
            {
                self.scratch.parent[j] = i;
                self.scratch.queue.push(j);
            }
        }
    }

    fn prime(&mut self, i: usize, from: Pos, w: &mut FluidWorld) {
        let v = &mut self.nodes[i];
        let (water, heat) = w.draw_jet(from, w.depth(from).unwrap(), CAPACITY - v.water);
        v.water += water;
        v.heat += heat as u32;
    }
}

impl Transport<'_> {
    fn outlet(&mut self, from: Pos, level: f64, p: Pos, port: Port) -> bool {
        let Some(depth) = self.world.depth(port.cell) else {
            return false;
        };
        let receiving = surface(port.cell, depth);
        let gap = receiving - level;
        if port.cell == from || gap <= 0. {
            return false;
        }
        if port.axis < 2 && receiving > height(p) && self.gravity > 0. {
            return self.launch(from, p, port);
        }
        let Some(to) = target(self.world, port.cell, depth) else {
            return false;
        };
        let top = rise(from, self.world.depth(from).unwrap().ceil() as u64 - 1);
        let n = ((gap * 0.5 * f64::from(FULL)) as u32).min(FULL / 32);
        self.world.transfer(top, to, Species::Water, n) > 0
    }

    fn launch(&mut self, from: Pos, p: Pos, port: Port) -> bool {
        if self.jets.len() >= self.limit || !self.gravity.is_finite() {
            return false;
        }
        let mut point = p.map(|x| (f64::from(x) + 0.5) * 0.25);
        let i = port.axis;
        let face = f64::from(port.cell[i]);
        point[i] = if port.sign < 0 {
            (face + 1.).next_down()
        } else {
            face
        };
        if let Some(jet) = self.world.discharge(
            from,
            point,
            (i, f64::from(port.sign)),
            self.gravity,
            1. / 16.,
        ) {
            self.jets.push(jet);
            return true;
        }
        false
    }
}

fn target(w: &FluidWorld, p: Pos, depth: f64) -> Option<Pos> {
    let n = depth.floor() as u64;
    if n == 0 {
        return Some(p);
    }
    let last = rise(p, n - 1);
    let above = crate::flow::offset(last, 2, -1)?;
    w.connected(last, above).then_some(above)
}

#[cfg(test)]
mod tests;
