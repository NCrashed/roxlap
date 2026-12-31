//! After the feed falls below a bore, residual water can run downhill
//! or out of a side opening. Reuse the same per-tick search budget.
use super::{CutCells, FluidWorld, NONE, Pos, Species, height, surface};
use crate::flow::thermal;

impl CutCells {
    pub(super) fn drain(&mut self, w: &mut FluidWorld) {
        for k in 0..self.boundary.len() {
            let i = self.boundary[k];
            if self.nodes[i].water == 0 || self.scratch.taken[i] {
                continue;
            }
            if let Some(to) = self.drain_to(i, w)
                && let Some(src) = self.upstream(i, w)
            {
                let v = &mut self.nodes[src];
                let moved = w.add(to, Species::Water, v.water);
                let heat = thermal::share(v.heat.into(), v.water.into(), moved);
                v.water -= moved;
                v.heat -= heat;
                w.set_heat(to, w.sensible(to) + heat);
                self.scratch.reserve(src);
            }
        }
    }

    fn drain_to(&self, i: usize, w: &FluidWorld) -> Option<Pos> {
        self.nodes[i].ports.iter().find_map(|p| {
            let depth = w.depth(p.cell)?;
            (depth < 1. && surface(p.cell, depth) > height(self.positions[i])).then_some(p.cell)
        })
    }

    // Draw the far end of the wet run so nearer voxels keep conducting.
    // A flooded entrance still holds the run even at the parcel cap.
    fn upstream(&mut self, root: usize, w: &FluidWorld) -> Option<usize> {
        self.scratch.begin(root);
        let mut cursor = 0;
        while cursor < self.scratch.queue.len() {
            let i = self.scratch.queue[cursor];
            cursor += 1;
            if self.scratch.remaining == 0 || self.fed(i, w) {
                return None;
            }
            self.scratch.remaining -= 1;
            for &j in &self.nodes[i].links {
                if self.scratch.parent[j] == NONE
                    && self.nodes[j].water > 0
                    && self.positions[j][2] <= self.positions[i][2]
                {
                    self.scratch.parent[j] = i;
                    self.scratch.queue.push(j);
                }
            }
        }
        self.scratch.queue.last().copied()
    }

    fn fed(&self, i: usize, w: &FluidWorld) -> bool {
        self.scratch.taken[i]
            || self.nodes[i].ports.iter().any(|p| {
                w.depth(p.cell)
                    .is_some_and(|d| d > 0. && surface(p.cell, d) < height(self.positions[i]))
            })
    }
}
