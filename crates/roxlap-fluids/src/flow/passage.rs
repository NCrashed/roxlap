//! Covered horizontal runs between two open shafts can act as pipes.
use super::{BTreeSet, FluidWorld, Pos, address};

fn above(mut p: Pos) -> Option<Pos> {
    p[2] = p[2].checked_sub(1)?;
    Some(p)
}

impl FluidWorld {
    /// Replace all two-port pipes with straight, roofed passages through
    /// the supplied cells. Call after terrain or residency changes. This
    /// preserves registered pressure networks. Returns the pipe count.
    ///
    /// Supply candidate tunnel interiors. The first open shaft on either
    /// side can lie outside the survey. A missing page cannot form a roof.
    /// At intersections, the first disjoint route in cell and axis order
    /// wins. The normal pressure pass checks valves and water each tick.
    pub fn rebuild_pipes(&mut self, cells: impl IntoIterator<Item = Pos>) -> usize {
        let covered: BTreeSet<_> = cells.into_iter().filter(|&p| self.covered(p)).collect();
        self.pipes.clear();
        for &p in &covered {
            for axis in 0..2 {
                if let Some(path) = self.passage(&covered, p, axis) {
                    self.add_pipe(&path);
                }
            }
        }
        self.pipes.len()
    }

    fn covered(&self, p: Pos) -> bool {
        self.sample(p).is_some()
            && above(p).is_some_and(|roof| {
                self.pages.contains_key(&address(roof).0) && self.sample(roof).is_none()
            })
    }

    fn shaft(&self, p: Pos) -> bool {
        self.sample(p).is_some() && above(p).is_some_and(|q| self.sample(q).is_some())
    }

    fn passage(&self, covered: &BTreeSet<Pos>, mut p: Pos, axis: usize) -> Option<Vec<Pos>> {
        let mut start = p;
        start[axis] = p[axis].checked_sub(1)?;
        if !self.shaft(start) {
            return None;
        }
        let mut path = vec![start];
        while covered.contains(&p) {
            path.push(p);
            p[axis] = p[axis].checked_add(1)?;
        }
        path.push(p);
        self.shaft(p).then_some(path)
    }
}
