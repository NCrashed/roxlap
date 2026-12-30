//! Covered horizontal channels between two open shafts can act as pipes.
use super::{BTreeSet, FluidWorld, Pos, address, offset};

fn sides(p: Pos) -> impl Iterator<Item = Pos> {
    [(0, -1), (1, -1), (1, 1), (0, 1)]
        .into_iter()
        .filter_map(move |(axis, d)| offset(p, axis, d))
}

impl FluidWorld {
    /// Replace all two-port pipes with horizontal roofed passages through
    /// the supplied cells. Call after terrain or residency changes. This
    /// preserves registered pressure networks. Returns the pipe count.
    ///
    /// Supply candidate tunnel interiors. The first open shaft on either
    /// side can lie outside the survey. A missing page cannot form a roof.
    /// Straight routes retain priority in cell and axis order. A turning
    /// channel must have exactly two open horizontal neighbours at each
    /// covered cell. The pressure pass checks valves and water each tick.
    pub fn rebuild_pipes(&mut self, cells: impl IntoIterator<Item = Pos>) -> usize {
        let covered: BTreeSet<_> = cells.into_iter().filter(|&p| self.covered(p)).collect();
        self.pipes.clear();
        for &p in &covered {
            for axis in 0..2 {
                if let Some(path) = self.straight(&covered, p, axis) {
                    self.add_pipe(&path);
                }
            }
        }
        let straight = self.pipes.iter().flatten().copied().collect();
        for &p in covered.difference(&straight) {
            if let Some(path) = self.channel(&covered, p) {
                self.add_pipe(&path);
            }
        }
        self.pipes.len()
    }

    fn covered(&self, p: Pos) -> bool {
        self.sample(p).is_some()
            && offset(p, 2, -1).is_some_and(|roof| {
                self.pages.contains_key(&address(roof).0) && self.sample(roof).is_none()
            })
    }

    fn shaft(&self, p: Pos) -> bool {
        self.sample(p).is_some() && offset(p, 2, -1).is_some_and(|q| self.sample(q).is_some())
    }

    fn straight(&self, covered: &BTreeSet<Pos>, mut p: Pos, axis: usize) -> Option<Vec<Pos>> {
        let start = offset(p, axis, -1)?;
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

    fn channel(&self, covered: &BTreeSet<Pos>, mut p: Pos) -> Option<Vec<Pos>> {
        let start = sides(p).find(|&q| self.shaft(q))?;
        let mut path = vec![start];
        while covered.contains(&p) {
            let from = *path.last().unwrap();
            let mut exits = sides(p).filter(|&q| q != from && self.sample(q).is_some());
            let next = exits.next()?;
            // No fork may choose a preferred outlet. Starting at a shaft
            // and requiring one onward edge also rules out interior cycles.
            if exits.next().is_some() {
                return None;
            }
            path.push(p);
            p = next;
        }
        // Discover the same route from either end but register it once.
        path.push(p);
        (start < p && self.shaft(p)).then_some(path)
    }
}

#[cfg(test)]
mod tests;
