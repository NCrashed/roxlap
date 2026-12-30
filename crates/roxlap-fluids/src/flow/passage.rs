//! Survey covered horizontal channels and the risers they serve.
use super::{BTreeSet, FluidWorld, Pos, address, offset};

fn sides(p: Pos) -> impl Iterator<Item = Pos> {
    [(0, -1), (1, -1), (1, 1), (0, 1)]
        .into_iter()
        .filter_map(move |(axis, d)| offset(p, axis, d))
}

/// Result of a terrain survey. Components with fewer than two shafts
/// need only local flow and are not counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassageStats {
    /// Simple routes with two ends.
    pub pipes: usize,
    /// Wide, cyclic or branching galleries.
    pub networks: usize,
    /// Candidates rejected because of limits or overlapping pressure routes.
    pub skipped: usize,
}

#[derive(Default)]
struct Gallery {
    floor: BTreeSet<Pos>,
    taps: BTreeSet<Pos>,
}

impl Gallery {
    // Visit each covered cell once. Join arms at a shared shaft, but never
    // expand across the open surface of a reservoir to find other shafts.
    fn discover(w: &FluidWorld, start: Pos, remaining: &mut BTreeSet<Pos>) -> Self {
        let mut gallery = Self::default();
        let mut stack = vec![start];
        while let Some(p) = stack.pop() {
            gallery.floor.insert(p);
            for q in sides(p) {
                if remaining.remove(&q) {
                    stack.push(q);
                } else if w.shaft(q) && gallery.taps.insert(q) {
                    stack.extend(sides(q).filter(|r| remaining.remove(r)));
                }
            }
        }
        gallery
    }

    fn simple(&self, w: &FluidWorld) -> Option<Vec<Pos>> {
        if self.taps.len() != 2 {
            return None;
        }
        let start = *self.taps.first()?;
        let p = sides(start).find(|q| self.floor.contains(q))?;
        w.channel(&self.floor, p)
            .filter(|path| path.len() == self.floor.len() + 2)
    }

    fn register(self, w: &mut FluidWorld) -> bool {
        if let Some(path) = self.simple(w) {
            return w.add_pipe(&path);
        }
        w.add_gallery(self.floor, self.taps)
    }
}

impl FluidWorld {
    /// Replace all two-port pipes and previously discovered galleries, keeping
    /// manually registered pressure networks. Supply the entire survey area
    /// after a terrain or residency change. Only covered cells in this set
    /// and directly adjacent shaft bases participate. Valves stay live.
    ///
    /// Simple channels use the pipe solver. Wider channels, loops and forks
    /// share pressure capacity within one horizontal layer, up to 16 shafts
    /// and a bounding rectangle of 1024 cells per component. Skipped components
    /// retain ordinary local flow.
    pub fn rebuild_passages(&mut self, cells: impl IntoIterator<Item = Pos>) -> PassageStats {
        let mut remaining = self.begin_survey(cells);
        let manual = self.networks.len();
        let mut skipped = 0;
        while let Some(p) = remaining.pop_first() {
            let gallery = Gallery::discover(self, p, &mut remaining);
            if gallery.taps.len() >= 2 && !gallery.register(self) {
                skipped += 1;
            }
        }
        PassageStats {
            pipes: self.pipes.len(),
            networks: self.networks.len() - manual,
            skipped,
        }
    }

    fn begin_survey(&mut self, cells: impl IntoIterator<Item = Pos>) -> BTreeSet<Pos> {
        self.pipes.clear();
        self.networks.retain(|n| n.spec.floor.is_none());
        cells.into_iter().filter(|&p| self.covered(p)).collect()
    }

    /// Replace all two-port pipes with horizontal roofed passages through
    /// the supplied cells. Call after terrain or residency changes. This
    /// preserves manual networks and removes discovered galleries. Returns the pipe count.
    ///
    /// Supply candidate tunnel interiors. The first open shaft on either
    /// side can lie outside the survey. A missing page cannot form a roof.
    /// Straight routes retain priority in cell and axis order. A turning
    /// channel must have exactly two open horizontal neighbours at each
    /// covered cell. The pressure pass checks valves and water each tick.
    pub fn rebuild_pipes(&mut self, cells: impl IntoIterator<Item = Pos>) -> usize {
        let covered = self.begin_survey(cells);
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
