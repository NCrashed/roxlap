//! An authored horizontal passage with an open riser at each end.
//! Recheck valves and resident cells before every pressure transfer.
use super::{BTreeSet, FULL, FluidWorld, Pos, Species, address, edge};

impl FluidWorld {
    /// True exactly when two resident cells share an unblocked face.
    #[must_use]
    pub fn connected(&self, a: Pos, b: Pos) -> bool {
        let Some((lo, axis)) = edge(a, b) else {
            return false;
        };
        let (key, i) = address(lo);
        self.sample(a).is_some() && self.sample(b).is_some() && self.pages[&key].permits(i, axis)
    }

    /// Register a simple horizontal route including both bottom corners.
    /// The caller supplies the path in order. Closed or unloaded faces suspend
    /// pressure. Shared routes and self intersections are rejected.
    pub fn add_pipe(&mut self, path: &[Pos]) -> bool {
        if path.len() < 2
            || !path
                .windows(2)
                .all(|p| edge(p[0], p[1]).is_some_and(|(_, axis)| axis != 2))
        {
            return false;
        }
        let unique: BTreeSet<_> = path.iter().copied().collect();
        if self
            .networks
            .iter()
            .any(|net| path.iter().any(|&p| net.spec.covers(p)))
            || unique.len() != path.len()
            || self.pipes.iter().flatten().any(|p| unique.contains(p))
        {
            return false;
        }
        self.pipes.push(path.to_vec());
        for p in path {
            let key = address(*p).0;
            if self.pages.contains_key(&key) {
                self.wake(key);
            }
        }
        true
    }

    /// Contiguous liquid depth from the bottom of the supplied cell upward,
    /// in cell heights. Stops at a partial layer, valve, wall or missing page.
    #[must_use]
    pub fn depth(&self, p: Pos) -> Option<f64> {
        let here = self.sample(p)?.water;
        let above = if here == FULL { self.head(p) } else { 0 };
        Some((above + u64::from(here)) as f64 / f64::from(FULL))
    }

    pub(super) fn head(&self, mut p: Pos) -> u64 {
        let mut head = 0;
        while let Some(z) = p[2].checked_sub(1) {
            let next = [p[0], p[1], z];
            if !self.connected(p, next) {
                break;
            }
            let water = self.sample(next).unwrap().water;
            head += u64::from(water);
            if water != FULL {
                break;
            }
            p = next;
        }
        head
    }

    pub(super) fn balance(&mut self, path: &[Pos]) -> u64 {
        if !path.windows(2).all(|p| self.connected(p[0], p[1])) {
            return 0;
        }
        let ends = [path[0], *path.last().unwrap()];
        let mut spent = 0;
        if !self.full(path) {
            spent += self.prime(self.head(ends[0]), path.iter().copied());
            spent += self.prime(self.head(ends[1]), path.iter().rev().copied());
            if !self.full(path) {
                return spent;
            }
        }
        spent + self.equalize(ends, path.len() as u64 - 1, spent)
    }

    fn full(&self, path: &[Pos]) -> bool {
        path.iter().all(|&p| self.sample(p).unwrap().water == FULL)
    }

    fn equalize(&mut self, ends: [Pos; 2], width: u64, spent: u64) -> u64 {
        let [a, b] = ends.map(|p| self.head(p));
        let gap = a.abs_diff(b);
        if gap < 2 {
            return 0;
        }
        let (donor, receiver) = if a > b {
            (ends[0], ends[1])
        } else {
            (ends[1], ends[0])
        };
        let unit = u64::from(FULL);
        let high = a.max(b);
        let low = a.min(b);
        let length = width + high.div_ceil(unit) + low / unit + 1;
        let budget = allowance(gap, length, spent);
        self.send_layers(donor, receiver, high, low, budget)
    }

    pub(super) fn send_layers(
        &mut self,
        donor: Pos,
        receiver: Pos,
        mut high: u64,
        mut low: u64,
        budget: u64,
    ) -> u64 {
        let unit = u64::from(FULL);
        // Both risers start at the same z. The destination cannot rise
        // above the measured donor surface. Finish partial layers before
        // advancing either surface, sharing one head and resistance budget.
        let mut moved = 0;
        while moved < budget {
            let to = rise(receiver, low / unit + 1);
            if !self.connected([to[0], to[1], to[2] + 1], to) {
                break;
            }
            let n = self.draw_head(donor, high, to, budget - moved);
            if n == 0 {
                break;
            }
            moved += n;
            high -= n;
            low += n;
        }
        moved
    }

    fn prime(&mut self, head: u64, mut route: impl Iterator<Item = Pos> + Clone) -> u64 {
        if head == 0 {
            return 0;
        }
        let high = head.div_ceil(u64::from(FULL));
        let donor = route.clone().next().unwrap();
        let mut spent = 0;
        for (d, p) in route.by_ref().enumerate() {
            let missing = FULL - self.sample(p).unwrap().water;
            if missing > 0 {
                let gap = head - spent + u64::from(missing);
                let q = self.draw_head(
                    donor,
                    head - spent,
                    p,
                    allowance(gap, high + d as u64, spent),
                );
                spent += q;
                if q < u64::from(missing) {
                    break;
                }
            }
        }
        spent
    }

    /// Draw at most the measured head, never the water in the gallery.
    /// A half-cell quota can touch two donor layers at most.
    pub(super) fn draw_head(&mut self, donor: Pos, head: u64, to: Pos, budget: u64) -> u64 {
        let limit = budget.min(head);
        let mut moved = 0;
        while moved < limit {
            let from = rise(donor, (head - moved).div_ceil(u64::from(FULL)));
            let n = self.transfer(from, to, Species::Water, (limit - moved) as u32);
            if n == 0 {
                break;
            }
            moved += u64::from(n);
        }
        moved
    }
}

pub(super) fn allowance(gap: u64, length: u64, spent: u64) -> u64 {
    (8 * gap)
        .div_ceil(length)
        .min(u64::from(FULL / 2))
        .saturating_sub(spent)
        .min(gap / 2)
}

pub(super) fn rise(mut p: Pos, n: u64) -> Pos {
    p[2] = p[2].checked_sub_unsigned(n.try_into().unwrap()).unwrap();
    p
}
