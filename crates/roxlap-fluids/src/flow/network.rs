//! A bounded survey of the gallery floor. Risers may be surveyed or authored.
//! Cache paths until a face, an obstruction or saturation actually changes.
mod allocation;
mod survey;
use super::{BTreeMap, BTreeSet, FluidWorld, Pos, address};
use allocation::{Face, Plan};
use survey::Map;

#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub(super) struct Spec {
    pub min: Pos,
    pub max: Pos,
    pub taps: Vec<Pos>,
    // None reserves the whole authored rectangle. Surveyed galleries own
    // just their covered cells and riser bases, in row-major order.
    pub floor: Option<Vec<bool>>,
}

impl Spec {
    pub(super) fn covers(&self, p: Pos) -> bool {
        (0..2).all(|a| (self.min[a]..=self.max[a]).contains(&p[a]))
            && self.floor.as_ref().is_none_or(|floor| floor[self.index(p)])
    }
    fn overlaps(&self, other: &Self) -> bool {
        let common = |a: usize| self.min[a].max(other.min[a])..=self.max[a].min(other.max[a]);
        common(0).any(|x| {
            common(1).any(|y| {
                let column = [x, y, self.min[2]];
                self.covers(column) && other.covers(column)
            })
        })
    }
    fn valid_bounds(&self) -> bool {
        let span = |a: usize| i64::from(self.max[a]) - i64::from(self.min[a]) + 1;
        let (x, y) = (span(0), span(1));
        x > 0
            && y > 0
            && x.saturating_mul(y) <= 1024
            && self.min[2] == self.max[2]
            && self.min[2] != i32::MIN
    }
    fn valid(&self) -> bool {
        self.valid_bounds()
            && self
                .floor
                .as_ref()
                .is_none_or(|f| f.len() == self.index(self.max) + 1)
            && self
                .taps
                .iter()
                .all(|&p| p[2] == self.min[2] && self.covers(p))
    }
}

#[derive(Clone)]
pub(super) struct Network {
    pub spec: Spec,
    map: Map,
}

impl FluidWorld {
    /// Enable pressure between 2–16 distinct riser bases on one horizontal
    /// layer. The inclusive survey rectangle (at most 1024 cells) may contain
    /// branches, loops, gates and missing pages. Only the risers need marking.
    /// Rectangles cannot overlap other networks or authored pipes in XY.
    /// Returns false without changes on invalid geometry or overlap.
    pub fn add_pressure_network(&mut self, min: Pos, max: Pos, taps: &[Pos]) -> bool {
        if !(2..=16).contains(&taps.len()) {
            return false;
        }
        self.install_network(Spec {
            min,
            max,
            taps: taps.to_vec(),
            floor: None,
        })
    }

    pub(super) fn add_gallery(&mut self, mut cells: BTreeSet<Pos>, taps: BTreeSet<Pos>) -> bool {
        cells.extend(&taps);
        let first = *cells.first().unwrap();
        let mut spec = Spec {
            min: first,
            max: first,
            taps: taps.into_iter().collect(),
            floor: None,
        };
        for p in &cells {
            for (i, &coord) in p.iter().enumerate() {
                spec.min[i] = spec.min[i].min(coord);
                spec.max[i] = spec.max[i].max(coord);
            }
        }
        if !spec.valid_bounds() {
            return false;
        }
        let mut floor = vec![false; spec.index(spec.max) + 1];
        for p in cells {
            floor[spec.index(p)] = true;
        }
        spec.floor = Some(floor);
        self.install_network(spec)
    }

    pub(super) fn install_network(&mut self, mut spec: Spec) -> bool {
        if !(2..=16).contains(&spec.taps.len()) {
            return false;
        }
        spec.taps.sort_unstable();
        if spec.taps.windows(2).any(|p| p[0] == p[1])
            || !spec.valid()
            || self.networks.iter().any(|n| spec.overlaps(&n.spec))
            || self.pipes.iter().flatten().any(|&p| spec.covers(p))
        {
            return false;
        }
        for &p in &spec.taps {
            let key = address(p).0;
            if self.pages.contains_key(&key) {
                self.wake(key);
            }
        }
        self.networks.push(Network {
            spec,
            map: Map::default(),
        });
        true
    }
}

pub(super) struct Ledger<'a> {
    local: BTreeMap<Face, u32>,
    visit: Option<&'a mut dyn FnMut(Pos, Pos, u32)>,
}
impl<'a> Ledger<'a> {
    pub fn new(visit: Option<&'a mut dyn FnMut(Pos, Pos, u32)>) -> Self {
        Self {
            local: BTreeMap::new(),
            visit,
        }
    }
    fn report(&mut self, path: &[Pos], source: Pos, n: u32) {
        let Some(visit) = &mut self.visit else {
            return;
        };
        if n == 0 {
            return;
        }
        if path[0] == source {
            for p in path.windows(2) {
                visit(p[0], p[1], n);
            }
        } else {
            for p in path.windows(2).rev() {
                visit(p[1], p[0], n);
            }
        }
    }
}

impl Network {
    pub(super) fn record(&self, ledger: &mut Ledger<'_>, a: Pos, b: Pos, n: u32) {
        let bottom = self.spec.min[2];
        let relevant = if a[2] == b[2] {
            a[2] == bottom && self.spec.covers(a) && self.spec.covers(b)
        } else {
            self.spec.taps.binary_search(&[a[0], a[1], bottom]).is_ok()
        };
        if relevant {
            ledger.local.insert(Face::new(a, b), n);
        }
    }

    fn active(&self, w: &FluidWorld) -> bool {
        let (lo, hi) = (address(self.spec.min).0, address(self.spec.max).0);
        w.awake
            .range([lo[0], i32::MIN, i32::MIN]..=[hi[0], i32::MAX, i32::MAX])
            .any(|p| p[2] <= hi[2] && (lo[1]..=hi[1]).contains(&p[1]))
    }

    pub(super) fn solve(
        &mut self,
        w: &mut FluidWorld,
        ledger: &mut Ledger<'_>,
        work: &mut impl FnMut(),
    ) -> u64 {
        work();
        if !self.active(w) {
            return 0;
        }
        let primed = self.map.refresh(w, &self.spec, ledger, work);
        let mut plan = Plan::default();
        for path in &self.map.routes {
            work();
            plan.offer(w, path, &ledger.local);
        }
        primed + plan.commit(w, ledger, work)
    }
}

#[cfg(test)]
#[path = "network/tests.rs"]
mod tests;
