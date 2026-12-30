//! Atomic displacement on the six-neighbour grid. The caller owns the
//! footprints. Terrain stays underneath, including every authored valve.
use super::{BTreeMap, BTreeSet, Fill, FluidPage, FluidWorld, Inventory, LEN, Pos, address, edge};
use std::collections::{HashSet, VecDeque};

// Bits 0..2 are the positive faces. Bit 3 is a temporary solid in open space.
pub(super) const SOLID: u8 = 8;

/// Result of committing an entire moving footprint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Displacement {
    /// Actual quantities transferred out of newly covered cells.
    pub displaced: Inventory,
    /// Number of source and destination cells visited by the routing searches.
    pub visited: usize,
}

/// Why the previous footprint and all fills were left intact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveFailure {
    /// A cell in the previous footprint is absent or not occupied.
    StaleFootprint,
    /// Another solid, terrain or an unloaded page blocks a new cell.
    Obstructed,
    /// No reachable void remains for one of the displaced species.
    NoRoom,
    /// The caller can retry with a larger search budget.
    SearchLimit,
}

/// The placement did not change any cells, even on a partial routing failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RejectedMove {
    /// Reason for refusal.
    pub reason: MoveFailure,
    /// Total resident fill covered by the proposal, including staged transfers.
    pub rejected: Inventory,
    /// Search work already spent.
    pub visited: usize,
}

impl FluidPage {
    pub(super) fn solid(&self, i: usize) -> bool {
        self.gates.as_ref().is_some_and(|g| g[i] & SOLID != 0)
    }
}

impl FluidWorld {
    /// True for a resident moving solid. Permanent terrain is excluded.
    #[must_use]
    pub fn is_solid(&self, p: Pos) -> bool {
        let (key, i) = address(p);
        self.pages.get(&key).is_some_and(|page| page.solid(i))
    }

    /// Atomically change the cells occupied by one solid or a group. Pass an
    /// empty set to insert or remove it. Only replace the caller's footprint
    /// on success. The caller keeps each body's cells disjoint and resident.
    ///
    /// Newly displaced contents seek nearby free space in deterministic
    /// breadth-first order. Newly vacated cells can receive fluid. Closed
    /// valves and retained solids isolate compartments. The budget counts
    /// popped cells across all searches, in addition to scanning both sets.
    /// This is a volume constraint, not a swept collision or momentum solver.
    ///
    /// # Errors
    /// Returns [`RejectedMove`] without editing the world if either footprint
    /// is invalid or all contents cannot be routed within the budget.
    pub fn move_solid(
        &mut self,
        from: &BTreeSet<Pos>,
        to: &BTreeSet<Pos>,
        budget: usize,
    ) -> Result<Displacement, RejectedMove> {
        let mut plan = Plan::new(self, from, to, budget);
        let result = plan.route();
        let stats = plan.stats;
        if let Err(reason) = result {
            return Err(RejectedMove {
                reason,
                rejected: stats.displaced,
                visited: stats.visited,
            });
        }
        let fills = plan.fills;
        for &p in from.difference(to) {
            self.mark_solid(p, false);
        }
        for &p in to.difference(from) {
            self.mark_solid(p, true);
        }
        for (p, (fill, heat)) in fills {
            let (key, i) = address(p);
            self.pages.get_mut(&key).unwrap().put_warm(i, fill, heat);
            self.wake(key);
        }
        Ok(stats)
    }

    fn mark_solid(&mut self, p: Pos, solid: bool) {
        let (key, i) = address(p);
        let page = self.pages.get_mut(&key).unwrap();
        let flags = page
            .gates
            .get_or_insert_with(|| vec![0; LEN].into_boxed_slice());
        if solid {
            flags[i] |= SOLID;
            page.put_heat(i, 0);
            if let Some(cells) = &mut page.cells {
                cells[i] = Fill::default();
            }
        } else {
            flags[i] &= !SOLID;
        }
        self.wake(key);
    }
}

struct Plan<'a> {
    world: &'a FluidWorld,
    from: &'a BTreeSet<Pos>,
    to: &'a BTreeSet<Pos>,
    budget: usize,
    stats: Displacement,
    fills: BTreeMap<Pos, (Fill, u32)>,
}

impl<'a> Plan<'a> {
    fn new(
        world: &'a FluidWorld,
        from: &'a BTreeSet<Pos>,
        to: &'a BTreeSet<Pos>,
        budget: usize,
    ) -> Self {
        Self {
            world,
            from,
            to,
            budget,
            stats: Displacement::default(),
            fills: BTreeMap::new(),
        }
    }

    fn route(&mut self) -> Result<(), MoveFailure> {
        let mut sources = self.sources()?;
        while let Some((point, fill)) = sources.pop_first() {
            let mut queue = VecDeque::from([point]);
            let mut left = Inventory::default();
            left.include(fill);
            // A contiguous wet face shares one wavefront. A closed valve
            // between two covered cells must still split their inventories.
            let mut i = 0;
            while i < queue.len() {
                let p = queue[i];
                for q in neighbours(p) {
                    if sources.contains_key(&q) && self.world.connected(p, q) {
                        left.include(sources.remove(&q).unwrap());
                        queue.push_back(q);
                    }
                }
                i += 1;
            }
            let heat = queue
                .iter()
                .map(|&p| u64::from(self.world.sensible(p)))
                .sum();
            self.spill(queue, left, heat)?;
        }
        Ok(())
    }

    fn sources(&mut self) -> Result<BTreeMap<Pos, Fill>, MoveFailure> {
        let mut sources = BTreeMap::new();
        let mut obstructed = false;
        for &p in self.to.difference(self.from) {
            match self.world.sample(p) {
                None => obstructed = true,
                Some(f) if f != Fill::default() => {
                    self.stats.displaced.include(f);
                    sources.insert(p, f);
                }
                _ => {}
            }
        }
        if self.from.iter().any(|&p| !self.world.is_solid(p)) {
            return Err(MoveFailure::StaleFootprint);
        }
        if obstructed {
            return Err(MoveFailure::Obstructed);
        }
        Ok(sources)
    }

    fn spill(
        &mut self,
        mut queue: VecDeque<Pos>,
        mut left: Inventory,
        mut heat: u64,
    ) -> Result<(), MoveFailure> {
        let mut seen: HashSet<_> = queue.iter().copied().collect();
        while let Some(p) = queue.pop_front() {
            if self.stats.visited == self.budget {
                return Err(MoveFailure::SearchLimit);
            }
            self.stats.visited += 1;
            if !self.to.contains(&p) {
                self.deposit(p, &mut left, &mut heat);
                if left == Inventory::default() {
                    return Ok(());
                }
            }
            for q in neighbours(p) {
                if !seen.contains(&q) && self.passable(p, q) {
                    seen.insert(q);
                    queue.push_back(q);
                }
            }
        }
        Err(MoveFailure::NoRoom)
    }

    fn deposit(&mut self, p: Pos, left: &mut Inventory, heat: &mut u64) {
        let (mut dest, old_heat) = self.fills.get(&p).copied().unwrap_or_else(|| {
            (
                self.world.sample(p).unwrap_or_default(),
                self.world.sensible(p),
            )
        });
        let mass = left.water + left.steam + left.smoke;
        let space = dest.free();
        if space == 0 {
            return;
        }
        for (src, species) in [
            (&mut left.water, super::Species::Water),
            (&mut left.steam, super::Species::Steam),
            (&mut left.smoke, super::Species::Smoke),
        ] {
            let n = (*src).min(u64::from(dest.free()));
            *src -= n;
            *dest.field(species) += n as u32;
        }
        let q = super::thermal::share(*heat, mass, space - dest.free());
        *heat -= u64::from(q);
        self.fills.insert(p, (dest, old_heat + q));
    }

    fn passable(&self, p: Pos, q: Pos) -> bool {
        let released = self.from.contains(&q) && !self.to.contains(&q);
        if !released && self.world.sample(q).is_none() {
            return false;
        }
        let (lo, axis) = edge(p, q).unwrap();
        let (key, i) = address(lo);
        self.world.pages[&key].permits(i, axis)
    }
}

fn neighbours(p: Pos) -> impl Iterator<Item = Pos> {
    [(2, 1), (0, -1), (0, 1), (1, -1), (1, 1), (2, -1)]
        .into_iter()
        .filter_map(move |(axis, d)| {
            let mut q = p;
            q[axis] = p[axis].checked_add(d)?;
            Some(q)
        })
}
