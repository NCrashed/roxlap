//! Atomic, local changes to the chamber's solid mask.
use super::{Bed, FULL, Pos, Site, offset};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// A rejected move leaves the chamber and all grain where they were.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Jam {
    /// An edit tried to remove a missing solid or close a non-open cell.
    Outside,
    /// The search exhausted its allowance of visited cells.
    Budget,
    /// No connected space for all of the displaced material.
    Trapped,
}

// Keep the original sweep indices even as cells enter and leave the domain.
#[derive(Default)]
pub(super) struct Walls {
    pub(super) sealed: BTreeMap<Pos, usize>,
    pub(super) shutters: BTreeSet<Pos>,
}

fn around(p: Pos) -> impl Iterator<Item = Pos> {
    (-1..=1)
        .filter_map(move |dx| offset(p, 0, dx))
        .flat_map(|q| (-1..=1).filter_map(move |dy| offset(q, 1, dy)))
        .chain([-1, 1].into_iter().filter_map(move |dz| offset(p, 2, dz)))
}

struct Edit {
    open: BTreeSet<Pos>,
    close: BTreeSet<Pos>,
    deposits: BTreeMap<usize, u32>,
    left: usize,
}

impl Edit {
    fn destination(&self, bed: &Bed, p: Pos) -> Option<usize> {
        if self.close.contains(&p) {
            return None;
        }
        // The trailing face stays sealed until commit. Otherwise a thin
        // piston can push grain straight through itself into its wake.
        bed.ids.get(&p).copied()
    }

    fn reserve(&mut self, bed: &Bed, source: Pos, mut amount: u32) -> Result<(), Jam> {
        let mut queue = VecDeque::from([source]);
        let mut seen = BTreeSet::from([source]);
        while let Some(p) = queue.pop_front() {
            self.left = self.left.checked_sub(1).ok_or(Jam::Budget)?;
            for q in bed.reachable(p) {
                if !seen.insert(q) {
                    continue;
                }
                let Some(i) = self.destination(bed, q) else {
                    continue;
                };
                let delta = self.deposits.entry(i).or_default();
                let moved = amount.min(FULL - bed.fill[i] - *delta);
                *delta += moved;
                amount -= moved;
                if amount == 0 {
                    return Ok(());
                }
                queue.push_back(q);
            }
        }
        Err(Jam::Trapped)
    }
}

impl Bed {
    fn shutter(&self, p: Pos, q: Pos) -> bool {
        p[2] != q[2] && self.walls.shutters.contains(&p.min(q))
    }

    fn reachable(&self, p: Pos) -> impl Iterator<Item = Pos> + '_ {
        [2, 0, 1]
            .into_iter()
            .flat_map(move |axis| [-1, 1].into_iter().filter_map(move |d| offset(p, axis, d)))
            .filter(move |&q| !self.shutter(p, q))
    }

    fn reconnect(&mut self, p: Pos) {
        let Some(&i) = self.ids.get(&p) else { return };
        let mut site = Site::new(&self.ids, p);
        for (k, d) in [1, -1].into_iter().enumerate() {
            if offset(p, 2, d).is_some_and(|q| self.shutter(p, q)) {
                site.vertical[k] = 0;
            }
        }
        self.sites[i] = site;
    }

    /// Replace a solid mask by its two disjoint differences. Pass only cells
    /// leaving and entering the solid, all within the original chamber.
    /// For swept motion submit one layer per call, stopping at the first jam.
    /// Displaced quanta can only reach cells open both before and after the
    /// move. Vacated cells open at commit, ready for the next tick or edit.
    /// The budget limits BFS expansions across the whole edit. A conservative
    /// rejection is possible when several sources compete for the same space.
    /// Returns the number of displaced quanta.
    ///
    /// # Errors
    /// Returns [`Jam`] on an invalid mask, insufficient search budget or
    /// lack of reachable capacity. The entire edit is then rejected.
    pub fn move_solid(
        &mut self,
        vacate: impl IntoIterator<Item = Pos>,
        occupy: impl IntoIterator<Item = Pos>,
        budget: usize,
    ) -> Result<u64, Jam> {
        let mut edit = Edit {
            open: vacate.into_iter().collect(),
            close: occupy.into_iter().collect(),
            deposits: BTreeMap::new(),
            left: budget,
        };
        if !edit.open.iter().all(|p| self.walls.sealed.contains_key(p)) {
            return Err(Jam::Outside);
        }
        let mut displaced = 0;
        let mut sources = Vec::new();
        for &p in &edit.close {
            let amount = self.sample(p).ok_or(Jam::Outside)?;
            if amount != 0 {
                sources.push((p, amount));
            }
        }
        for (p, amount) in sources {
            edit.reserve(self, p, amount)?;
            displaced += u64::from(amount);
        }
        self.commit(edit);
        Ok(displaced)
    }

    fn commit(&mut self, edit: Edit) {
        for p in &edit.open {
            let i = self.walls.sealed.remove(p).unwrap();
            self.ids.insert(*p, i);
        }
        for p in &edit.close {
            let i = self.ids.remove(p).unwrap();
            self.walls.sealed.insert(*p, i);
            self.sites[i] = Site::default();
            self.fill[i] = 0;
        }
        for (i, q) in edit.deposits {
            self.fill[i] += q;
        }
        let dirty: BTreeSet<_> = edit
            .open
            .into_iter()
            .chain(edit.close)
            .flat_map(around)
            .collect();
        for p in dirty {
            self.reconnect(p);
            self.asleep = false;
        }
    }
}
