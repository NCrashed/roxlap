//! Flood the saturated floor from each tap when its topology changes.
//! A partial cell may receive water but is never a through route.
use super::{FluidWorld, Ledger, Pos, Spec, allocation};
use crate::flow::FULL;
use std::collections::VecDeque;

#[derive(Default, Clone, PartialEq, Eq)]
struct Tile {
    full: bool,
    room: bool,
    links: [bool; 4],
}

#[derive(Default, Clone)]
pub(super) struct Map {
    tiles: Vec<Tile>,
    unfinished: bool,
    pub routes: Vec<Vec<Pos>>,
}

impl Spec {
    fn width(&self) -> usize {
        self.min[0].abs_diff(self.max[0]) as usize + 1
    }
    fn position(&self, i: usize) -> Pos {
        let w = self.width();
        [
            self.min[0] + (i % w) as i32,
            self.min[1] + (i / w) as i32,
            self.min[2],
        ]
    }
    pub(super) fn index(&self, p: Pos) -> usize {
        (p[1] - self.min[1]) as usize * self.width() + (p[0] - self.min[0]) as usize
    }
    fn permits(&self, p: Pos, q: Pos) -> bool {
        // Adjacent shafts in open water are not a covered bypass.
        self.covers(q)
            && (self.floor.is_none()
                || self.taps.binary_search(&p).is_err()
                || self.taps.binary_search(&q).is_err())
    }
    fn survey(&self, w: &FluidWorld, i: usize) -> Tile {
        if self.floor.as_ref().is_some_and(|floor| !floor[i]) {
            return Tile::default();
        }
        let p = self.position(i);
        let Some(f) = w.sample(p) else {
            return Tile::default();
        };
        let links = std::array::from_fn(|d| {
            let mut q = p;
            let a = d / 2;
            q[a] = q[a].saturating_add(if d % 2 == 0 { -1 } else { 1 });
            self.permits(p, q) && w.connected(p, q)
        });
        Tile {
            full: f.water == FULL,
            room: f.free() != 0,
            links,
        }
    }
}

impl Map {
    pub fn refresh(
        &mut self,
        w: &mut FluidWorld,
        s: &Spec,
        ledger: &mut Ledger<'_>,
        work: &mut impl FnMut(),
    ) -> u64 {
        if !self.scan(w, s, work) && !self.unfinished {
            return 0;
        }
        self.routes.clear();
        self.unfinished = false;
        let mut moved = 0;
        let n = s.taps.len();
        for j in 0..n {
            work();
            let tap = s.taps[(w.tick as usize + j) % n];
            moved += self.trace(s, tap, w, ledger, work);
        }
        // If another port primes a later branch, rebuild in canonical order
        // next tick. Never retain a path through a still-dry cell.
        self.routes.sort_unstable();
        self.unfinished |= moved != 0;
        moved
    }

    fn scan(&mut self, w: &FluidWorld, s: &Spec, work: &mut impl FnMut()) -> bool {
        let size = s.index(s.max) + 1;
        let mut changed = self.tiles.is_empty();
        self.tiles.resize_with(size, Tile::default);
        for (i, tile) in self.tiles.iter_mut().enumerate() {
            if i % 128 == 0 {
                work();
            }
            let now = s.survey(w, i);
            changed |= *tile != now;
            *tile = now;
        }
        changed
    }

    fn trace(
        &mut self,
        s: &Spec,
        p: Pos,
        w: &mut FluidWorld,
        ledger: &mut Ledger<'_>,
        work: &mut impl FnMut(),
    ) -> u64 {
        let root = s.index(p);
        let mut queue = VecDeque::from([root]);
        let mut parent = vec![usize::MAX; self.tiles.len()];
        parent[root] = root;
        let mut moved = 0;
        while let Some(i) = queue.pop_front() {
            if self.tiles[i].room {
                work();
                let sent = allocation::prime(w, &route(s, &parent, i), ledger);
                moved += u64::from(sent);
                self.tiles[i] = s.survey(w, i);
                self.unfinished |= self.tiles[i].room;
            }
            let tile = &self.tiles[i];
            if !tile.full {
                continue;
            }
            let here = s.position(i);
            if here > p && s.taps.binary_search(&here).is_ok() {
                self.routes.push(route(s, &parent, i));
            }
            expand(&mut queue, &mut parent, i, s.width(), tile);
        }
        moved
    }
}

fn expand(queue: &mut VecDeque<usize>, parent: &mut [usize], i: usize, width: usize, tile: &Tile) {
    for (d, open) in tile.links.iter().enumerate() {
        if *open {
            let next = match d {
                0 => i - 1,
                1 => i + 1,
                2 => i - width,
                _ => i + width,
            };
            if parent[next] == usize::MAX {
                parent[next] = i;
                queue.push_back(next);
            }
        }
    }
}

fn route(s: &Spec, parent: &[usize], mut i: usize) -> Vec<Pos> {
    let mut path = vec![s.position(i)];
    while parent[i] != i {
        i = parent[i];
        path.push(s.position(i));
    }
    path.reverse();
    path
}
