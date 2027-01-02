//! Across a face the two representations share a single capacity check.
//! Never debit a source for material the receiver could not store.
use super::{Column, Drift, FULL, LEVELS, Movement, Point, Pos, bits};
use crate::granular::{Bulk, slope};

pub(super) fn supported(c: &Column) -> u32 {
    c.grains & (((c.full | c.walls) << 1) | 1)
}

fn slide(a: &Column, b: &Column) -> Option<(u32, u32)> {
    // A cliff can also feed an opening below a lintel.
    let faces = supported(a) & !(b.full | b.walls) & (!(a.grains >> 1) | (b.walls >> 1));
    bits(faces)
        .filter_map(|h| {
            let above = if h + 1 < LEVELS as u32 {
                a.at(h + 1)
            } else {
                0
            };
            let void = if h == 0 || b.walls & (1 << (h - 1)) != 0 {
                0
            } else {
                FULL - b.at(h - 1)
            };
            let drop = (a.at(h) + above + void).saturating_sub(b.at(h));
            let q = slope::slide(drop, false, Bulk::Sand.gradients());
            (q != 0).then_some((h, q))
        })
        .max_by_key(|&(_, q)| q)
}

fn blow(a: &Column, b: &Column) -> Option<(u32, u32, u32)> {
    if a.grains <= a.walls {
        return None;
    }
    let h = a.grains.ilog2();
    let to = h + u32::from(b.at(h) == FULL);
    if to >= LEVELS as u32 || b.walls & (1 << to) != 0 {
        return None;
    }
    Some((h, to, FULL / 2))
}

impl Drift {
    pub(super) fn send(&mut self, i: usize, j: usize, h: u32, to: u32, want: u32) -> u64 {
        let have = self.cols[i].at(h);
        let old = self.cols[j].at(to);
        let q = want.min(have).min(FULL - old);
        self.cols[i].set(h, have - q);
        self.cols[j].set(to, old + q);
        u64::from(q)
    }

    pub(super) fn adjacent(&self, i: usize, [dx, dy]: Point) -> Option<usize> {
        let [x, y] = self.point(i);
        self.index([x.checked_add(dx)?, y.checked_add(dy)?])
    }
    fn advect(&mut self, wind: Point, mut sheltered: impl FnMut(Pos) -> bool) -> u64 {
        let mut moved = 0;
        let reverse = wind[0] + wind[1] > 0;
        for k in 0..self.cols.len() {
            // Visit downwind first, so even a thin moving sheet advances
            // by at most one wind step.
            let i = if reverse { self.cols.len() - 1 - k } else { k };
            let Some(j) = self.adjacent(i, wind) else {
                continue;
            };
            if let Some((h, to, q)) = blow(&self.cols[i], &self.cols[j]) {
                let [x, y] = self.point(i);
                if !sheltered([x, y, !(h as i32)]) {
                    moved += self.send(i, j, h, to, q);
                }
            }
        }
        moved
    }

    fn relax(&mut self) -> u64 {
        // Both directions of a disjoint pair use the same original state.
        // Alternate the matching every tick, then change axis.
        let axis = (self.phase as usize >> 1) & 1;
        let mut step = [0, 0];
        step[axis] = 1;
        let mut moved = 0;
        for i in 0..self.cols.len() {
            if (self.point(i)[axis] as u8 ^ self.phase) & 1 != 0 {
                continue;
            }
            let Some(j) = self.adjacent(i, step) else {
                continue;
            };
            for (s, d) in [(i, j), (j, i)] {
                if let Some((h, q)) = slide(&self.cols[s], &self.cols[d]) {
                    moved += self.send(s, d, h, h, q);
                    break;
                }
            }
        }
        moved
    }
    /// Advance gravity, a one-face surface wind and one matching of
    /// avalanche faces. Wind is a cardinal unit vector or `[0, 0]` for calm.
    /// # Panics
    /// If wind is neither calm nor cardinal.
    pub fn tick(&mut self, wind: Point) -> Movement {
        self.tick_with_shelter(wind, |_| false)
    }

    /// Like [Self::tick], with a local windbreak at exposed source cells.
    /// Return true to suppress wind pickup there for this tick. Gravity
    /// and slope relaxation still run. Use position and the host tick for
    /// repeatable gusts independent of the detail window.
    /// # Panics
    /// If wind is neither calm nor cardinal.
    pub fn tick_with_shelter(
        &mut self,
        wind: Point,
        sheltered: impl FnMut(Pos) -> bool,
    ) -> Movement {
        assert!(matches!(wind, [-1..=1, 0] | [0, -1..=1]));
        if self.quiet == 4 && wind == [0, 0] {
            return Movement::default();
        }
        let mut m = Movement::default();
        for c in &mut self.cols {
            if c.grains != 0 {
                m.active += c.grains.count_ones() as usize;
                m.fallen += c.fall();
            }
        }
        if wind != [0, 0] {
            m.slid = self.advect(wind, sheltered);
        }
        m.slid += self.relax();
        self.phase = (self.phase + 1) % 4;
        self.quiet = if m.fallen == 0 && m.slid == 0 {
            (self.quiet + 1).min(4)
        } else {
            0
        };
        m
    }
}
