//! Across a face the two representations share a single capacity check.
//! Never debit a source for material the receiver could not store.
use super::{Column, Drift, FULL, LEVELS, Movement, Point, Pos, bits};
use crate::granular::{Bulk, slope};

/// Cause of a committed movement of dry sand.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Transport {
    /// Gravity into the cell immediately below.
    Fall,
    /// Relaxation across an unstable slope.
    Slide,
    /// A one-face wind step or a longer gust.
    Wind,
}

/// One nonempty crossing in solver order. A given grain can cross
/// multiple faces during a step. No events are stored in the drift.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Transfer {
    /// Source cell before the crossing.
    pub from: Pos,
    /// Receiving cell, including the actual landing level.
    pub to: Pos,
    /// Accepted quanta, at most [FULL].
    pub amount: u32,
    /// What moved this portion of the bed.
    pub kind: Transport,
}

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
    pub(super) fn send(
        &mut self,
        (i, h): (usize, u32),
        (j, to): (usize, u32),
        want: u32,
        kind: Transport,
        report: &mut impl FnMut(Transfer),
    ) -> u64 {
        let have = self.cols[i].at(h);
        let old = self.cols[j].at(to);
        let q = want.min(have).min(FULL - old);
        self.cols[i].set(h, have - q);
        self.cols[j].set(to, old + q);
        if q != 0 {
            let at = |i, h: u32| {
                let [x, y] = self.point(i);
                [x, y, !(h as i32)]
            };
            report(Transfer {
                from: at(i, h),
                to: at(j, to),
                amount: q,
                kind,
            });
        }
        u64::from(q)
    }

    pub(super) fn adjacent(&self, i: usize, [dx, dy]: Point) -> Option<usize> {
        let [x, y] = self.point(i);
        self.index([x.checked_add(dx)?, y.checked_add(dy)?])
    }
    fn advect(
        &mut self,
        wind: Point,
        mut sheltered: impl FnMut(Pos) -> bool,
        report: &mut impl FnMut(Transfer),
    ) -> u64 {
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
                    moved += self.send((i, h), (j, to), q, Transport::Wind, report);
                }
            }
        }
        moved
    }

    fn relax(&mut self, report: &mut impl FnMut(Transfer)) -> u64 {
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
                    moved += self.send((s, h), (d, h), q, Transport::Slide, report);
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
        self.tick_traced(wind, sheltered, |_| {})
    }

    /// Like [Self::tick_with_shelter], reporting each accepted transfer
    /// immediately. Returning from the observer never affects the solver.
    /// # Panics
    /// If wind is neither calm nor cardinal.
    pub fn tick_traced(
        &mut self,
        wind: Point,
        sheltered: impl FnMut(Pos) -> bool,
        mut report: impl FnMut(Transfer),
    ) -> Movement {
        assert!(matches!(wind, [-1..=1, 0] | [0, -1..=1]));
        if self.quiet == 4 && wind == [0, 0] {
            return Movement::default();
        }
        let mut m = Movement::default();
        for i in 0..self.cols.len() {
            let [x, y] = self.point(i);
            let c = &mut self.cols[i];
            if c.grains != 0 {
                m.active += c.grains.count_ones() as usize;
                m.fallen += c.fall(|h, amount| {
                    report(Transfer {
                        from: [x, y, !(h as i32) - 1],
                        to: [x, y, !(h as i32)],
                        amount,
                        kind: Transport::Fall,
                    });
                });
            }
        }
        if wind != [0, 0] {
            m.slid = self.advect(wind, sheltered, &mut report);
        }
        m.slid += self.relax(&mut report);
        self.phase = (self.phase + 1) % 4;
        self.quiet = if m.fallen == 0 && m.slid == 0 {
            (self.quiet + 1).min(4)
        } else {
            0
        };
        m
    }
}
