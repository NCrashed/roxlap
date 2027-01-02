//! Granular material on a signed voxel lattice and wet surface banks.
//!
//! Build a local domain from its open voxels. All other space is sealed.
//! Coordinates increase downwards in Z. Each tick resolves at most one
//! vertical layer and one lateral spill per parcel. A tick has no SI duration
//! attached. The caller chooses its rate and the voxel scale.
//!
//! A shutter holds the grains until it opens.
//!
//! ```
//! use roxlap_fluids::granular::{Bed, FULL};
//!
//! let top = [0, 0, -1];
//! let bottom = [0, 0, 0];
//! let mut sand = Bed::new([top, bottom]);
//! assert!(sand.gate(top, false));
//! assert_eq!(sand.pour(top, FULL), FULL);
//! assert_eq!(sand.tick().fallen, 0);
//! assert!(sand.gate(top, true));
//! assert_eq!(sand.tick().fallen, u64::from(FULL));
//! assert_eq!(sand.take(bottom, FULL), FULL);
//! ```

mod ball;
mod boundary;
mod quicksand;
mod suspension;
pub use ball::SuspensionBall;
mod wet;
pub use quicksand::{Bearing, Footing, Quicksand};
pub use suspension::{Dilatant, Suspension};
pub use wet::{Bank, BankFlow, Outfall, Runoff, Soil};
mod drift;
pub use drift::{Drift, DriftFrame, Gust, Transfer, Transport};
mod load;
pub use boundary::Jam;
pub use load::{Bulk, Loads};
mod slope;
use std::collections::BTreeMap;
#[cfg(test)]
mod tests;

/// Signed voxel in the local frame of the container.
pub type Pos = [i32; 3];
/// Solid volume quanta per packed voxel at a packing fraction of 5/8.
/// One cubic voxel of solid material contains 65,536 quanta.
pub const FULL: u32 = 40_960;

/// Movement on one tick. Throughput counts crossings, not distinct grains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Movement {
    /// Occupied sites considered for vertical movement.
    pub active: usize,
    /// Quanta crossing vertical faces.
    pub fallen: u64,
    /// Quanta sliding into neighbouring columns.
    pub slid: u64,
}

// Sites are ordered by Z. Index zero is a permanently sealed neighbour.
#[derive(Default)]
struct Site {
    vertical: [usize; 2],
    sides: [usize; 8],
}

fn offset(p: Pos, axis: usize, delta: i32) -> Option<Pos> {
    let mut q = p;
    q[axis] = q[axis].checked_add(delta)?;
    Some(q)
}

fn neighbour(ids: &BTreeMap<Pos, usize>, p: Pos, axis: usize, delta: i32) -> usize {
    offset(p, axis, delta)
        .and_then(|q| ids.get(&q).copied())
        .unwrap_or(0)
}

impl Site {
    fn new(ids: &BTreeMap<Pos, usize>, p: Pos) -> Self {
        let mut sides = [0; 8];
        let axes = [(0, 1), (1, 1), (0, -1), (1, -1)];
        for (i, (axis, sign)) in axes.into_iter().enumerate() {
            sides[2 * i] = neighbour(ids, p, axis, sign);
        }
        // Both orthogonal paths must be open to use a diagonal.
        for (i, (axis, sign)) in axes.into_iter().enumerate() {
            let next = (i + 1) % 4;
            if sides[2 * i] != 0 && sides[2 * next] != 0 {
                let (cross, step) = axes[next];
                let mut side = p;
                side[axis] += sign;
                sides[2 * i + 1] = neighbour(ids, side, cross, step);
            }
        }
        Self {
            vertical: [1, -1].map(|dz| neighbour(ids, p, 2, dz)),
            sides,
        }
    }
}

/// A finite chamber of dry sand. Storage is proportional to the open cells.
/// Neighbours are compiled once so the solver never searches the coordinate
/// map during a tick. Vertical shutters can be changed without rebuilding it.
pub struct Bed {
    walls: boundary::Walls,
    gradients: [u32; 2],
    ids: BTreeMap<Pos, usize>,
    sites: Vec<Site>,
    fill: Vec<u32>,
    supported: Vec<bool>,
    proposals: Vec<(usize, usize, u32)>,
    down: usize,
    phase: usize,
    asleep: bool,
}

impl Bed {
    /// Open these cells, ignoring duplicate positions. Starts empty and at rest.
    #[must_use]
    pub fn new(open: impl IntoIterator<Item = Pos>) -> Self {
        let mut positions: Vec<_> = open.into_iter().collect();
        positions.sort_unstable_by_key(|&[x, y, z]| (z, y, x));
        positions.dedup();
        let ids = positions.iter().copied().zip(1..).collect();
        let len = positions.len() + 1;
        let mut sites = Vec::with_capacity(len);
        sites.push(Site::default());
        sites.extend(positions.into_iter().map(|p| Site::new(&ids, p)));
        Self {
            ids,
            walls: boundary::Walls::default(),
            gradients: Bulk::Sand.gradients(),
            sites,
            fill: vec![0; len],
            supported: vec![false; len],
            proposals: Vec::new(),
            down: 0,
            phase: 0,
            asleep: true,
        }
    }

    /// Set the start and stop slopes for this chamber. Defaults to sand.
    pub fn set_material(&mut self, bulk: Bulk) {
        self.gradients = bulk.gradients();
        self.asleep = false;
    }

    /// Quanta in an open voxel. Sealed space returns `None`.
    #[must_use]
    pub fn sample(&self, p: Pos) -> Option<u32> {
        self.ids.get(&p).map(|&i| self.fill[i])
    }

    /// All occupied voxels, including material still in flight.
    pub fn occupied(&self) -> impl DoubleEndedIterator<Item = (Pos, u32)> + '_ {
        self.ids
            .iter()
            .filter_map(|(&p, &i)| (self.fill[i] != 0).then_some((p, self.fill[i])))
    }

    /// True if the domain can skip its next sweep. Any successful edit
    /// or gravity change wakes it again.
    #[must_use]
    pub fn is_sleeping(&self) -> bool {
        self.asleep
    }

    /// Sum all solid quanta, independent of the direction of gravity.
    #[must_use]
    pub fn inventory(&self) -> u64 {
        self.fill.iter().copied().map(u64::from).sum()
    }

    /// Add as much as fits. Returns the accepted amount.
    pub fn pour(&mut self, p: Pos, amount: u32) -> u32 {
        let Some(&i) = self.ids.get(&p) else { return 0 };
        let moved = amount.min(FULL - self.fill[i]);
        self.fill[i] += moved;
        self.asleep &= moved == 0;
        moved
    }

    /// Scoop up to the requested amount and return the actual withdrawal.
    pub fn take(&mut self, p: Pos, amount: u32) -> u32 {
        let Some(&i) = self.ids.get(&p) else { return 0 };
        let moved = amount.min(self.fill[i]);
        self.fill[i] -= moved;
        self.asleep &= moved == 0;
        moved
    }

    /// Open or close the face from `p` to `p + [0, 0, 1]` in both directions.
    /// Returns false if either cell is outside the domain.
    pub fn gate(&mut self, p: Pos, open: bool) -> bool {
        let Some(&a) = self.ids.get(&p) else {
            return false;
        };
        let b = neighbour(&self.ids, p, 2, 1);
        if b == 0 {
            return false;
        }
        if open {
            self.walls.shutters.remove(&p);
        } else {
            self.walls.shutters.insert(p);
        }
        self.sites[a].vertical[0] = if open { b } else { 0 };
        self.sites[b].vertical[1] = if open { a } else { 0 };
        self.asleep = false;
        true
    }

    /// Reverse gravity in the local frame, preserving every fill and shutter.
    pub fn flip(&mut self) {
        self.down ^= 1;
        self.asleep = false;
    }

    /// Advance the chamber one step. A resting chamber skips both sweeps.
    pub fn tick(&mut self) -> Movement {
        let mut stats = Movement::default();
        if self.asleep {
            return stats;
        }
        // Visit the receiving layer first. A full plug can descend together,
        // but anything arriving there must wait until the next tick.
        for k in 1..self.fill.len() {
            let i = if self.down == 0 {
                self.fill.len() - k
            } else {
                k
            };
            let j = self.sites[i].vertical[self.down];
            if self.fill[i] != 0 {
                stats.active += 1;
                if j != 0 {
                    let amount = self.fill[i].min(FULL - self.fill[j]);
                    self.fill[i] -= amount;
                    self.fill[j] += amount;
                    stats.fallen += u64::from(amount);
                }
            }
            self.supported[i] = j == 0 || (self.supported[j] && self.fill[j] == FULL);
        }
        stats.slid = self.spill();
        self.asleep = stats.fallen == 0 && stats.slid == 0;
        self.phase = self.phase.wrapping_add(1);
        stats
    }
}
