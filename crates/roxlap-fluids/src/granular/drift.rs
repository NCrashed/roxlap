//! Dry drifts in a finite patch. Bit zero denotes the first layer above
//! the floor (z = -1). All columns use the same horizontal pitch.
mod column;
#[cfg(test)]
mod tests;
mod transport;
mod wind;
pub use transport::{Transfer, Transport};
pub use wind::Gust;

use super::{FULL, Movement, Pos};
use column::Column;
const LEVELS: usize = 32;
type Point = [i32; 2];

/// A height field with exact local 3D storage for caves, roofs and falls.
/// Horizontal coordinates are signed. The ground at z=0 and the outside
/// of the rectangle are sealed. Each voxel holds [FULL] quanta of sand.
#[derive(Clone)]
pub struct Drift {
    lo: Point,
    width: usize,
    cols: Vec<Column>,
    phase: u8,
    quiet: u8,
}

fn bits(mut mask: u32) -> impl Iterator<Item = u32> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let h = mask.trailing_zeros();
        mask &= mask - 1;
        Some(h)
    })
}

impl Drift {
    /// Empty patch starting at the inclusive low corner.
    /// # Panics
    /// If either extent is zero or its coordinates overflow i32.
    #[must_use]
    pub fn new(lo: Point, extent: [u16; 2]) -> Self {
        for (start, n) in lo.into_iter().zip(extent) {
            assert!(n != 0 && start.checked_add(i32::from(n) - 1).is_some());
        }
        let [width, depth] = extent.map(usize::from);
        Self {
            lo,
            width,
            cols: vec![Column::default(); width * depth],
            phase: 0,
            quiet: 4,
        }
    }

    fn point(&self, i: usize) -> Point {
        [
            self.lo[0] + (i % self.width) as i32,
            self.lo[1] + (i / self.width) as i32,
        ]
    }
    fn index(&self, [x, y]: Point) -> Option<usize> {
        let [u, v] = [
            x.checked_sub(self.lo[0])? as usize,
            y.checked_sub(self.lo[1])? as usize,
        ];
        (u < self.width && v < self.cols.len() / self.width).then(|| v * self.width + u)
    }
    fn slot(&self, [x, y, z]: Pos) -> Option<(usize, u32)> {
        let h = (!z) as u32;
        (h < LEVELS as u32).then_some((self.index([x, y])?, h))
    }
    /// Read the contents of an open voxel. Solid or out of bounds returns None.
    #[must_use]
    pub fn sample(&self, p: Pos) -> Option<u32> {
        let (i, h) = self.slot(p)?;
        let c = &self.cols[i];
        (c.walls & (1 << h) == 0).then(|| c.at(h))
    }

    /// Edit a wall or support. An occupied cell rejects closure.
    pub fn wall(&mut self, p: Pos, solid: bool) -> bool {
        let Some((i, h)) = self.slot(p) else {
            return false;
        };
        let ok = self.cols[i].wall(h, solid);
        if ok {
            self.quiet = 0;
        }
        ok
    }

    /// Pour into one cell. Returns only the amount accepted.
    pub fn pour(&mut self, p: Pos, q: u32) -> u32 {
        self.edit(p, |old| q.min(FULL - old) + old)
    }
    /// Withdraw up to q from a cell. Returns the amount removed.
    pub fn take(&mut self, p: Pos, q: u32) -> u32 {
        self.edit(p, |old| old.saturating_sub(q))
    }
    fn edit(&mut self, p: Pos, change: impl FnOnce(u32) -> u32) -> u32 {
        let Some(old) = self.sample(p) else {
            return 0;
        };
        let (i, h) = self.slot(p).unwrap();
        let new = change(old);
        self.cols[i].set(h, new);
        if old != new {
            self.quiet = 0;
        }
        old.abs_diff(new)
    }

    /// Move the detail window between ticks. Irregular columns stay
    /// resident until they can be represented exactly by a packed height.
    pub fn refine(&mut self, mut keep: impl FnMut(Point) -> bool) {
        for i in 0..self.cols.len() {
            let pinned = keep(self.point(i));
            let c = &mut self.cols[i];
            c.pinned = pinned;
            if pinned {
                c.expand();
            } else {
                c.compact();
            }
        }
    }
    /// Number of resident 3D columns, including pinned and falling material.
    #[must_use]
    pub fn detail_count(&self) -> usize {
        self.cols.iter().filter(|c| c.layers.is_some()).count()
    }
    /// Live column storage in bytes, excluding allocator bookkeeping.
    #[must_use]
    pub fn storage_bytes(&self) -> usize {
        self.cols.capacity() * size_of::<Column>()
            + self.detail_count() * size_of::<[u16; LEVELS]>()
    }
    /// Total stored quanta including falling layers.
    #[must_use]
    pub fn inventory(&self) -> u64 {
        self.cols.iter().map(|c| u64::from(c.mass)).sum()
    }
    /// All occupied cells in stable order, from the ground up in each column.
    pub fn occupied(&self) -> impl Iterator<Item = (Pos, u32)> + '_ {
        self.cols.iter().enumerate().flat_map(|(i, c)| {
            let [x, y] = self.point(i);
            bits(c.grains).map(move |h| ([x, y, !(h as i32)], c.at(h)))
        })
    }
}

/// Only committed physical state. The host restores the same solid mask
/// before loading. The detail window is a cache, independent of the result.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct DriftFrame {
    phase: u8,
    quiet: u8,
    cells: Vec<(Pos, u32)>,
}
impl Drift {
    /// Capture between ticks, including grains in free fall.
    #[must_use]
    pub fn snapshot(&self) -> DriftFrame {
        DriftFrame {
            phase: self.phase,
            quiet: self.quiet,
            cells: self.occupied().collect(),
        }
    }
    /// Install a checkpoint into an empty patch with matching geometry.
    /// Rejects invalid or duplicate cells without changing the patch.
    pub fn restore(&mut self, frame: DriftFrame) -> bool {
        if self.inventory() != 0 || frame.phase >= 4 || frame.quiet > 4 {
            return false;
        }
        let mut next = self.clone();
        for (p, q) in frame.cells {
            if q == 0 || next.sample(p) != Some(0) || next.pour(p, q) != q {
                return false;
            }
        }
        next.phase = frame.phase;
        next.quiet = frame.quiet;
        *self = next;
        true
    }
}
