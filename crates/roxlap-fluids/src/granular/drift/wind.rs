//! Short saltation hops between exposed faces. A roof casts a wind
//! shadow and can catch grains, including above an occupied room.
use super::{Column, Drift, LEVELS, Point, Pos, Transfer, Transport, transport::supported};

/// One deterministic wind pulse. Coordinates and distances are in drift cells.
#[derive(Clone, Copy, Debug)]
pub struct Gust {
    /// Cardinal unit vector pointing downwind.
    pub direction: Point,
    /// Host pulse number, used for spatial variation of hop lengths.
    pub tick: u64,
    /// Maximum horizontal flight in cells. Zero disables wind.
    pub reach: u8,
    /// Extra clearance above the launch layer.
    pub lift: u8,
    /// Maximum quanta picked up per exposed column.
    pub budget: u32,
}

impl Gust {
    fn distance(self, i: usize) -> u8 {
        let span = self.reach / 2 + 1;
        let seed = (i as u64).wrapping_add(self.tick.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let hash = (seed ^ seed.rotate_right(19)).wrapping_mul(0xd6e8_feb8_6659_fd93);
        self.reach - (hash >> 32) as u8 % span
    }
}

impl Column {
    fn launch(&self) -> Option<u32> {
        if self.grains <= self.walls {
            return None;
        }
        let h = self.grains.ilog2();
        (supported(self) & (1 << h) != 0).then_some(h)
    }

    fn height(&self) -> u32 {
        u32::BITS - (self.walls | self.grains).leading_zeros()
    }

    fn landing(&self) -> u32 {
        // Top layer with capacity, never lower than a wall.
        u32::BITS - (self.walls | self.full).leading_zeros()
    }
}

impl Drift {
    fn lee(&self, mut i: usize, h: u32, [dx, dy]: Point) -> bool {
        for distance in 1..=12 {
            let Some(j) = self.adjacent(i, [-dx, -dy]) else {
                break;
            };
            if self.cols[j].height() > h + 1 + distance {
                return true;
            }
            i = j;
        }
        false
    }

    fn flight(&self, mut i: usize, h: u32, g: Gust) -> Option<(usize, u32)> {
        let ceiling = (h + u32::from(g.lift)).min(LEVELS as u32 - 1);
        let mut destination = None;
        for _ in 0..g.distance(i) {
            let Some(j) = self.adjacent(i, g.direction) else {
                break;
            };
            let to = self.cols[j].landing();
            if to > ceiling {
                break;
            }
            destination = Some((j, to));
            i = j;
        }
        destination
    }

    /// Transport dry sand without advancing the gravity clock. Visit
    /// downwind cells first so a deposit cannot be lifted twice. A local
    /// exposure predicate can protect a wet bed or a planted windbreak.
    /// Returns the transferred quanta. Run [Self::tick] separately to settle.
    /// # Panics
    /// If the wind is not a cardinal unit vector.
    pub fn gust(&mut self, g: Gust, exposed: impl FnMut(Pos) -> bool) -> u64 {
        self.gust_traced(g, exposed, |_| {})
    }

    /// Like [Self::gust], reporting actual hops after clipping against
    /// obstructions, available grains and receiver capacity.
    /// # Panics
    /// If the wind is not a cardinal unit vector.
    pub fn gust_traced(
        &mut self,
        g: Gust,
        mut exposed: impl FnMut(Pos) -> bool,
        mut report: impl FnMut(Transfer),
    ) -> u64 {
        assert!(matches!(g.direction, [1 | -1, 0] | [0, 1 | -1]));
        let reverse = g.direction[0] + g.direction[1] > 0;
        let mut moved = 0;
        for k in 0..self.cols.len() {
            let i = if reverse { self.cols.len() - 1 - k } else { k };
            let Some(h) = self.cols[i].launch() else {
                continue;
            };
            let [x, y] = self.point(i);
            if !exposed([x, y, !(h as i32)]) || self.lee(i, h, g.direction) {
                continue;
            }
            if let Some((j, to)) = self.flight(i, h, g) {
                moved += self.send((i, h), (j, to), g.budget, Transport::Wind, &mut report);
            }
        }
        if moved > 0 {
            self.quiet = 0;
        }
        moved
    }
}
