//! Surface relaxation. Start near 34°, slip towards 29°. Diagonal
//! neighbours are √2 times farther away than cardinal neighbours.
use super::{Bed, FULL};

pub(super) fn slide(drop: u32, diagonal: bool, [start, stop]: [u32; 2]) -> u32 {
    let distance = if diagonal { 57_926 } else { FULL };
    if drop <= distance * start / 100 {
        return 0;
    }
    (drop - distance * stop / 100) / 2
}

impl Bed {
    fn drop_to(&self, i: usize, j: usize) -> u32 {
        let above = self.sites[i].vertical[1 - self.down];
        let under = self.sites[j].vertical[self.down];
        let void = if under == 0 {
            0
        } else {
            FULL - self.fill[under]
        };
        (self.fill[i] + self.fill[above] + void).saturating_sub(self.fill[j])
    }

    fn allowance(&self, i: usize, j: usize) -> u32 {
        if j == 0 || self.fill[j] == FULL {
            return 0;
        }
        let up = 1 - self.down;
        if self.fill[self.sites[i].vertical[up]] == 0 || self.sites[j].vertical[up] == 0 {
            // Free surface or a side outlet under a lintel.
            return self.fill[i];
        }
        // A cliff can shear below its crest. Without this escape route
        // a continuous jet props itself up all the way to the aperture.
        let under = self.sites[j].vertical[self.down];
        if under != 0 && self.fill[under] == 0 {
            FULL / 2
        } else {
            0
        }
    }

    fn proposal(&self, i: usize) -> Option<(usize, usize, u32)> {
        // Rotate equal-slope choices so a point source has no preferred axis.
        // max_by_key takes the last equal entry, hence the reversed iteration.
        let first = self.phase.wrapping_add(i) % 8;
        (0..8)
            .rev()
            .filter_map(|k| {
                let d = (k + first) % 8;
                let j = self.sites[i].sides[d];
                let limit = self.allowance(i, j);
                if limit == 0 {
                    return None;
                }
                let amount = slide(self.drop_to(i, j), d % 2 != 0, self.gradients);
                (amount != 0).then_some((j, amount.min(limit)))
            })
            .max_by_key(|&(_, amount)| amount)
            .map(|(j, amount)| (i, j, amount.min(self.fill[i])))
    }

    pub(super) fn spill(&mut self) -> u64 {
        self.proposals.clear();
        for i in 1..self.fill.len() {
            if self.supported[i]
                && self.fill[i] != 0
                && let Some(p) = self.proposal(i)
            {
                self.proposals.push(p);
            }
        }
        let mut moved = 0;
        for &(i, j, wanted) in &self.proposals {
            let accepted = wanted.min(FULL - self.fill[j]);
            self.fill[i] -= accepted;
            self.fill[j] += accepted;
            moved += u64::from(accepted);
        }
        moved
    }
}
