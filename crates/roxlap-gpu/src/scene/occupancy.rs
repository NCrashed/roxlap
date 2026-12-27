//! Which slots hold a chunk with voxels, with a pyramid above it, so the
//! shader can skip whole blocks of empty slots.

use super::layout::{modular_slot_idx, slot_at};

/// Levels above the slots that [`super::GridStaticMeta`] has room for.
const MAX_LEVELS: u32 = 4;

/// One bit per cell, starting with the slots themselves. Each level halves
/// the one below, and its bits are set if any of the up to 2×2×2 cells
/// below them is.
pub(super) struct ChunkOccupancy {
    pool: [u32; 3],
    levels: Vec<Vec<u32>>,
}

/// A word that [`ChunkOccupancy::set`] changed.
pub(super) struct ChangedWord {
    /// Position after the first word of the slot level.
    pub(super) at: usize,
    pub(super) word: u32,
}

impl ChunkOccupancy {
    pub(super) fn empty(pool: [u32; 3]) -> Self {
        Self {
            pool,
            levels: level_words(pool).map(|words| vec![0; words]).collect(),
        }
    }

    /// How many [`Self::words`] a pool has, without allocating it. Saturates.
    pub(super) fn words_for(pool: [u32; 3]) -> usize {
        level_words(pool).fold(0, usize::saturating_add)
    }

    /// All words in buffer order.
    pub(super) fn words(&self) -> impl Iterator<Item = u32> + '_ {
        self.levels.iter().flatten().copied()
    }

    /// The levels above the slots.
    pub(super) fn pyramid(&self) -> &[Vec<u32>] {
        &self.levels[1..]
    }

    /// Start of each pyramid level after the first word of the slots.
    pub(super) fn pyramid_starts(&self) -> impl Iterator<Item = usize> + '_ {
        self.levels
            .iter()
            .scan(0, |end, level| {
                *end += level.len();
                Some(*end)
            })
            .take(self.levels.len() - 1)
    }

    /// Mark a slot and update the cells above it. Stops at the first cell
    /// that doesn't change, as those above it can't change either.
    pub(super) fn set(&mut self, slot: usize, solid: bool, mut changed: impl FnMut(ChangedWord)) {
        let [x, y, z] = slot_at(slot, self.pool);
        let mut start = 0;
        for level in 0..self.levels.len() {
            let cell = [x >> level, y >> level, z >> level];
            let solid = solid || (level > 0 && self.any_below(level, cell));
            let i = modular_slot_idx(cell.map(|n| n as i32), dims(self.pool, level as u32));
            let word = &mut self.levels[level][i / 32];
            let bit = 1 << (i % 32);
            if (*word & bit != 0) == solid {
                return;
            }
            *word ^= bit;
            changed(ChangedWord {
                at: start + i / 32,
                word: *word,
            });
            start += self.levels[level].len();
        }
    }

    fn any_below(&self, level: usize, cell: [u32; 3]) -> bool {
        let below = dims(self.pool, level as u32 - 1);
        (0..8).any(|i| {
            let [x, y, z] = [
                cell[0] * 2 + (i & 1),
                cell[1] * 2 + (i >> 1 & 1),
                cell[2] * 2 + (i >> 2),
            ];
            x < below[0] && y < below[1] && z < below[2] && {
                let i = (x + below[0] * (y + below[1] * z)) as usize;
                self.levels[level - 1][i / 32] >> (i % 32) & 1 == 1
            }
        })
    }
}

/// Words of each level, from the slots up.
fn level_words(pool: [u32; 3]) -> impl Iterator<Item = usize> {
    let [x, y, z] = pool;
    let above = x.max(y).max(z).max(1).ilog2().min(MAX_LEVELS);
    (0..=above).map(move |level| slot_count(dims(pool, level)).div_ceil(32))
}

/// Cells in a box, saturating.
pub(super) fn slot_count(dims: [u32; 3]) -> usize {
    dims.into_iter()
        .fold(1, |n: usize, dim| n.saturating_mul(dim as usize))
}

/// Cells per axis of a level.
fn dims(pool: [u32; 3], level: u32) -> [u32; 3] {
    pool.map(|n| (n >> level).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Set and clear slots in a random order. Each step must leave the
    /// levels as a fresh OR over the slots gives them, and report exactly
    /// the words that differ.
    #[test]
    fn every_level_follows_the_slots() {
        for pool in [[8, 8, 4], [1, 1, 1], [32, 2, 1], [2, 64, 4]] {
            let mut grid = ChunkOccupancy::empty(pool);
            assert_eq!(ChunkOccupancy::words_for(pool), grid.words().count());
            let slots = (pool[0] * pool[1] * pool[2]) as usize;
            let mut solid = vec![false; slots];
            let mut mirror = vec![0; ChunkOccupancy::words_for(pool)];
            let mut random = 12345u32;
            for step in 0..300 {
                random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let slot = (random >> 8) as usize % slots;
                // Fill up first, then empty it again.
                solid[slot] = step < 150;
                grid.set(slot, solid[slot], |c| mirror[c.at] = c.word);

                assert!(grid.words().eq(mirror.iter().copied()));
                for level in 0..grid.levels.len() as u32 {
                    let size = dims(pool, level);
                    let mut expected = vec![0u32; grid.levels[level as usize].len()];
                    for slot in (0..slots).filter(|&s| solid[s]) {
                        let [x, y, z] = slot_at(slot, pool).map(|n| n >> level);
                        let i = (x + size[0] * (y + size[1] * z)) as usize;
                        expected[i / 32] |= 1 << (i % 32);
                    }
                    assert_eq!(
                        grid.levels[level as usize], expected,
                        "{pool:?} level {level}"
                    );
                }
            }
        }
        let grid = ChunkOccupancy::empty([8, 8, 4]);
        assert_eq!(grid.pyramid_starts().collect::<Vec<_>>(), [8, 9, 10]);
        assert_eq!(ChunkOccupancy::empty([64, 1, 1]).pyramid().len(), 4);
    }
}
