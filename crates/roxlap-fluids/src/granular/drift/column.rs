//! A packed height has exactly one canonical expansion. Edits which
//! cannot be expressed as a height first materialise that expansion.
use super::{FULL, LEVELS};

#[derive(Clone, Default)]
pub(super) struct Column {
    pub walls: u32,
    pub grains: u32,
    pub full: u32,
    pub mass: u32,
    pub layers: Option<Box<[u16; LEVELS]>>,
    pub pinned: bool,
}

fn bit(mask: &mut u32, h: u32, yes: bool) {
    if yes {
        *mask |= 1 << h;
    } else {
        *mask &= !(1 << h);
    }
}

impl Column {
    pub fn at(&self, h: u32) -> u32 {
        match &self.layers {
            Some(values) => u32::from(values[h as usize]),
            None => self.mass.saturating_sub(h * FULL).min(FULL),
        }
    }

    pub fn expand(&mut self) {
        if self.layers.is_none() {
            self.layers = Some(Box::new(std::array::from_fn(|h| self.at(h as u32) as u16)));
        }
    }

    pub fn compact(&mut self) {
        if self.pinned || self.walls != 0 {
            return;
        }
        // No holes or partially supported layers. This also handles a full
        // 32-layer column without shifting a 32-bit mask by its width.
        if (self.grains >> 1) & !self.full == 0 {
            self.layers = None;
        }
    }

    pub fn wall(&mut self, h: u32, solid: bool) -> bool {
        if self.at(h) != 0 {
            return false;
        }
        bit(&mut self.walls, h, solid);
        if solid {
            self.expand();
        } else {
            self.compact();
        }
        true
    }

    pub fn set(&mut self, h: u32, q: u32) {
        let old = self.at(h);
        if old == q {
            return;
        }
        let mass = self.mass - old + q;
        if mass.saturating_sub(h * FULL).min(FULL) != q {
            self.expand();
        }
        // Removing a complete buried layer can leave the same local value
        // as a compact column only if no grains remain above it.
        if let Some(a) = &mut self.layers {
            a[h as usize] = q as u16;
        }
        self.mass = mass;
        bit(&mut self.grains, h, q != 0);
        bit(&mut self.full, h, q == FULL);
    }

    pub fn fall(&mut self, mut report: impl FnMut(u32, u32)) -> u64 {
        let mut moved = 0;
        let mut gaps = (self.grains >> 1) & !(self.full | self.walls);
        // A plug follows the first opening, bottom first, at most one
        // layer per grain. Earlier arrivals cannot take another step.
        while gaps != 0 {
            let h = gaps.trailing_zeros();
            gaps &= gaps - 1;
            let q = self.at(h + 1).min(FULL - self.at(h));
            self.set(h + 1, self.at(h + 1) - q);
            self.set(h, self.at(h) + q);
            gaps |= (1 << (h + 1)) & (self.grains >> 1);
            report(h, q);
            moved += u64::from(q);
        }
        self.compact();
        moved
    }
}
