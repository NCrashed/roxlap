//! At the end of the gravity pass, snapshot vertical escape routes before
//! spreading sideways. A ledge can pour into air, but the jet cannot spread
//! again mid-flight. Gas and heat can still cross that face.
use super::{BTreeMap, FULL, FluidPage, FluidWorld, Pos, STRIDE};

impl FluidWorld {
    /// Keep falling water in jets until it meets a filled cell or a solid
    /// face. Off by default. This extra pass leaves gas and heat mobile.
    /// The choice is saved with the world.
    pub fn set_free_fall(&mut self, enabled: bool) {
        if self.free_fall != enabled {
            self.free_fall = enabled;
            self.awake.extend(self.pages.keys().copied());
            for page in self.pages.values_mut() {
                page.quiet = 0;
            }
        }
    }
}

type Mask = [u64; 64];

#[derive(Default)]
pub(super) struct Falls(BTreeMap<Pos, Mask>);

impl Falls {
    pub fn survey(&mut self, w: &FluidWorld, work: &mut impl FnMut()) {
        for &key in &w.awake {
            work();
            self.0.insert(key, mask(w, &w.pages[&key]));
        }
    }

    pub fn page(&self, key: Pos) -> Option<&Mask> {
        self.0.get(&key)
    }

    pub fn free(&self, w: &FluidWorld, page: &FluidPage, i: usize) -> bool {
        if !w.free_fall {
            return false;
        }
        if let Some(bits) = self.page(page.key) {
            return falling(bits, i);
        }
        // A sleeping neighbour may still donate across an active seam.
        let lower = lower_page(w, page.key);
        free_below(page, lower, i)
    }
}

pub(super) fn falling(mask: &Mask, i: usize) -> bool {
    mask[i / 64] & (1 << (i % 64)) != 0
}

fn lower_page(w: &FluidWorld, mut key: Pos) -> Option<&FluidPage> {
    key[2] += 1;
    w.pages.get(&key)
}

fn free_below(page: &FluidPage, lower: Option<&FluidPage>, i: usize) -> bool {
    let next = i + STRIDE[2];
    let (other, j) = if next < super::LEN {
        (page, next)
    } else if let Some(b) = lower {
        (b, next - super::LEN)
    } else {
        return false;
    };
    page.permits(i, 2) && other.contains(j) && other.get(j).water < FULL
}

fn mask(w: &FluidWorld, page: &FluidPage) -> Mask {
    let lower = lower_page(w, page.key);
    let mut result = [0; 64];
    for (row, &open) in page.open.iter().enumerate() {
        let mut candidates = open;
        while candidates != 0 {
            let bit = candidates.trailing_zeros() as usize;
            candidates &= candidates - 1;
            if free_below(page, lower, row * 64 + bit) {
                result[row] |= 1 << bit;
            }
        }
    }
    result
}
