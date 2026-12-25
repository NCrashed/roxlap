//! Grid cell to input slot. Compact patches use contiguous layers, with the
//! bottom layer first. Widely separated coordinates keep a sparse index.
use glam::IVec3;
use std::collections::HashMap;

#[derive(Debug)]
pub(super) enum Index {
    Dense {
        lo: IVec3,
        hi: IVec3,
        nx: usize,
        ny: usize,
        slots: Vec<u32>,
    },
    Sparse(HashMap<IVec3, usize>),
}

impl Default for Index {
    fn default() -> Self {
        Self::Sparse(HashMap::new())
    }
}

impl Index {
    pub(super) fn new(points: impl ExactSizeIterator<Item = IVec3>) -> Self {
        let n = points.len();
        let fallback = || Self::Sparse(HashMap::with_capacity(n));
        if n == 0 {
            return fallback();
        }
        let (lo, hi) = points.fold((IVec3::MAX, IVec3::MIN), |(lo, hi), p| {
            (lo.min(p), hi.max(p))
        });
        let size = hi.as_i64vec3() - lo.as_i64vec3() + 1;
        let volume = size.x.saturating_mul(size.y).saturating_mul(size.z);
        // Keep the scratch table bounded even for pathological coordinates.
        if volume > 32 * 1024 * 1024
            || volume > (n as i64).saturating_mul(20)
            || n >= u32::MAX as usize
        {
            return fallback();
        }
        Self::Dense {
            lo,
            hi,
            nx: size.x as usize,
            ny: size.y as usize,
            slots: vec![u32::MAX; volume as usize],
        }
    }

    fn offset(&self, p: IVec3) -> Option<usize> {
        let Self::Dense { lo, hi, nx, ny, .. } = *self else {
            return None;
        };
        if !p.cmpge(lo).all() || !p.cmple(hi).all() {
            return None;
        }
        Some((((hi.z - p.z) as usize * nx) + (p.x - lo.x) as usize) * ny + (p.y - lo.y) as usize)
    }

    pub(super) fn insert(&mut self, p: IVec3, slot: usize) -> bool {
        if let Self::Sparse(map) = self {
            return map.insert(p, slot).is_none();
        }
        let i = self.offset(p).unwrap();
        let Self::Dense { slots, .. } = self else {
            unreachable!()
        };
        std::mem::replace(&mut slots[i], slot as u32) == u32::MAX
    }

    pub(super) fn get(&self, p: IVec3) -> Option<usize> {
        match self {
            Self::Sparse(map) => map.get(&p).copied(),
            Self::Dense { slots, .. } => {
                let i = slots[self.offset(p)?];
                (i != u32::MAX).then_some(i as usize)
            }
        }
    }

    pub(super) fn bottom_up(&self, n: usize) -> Vec<usize> {
        match self {
            Self::Dense { slots, .. } => {
                let mut order = Vec::with_capacity(n);
                order.extend(
                    slots
                        .iter()
                        .filter(|&&i| i != u32::MAX)
                        .map(|&i| i as usize),
                );
                order
            }
            Self::Sparse(map) => {
                let mut points: Vec<_> = map.iter().collect();
                points.sort_unstable_by_key(|(p, _)| (std::cmp::Reverse(p.z), p.x, p.y));
                points.into_iter().map(|(_, i)| *i).collect()
            }
        }
    }
}
