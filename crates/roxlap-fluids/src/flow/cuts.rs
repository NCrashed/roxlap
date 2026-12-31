//! Sparse 4³ refinement along excavated boundaries. The main grid keeps
//! mixed cells sealed. Only their connected empty voxels store water.
use super::{BTreeMap, FULL, FluidWorld, Pos, Species, WaterJet, offset, thermal};
use std::io;

mod flow;

const CAPACITY: u32 = FULL / 64;
const NONE: usize = usize::MAX;

/// Liquid and sensible heat in a single terrain voxel. Coordinates are
/// global terrain voxels (four per fluid cell on each axis).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CutWater {
    /// Terrain voxel address.
    pub voxel: Pos,
    /// Quanta of liquid, at most [FULL] / 64.
    pub water: u32,
    /// Energy above ambient in the same units as [FluidWorld::total_energy].
    pub heat: u32,
}

impl CutWater {
    fn valid(self) -> bool {
        (1..=CAPACITY).contains(&self.water) && self.heat <= self.water * thermal::MAX_RISE
    }
}

#[derive(Clone, Copy)]
struct Port {
    cell: Pos,
    axis: usize,
    sign: i32,
}

#[derive(Default)]
struct Voxel {
    links: Vec<usize>,
    ports: Vec<Port>,
    water: u32,
    heat: u32,
}

/// Optional fine water grid for partially carved terrain. Build on a
/// terrain edit, then call [Self::step] before each coarse tick. The host
/// owns this grid alongside any airborne [WaterJet]s.
#[derive(Default)]
pub struct CutCells {
    index: BTreeMap<Pos, usize>,
    positions: Vec<Pos>,
    nodes: Vec<Voxel>,
    boundary: Vec<usize>,
    scratch: flow::Search,
}

fn coarse(p: Pos) -> Pos {
    p.map(|x| x.div_euclid(4))
}

fn local(i: u32) -> Pos {
    [i & 3, (i >> 2) & 3, i >> 4].map(|x| x as i32)
}

impl CutCells {
    /// Bits set for open voxels, X fastest. The predicate receives local
    /// coordinates in 0..4, including for cells at negative coordinates.
    pub fn mask(mut empty: impl FnMut(Pos) -> bool) -> u64 {
        (0..64).fold(0, |bits, i| bits | (u64::from(empty(local(i))) << i))
    }

    /// Build from (fluid cell, open mask) pairs. Supply all mixed cells in
    /// the resident region. Empty and completely open masks are ignored.
    /// Keep mixed cells closed in the coarse world. Cells outside the
    /// signed terrain voxel range are treated as solid.
    pub fn new(cells: impl IntoIterator<Item = (Pos, u64)>) -> Self {
        let mut cuts = Self::default();
        for (p, bits) in cells {
            if bits != u64::MAX && p.iter().all(|n| n.checked_mul(4).is_some()) {
                cuts.insert(p, bits);
            }
        }
        cuts.positions = cuts.index.keys().copied().collect();
        for (i, key) in cuts.index.values_mut().enumerate() {
            *key = i;
        }
        for (i, &p) in cuts.positions.iter().enumerate() {
            let node = cuts.voxel(p);
            if !node.ports.is_empty() {
                cuts.boundary.push(i);
            }
            cuts.nodes.push(node);
        }
        cuts
    }

    fn insert(&mut self, p: Pos, mut bits: u64) {
        while bits != 0 {
            let d = local(bits.trailing_zeros());
            self.index
                .insert(std::array::from_fn(|a| p[a] * 4 + d[a]), 0);
            bits &= bits - 1;
        }
    }

    fn voxel(&self, p: Pos) -> Voxel {
        let mut v = Voxel::default();
        for axis in [2, 0, 1] {
            for sign in [1, -1] {
                let Some(q) = offset(p, axis, sign) else {
                    continue;
                };
                if let Some(&j) = self.index.get(&q) {
                    v.links.push(j);
                } else if coarse(q) != coarse(p) {
                    v.ports.push(Port {
                        cell: coarse(q),
                        axis,
                        sign,
                    });
                }
            }
        }
        v
    }

    /// Save these records with the terrain, or migrate them into the
    /// replacement cut grid after more excavation.
    pub fn wet(&self) -> impl Iterator<Item = CutWater> + '_ {
        self.nodes
            .iter()
            .zip(&self.positions)
            .filter(|(v, _)| v.water != 0)
            .map(|(v, &voxel)| CutWater {
                voxel,
                water: v.water,
                heat: v.heat,
            })
    }

    /// Liquid held outside the ordinary pages.
    #[must_use]
    pub fn water(&self) -> u64 {
        self.wet().map(|v| u64::from(v.water)).sum()
    }

    /// Sensible heat held outside the ordinary pages.
    #[must_use]
    pub fn energy(&self) -> u64 {
        self.wet().map(|v| u64::from(v.heat)).sum()
    }

    /// Restore saved water after building the new geometry. Water in cells
    /// which have become completely open moves into the coarse grid.
    ///
    /// # Errors
    /// Rejects invalid contents or insufficient space before any transfer.
    pub fn restore(&mut self, w: &mut FluidWorld, wet: &[CutWater]) -> io::Result<()> {
        self.check(w, wet)?;
        for &v in wet {
            if let Some(&i) = self.index.get(&v.voxel) {
                self.nodes[i].water = v.water;
                self.nodes[i].heat = v.heat;
            } else {
                let p = coarse(v.voxel);
                w.add(p, Species::Water, v.water);
                w.set_heat(p, w.sensible(p) + v.heat);
            }
        }
        Ok(())
    }

    fn check(&self, w: &FluidWorld, wet: &[CutWater]) -> io::Result<()> {
        let mut coarse_water = BTreeMap::<Pos, u32>::new();
        let mut seen = super::BTreeSet::new();
        for &v in wet {
            if !v.valid() || !seen.insert(v.voxel) {
                return Err(io::Error::other("invalid cut water record"));
            }
            if let Some(&i) = self.index.get(&v.voxel) {
                if self.nodes[i].water != 0 {
                    return Err(io::Error::other("occupied cut voxel"));
                }
            } else {
                let p = coarse(v.voxel);
                let sum = coarse_water.entry(p).or_default();
                *sum += v.water;
                if w.sample(p).is_none_or(|f| f.free() < *sum) {
                    return Err(io::Error::other("water buried by terrain"));
                }
            }
        }
        Ok(())
    }
}
