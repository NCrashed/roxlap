//! A temple stays resident for the lifetime of its structural model.
//! Each cut invalidates only the touched chunks. Queued solves keep an
//! immutable copy of the old intervals until the worker releases them.
use super::{Grid, IVec3, Masonry, MasonryMaterial, foundation, frame::parts};
use roxlap_core::GridView;
use roxlap_scene::{voxel_global, voxel_split};
use std::sync::Arc;

struct Section {
    stone: MasonryMaterial,
    runs: Vec<(IVec3, i32)>,
}

impl Section {
    fn sample(
        view: &GridView<'_>,
        base: IVec3,
        lo: IVec3,
        hi: IVec3,
        stone: MasonryMaterial,
    ) -> Self {
        let size = (hi - lo + IVec3::ONE).as_uvec3();
        let mut runs = Vec::with_capacity((size.x * size.y) as usize);
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let local = (IVec3::new(x, y, 0) - base).as_uvec3();
                // The rear sanctuary has its own footing.
                let start = if x <= -48 && y.abs() <= 21 {
                    lo.z.max(17)
                } else {
                    lo.z
                };
                view.for_each_run(local.x, local.y, |top, bot| {
                    let z = top.max(start);
                    let end = bot.min(hi.z + 1);
                    if z < end {
                        runs.push((IVec3::new(x, y, z), end));
                    }
                });
            }
        }
        Self { stone, runs }
    }
}

#[derive(Clone)]
struct Chunk {
    key: IVec3,
    version: Option<u64>,
    sections: Arc<Vec<Section>>,
}

impl Chunk {
    fn refresh(&mut self, g: &Grid) -> bool {
        let chunk = g.chunk(self.key);
        let version = chunk.map(|_| g.chunk_version(self.key));
        if self.version == version {
            return false;
        }
        self.version = version;
        let mut sections = Vec::new();
        if let Some(chunk) = chunk {
            let base = voxel_global(self.key, glam::UVec3::ZERO);
            let end = voxel_global(self.key + IVec3::ONE, glam::UVec3::ZERO) - IVec3::ONE;
            let view = GridView::from_single_vxl(chunk);
            parts(|lo, hi, _, stone| {
                let lo = lo.max(base);
                let hi = hi.min(end);
                if lo.cmple(hi).all() {
                    sections.push(Section::sample(&view, base, lo, hi, stone));
                }
            });
        }
        self.sections = Arc::new(sections);
        true
    }
}

#[derive(Clone)]
pub(in super::super) struct Snapshot(Vec<Chunk>);

impl Snapshot {
    pub(super) fn capture(g: &Grid) -> Self {
        let mut keys = std::collections::BTreeSet::new();
        parts(|lo, hi, _, _| {
            let a = voxel_split(lo).0;
            let b = voxel_split(hi).0;
            debug_assert_eq!((a.z, b.z), (0, 0));
            for cy in a.y..=b.y {
                for cx in a.x..=b.x {
                    keys.insert([cx, cy, 0]);
                }
            }
        });
        let mut result = Self(
            keys.into_iter()
                .map(|key| Chunk {
                    key: IVec3::from_array(key),
                    version: None,
                    sections: Arc::default(),
                })
                .collect(),
        );
        result.refresh(g);
        result
    }

    fn refresh(&mut self, g: &Grid) -> usize {
        self.0
            .iter_mut()
            .map(|chunk| usize::from(chunk.refresh(g)))
            .sum()
    }

    fn sections(&self) -> impl Iterator<Item = &Section> {
        self.0.iter().flat_map(|c| c.sections.iter())
    }

    pub(super) fn expand(&self) -> Vec<(IVec3, MasonryMaterial)> {
        let count = self
            .sections()
            .flat_map(|s| &s.runs)
            .map(|(p, end)| (end - p.z) as usize)
            .sum();
        let mut cells = Vec::with_capacity(count);
        for section in self.sections() {
            for &(start, end) in &section.runs {
                cells.extend((start.z..end).map(|z| (start.with_z(z), section.stone)));
            }
        }
        cells
    }

    pub(in super::super) fn prepare(&mut self, g: &Grid) -> roxlap_physics::AsyncMasonry {
        self.refresh(g);
        let copy = self.clone();
        Masonry::prepare_with(move || Masonry::solve(copy.expand(), foundation))
    }

    #[cfg(test)]
    fn bytes(&self) -> usize {
        self.0.capacity() * size_of::<Chunk>()
            + self
                .0
                .iter()
                .map(|c| c.sections.capacity() * size_of::<Section>())
                .sum::<usize>()
            + self
                .sections()
                .map(|s| s.runs.capacity() * size_of::<(IVec3, i32)>())
                .sum::<usize>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_cut_only_recaptures_the_edited_chunk() {
        let mut scene = super::super::courtyard::build();
        let id = scene.grids().next().unwrap().0;
        let g = scene.grid_mut(id).unwrap();
        let mut snap = Snapshot::capture(g);
        assert_eq!(snap.refresh(g), 0);
        let old = snap.clone();
        let before = old.expand().len();
        let pos = IVec3::new(-82, 73, 145);
        assert!(g.voxel_solid(pos));
        g.set_rect(pos, pos, None);
        assert_eq!(snap.refresh(g), 1);
        assert_eq!(snap.expand().len(), before - 1);
        assert_eq!(old.expand().len(), before);
        assert_eq!(snap.refresh(g), 0);
    }

    #[test]
    fn captured_runs_match_edited_masonry_without_copying_slab_pools() {
        let mut scene = super::super::courtyard::build();
        let id = scene.grids().next().unwrap().0;
        let g = scene.grid_mut(id).unwrap();
        for x in [-129, -128, -1, 0] {
            g.set_rect([x, -72, 49].into(), [x, -70, 50].into(), None);
        }
        let expected = reference(g);
        let snap = Snapshot::capture(g);
        g.set_rect([-165, -87, 48].into(), [24, -60, 51].into(), None);
        assert!(snap.bytes() < 2 * 1024 * 1024, "{} bytes", snap.bytes());
        let mut actual = snap.expand();
        actual.sort_unstable_by_key(|(p, _)| p.to_array());
        assert_eq!(actual.len(), expected.len());
        for ((p, a), (q, b)) in actual.into_iter().zip(expected) {
            assert_eq!(p, q);
            assert_eq!(a.mass_kg, b.mass_kg);
            assert_eq!(a.compression_n, b.compression_n);
            assert_eq!(a.tension_n, b.tension_n);
        }
    }

    fn reference(g: &Grid) -> Vec<(IVec3, MasonryMaterial)> {
        let mut cells = Vec::new();
        parts(|lo, hi, _, stone| {
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        let p = IVec3::new(x, y, z);
                        if !(z <= 16 && x <= -48 && y.abs() <= 21) && g.voxel_solid(p) {
                            cells.push((p, stone));
                        }
                    }
                }
            }
        });
        cells.sort_unstable_by_key(|(p, _)| p.to_array());
        cells
    }
}
