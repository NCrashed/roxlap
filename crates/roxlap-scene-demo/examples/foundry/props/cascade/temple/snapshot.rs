//! A temple stays resident for the lifetime of its structural model.
//! Each cut invalidates only the touched chunks. Queued solves keep an
//! immutable copy of the old intervals until the worker releases them.
use super::{super::CutMask, PAVING, batches, courtyard::SUN_RADIUS};
use super::{Grid, IVec3, Masonry, MasonryMaterial, foundation, frame::Zone};
use roxlap_core::GridView;
use roxlap_scene::{voxel_global, voxel_split};
use std::{
    collections::VecDeque,
    sync::{Arc, OnceLock},
};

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
                // The solar relief projects beyond the crown.
                let start = if x <= -48 && y.abs() <= SUN_RADIUS {
                    lo.z.max(17)
                } else {
                    lo.z
                };
                view.for_each_run(local.x, local.y, |top, bot| {
                    let z = top.max(start);
                    let end = bot.min(hi.z + 1);
                    if z < end {
                        // One fixed contact per intact column of paving under
                        // a foot. Ignore open court and holes below the surface.
                        let supported = end == PAVING[0].z && bot > PAVING[1].z;
                        runs.push((IVec3::new(x, y, z), end + i32::from(supported)));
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
    fn refresh(&mut self, g: &Grid, zone: Zone) -> bool {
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
            zone.parts(|lo, hi, _, stone| {
                let lo = lo.max(base);
                let hi = hi.min(end);
                if lo.cmple(hi).all() {
                    sections.push(Section::sample(&view, base, lo, hi, stone));
                }
            });
        }
        // The layout and materials of a zone are constant. Another structure
        // in this chunk can change without altering any of these intervals.
        if self
            .sections
            .iter()
            .map(|s| &s.runs)
            .eq(sections.iter().map(|s| &s.runs))
        {
            return false;
        }
        self.sections = Arc::new(sections);
        true
    }
}

#[derive(Clone)]
pub(in super::super) struct Snapshot {
    pub(super) zone: Zone,
    chunks: Vec<Chunk>,
    pieces: Arc<OnceLock<VecDeque<CutMask>>>,
}

impl Snapshot {
    pub(super) fn solve(&self) -> std::io::Result<Masonry> {
        if self.zone == Zone::Gate {
            // The vault profile in courtyard::vault splits below the keystone.
            let arch = roxlap_physics::Arch {
                crown: IVec3::new(36, 0, 94),
                span: 40.,
                rise: 20.,
            };
            Masonry::solve_with_arch(self.expand(), foundation, arch)
        } else {
            Masonry::solve(self.expand(), foundation)
        }
    }

    pub(super) fn capture(g: &Grid, zone: Zone) -> Self {
        let mut keys = std::collections::BTreeSet::new();
        zone.parts(|lo, hi, _, _| {
            let a = voxel_split(lo).0;
            let b = voxel_split(hi).0;
            debug_assert_eq!((a.z, b.z), (0, 0));
            for cy in a.y..=b.y {
                for cx in a.x..=b.x {
                    keys.insert([cx, cy, 0]);
                }
            }
        });
        let mut result = Self {
            zone,
            pieces: Arc::default(),
            chunks: keys
                .into_iter()
                .map(|key| Chunk {
                    key: IVec3::from_array(key),
                    version: None,
                    sections: Arc::default(),
                })
                .collect(),
        };
        result.refresh(g);
        result
    }

    fn refresh(&mut self, g: &Grid) -> usize {
        self.chunks
            .iter_mut()
            .map(|chunk| usize::from(chunk.refresh(g, self.zone)))
            .sum()
    }

    fn sections(&self) -> impl Iterator<Item = &Section> {
        self.chunks.iter().flat_map(|c| c.sections.iter())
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

    pub(in super::super) fn prepare(&mut self, g: &Grid) -> Option<roxlap_physics::AsyncMasonry> {
        if self.refresh(g) == 0 {
            return None;
        }
        // The worker can partition a whole wall before the simulation
        // publishes its bearings. A later edit owns a different result.
        self.pieces = Arc::default();
        let copy = self.clone();
        Some(Masonry::prepare_with(move || {
            let model = copy.solve()?;
            copy.pieces.get_or_init(|| copy.partition(model.loose()));
            Ok(model)
        }))
    }

    fn partition(&self, loose: &[IVec3]) -> VecDeque<CutMask> {
        if self.zone == Zone::Arcade {
            batches::spans(loose)
        } else {
            batches::stone(loose)
        }
    }

    pub(in super::super) fn release(&mut self, loose: &[IVec3]) -> VecDeque<CutMask> {
        let ready = Arc::unwrap_or_clone(std::mem::take(&mut self.pieces));
        ready.into_inner().unwrap_or_else(|| self.partition(loose))
    }

    // The solver has already excluded these loose cells from all load paths.
    // Bring the comparison baseline forward so the next unrelated chip in
    // this chunk cannot restart the release of the same wall.
    pub(in super::super) fn released(&mut self, g: &Grid) {
        self.refresh(g);
    }

    #[cfg(test)]
    fn bytes(&self) -> usize {
        self.chunks.capacity() * size_of::<Chunk>()
            + self
                .chunks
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
    fn loaded_vault_pushes_outward_and_off_axis_blows_twist_the_top_deck() {
        let (scene, _) = super::super::courtyard::build();
        let g = scene.grids().next().unwrap().1;
        let gate = Snapshot::capture(g, Zone::Gate).solve().unwrap();
        let feet: Vec<_> = gate.bearings().iter().filter(|b| b.peak.z == 95).collect();
        assert_eq!(feet.len(), 2);
        assert!(feet[0].shear_n.y.abs() > 1.);
        assert!((feet[0].shear_n + feet[1].shear_n).length() < 1e-6);
        assert!(gate.bearings().iter().all(|b| b.utilization <= 1.));
        let mut model = Snapshot::capture(g, Zone::Arcade).solve().unwrap();
        let mut hits = super::super::SideHits::new();
        for (x, sign) in [(-50, 1), (-31, -1)] {
            hits.insert(
                ([x, sign * 22, 48], [0, sign, 0]),
                roxlap_physics::DT * 1000.,
            );
        }
        model
            .set_forces(super::super::side_reactions(g, &hits))
            .unwrap();
        assert!(
            model
                .bearings()
                .iter()
                .any(|b| b.peak.z == 48 && b.torque_n_voxels.abs() > 18_999.)
        );
    }

    #[test]
    fn reversing_a_side_blow_reverses_the_crack_inside_the_upper_beam() {
        use super::super::{STONE, failure};
        use glam::DVec3;
        let (scene, _) = super::super::courtyard::build();
        let g = scene.grids().next().unwrap().1;
        let snap = Snapshot::capture(g, Zone::Arcade);
        let edge = IVec3::new(-140, 73, 51);
        // Keep only one contact to isolate the orientation of its fracture.
        let mut joint =
            Masonry::solve([(edge, STONE), (edge + IVec3::Z, STONE)], |p| p.z == 52).unwrap();
        for dir in [IVec3::X, IVec3::NEG_X] {
            joint
                .set_forces([(edge, dir.as_dvec3() * 500. + DVec3::Z)])
                .unwrap();
            let b = &joint.bearings()[0];
            assert!(b.utilization > 1.);
            let cells = failure(b, g, &snap);
            assert!(cells.iter().any(|(p, _)| *p == edge - IVec3::Z + dir));
            assert!(!cells.iter().any(|(p, _)| *p == edge - IVec3::Z - dir));
        }
    }

    #[test]
    fn a_gate_cut_leaves_the_other_models_in_the_same_chunk_current() {
        let (mut scene, _) = super::super::courtyard::build();
        let id = scene.grids().next().unwrap().0;
        let g = scene.grid_mut(id).unwrap();
        let mut snap = Snapshot::capture(g, Zone::Arcade);
        let mut arch = Snapshot::capture(g, Zone::Gate);
        let gate = IVec3::new(37, 43, 130);
        assert!(g.voxel_solid(gate));
        g.set_rect(gate, gate, None);
        assert_eq!(snap.refresh(g), 0);
        assert_eq!(arch.refresh(g), 1);
    }

    #[test]
    fn paving_contact_needs_a_full_column_only_under_a_solid_foot() {
        let (mut scene, _) = super::super::courtyard::build();
        let id = scene.grids().next().unwrap().0;
        let g = scene.grid_mut(id).unwrap();
        let mut snap = Snapshot::capture(g, Zone::Braziers);
        let at = IVec3::new(-101, 42, 160);
        let count = snap.expand().len();
        // Changes to the open court in the same chunk don't require a solve.
        g.set_voxel(at + IVec3::X * 8, None);
        assert_eq!(snap.refresh(g), 0);
        for z in [160, 164, 167] {
            g.set_voxel(at.with_z(z), None);
            assert_eq!(snap.refresh(g), 1);
            let cells = snap.expand();
            assert_eq!(cells.len(), count - 1);
            assert!(!cells.iter().any(|&(p, _)| p == at));
            g.set_voxel(at.with_z(z), Some(crate::architecture::paint(0)));
            assert_eq!(snap.refresh(g), 1);
        }
        g.set_voxel(at - IVec3::Z, None);
        assert_eq!(snap.refresh(g), 1);
        assert_eq!(snap.expand().len(), count - 2);
    }

    #[test]
    fn one_cut_only_recaptures_the_edited_chunk() {
        let (mut scene, _) = super::super::courtyard::build();
        let id = scene.grids().next().unwrap().0;
        let g = scene.grid_mut(id).unwrap();
        let mut snap = Snapshot::capture(g, Zone::Arcade);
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
        let (mut scene, _) = super::super::courtyard::build();
        let id = scene.grids().next().unwrap().0;
        let g = scene.grid_mut(id).unwrap();
        for x in [-129, -128, -1, 0] {
            g.set_rect([x, -72, 49].into(), [x, -70, 50].into(), None);
        }
        let expected = reference(g);
        let snaps = Zone::ALL.map(|zone| Snapshot::capture(g, zone));
        g.set_rect([-165, -87, 48].into(), [24, -60, 51].into(), None);
        let bytes: usize = snaps.iter().map(Snapshot::bytes).sum();
        assert!(bytes < 2 * 1024 * 1024, "{bytes} bytes");
        let mut actual: Vec<_> = snaps.iter().flat_map(Snapshot::expand).collect();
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
        super::super::frame::parts(|lo, hi, _, stone| {
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        let p = IVec3::new(x, y, z);
                        if !(z <= 16 && x <= -48 && y.abs() <= SUN_RADIUS) && g.voxel_solid(p) {
                            cells.push((p, stone));
                            if z == 159
                                && (PAVING[0].z..=PAVING[1].z).all(|d| g.voxel_solid(p.with_z(d)))
                            {
                                cells.push((p + IVec3::Z, stone));
                            }
                        }
                    }
                }
            }
        });
        cells.sort_unstable_by_key(|(p, _)| p.to_array());
        cells
    }
}
