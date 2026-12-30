//! The geometry and the HUD have pier positions. The solver gets only solid
//! cells, material properties and a foundation, with no authored load paths.
mod crushing;
mod dispatch;
mod masonry;
mod sandstone;
mod temple;
mod wave;
pub(crate) use temple::{BRAZIERS, Cut};
pub(super) use temple::{on_ground, rubble_region};

use super::{
    Works,
    stonework::{GRANITE, PreparedChips, SANDSTONE},
};
use crate::edit::DEBRIS_KG_PER_CELL;
pub(crate) use crushing::Crushing;
use dispatch::Job;
use glam::{DVec3, IVec3};
use roxlap_physics::{
    AsyncDemolition, AsyncMasonry, Bearing, ChipLimits, FractureAction, Masonry, MasonryMaterial,
    PhysicsWorld, TerrainChipping, TerrainDemolition, TerrainFragments, TerrainLoad,
};
use roxlap_scene::{Grid, GridId, Scene, voxel_split};
use sandstone::Sandstone;
use std::{
    collections::{BTreeMap, VecDeque},
    io,
};

const PIERS: usize = 7;
const OVERLOAD_SECONDS: f64 = 0.47;
const X: i32 = -70;
const CAP: i32 = 108;
const FOOT: i32 = 152;
const BASE: i32 = 159;
const GRANITE_BLOCK: MasonryMaterial = MasonryMaterial {
    mass_kg: DEBRIS_KG_PER_CELL,
    compression_n: 105.,
    tension_n: 64.,
};
const STONE: MasonryMaterial = MasonryMaterial {
    mass_kg: DEBRIS_KG_PER_CELL,
    compression_n: 46.,
    tension_n: 36.,
};

fn center(i: usize) -> i32 {
    (i as i32 - (PIERS / 2) as i32) * 20
}

// Granite lintels sit on sandstone capitals. The interface transmits
// force while supported, but the two stones can slide apart when released.
fn material(z: i32) -> u8 {
    if z < CAP { GRANITE } else { SANDSTONE }
}

fn foundation(p: IVec3) -> bool {
    p.z == BASE
}

// The vertical range fits in one chunk. Borrow it once per column and
// resample only on edits. Connectivity and stresses are solved off-thread.
fn snapshot(g: &Grid, stone: Sandstone) -> Vec<(IVec3, MasonryMaterial)> {
    let mut cells = Vec::new();
    for x in X - 7..X + 7 {
        for y in center(0) - 5..=center(PIERS - 1) + 5 {
            let (chunk, mut local) = voxel_split(IVec3::new(x, y, 87));
            let Some(vxl) = g.chunk(chunk) else { continue };
            for z in 87..=BASE {
                if Grid::chunk_voxel_solid(vxl, local) {
                    let p = IVec3::new(x, y, z);
                    cells.push((p, stone.at(p)));
                }
                local.z += 1;
            }
        }
    }
    cells
}

fn notch(g: &mut Grid, grid: GridId, chips: &TerrainChipping) {
    let cells: Vec<_> = (133..=137)
        .flat_map(|z| (-3..=3).flat_map(move |y| [X - 3, X - 2].map(|x| IVec3::new(x, y, z))))
        .filter(|&p| g.voxel_solid(p))
        .collect();
    if !cells.is_empty() {
        g.carve_cells_with_colfunc(&cells, |p| {
            chips
                .materials
                .interior_at(grid, p, crate::architecture::paint(0xb9_67_43))
        });
    }
}

// A compressed edge sheds a wedge. When the remaining joint opens,
// the last few stones at the heel can roll under the falling course.
fn spall<'a>(
    b: &'a Bearing,
    g: &'a Grid,
    stone: Sandstone,
) -> impl Iterator<Item = (IVec3, FractureAction)> + 'a {
    let n = b.contacts().len();
    b.crack().enumerate().flat_map(move |(rank, p)| {
        let heel = b.utilization >= 6.
            && if b.tension {
                rank < n.div_ceil(4)
            } else {
                rank >= n * 3 / 4
            };
        let depth = if heel {
            2
        } else {
            stone.depth(b.peak, p, b.tension)
        };
        let action = if heel {
            FractureAction::Detach(1)
        } else {
            FractureAction::Crush
        };
        (0..depth)
            .map(move |d| (p - IVec3::Z * d, action))
            .take_while(move |(q, _)| material(q.z) == material(p.z) && g.voxel_solid(*q))
    })
}

enum Site {
    Aqueduct(Sandstone),
    Temple(temple::Snapshot),
}

type CutMask = Vec<(IVec3, FractureAction)>;

// A solve stalls only its own footing. A pending patch keeps landing
// impulses until its first valid tick, then consumes them exactly once.
struct Patch {
    site: Site,
    model: Masonry,
    analysis: Option<AsyncMasonry>,
    shocks: BTreeMap<[i32; 3], f64>,
    sides: temple::SideHits,
    remaining: VecDeque<CutMask>,
}

impl Patch {
    fn new(site: Site, model: Masonry) -> Self {
        Self {
            site,
            model,
            analysis: None,
            shocks: BTreeMap::new(),
            sides: temple::SideHits::new(),
            remaining: VecDeque::new(),
        }
    }

    fn refresh(&mut self, g: &Grid) {
        let next = match &mut self.site {
            Site::Temple(snap) => snap.prepare(g),
            Site::Aqueduct(stone) => Some(Masonry::prepare(snapshot(g, *stone), foundation)),
        };
        if next.is_some() {
            self.analysis = next;
            self.remaining.clear();
        }
    }

    fn update(
        &mut self,
        world: &mut PhysicsWorld,
        g: &Grid,
        loads: impl Iterator<Item = (IVec3, f64)>,
    ) -> io::Result<bool> {
        let replacement = if let Some(task) = &mut self.analysis {
            let Some(model) = task.poll(world)? else {
                return Ok(false);
            };
            Some(model)
        } else {
            None
        };
        let shocks = std::mem::take(&mut self.shocks);
        let sides = std::mem::take(&mut self.sides);
        let forces = loads
            .chain(temple::reactions(g, &shocks))
            .map(|(p, f)| (p, DVec3::Z * f))
            .chain(temple::side_reactions(g, &sides));
        if let Some(mut model) = replacement {
            model.set_forces(forces)?;
            model.resume(&self.model);
            if let Site::Temple(snap) = &mut self.site {
                self.remaining = snap.release(model.loose());
            }
            self.model = model;
            self.analysis = None;
        } else if matches!(self.site, Site::Temple(_)) {
            self.model.set_forces(forces)?;
        }
        Ok(true)
    }
}

pub(crate) struct Arcade {
    patches: Vec<Patch>,
    ornaments: temple::Ornaments,
    requests: Vec<temple::Cut>,
    wave: Option<wave::Wave>,
    next_patch: usize,
    grid: GridId,
    pub crushing: Crushing,
    revision: u64,
    jobs: VecDeque<Job>,
}

impl Arcade {
    pub fn build() -> io::Result<(Scene, TerrainChipping, Self)> {
        Self::aqueduct(masonry::build())
    }

    pub fn reservoir() -> io::Result<(Scene, TerrainChipping, Self)> {
        let mut scene = masonry::build();
        let id = scene.grids().next().unwrap().0;
        crate::breach::layout::build(scene.grid_mut(id).unwrap());
        Self::aqueduct(scene)
    }

    fn aqueduct(scene: Scene) -> io::Result<(Scene, TerrainChipping, Self)> {
        let stone = Sandstone::new()?;
        let grid = scene.grids().next().unwrap().0;
        let mut chips = TerrainChipping::default();
        chips.limits.loose = crate::quarry::MAX_LOOSE;
        chips.limits.search = 4 * chips.limits.loose;
        super::interiors::configure(&mut chips.materials, 0xef_af_74, 0x91_b9_be);
        for (start, end) in [(87, CAP - 1), (CAP, BASE)] {
            chips.materials.paint(
                grid,
                IVec3::new(X - 7, center(0) - 5, start),
                IVec3::new(X + 6, center(PIERS - 1) + 5, end),
                material(start),
            );
        }
        let g = scene.grid(grid).unwrap();
        let model = Masonry::solve(snapshot(g, stone), foundation)?;
        let arcade = Self::new(grid, g, vec![Patch::new(Site::Aqueduct(stone), model)]);
        Ok((scene, chips, arcade))
    }

    fn new(grid: GridId, g: &Grid, patches: Vec<Patch>) -> Self {
        Self {
            patches,
            ornaments: temple::Ornaments::default(),
            requests: Vec::new(),
            wave: None,
            next_patch: 0,
            grid,
            crushing: Crushing::default(),
            revision: g.mutation_counter(),
            jobs: VecDeque::new(),
        }
    }

    pub fn seed(&self) -> Option<u32> {
        match &self.patches[0].site {
            Site::Temple(_) => None,
            Site::Aqueduct(stone) => Some(stone.0),
        }
    }

    // Worker tokens and support paths refer to the old scene. Recompute
    // them from the saved cells before the first HUD or simulation step.
    pub fn rebind(&mut self, scene: &mut Scene, seed: Option<u32>) -> io::Result<()> {
        let g = scene.grid_mut(self.grid).unwrap();
        self.ornaments.prune(g);
        self.patches = match (self.is_temple(), seed) {
            (true, None) => temple::temple_patches(g)?,
            (false, Some(seed)) => {
                eprintln!("Restored aqueduct --masonry-seed={seed}");
                let stone = Sandstone(seed);
                let model = Masonry::solve(snapshot(g, stone), foundation)?;
                vec![Patch::new(Site::Aqueduct(stone), model)]
            }
            _ => return Err(io::Error::other("incompatible saved masonry")),
        };
        self.revision = g.mutation_counter();
        Ok(())
    }

    pub fn save_damage(&self, out: &mut roxlap_physics::checkpoint::Writer) -> io::Result<()> {
        out.write(&self.requests)?;
        out.write(&self.wave)?;
        for patch in &self.patches {
            patch.model.save_damage(out)?;
        }
        Ok(())
    }

    pub fn load_damage(
        &mut self,
        input: &mut roxlap_physics::checkpoint::Reader,
        version: u32,
    ) -> io::Result<()> {
        self.requests = input.read()?;
        if version >= 2 {
            self.read_wave(input)?;
        }
        for patch in &mut self.patches {
            patch.model.load_damage(input)?;
        }
        Ok(())
    }

    fn is_temple(&self) -> bool {
        matches!(self.patches[0].site, Site::Temple(_))
    }

    // Only the readout uses the original column locations. A pier is still
    // standing if its capital retains a load path to the plinth.
    fn gauge(&self, i: usize) -> Option<&Bearing> {
        let shaft = self.patches[0].model.bearings().iter().filter(|b| {
            (b.peak.y - center(i)).abs() <= 5 && (CAP + 4..FOOT + 1).contains(&b.peak.z)
        });
        if !self.patches[0]
            .model
            .bearings()
            .iter()
            .any(|b| b.peak.z == CAP && (b.peak.y - center(i)).abs() <= 5)
        {
            return None;
        }
        shaft.max_by(|a, b| a.utilization.total_cmp(&b.utilization))
    }

    pub fn piers(&self) -> impl Iterator<Item = (DVec3, &Bearing)> {
        (0..PIERS).filter_map(|i| {
            if self.is_temple() {
                return temple::gauge(&self.patches[0].model, i);
            }
            let b = self.gauge(i)?;
            Some((
                DVec3::new(f64::from(X - 4), f64::from(center(i)) + 0.5, 121.),
                b,
            ))
        })
    }

    pub fn standing(&self) -> usize {
        self.piers().count()
    }

    pub fn cuts_in_flight(&self) -> usize {
        self.jobs.len()
    }

    pub fn pending(&self) -> bool {
        !self.jobs.is_empty()
            || !self.requests.is_empty()
            || self.collapse_progress().is_some_and(|p| p < 100)
            || self
                .patches
                .iter()
                .any(|p| p.analysis.is_some() || !p.remaining.is_empty())
    }

    pub fn live_newtons(&self) -> f64 {
        self.patches.iter().map(|p| p.model.live_load_n()).sum()
    }

    pub fn landings(&mut self, works: &Works, hits: &[roxlap_physics::TerrainImpact]) {
        if !self.is_temple() {
            return;
        }
        // Slow contacts already supply TerrainLoad. Capture the solved
        // impulse before fracture can remove the incoming rigid body.
        for h in hits {
            if h.grid != self.grid || h.cell.z >= temple::PAVING[0].z {
                continue;
            }
            self.record_impact(works, h);
        }
    }

    fn record_impact(&mut self, works: &Works, h: &roxlap_physics::TerrainImpact) {
        let heavy = works.structural_hit(h);
        if h.normal == IVec3::NEG_Z && heavy {
            for patch in &mut self.patches {
                *patch.shocks.entry(h.cell.to_array()).or_default() += h.impulse;
            }
        } else if h.normal.z == 0 && (heavy || works.shot == Some(h.body)) {
            let key = (h.cell.to_array(), h.normal.to_array());
            for patch in &mut self.patches {
                *patch.sides.entry(key).or_default() += h.impulse;
            }
        }
    }

    fn refresh_geometry(&mut self, g: &mut Grid) {
        if self.revision != g.mutation_counter() {
            self.ornaments.prune(g);
            self.revision = g.mutation_counter();
            for patch in &mut self.patches {
                patch.refresh(g);
            }
        }
    }

    fn update(
        &mut self,
        world: &mut PhysicsWorld,
        g: &mut Grid,
        loads: &[TerrainLoad],
    ) -> io::Result<bool> {
        self.refresh_geometry(g);
        let forces = loads
            .iter()
            .filter(|l| l.grid == self.grid && l.cell.z < temple::PAVING[0].z)
            .map(|l| (l.cell, l.force_n));
        let mut ready = true;
        for patch in &mut self.patches {
            // Poll every region even when an earlier task is still running.
            ready &= patch.update(world, g, forces.clone())?;
        }
        Ok(ready)
    }

    pub fn step(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        works: &mut Works,
        chips: &TerrainChipping,
        loads: &[TerrainLoad],
        trigger: bool,
    ) -> io::Result<()> {
        if trigger {
            match self.patches[0].site {
                Site::Aqueduct(_) => notch(scene.grid_mut(self.grid).unwrap(), self.grid, chips),
                // Retain a press while an earlier edit is being analysed.
                Site::Temple(_) => self.request_cut(temple::Cut::Brackets),
            }
        }
        self.update(world, scene.grid_mut(self.grid).unwrap(), loads)?;
        for patch in &mut self.patches {
            if patch.analysis.is_none() {
                patch.model.step(OVERLOAD_SECONDS)?;
            }
        }
        self.dispatch(world, scene, works, chips)?;
        self.settle(world, works, loads);
        Ok(())
    }

    fn settle(&self, world: &mut PhysicsWorld, works: &mut Works, loads: &[TerrainLoad]) {
        if self.is_temple() {
            let grounded = loads
                .iter()
                .filter(|l| l.grid == self.grid && temple::on_ground(l.cell))
                .map(|l| l.body);
            works.settle_stone(world, grounded);
            if works.limit_secondary_splits() && !works.exact_debris {
                for p in &works.props {
                    if world.simplified_debris(p.id) {
                        world.rest_debris(p.id, |grid, at| {
                            grid == self.grid && at.z >= temple::PAVING[0].z
                        });
                    }
                }
            }
        }
    }

    fn publish(
        world: &mut PhysicsWorld,
        works: &mut Works,
        grid: &Grid,
        cut: TerrainFragments,
        prepared: PreparedChips,
    ) -> io::Result<()> {
        if let Some(dust) = &mut works.dust
            && let Some(first) = cut.dust.first()
        {
            dust.emit(&cut.dust, first.at.as_dvec3(), grid.transform, false);
        }
        works.eject(world, grid.transform, cut.pieces, prepared, |p| {
            (p.as_dvec3(), DVec3::ZERO)
        })?;
        works.release_mounts(world, grid);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
