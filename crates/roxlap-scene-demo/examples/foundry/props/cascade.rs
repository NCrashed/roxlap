//! The geometry and the HUD have pier positions. The solver gets only solid
//! cells, material properties and a foundation, with no authored load paths.
mod crushing;
mod masonry;
mod sandstone;
mod temple;
pub(crate) use temple::{BRAZIERS, Cut};

use super::{
    Works,
    stonework::{GRANITE, PreparedChips, SANDSTONE},
};
use crate::edit::DEBRIS_KG_PER_CELL;
use crushing::Crushing;
use glam::{DVec3, IVec3};
use roxlap_physics::{
    AsyncDemolition, AsyncMasonry, Bearing, ChipLimits, FractureAction, Masonry, MasonryMaterial,
    PhysicsWorld, TerrainChipping, TerrainDemolition, TerrainFragments, TerrainLoad,
};
use roxlap_scene::{Grid, GridId, Scene, voxel_split};
use sandstone::Sandstone;
use std::io;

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

fn notch(g: &mut Grid) {
    let cells: Vec<_> = (133..=137)
        .flat_map(|z| (-3..=3).flat_map(move |y| [X - 3, X - 2].map(|x| IVec3::new(x, y, z))))
        .filter(|&p| g.voxel_solid(p))
        .collect();
    if !cells.is_empty() {
        g.carve_cells_with_colfunc(&cells, |_| crate::architecture::paint(0xb9_67_43));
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

// Independent footings share the same demolition queue. Keep a finished
// replacement until all touched patches can consume the same tick's loads.
struct Patch {
    site: Site,
    model: Masonry,
    analysis: Option<AsyncMasonry>,
    ready: Option<Masonry>,
}

impl Patch {
    fn new(site: Site, model: Masonry) -> Self {
        Self {
            site,
            model,
            analysis: None,
            ready: None,
        }
    }

    fn refresh(&mut self, g: &Grid) {
        let next = match &mut self.site {
            Site::Temple(snap) => snap.prepare(g),
            Site::Aqueduct(stone) => Some(Masonry::prepare(snapshot(g, *stone), foundation)),
        };
        if next.is_some() {
            self.analysis = next;
            self.ready = None;
        }
    }

    fn poll(&mut self, world: &mut PhysicsWorld) -> io::Result<bool> {
        if let Some(task) = &mut self.analysis {
            let Some(model) = task.poll(world)? else {
                return Ok(false);
            };
            self.analysis = None;
            self.ready = Some(model);
        }
        Ok(true)
    }

    fn load(&mut self, forces: impl Iterator<Item = (IVec3, f64)>) -> io::Result<()> {
        if let Some(mut model) = self.ready.take() {
            model.set_loads(forces)?;
            model.resume(&self.model);
            self.model = model;
        } else if matches!(self.site, Site::Temple(_)) {
            self.model.set_loads(forces)?;
        }
        Ok(())
    }
}

type CutMask = Vec<(IVec3, FractureAction)>;

pub(crate) struct Arcade {
    // Vertical impulses (N·s) accumulated while a chipped course is being rebuilt.
    shocks: std::collections::BTreeMap<[i32; 3], f64>,
    remaining: std::collections::VecDeque<CutMask>,
    patches: Vec<Patch>,
    ornaments: temple::Ornaments,
    request: Option<temple::Cut>,
    grid: GridId,
    pub crushing: Crushing,
    revision: u64,
    job: Option<AsyncDemolition<PreparedChips>>,
}

impl Arcade {
    pub fn build() -> io::Result<(Scene, TerrainChipping, Self)> {
        let stone = Sandstone::new()?;
        let scene = masonry::build();
        let grid = scene.grids().next().unwrap().0;
        let mut chips = TerrainChipping::default();
        chips.limits.loose = crate::quarry::MAX_LOOSE;
        chips.limits.search = 4 * chips.limits.loose;
        chips
            .materials
            .set_interior(SANDSTONE, crate::architecture::paint(0xef_af_74));
        chips
            .materials
            .set_interior(GRANITE, crate::architecture::paint(0x91_b9_be));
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
            shocks: std::collections::BTreeMap::new(),
            patches,
            ornaments: temple::Ornaments::default(),
            request: None,
            grid,
            crushing: Crushing::default(),
            revision: g.mutation_counter(),
            remaining: std::collections::VecDeque::new(),
            job: None,
        }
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

    pub fn pending(&self) -> bool {
        self.job.is_some()
            || self.patches.iter().any(|p| p.analysis.is_some())
            || !self.remaining.is_empty()
    }

    fn fracture(&self, grid: &Grid) -> Vec<(IVec3, FractureAction)> {
        if !self.patches[0].model.loose().is_empty() {
            return self.patches[0]
                .model
                .loose()
                .iter()
                .map(|&p| (p, FractureAction::Detach(u16::from(material(p.z)))))
                .collect();
        }
        let mut failed: Vec<_> = self
            .patches
            .iter()
            .flat_map(|p| p.model.bearings().iter().map(|b| (&p.site, b)))
            .filter(|(_, b)| b.damage() >= 1.)
            .collect();
        failed.sort_by(|(_, a), (_, b)| b.utilization.total_cmp(&a.utilization));
        let Some(first) = failed.first() else {
            return Vec::new();
        };
        // At most two spatially distinct cracks in one pass. Stacked
        // sections of the same column must see the previous edit first.
        let other = failed
            .iter()
            .find(|(_, b)| (b.peak - first.1.peak).truncate().length_squared() > 144);
        let mut mask = Vec::new();
        for (site, b) in [Some(first), other].into_iter().flatten() {
            match site {
                Site::Temple(snap) => mask.extend(temple::failure(b, grid, snap)),
                Site::Aqueduct(stone) => mask.extend(spall(b, grid, *stone)),
            }
        }
        mask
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
            if h.grid == self.grid && h.normal == IVec3::NEG_Z && works.structural_hit(h) {
                *self.shocks.entry(h.cell.to_array()).or_default() += h.impulse;
            }
        }
    }

    fn refresh_geometry(&mut self, g: &mut Grid) {
        if self.revision != g.mutation_counter() {
            self.job = None;
            self.remaining.clear();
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
        for patch in &mut self.patches {
            if !patch.poll(world)? {
                return Ok(false);
            }
        }
        let shocks = std::mem::take(&mut self.shocks);
        let forces = loads
            .iter()
            .filter(|l| l.grid == self.grid)
            .map(|l| (l.cell, l.force_n))
            .chain(temple::reactions(g, &shocks));
        for patch in &mut self.patches {
            patch.load(forces.clone())?;
        }
        Ok(true)
    }

    fn schedule(&mut self, scene: &Scene, works: &Works) -> io::Result<()> {
        if self.job.is_some() {
            return Ok(());
        }
        let grid = scene.grid(self.grid).unwrap();
        let mut mask = if let Some(next) = self.remaining.pop_front() {
            next
        } else if let Some(cut) = self.request.take() {
            temple::notch(grid, cut)
        } else if let Some(patch) = self
            .patches
            .iter_mut()
            .find(|p| !p.model.loose().is_empty())
            && let Site::Temple(snap) = &mut patch.site
        {
            self.remaining = snap.release(patch.model.loose());
            self.remaining.pop_front().unwrap()
        } else {
            self.fracture(grid)
        };
        if mask.is_empty() {
            return Ok(());
        }
        self.ornaments.include(grid, &mut mask);
        // The solver already classified detached cells. A terrain flood here
        // would weld them to adjacent pieces hanging from the course above.
        let limits = ChipLimits {
            cells: mask.len(),
            loose: 0,
            ..ChipLimits::default()
        };
        let plan = TerrainDemolition::new(scene, self.grid, mask, limits)?;
        let batch = works.chip_batch(works.backend);
        self.job = Some(plan.prepare_async(move |cut, t| batch.falling(&cut.pieces, t)));
        Ok(())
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
                Site::Aqueduct(_) => notch(scene.grid_mut(self.grid).unwrap()),
                // Retain a press while an earlier edit is being analysed.
                Site::Temple(_) => self.request = Some(temple::Cut::Brackets),
            }
        }
        if !self.update(world, scene.grid_mut(self.grid).unwrap(), loads)? {
            return Ok(());
        }
        for patch in &mut self.patches {
            patch.model.step(OVERLOAD_SECONDS)?;
        }
        self.schedule(scene, works)?;
        self.poll_cut(world, scene, works, chips, loads)
    }

    fn poll_cut(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        works: &mut Works,
        chips: &TerrainChipping,
        loads: &[TerrainLoad],
    ) -> io::Result<()> {
        let Some(job) = &mut self.job else {
            return Ok(());
        };
        let Some((cut, prepared)) = job.poll(world, scene, &chips.materials, 2048)? else {
            return Ok(());
        };
        self.job = None;
        let grid = scene.grid_mut(self.grid).unwrap();
        Self::publish(world, works, grid, cut, prepared)?;
        // The solver already excluded every cell in these batches. Our own
        // removal of a loose member cannot change a surviving load path.
        // Any other terrain edit invalidates the queue in update().
        if self.remaining.is_empty() {
            self.update(world, grid, loads)?;
        } else {
            self.revision = grid.mutation_counter();
        }
        Ok(())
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
