//! Streaming masonry for games. One registration is one load domain.
//! Solve adjacent chunks together and publish only against the sampled versions.
mod release;
mod sampling;
mod save;
use crate::{
    Anchor, Bearing, Masonry, MasonryMaterial, PhysicsWorld, TerrainLoad, TerrainMaterials,
    invalid, positive,
};
use glam::{DVec3, IVec3};
use release::Cut;
pub use release::{Fallen, Release};
use roxlap_scene::{Grid, GridId, GridTransform, Scene, SceneInstance, voxel_split};
use sampling::Scan;
use std::{
    collections::BTreeMap,
    io,
    time::{Duration, Instant},
};

/// Stable registration index within one destruction manager.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StructureId(usize);

/// All coordinates are grid-local. Positive Z points down.
#[derive(Clone)]
pub struct StructureConfig {
    /// Material for unlisted voxel IDs.
    pub stone: MasonryMaterial,
    /// Optional overrides keyed by terrain material ID.
    pub materials: BTreeMap<u8, MasonryMaterial>,
    /// Fixed courses start at and below this grid Z.
    pub foundation_z: i32,
    /// Optional crown geometry for a two-bank arch in this registration.
    pub arch: Option<crate::Arch>,
    /// Time to break at twice the rated stress.
    pub failure_seconds: f64,
    /// Choose failed contact cells. Results are clipped to the joint.
    pub crack: fn(&Bearing) -> Vec<IVec3>,
}

impl StructureConfig {
    /// Start with uniform stone and progressive edge cracks.
    #[must_use]
    pub fn new(stone: MasonryMaterial, foundation_z: i32) -> Self {
        Self {
            stone,
            foundation_z,
            arch: None,
            materials: BTreeMap::new(),
            failure_seconds: 0.3,
            crack: |b| b.crack().collect(),
        }
    }

    fn valid(&self) -> bool {
        positive(self.failure_seconds)
            && self.arch.is_none_or(crate::Arch::valid)
            && self.stone.valid()
            && self.materials.values().all(|m| m.valid())
    }

    fn material(&self, id: u8) -> MasonryMaterial {
        self.materials.get(&id).copied().unwrap_or(self.stone)
    }
}

/// Admission limits. Running tasks and committed edits are never interrupted.
#[derive(Clone, Copy, Debug)]
pub struct DestructionBudget {
    /// Stop starting simulation-thread work after this interval. Zero pauses it.
    pub time: Duration,
    /// Total occupied cells allowed in structural snapshots, including pending reads.
    pub max_resident_cells: usize,
    /// Maximum edited cells in any single publication.
    pub max_cut_cells: usize,
    /// Maximum cuts per call, also subject to the world's commit allowance.
    pub max_commits: usize,
    /// Keep a stable structure this many world units outside an anchor.
    pub retain: f64,
}

impl Default for DestructionBudget {
    fn default() -> Self {
        Self {
            time: Duration::from_millis(3),
            max_resident_cells: 2_000_000,
            max_cut_cells: 4096,
            max_commits: 2,
            retain: 16.,
        }
    }
}

/// Work completed since the last successful call.
#[derive(Default)]
pub struct DestructionStep {
    /// New dynamic bodies and fracture dust. Keep the volumes for later edits.
    pub releases: Vec<Release>,
    /// Cells charged to the input budget, including reservations.
    pub resident_cells: usize,
    /// Number of registered structures with an installed model.
    pub resident_models: usize,
    /// Active jobs and unfinished cascades.
    pub pending: usize,
    /// Registrations waiting for more cell capacity.
    pub blocked: usize,
    /// Number of sites deferred by the wall-time limit.
    pub deferred: usize,
    /// Actual host duration, including complete atomic publications.
    pub elapsed: Duration,
}

struct Site {
    grid: GridId,
    bounds: [IVec3; 2],
    config: StructureConfig,
    revision: u64,
    transform: GridTransform,
    catalog: sampling::Versions,
    roots: Vec<IVec3>,
    scan: Scan,
    model: Option<Masonry>,
    cut: Option<Cut>,
    damage: Vec<(IVec3, f64)>,
    forces: Vec<(IVec3, DVec3)>,
    // Prefix used to prepare a cut. Until publication, damage holds
    // the pre-pulse snapshot and the forces can be retried or saved.
    staged_forces: usize,
    ongoing: bool,
    wake_all: bool,
    blocked: bool,
}

impl Site {
    fn distance(t: GridTransform, bounds: [IVec3; 2], anchors: &[Anchor]) -> f64 {
        let [lo, hi] = bounds.map(IVec3::as_dvec3);
        anchors
            .iter()
            .map(|a| {
                let at = t.world_to_local(a.center);
                at.distance(at.clamp(lo, hi + DVec3::ONE)) * t.voxel_world_size - a.radius
            })
            .fold(f64::INFINITY, f64::min)
    }

    fn record_damage(&mut self) {
        if let Some(model) = &self.model {
            self.damage
                .retain(|(p, _)| !self.scan.keys.contains(&voxel_split(*p).0));
            self.damage.extend(model.damage_record());
        }
    }

    fn clear(&mut self) {
        if self.staged_forces == 0 {
            self.record_damage();
        }
        self.model = None;
        self.staged_forces = 0;
        if !self.ongoing {
            self.roots.clear();
        } else if self.scan.active() {
            self.roots.clone_from(&self.scan.keys);
        }
        self.scan = Scan::default();
        self.cut = None;
        self.blocked = false;
    }

    fn check(&mut self, g: &Grid) {
        if self.revision == g.mutation_counter() && self.transform == g.transform {
            return;
        }
        let latest = sampling::versions(g, self.bounds);
        if self.catalog != latest || self.transform != g.transform {
            self.ongoing |= self.scan.active();
            self.clear();
            self.roots.retain(|p| latest.iter().any(|(at, _)| p == at));
            self.catalog = latest;
        }
        self.revision = g.mutation_counter();
        self.transform = g.transform;
    }

    fn select(&mut self, anchors: &[Anchor], retain: f64) -> bool {
        if std::mem::take(&mut self.wake_all) {
            self.roots = self.catalog.iter().map(|&(at, _)| at).collect();
            self.ongoing = !self.roots.is_empty();
        }
        if self.ongoing {
            if !self.scan.active() {
                self.scan.keys.clone_from(&self.roots);
            }
            return true;
        }
        let roots: Vec<_> = self
            .catalog
            .iter()
            .filter_map(|&(at, _)| {
                let distance =
                    Self::distance(self.transform, sampling::clip(at, self.bounds), anchors);
                let margin = if self.roots.contains(&at) { retain } else { 0. };
                (distance <= margin).then_some(at)
            })
            .collect();
        if self.roots != roots {
            self.clear();
            self.roots = roots;
            self.scan.keys.clone_from(&self.roots);
        }
        self.scan.active()
    }

    fn tick(&mut self, cx: &mut Tick, id: StructureId, available: usize) -> io::Result<()> {
        if self.model.is_none() {
            let Some(mut model) = self.scan.poll(
                cx,
                (&self.catalog, self.grid, self.bounds, &self.config),
                available,
            )?
            else {
                self.blocked = self.scan.blocked();
                return Ok(());
            };
            if !self.damage.is_empty() {
                model.restore_damage(&self.damage);
            }
            self.model = Some(model);
            self.blocked = false;
        }
        if self.cut.is_none() {
            self.plan(cx)?;
        }
        if self.cut.is_some() && cx.out.len() < cx.budget.max_commits {
            self.publish(cx, id)?;
        }
        Ok(())
    }
}

struct Tick<'a> {
    world: &'a mut PhysicsWorld,
    scene: &'a mut Scene,
    paint: &'a TerrainMaterials,
    loads: &'a [TerrainLoad],
    budget: DestructionBudget,
    pivot: IVec3,
    fragment_group: fn(IVec3) -> u16,
    simultaneous: bool,
    out: &'a mut Vec<Release>,
}

/// Owns solver snapshots, pending cuts and cold damage records.
/// Use one manager per scene. Registrations have disjoint inclusive bounds.
/// Put members sharing a support into the same registration.
pub struct Destruction {
    scene: Option<SceneInstance>,
    sites: Vec<Site>,
    budget: DestructionBudget,
    pivot: IVec3,
    fragment_group: fn(IVec3) -> u16,
    simultaneous: bool,
    cursor: usize,
    out: Vec<Release>,
}

impl Destruction {
    /// Create a manager with explicit space and publication limits.
    ///
    /// # Errors
    /// Invalid retention distance or empty cell limits.
    pub fn new(budget: DestructionBudget) -> io::Result<Self> {
        Self::new_with_pivot(budget, IVec3::ZERO)
    }

    /// Use the host's local voxel origin for every released shape and volume.
    /// This keeps the original world pose and avoids rebaking on the main thread.
    ///
    /// # Errors
    /// Invalid budget or insufficient coordinate space for a connected cut.
    pub fn new_with_pivot(budget: DestructionBudget, pivot: IVec3) -> io::Result<Self> {
        let reach = budget.max_cut_cells.saturating_sub(1);
        if pivot != IVec3::ZERO
            && i64::try_from(reach).unwrap_or(i64::MAX)
                > i64::from(i32::MAX) - pivot.as_i64vec3().abs().max_element()
        {
            return Err(invalid(
                "structural piece pivot too close to coordinate limit",
            ));
        }
        if !budget.retain.is_finite()
            || budget.retain < 0.
            || budget.max_cut_cells == 0
            || budget.max_resident_cells == 0
        {
            return Err(invalid("invalid structural budget"));
        }
        Ok(Self {
            scene: None,
            sites: Vec::new(),
            budget,
            pivot,
            fragment_group: |_| 1,
            simultaneous: false,
            cursor: 0,
            out: Vec::new(),
        })
    }

    /// Partition unsupported cells along host-defined seams in grid space.
    /// Each face-connected component with the same label becomes one body.
    /// Labels only affect future releases, never load paths or crushed contacts.
    #[must_use]
    pub fn with_fragment_groups(mut self, group: fn(IVec3) -> u16) -> Self {
        self.fragment_group = group;
        self
    }

    /// Resolve concurrent failures from the supports upward. Use for
    /// short pressure pulses that can break several independent piers in
    /// one tick. Once every support of a course has failed, spare the
    /// section above it until the next solve. The cell limit still applies.
    /// The default breaks only the most overloaded joint per update.
    #[must_use]
    pub fn with_simultaneous_failures(mut self) -> Self {
        self.simultaneous = true;
        self
    }

    /// Register a building without reading any voxel pages. Include the
    /// supporting layer and leave independent buildings in separate bounds.
    ///
    /// # Errors
    /// Rejects overlapping boxes, invalid material properties and wrong scenes.
    pub fn register_structure(
        &mut self,
        scene: &Scene,
        grid: GridId,
        bounds: [IVec3; 2],
        config: StructureConfig,
    ) -> io::Result<StructureId> {
        self.validate(scene)?;
        let g = scene
            .grid(grid)
            .ok_or_else(|| invalid("missing structure grid"))?;
        let [lo, hi] = bounds;
        if !lo.cmple(hi).all() || !config.valid() {
            return Err(invalid("invalid structural domain"));
        }
        if self
            .sites
            .iter()
            .any(|s| s.grid == grid && lo.cmple(s.bounds[1]).all() && hi.cmpge(s.bounds[0]).all())
        {
            return Err(invalid("overlapping structural domains"));
        }
        let id = StructureId(self.sites.len());
        self.scene = Some(scene.instance());
        self.sites.push(Site {
            grid,
            bounds,
            config,
            revision: g.mutation_counter(),
            transform: g.transform,
            catalog: sampling::versions(g, bounds),
            roots: Vec::new(),
            scan: Scan::default(),
            model: None,
            cut: None,
            damage: Vec::new(),
            forces: Vec::new(),
            staged_forces: 0,
            ongoing: false,
            wake_all: false,
            blocked: false,
        });
        Ok(id)
    }

    fn validate(&self, scene: &Scene) -> io::Result<()> {
        if self.scene.is_some_and(|id| id != scene.instance()) {
            return Err(invalid("different destruction scene"));
        }
        Ok(())
    }

    /// Current bearings and loose cells. Cold or rebuilding sites have no model.
    #[must_use]
    pub fn model(&self, id: StructureId) -> Option<&Masonry> {
        self.sites.get(id.0)?.model.as_ref()
    }

    /// Request a solve even far from every anchor. Use after repainting
    /// material IDs without editing voxels, or to start a distant collapse.
    pub fn wake(&mut self, id: StructureId) {
        if let Some(s) = self.sites.get_mut(id.0) {
            s.clear();
            s.wake_all = true;
            s.ongoing = true;
        }
    }

    /// One-step loads awaiting a solve or publication of a simultaneous
    /// failure. Checkpoint them separately from damage, then replay once with
    /// [`Self::apply_force`]. Consumed loads are never returned.
    #[must_use]
    pub fn pending_forces(&self, id: StructureId) -> &[(IVec3, DVec3)] {
        self.sites.get(id.0).map_or(&[], |s| s.forces.as_slice())
    }

    /// Queue a grid-local force (newtons) for the next successful solve,
    /// including when its chunk is still cold. Use impulse / DT for impacts.
    ///
    /// # Errors
    /// Invalid structure, location outside the domain, uplift or nonfinite load.
    pub fn apply_force(&mut self, id: StructureId, at: IVec3, force: DVec3) -> io::Result<()> {
        let s = self
            .sites
            .get_mut(id.0)
            .ok_or_else(|| invalid("unknown structure"))?;
        if !at.cmpge(s.bounds[0]).all()
            || !at.cmple(s.bounds[1]).all()
            || !force.is_finite()
            || force.z < 0.
        {
            return Err(invalid("invalid structure force"));
        }
        let key = voxel_split(at).0;
        if !s.scan.keys.contains(&key) && !s.roots.contains(&key) {
            s.ongoing = true;
            s.clear();
            s.roots.push(key);
        }
        s.forces.push((at, force));
        s.ongoing = true;
        Ok(())
    }

    /// Set a new cell ceiling. Existing reservations are preserved.
    pub fn set_capacity(&mut self, cells: usize) {
        self.budget.max_resident_cells = cells;
    }

    fn order(&mut self, scene: &Scene, anchors: &[Anchor]) -> io::Result<Vec<usize>> {
        let n = self.sites.len();
        let mut order = Vec::new();
        for (i, s) in self.sites.iter_mut().enumerate() {
            let g = scene
                .grid(s.grid)
                .ok_or_else(|| invalid("missing structure grid"))?;
            let d = Site::distance(g.transform, s.bounds, anchors);
            if d > self.budget.retain && !s.ongoing && !s.scan.active() {
                continue;
            }
            s.check(g);
            if s.select(anchors, self.budget.retain) {
                order.push((i, d));
            }
        }
        // Start with the oldest deferred site, then prefer nearby work.
        let cursor = self.cursor;
        order.sort_by_key(|&(i, d)| (i != cursor, d > 0., (i + n - cursor) % n));
        Ok(order.into_iter().map(|(i, _)| i).collect())
    }

    /// Call once after each successful physics tick. Working sets span chunk
    /// boundaries. Unsupported regions keep advancing after the player leaves.
    ///
    /// # Errors
    /// Reports invalid inputs, disk errors and worker failures. A failed
    /// poll never partially publishes its cut. Earlier releases remain queued.
    pub fn step(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        paint: &TerrainMaterials,
        anchors: &[Anchor],
        loads: &[TerrainLoad],
    ) -> io::Result<DestructionStep> {
        let start = Instant::now();
        self.validate(scene)?;
        if anchors
            .iter()
            .any(|a| !a.center.is_finite() || !a.radius.is_finite() || a.radius < 0.)
        {
            return Err(invalid("invalid destruction anchor"));
        }
        let order = self.order(scene, anchors)?;
        let mut status = DestructionStep::default();
        let mut cx = Tick {
            world,
            scene,
            paint,
            loads,
            budget: self.budget,
            pivot: self.pivot,
            fragment_group: self.fragment_group,
            simultaneous: self.simultaneous,
            out: &mut self.out,
        };
        status.deferred = Self::advance(
            &mut cx,
            anchors,
            &mut self.sites,
            &order,
            &mut self.cursor,
            start,
        )?;

        status.releases = std::mem::take(&mut self.out);
        status.summarize(&self.sites);
        status.elapsed = start.elapsed();
        Ok(status)
    }

    fn advance(
        cx: &mut Tick,
        anchors: &[Anchor],
        sites: &mut [Site],
        order: &[usize],
        cursor: &mut usize,
        start: Instant,
    ) -> io::Result<usize> {
        let mut used: usize = sites.iter().map(|s| s.scan.charge()).sum();
        for (turn, i) in order.iter().copied().enumerate() {
            *cursor = i;
            if cx.budget.time.is_zero() || turn > 0 && start.elapsed() >= cx.budget.time {
                return Ok(order.len() - turn);
            }
            let s = &mut sites[i];
            used -= s.scan.charge();
            // The previous publication can have changed a shared chunk.
            s.check(cx.scene.grid(s.grid).unwrap());
            if !s.scan.active() && !s.select(anchors, cx.budget.retain) {
                continue;
            }
            let result = s.tick(
                cx,
                StructureId(i),
                cx.budget.max_resident_cells.saturating_sub(used),
            );
            if let Err(e) = result {
                s.clear();
                return Err(e);
            }
            used += s.scan.charge();
            *cursor = (i + 1) % sites.len();
        }
        Ok(0)
    }
}

impl DestructionStep {
    fn summarize(&mut self, sites: &[Site]) {
        for s in sites {
            self.resident_cells += s.scan.charge();
            self.resident_models += usize::from(s.model.is_some());
            self.pending += usize::from(s.ongoing || s.scan.active() && s.model.is_none());
            self.blocked += usize::from(s.blocked);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_scene::VoxColor;
    #[test]
    fn pulse_survives_a_stale_cut_until_publication() {
        let mut scene = Scene::new();
        let grid = scene.add_grid(GridTransform::identity());
        scene.grid_mut(grid).unwrap().set_rect(
            IVec3::ZERO,
            IVec3::Z * 5,
            Some(VoxColor::rgb(5, 6, 7)),
        );
        let mut city = Destruction::new(DestructionBudget::default())
            .unwrap()
            .with_simultaneous_failures();
        let stone = MasonryMaterial {
            mass_kg: 0.01,
            compression_n: 500.,
            tension_n: 450.,
        };
        let id = city
            .register_structure(
                &scene,
                grid,
                [IVec3::ZERO, IVec3::Z * 5],
                StructureConfig::new(stone, 5),
            )
            .unwrap();
        let mut world = PhysicsWorld::new(crate::Config::default()).unwrap();
        let paint = TerrainMaterials::default();
        city.apply_force(id, IVec3::ZERO, DVec3::X * 1e6).unwrap();
        let mut retried = false;
        for _ in 0..500 {
            let result = city.step(&mut world, &mut scene, &paint, &[], &[]).unwrap();
            if !retried && city.sites[id.0].cut.is_some() {
                city.wake(id);
                assert_eq!(city.pending_forces(id).len(), 1);
                assert!(city.sites[id.0].damage.is_empty());
                retried = true;
            }
            if !result.releases.is_empty() {
                assert!(retried);
                assert_eq!(result.releases[0].cells, 1);
                assert!(city.pending_forces(id).is_empty());
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("no release");
    }
}
