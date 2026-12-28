//! Staged, all-or-nothing edits for scripted destruction.
mod preparation;
use super::{
    ChipLimits, FractureAction, GridId, IVec3, Plan, Probe, Read, Reads, TerrainFragments,
    TerrainMaterials,
};
use crate::{PhysicsWorld, chips::Loading, invalid};
pub use preparation::AsyncDemolition;
use roxlap_scene::{GridTransform, Scene, SceneInstance, VoxColor, voxel_split};
use std::io;

/// A single grid-local demolition. Submit all cuts through a structure
/// together so that support is checked against the union of their masks.
/// Drop the job to cancel it before it commits.
pub struct TerrainDemolition {
    scene: SceneInstance,
    id: GridId,
    transform: GridTransform,
    limits: ChipLimits,
    mask: Vec<(IVec3, FractureAction)>,
    reads: Option<Reads>,
    loading: Loading,
    plan: Option<Plan>,
    support: fn(IVec3) -> bool,
}

impl TerrainDemolition {
    /// Capture one grid and an explicit mask. The last action at each cell
    /// wins, including `Keep`. Adjacent equal labels form one direct piece.
    /// The caller can consult [`TerrainMaterials::at`] while building the mask.
    /// This does not read geometry or mutate the scene.
    ///
    /// # Errors
    /// Rejects a missing grid or more than [`ChipLimits::cells`] entries,
    /// counting duplicates and empty cells. No prefix is ever applied.
    pub fn new(
        scene: &Scene,
        id: GridId,
        mask: impl IntoIterator<Item = (IVec3, FractureAction)>,
        limits: ChipLimits,
    ) -> io::Result<Self> {
        let grid = scene
            .grid(id)
            .ok_or_else(|| invalid("missing demolition grid"))?;
        let mut cells = Vec::new();
        for (i, (at, action)) in mask.into_iter().enumerate() {
            if i == limits.cells {
                return Err(invalid("demolition mask exceeds cell budget"));
            }
            cells.push((at, action));
        }
        // Stable ordering retains the last action at each coordinate,
        // including a final Keep cancelling an earlier cut.
        cells.sort_by_key(|(at, _)| at.to_array());
        cells.dedup_by(|later, first| {
            if later.0 != first.0 {
                return false;
            }
            first.1 = later.1;
            true
        });
        let mut reads = Reads::default();
        let mask = cells
            .into_iter()
            .filter(|(_, action)| *action != FractureAction::Keep)
            .inspect(|(p, _)| {
                reads.observe(grid, voxel_split(*p).0);
            })
            .collect();
        Ok(Self {
            scene: scene.instance(),
            id,
            transform: grid.transform,
            limits,
            mask,
            reads: Some(reads),
            loading: Loading::default(),
            plan: None,
            support: |_| false,
        })
    }

    /// Stop a search as soon as it reaches a known fixed bearing, e.g. a
    /// foundation layer. Only surviving solid cells are tested.
    #[must_use]
    pub fn with_support(mut self, support: fn(IVec3) -> bool) -> Self {
        self.support = support;
        self
    }

    /// False after commit or when a participating grid or chunk has changed.
    #[must_use]
    pub fn is_current(&self, scene: &Scene) -> bool {
        self.scene == scene.instance()
            && scene.grid(self.id).is_some_and(|g| {
                g.transform == self.transform && self.reads.as_ref().is_some_and(|r| r.current(g))
            })
    }

    /// Expand at most `visits` solid cells in the support search. Direct mask
    /// evaluation and the final commit are separate, unsliced operations.
    /// `None` means more search or an asynchronous archive read is pending.
    /// Keep polling with the same world and material map. Only `Some` changes
    /// the scene and patches collision pages. Empty cuts are successful.
    ///
    /// # Errors
    /// Reports zero visits, stale geometry, a moved grid, a finished job or
    /// a failed read. An error never commits a partial cut.
    pub fn poll(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &TerrainMaterials,
        visits: usize,
    ) -> io::Result<Option<TerrainFragments>> {
        let Some(mut cut) = self.plan_step(world, scene, materials, visits)? else {
            return Ok(None);
        };
        self.commit(world, scene, materials, &mut cut);
        Ok(Some(cut))
    }

    fn commit(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &TerrainMaterials,
        cut: &mut TerrainFragments,
    ) {
        self.reads = None;
        cut.commit(world, scene, self.id, materials, VoxColor::BEDROCK_FALLBACK);
    }

    fn validate(&self, scene: &Scene, visits: usize) -> io::Result<()> {
        if visits == 0 {
            return Err(invalid("expected a positive demolition visit budget"));
        }
        if !self.is_current(scene) {
            return Err(invalid("stale or completed demolition"));
        }
        Ok(())
    }

    fn plan_step(
        &mut self,
        world: &PhysicsWorld,
        scene: &Scene,
        materials: &TerrainMaterials,
        visits: usize,
    ) -> io::Result<Option<TerrainFragments>> {
        self.validate(scene, visits)?;
        let grid = scene.grid(self.id).unwrap();
        let reads = self.reads.as_mut().unwrap();
        if !self.loading.ready()? {
            return Ok(None);
        }
        let mut probe = Probe {
            grid,
            reads,
            id: self.id,
            face: None,
            materials,
            solidity: world.terrain.policy,
            support: self.support,
        };
        match advance(&mut self.plan, &mut probe, &self.mask, self.limits, visits) {
            Err(page) => {
                self.loading.start(page)?;
                Ok(None)
            }
            Ok(false) => Ok(None),
            Ok(true) => Ok(Some(self.plan.take().unwrap().fragments)),
        }
    }
}

fn advance(
    plan: &mut Option<Plan>,
    probe: &mut Probe<'_>,
    mask: &[(IVec3, FractureAction)],
    limits: ChipLimits,
    visits: usize,
) -> Read<bool> {
    if plan.is_none() {
        let mut removed = Vec::new();
        for &(at, action) in mask {
            if probe.solid(at)? {
                removed.push((at, action));
            }
        }
        let mut initial = probe.plan(&removed, limits)?;
        initial.link_boundaries();
        *plan = Some(initial);
    }
    plan.as_mut().unwrap().advance(probe, visits)
}

// Connect the surviving faces of each connected cut in a star. An edge
// crossing a final flood boundary proves that the cut severed a real path.
// Independent notches in two unrelated walls must not uproot both walls.
impl Plan {
    fn link_boundaries(&mut self) {
        if self.rim.is_empty() {
            return;
        }
        let mut seen = std::collections::HashSet::new();
        for &seed in &self.removed {
            if !seen.insert(seed) {
                continue;
            }
            let mut queue = vec![seed];
            let mut first = None;
            while let Some(p) = queue.pop() {
                for q in super::neighbors(p) {
                    if self.removed.contains(&q) && seen.insert(q) {
                        queue.push(q);
                    } else if self.rim.contains(&q.to_array()) {
                        let root = *first.get_or_insert(q);
                        self.links.entry(q).or_default().push(root);
                        self.links.entry(root).or_default().push(q);
                    }
                }
            }
        }
    }
}
