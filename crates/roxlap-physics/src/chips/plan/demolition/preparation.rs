use super::{
    GridTransform, PhysicsWorld, Scene, TerrainDemolition, TerrainFragments, TerrainMaterials, io,
};
use crate::{FractureAction, invalid, worker::Task};
use glam::IVec3;
use roxlap_scene::{Grid, GridId, Solidity};

// Structural solvers already supply a full list of loose cells. Copy only
// the touched resident chunks. A worker can classify, flood and bake these
// without borrowing the live world or reading from the archive.
struct Direct {
    grid: Grid,
    id: GridId,
    mask: Vec<(IVec3, FractureAction)>,
    materials: TerrainMaterials,
    solidity: Solidity,
}

impl Direct {
    fn partition(mut self) -> TerrainFragments {
        self.mask
            .retain(|&(at, _)| super::super::blocks(&self.grid, at, self.solidity));
        let probe = super::Probe {
            reads: &mut super::Reads::default(),
            id: self.id,
            grid: &self.grid,
            materials: &self.materials,
            face: None,
            solidity: self.solidity,
            support: |_| false,
        };
        super::super::partition(&self.mask, |p| probe.voxel(p))
    }
}

type Prepare<T> = Box<dyn FnOnce(&TerrainFragments, GridTransform) -> io::Result<T> + Send>;
type Output<T> = (TerrainFragments, T);

enum Stage<T> {
    Planning(Prepare<T>),
    Preparing(Task<Output<T>>),
    Finished,
}

/// A cut whose fragments are prepared on a background thread before commit.
/// Created by [`TerrainDemolition::prepare_async`]. Dropping the handle cancels
/// publication. A running callback may finish, but its result will be discarded.
pub struct AsyncDemolition<T> {
    job: TerrainDemolition,
    stage: Stage<T>,
    priority: bool,
}

impl TerrainDemolition {
    fn direct_snapshot(
        &mut self,
        world: &PhysicsWorld,
        scene: &Scene,
        materials: &TerrainMaterials,
    ) -> Option<Direct> {
        if self.limits.loose != 0
            || self.mask.len() < 512
            || materials.rubble.contains_key(&self.id)
        {
            return None;
        }
        let source = scene.grid(self.id)?;
        let keys = &self.reads.as_ref()?.0;
        if keys.len() > 8 || keys.values().any(|(_, page)| page.is_some()) {
            return None;
        }
        let (grid, paint) = self.capture_chunks(source, materials, keys.keys().copied());
        Some(Direct {
            grid,
            id: self.id,
            mask: std::mem::take(&mut self.mask),
            materials: paint,
            solidity: world.terrain.policy,
        })
    }

    fn capture_chunks(
        &self,
        source: &Grid,
        materials: &TerrainMaterials,
        keys: impl Iterator<Item = IVec3>,
    ) -> (Grid, TerrainMaterials) {
        let mut grid = Grid::new(self.transform);
        let mut paint = TerrainMaterials::default();
        paint.interiors.clone_from(&materials.interiors);
        if let Some(&id) = materials.defaults.get(&self.id) {
            paint.set_default(self.id, id);
        }
        for at in keys {
            if let Some(chunk) = source.chunks.get(&at) {
                grid.chunks.insert(at, chunk.packed_base());
            }
            let key = (self.id, at);
            if let Some(regions) = materials.regions.get(&key) {
                paint.regions.insert(key, regions.clone());
            }
        }
        (grid, paint)
    }

    /// Prepare collision shapes, CPU models or other application data off-thread.
    /// The callback receives the intact plan and grid transform. It should only
    /// produce data, as changes to the scene can invalidate it at any time.
    /// Configure concurrency with [PhysicsWorld::set_destruction_workers].
    /// Additional jobs retain their plans and retry on subsequent polls.
    #[must_use]
    pub fn prepare_async<T: Send + 'static>(
        self,
        prepare: impl FnOnce(&TerrainFragments, GridTransform) -> io::Result<T> + Send + 'static,
    ) -> AsyncDemolition<T> {
        AsyncDemolition {
            job: self,
            priority: false,
            stage: Stage::Planning(Box::new(prepare)),
        }
    }
}

impl<T: Send + 'static> AsyncDemolition<T> {
    /// Request the reserved player input slot before the first poll.
    /// Priority affects queued preparation only. A running job is never interrupted.
    #[must_use]
    pub fn prioritized(mut self) -> Self {
        self.priority = true;
        self
    }

    /// False for stale, completed or failed preparations.
    #[must_use]
    pub fn is_current(&self, scene: &Scene) -> bool {
        self.job.is_current(scene)
    }

    fn schedule(&mut self, partition: impl FnOnce() -> TerrainFragments + Send + 'static) {
        let Stage::Planning(prepare) = std::mem::replace(&mut self.stage, Stage::Finished) else {
            unreachable!()
        };
        let transform = self.job.transform;
        let mut task = Task::new(move || {
            let cut = partition();
            prepare(&cut, transform).map(|data| (cut, data))
        });
        task.priority = self.priority;
        self.stage = Stage::Preparing(task);
    }

    /// Advance the same support search as [`TerrainDemolition::poll`] without
    /// waiting for the worker. Use the same world and material map throughout.
    /// Only `Some` commits the cut and returns its matching prepared data.
    ///
    /// # Errors
    /// Reports invalid or stale jobs, failed reads, worker or callback errors.
    /// No terrain is carved on error.
    pub fn poll(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        materials: &TerrainMaterials,
        visits: usize,
    ) -> io::Result<Option<(TerrainFragments, T)>> {
        self.job.validate(scene, visits)?;
        if matches!(self.stage, Stage::Planning(_)) {
            if let Some(direct) = self.job.direct_snapshot(world, scene, materials) {
                self.schedule(move || direct.partition());
            } else {
                let Some(cut) = self.job.plan_step(world, scene, materials, visits)? else {
                    return Ok(None);
                };
                self.schedule(move || cut);
            }
        }
        let (mut cut, data) = match self.collect(world) {
            Ok(None) => return Ok(None),
            Ok(Some(output)) => output,
            Err(error) => {
                self.stage = Stage::Finished;
                self.job.reads = None;
                return Err(error);
            }
        };
        self.stage = Stage::Finished;
        self.job.commit(world, scene, materials, &mut cut);
        world.demolition.commits += 1;
        Ok(Some((cut, data)))
    }

    fn collect(&mut self, world: &mut PhysicsWorld) -> io::Result<Option<Output<T>>> {
        let Stage::Preparing(task) = &mut self.stage else {
            return Err(invalid("completed demolition"));
        };
        task.poll_cut(&mut world.demolition)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ChipLimits, Config,
        FractureAction::{Crush, Detach, Keep},
    };
    use glam::IVec3;
    use roxlap_scene::VoxColor;

    #[test]
    fn direct_mask_runs_on_a_worker_then_commits_the_matching_snapshot_once() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let lo = IVec3::new(-8, 0, 1);
        let hi = IVec3::new(7, 7, 9);
        let paint = VoxColor::rgb(2, 3, 4);
        scene.grid_mut(id).unwrap().set_rect(lo, hi, Some(paint));
        let mask = (0..1024).map(|i| (lo + IVec3::new(i % 16, (i / 16) % 8, i / 128), Detach(1)));
        let m = TerrainMaterials::default();
        let mut w = PhysicsWorld::with_paged_terrain(Config::default()).unwrap();
        let here = std::thread::current().id();
        let mut job = TerrainDemolition::new(
            &scene,
            id,
            mask,
            ChipLimits {
                loose: 0,
                cells: 1024,
                ..ChipLimits::default()
            },
        )
        .unwrap()
        .prepare_async(move |cut, _| {
            assert_ne!(here, std::thread::current().id());
            Ok(cut.pieces[0].cells.len())
        });
        let start = std::time::Instant::now();
        loop {
            assert!(scene.grid(id).unwrap().voxel_solid(lo));
            if let Some((cut, n)) = job.poll(&mut w, &mut scene, &m, 1).unwrap() {
                assert_eq!(n, 1024);
                assert_eq!(cut.pieces.len(), 1);
                break;
            }
            assert!(start.elapsed().as_secs() < 5);
            std::thread::yield_now();
        }
        assert!(!scene.grid(id).unwrap().voxel_solid(lo));
        assert!(scene.grid(id).unwrap().voxel_solid(hi));
        assert!(job.poll(&mut w, &mut scene, &m, 1).is_err());
    }

    #[test]
    fn direct_mask_worker_keeps_holes_labels_material_and_source_versions() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let lo = IVec3::new(-8, 0, 3);
        let hi = IVec3::new(7, 7, 10);
        let g = scene.grid_mut(id).unwrap();
        g.set_rect(lo, hi, Some(VoxColor::rgb(3, 4, 5)));
        g.set_voxel(hi, None);
        let mut mask = Vec::new();
        for x in lo.x..=hi.x {
            for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    mask.push((IVec3::new(x, y, z), Detach(u16::from(x >= 0))));
                }
            }
        }
        mask.extend([(lo, Crush), (lo, Keep), (lo + IVec3::Z, Crush)]);
        let mut m = TerrainMaterials::default();
        m.set_default(id, 1);
        m.paint(id, lo, hi.with_x(-1), 2);
        let mut w = PhysicsWorld::new(Config::default()).unwrap();
        let mut job = TerrainDemolition::new(
            &scene,
            id,
            mask,
            ChipLimits {
                loose: 0,
                cells: 1027,
                ..ChipLimits::default()
            },
        )
        .unwrap();
        let direct = job.direct_snapshot(&w, &scene, &m).unwrap();
        scene.grid_mut(id).unwrap().set_voxel(lo + IVec3::X, None);
        assert!(!job.is_current(&scene));
        let cut = direct.partition();
        assert_eq!(cut.dust[0].at, lo + IVec3::Z);
        assert_eq!(cut.pieces.len(), 2);
        assert_eq!(cut.pieces[0].cells.len(), 510);
        assert_eq!(cut.pieces[1].cells.len(), 511);
        assert!(cut.pieces[0].cells.iter().all(|v| v.material == 2));
        assert!(cut.pieces[1].cells.iter().all(|v| v.material == 1));
        assert!(job.poll(&mut w, &mut scene, &m, 1).is_err());
    }
}
