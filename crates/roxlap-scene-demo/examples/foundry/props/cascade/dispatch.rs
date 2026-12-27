//! One commit per tick across all footings. Keep a batch at the front
//! until it commits. A stale background read can then retry on fresh voxels
//! without losing a command or duplicating already published fragments.
use super::{
    Arcade, AsyncDemolition, ChipLimits, CutMask, FractureAction, Grid, Patch, PhysicsWorld,
    PreparedChips, Scene, Site, TerrainChipping, TerrainDemolition, Works, io, material, spall,
    temple,
};

#[derive(Clone, Copy)]
enum Source {
    Commands(usize),
    Region(usize),
}

pub(super) struct Job {
    source: Source,
    work: AsyncDemolition<PreparedChips>,
}

impl Patch {
    fn cut(&self, grid: &Grid) -> CutMask {
        if self.analysis.is_some() {
            return Vec::new();
        }
        if let Some(mask) = self.remaining.front() {
            return mask.clone();
        }
        if matches!(self.site, Site::Aqueduct(_)) && !self.model.loose().is_empty() {
            return self
                .model
                .loose()
                .iter()
                .map(|&p| (p, FractureAction::Detach(u16::from(material(p.z)))))
                .collect();
        }
        self.cracks(grid)
    }

    fn cracks(&self, grid: &Grid) -> CutMask {
        // At most two spatially distinct cracks. Stacked sections of the same
        // column must see the previous edit first.
        let failed = self.model.bearings().iter().filter(|b| b.damage() >= 1.);
        let rank =
            |a: &&super::Bearing, b: &&super::Bearing| b.utilization.total_cmp(&a.utilization);
        let Some(first) = failed.clone().min_by(rank) else {
            return Vec::new();
        };
        let other = failed
            .filter(|b| (b.peak - first.peak).truncate().length_squared() > 144)
            .min_by(rank);
        let mut mask = Vec::new();
        for b in [Some(first), other].into_iter().flatten() {
            match &self.site {
                Site::Temple(snap) => mask.extend(temple::failure(b, grid, snap)),
                Site::Aqueduct(stone) => mask.extend(spall(b, grid, *stone)),
            }
        }
        mask
    }
}

impl Arcade {
    fn next_cut(&mut self, grid: &Grid) -> Option<(Source, CutMask)> {
        if !self.requests.is_empty() {
            let mask: CutMask = self
                .requests
                .iter()
                .flat_map(|&cut| temple::notch(grid, cut))
                .collect();
            if !mask.is_empty() {
                return Some((Source::Commands(self.requests.len()), mask));
            }
            self.requests.clear();
        }
        for _ in 0..self.patches.len() {
            let i = self.next_patch;
            self.next_patch = (i + 1) % self.patches.len();
            let mask = self.patches[i].cut(grid);
            if !mask.is_empty() {
                return Some((Source::Region(i), mask));
            }
        }
        None
    }

    fn schedule(&mut self, scene: &Scene, works: &Works) -> io::Result<()> {
        let grid = scene.grid(self.grid).unwrap();
        let Some((source, mut mask)) = self.next_cut(grid) else {
            return Ok(());
        };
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
        let work = plan.prepare_async(move |cut, t| batch.falling(&cut.pieces, t));
        self.job = Some(Job { source, work });
        Ok(())
    }

    fn current(&self, job: &Job, scene: &Scene) -> bool {
        // A changed support can be in a different chunk from the fracture.
        let valid = match job.source {
            Source::Commands(_) => true,
            Source::Region(i) => self.patches[i].analysis.is_none(),
        };
        valid && job.work.is_current(scene)
    }

    pub(super) fn dispatch(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        works: &mut Works,
        chips: &TerrainChipping,
    ) -> io::Result<()> {
        if !self
            .job
            .as_ref()
            .is_some_and(|job| self.current(job, scene))
        {
            self.job = None;
            self.schedule(scene, works)?;
        }
        let Some(job) = &mut self.job else {
            return Ok(());
        };
        let Some((cut, prepared)) = job.work.poll(world, scene, &chips.materials, 2048)? else {
            return Ok(());
        };
        let source = self.job.take().unwrap().source;
        let grid = scene.grid_mut(self.grid).unwrap();
        Self::publish(world, works, grid, cut, prepared)?;
        self.committed(source, grid);
        Ok(())
    }

    fn committed(&mut self, source: Source, grid: &mut Grid) {
        match source {
            Source::Commands(count) => {
                self.requests.drain(..count);
            }
            Source::Region(i) => {
                let patch = &mut self.patches[i];
                if let Site::Temple(snap) = &mut patch.site
                    && patch.remaining.pop_front().is_some()
                {
                    snap.released(grid);
                    self.revision = grid.mutation_counter();
                    return;
                }
            }
        }
        self.refresh_geometry(grid);
    }
}
