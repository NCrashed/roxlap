//! Keep each region's front batch until commit. Independent chunks can
//! prepare together, but only the simulation thread publishes an edit.
//! An obsolete result leaves the source queue intact for a fresh attempt.
use super::{
    Arcade, AsyncDemolition, ChipLimits, CutMask, FractureAction, Grid, IVec3, Patch, PhysicsWorld,
    PreparedChips, Scene, Site, TerrainChipping, TerrainDemolition, Works, io, material, spall,
    temple, voxel_split,
};

#[derive(Clone, Copy)]
enum Source {
    Commands(usize),
    Paving,
    Region(usize),
}

pub(super) struct Job {
    source: Source,
    work: AsyncDemolition<PreparedChips>,
    chunks: Vec<IVec3>,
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

impl Job {
    fn current(&self, scene: &Scene, patches: &[Patch]) -> bool {
        // A missing support may be in a different chunk from the cut.
        let valid = match self.source {
            Source::Commands(_) | Source::Paving => true,
            Source::Region(i) => patches[i].analysis.is_none(),
        };
        valid && self.work.is_current(scene)
    }

    fn overlaps(&self, chunks: &[IVec3]) -> bool {
        chunks.iter().any(|at| self.chunks.contains(at))
    }
}

fn footprint(mask: &CutMask) -> Vec<IVec3> {
    // Structural batches have no support flood. Only mask chunks are read.
    let mut chunks = Vec::new();
    for &(p, _) in mask {
        let at = voxel_split(p).0;
        if !chunks.contains(&at) {
            chunks.push(at);
        }
    }
    chunks
}

impl Arcade {
    fn enqueue(
        &mut self,
        scene: &Scene,
        works: &Works,
        source: Source,
        mut mask: CutMask,
    ) -> io::Result<()> {
        self.ornaments
            .include(scene.grid(self.grid).unwrap(), &mut mask);
        let chunks = footprint(&mask);
        let player = matches!(source, Source::Commands(_));
        if player {
            // A user cut takes precedence. The displaced batches stay at
            // the front of their own queues until geometry is re-evaluated.
            self.jobs.retain(|job| !job.overlaps(&chunks));
        } else if self.jobs.iter().any(|job| job.overlaps(&chunks)) {
            return Ok(());
        }
        // The solver has already classified the unsupported cells.
        let limits = ChipLimits {
            cells: mask.len(),
            loose: 0,
            ..ChipLimits::default()
        };
        let plan = TerrainDemolition::new(scene, self.grid, mask, limits)?;
        let batch = works.chip_batch(works.backend);
        let work = plan.prepare_async(move |cut, t| batch.falling(&cut.pieces, t));
        if player {
            self.jobs.push_front(Job {
                source,
                work: work.prioritized(),
                chunks,
            });
        } else {
            self.jobs.push_back(Job {
                source,
                work,
                chunks,
            });
        }
        Ok(())
    }

    fn commands(&mut self, scene: &Scene, works: &Works) -> io::Result<()> {
        if self.requests.is_empty()
            || self
                .jobs
                .iter()
                .any(|j| matches!(j.source, Source::Commands(_)))
        {
            return Ok(());
        }
        let grid = scene.grid(self.grid).unwrap();
        let mask: CutMask = self
            .requests
            .iter()
            .flat_map(|&cut| temple::notch(grid, cut))
            .collect();
        if mask.is_empty() {
            self.finish_commands(self.requests.len());
            return Ok(());
        }
        self.enqueue(scene, works, Source::Commands(self.requests.len()), mask)
    }

    fn paving(&mut self, scene: &Scene, works: &Works) -> io::Result<()> {
        let Some(wave) = &mut self.wave else {
            return Ok(());
        };
        if !wave.ready() || self.jobs.iter().any(|j| matches!(j.source, Source::Paving)) {
            return Ok(());
        }
        let mask = wave.mask();
        self.enqueue(scene, works, Source::Paving, mask)
    }

    fn schedule(&mut self, scene: &Scene, works: &Works, width: usize) -> io::Result<()> {
        self.jobs.retain(|j| j.current(scene, &self.patches));
        self.commands(scene, works)?;
        self.paving(scene, works)?;
        // Building each direct mask also costs simulation time. Admit at
        // most two new regional masks per tick, even on a wide worker pool.
        let limit = width.min(self.jobs.len() + 2);
        let start = self.next_patch;
        for offset in 0..self.patches.len() {
            if self.jobs.len() >= limit {
                break;
            }
            let i = (start + offset) % self.patches.len();
            if self
                .jobs
                .iter()
                .any(|j| matches!(j.source, Source::Region(r) if r == i))
            {
                continue;
            }
            let mask = self.patches[i].cut(scene.grid(self.grid).unwrap());
            if !mask.is_empty() {
                let previous = self.jobs.len();
                self.enqueue(scene, works, Source::Region(i), mask)?;
                if self.jobs.len() > previous {
                    self.next_patch = (i + 1) % self.patches.len();
                }
            }
        }
        Ok(())
    }

    pub(super) fn dispatch(
        &mut self,
        world: &mut PhysicsWorld,
        scene: &mut Scene,
        works: &mut Works,
        chips: &TerrainChipping,
    ) -> io::Result<()> {
        self.schedule(scene, works, world.destruction_workers())?;
        for _ in 0..self.jobs.len() {
            let mut job = self.jobs.pop_front().unwrap();
            // The previous commit may have removed a remote support.
            if !job.current(scene, &self.patches) {
                continue;
            }
            let Some((cut, prepared)) = job.work.poll(world, scene, &chips.materials, 2048)? else {
                self.jobs.push_back(job);
                continue;
            };
            let grid = scene.grid_mut(self.grid).unwrap();
            let first = works.props.len();
            Self::publish(world, works, grid, cut, prepared)?;
            if self.wave.is_some() && matches!(job.source, Source::Region(_)) {
                super::wave::shake(world, &works.props[first..])?;
            }
            self.committed(job.source, grid);
        }
        Ok(())
    }

    fn finish_commands(&mut self, count: usize) {
        if self
            .requests
            .drain(..count)
            .any(|c| c == temple::Cut::Collapse)
        {
            self.start_wave();
        }
    }

    fn committed(&mut self, source: Source, grid: &mut Grid) {
        match source {
            Source::Commands(count) => self.finish_commands(count),
            Source::Paving => self.wave.as_mut().unwrap().advance(),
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
