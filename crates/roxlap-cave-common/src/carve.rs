//! Carving craters, and finding the rock they cut loose.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread;

use glam::IVec3;
use roxlap_core::ESTNORMRAD;
use roxlap_formats::vxl::Vxl;
use roxlap_scene::islands::{DEFAULT_ISLAND_BUDGET, Island, detect_islands};
use roxlap_scene::{BakeLight, BakeMode, Grid, GridTransform, SpanOp, VoxColor};

use crate::world::MIP_LEVELS;

/// Radius of a crater in voxels.
const CRATER_RADIUS: u32 = 4;
/// Colour of rock a crater exposes: scorched, dark brown.
const CRATER_COLOR: VoxColor = VoxColor(0x8050_3018);

/// Carves craters into the cave, either at once or on a worker thread.
///
/// A worker takes the cost of relighting and rebuilding mips out of the
/// frame. It carves a copy of the chunk, and the game swaps the
/// result in a few frames later. Browsers have no threads to spawn this way
/// and carve at once.
#[derive(Debug)]
pub struct Carver {
    pending: Vec<IVec3>,
    /// Whether rock that lost its support falls.
    crumble: bool,
    worker: Option<Worker>,
}

#[derive(Debug)]
struct Worker {
    jobs: Sender<Job>,
    results: Receiver<Carved>,
    /// At most one job runs at a time, since each starts from the result of
    /// the one before.
    busy: bool,
    /// Which cave is loaded. A result for an older one is dropped.
    epoch: u64,
}

struct Job {
    chunk: Vxl,
    lights: Vec<BakeLight>,
    impacts: Vec<IVec3>,
    crumble: bool,
    epoch: u64,
}

struct Carved {
    chunk: Vxl,
    islands: Vec<Island>,
    epoch: u64,
}

impl Carver {
    /// Carve within the frame.
    #[must_use]
    pub fn inline(crumble: bool) -> Self {
        Self {
            pending: Vec::new(),
            crumble,
            worker: None,
        }
    }

    /// Carve on a new thread, which ends when the carver is dropped.
    ///
    /// # Panics
    ///
    /// Panics if the thread can't be started.
    #[must_use]
    pub fn background(crumble: bool) -> Self {
        let (jobs, job_queue) = channel::<Job>();
        let (result_queue, results) = channel();
        thread::Builder::new()
            .name("cave-carve".to_owned())
            .spawn(move || {
                for job in job_queue {
                    if result_queue.send(job.run()).is_err() {
                        break;
                    }
                }
            })
            .expect("start the carve thread");
        Self {
            worker: Some(Worker {
                jobs,
                results,
                busy: false,
                epoch: 0,
            }),
            ..Self::inline(crumble)
        }
    }

    /// Carve craters at these voxels soon.
    pub(crate) fn enqueue(&mut self, impacts: &[IVec3]) {
        self.pending.extend_from_slice(impacts);
    }

    /// Forget all craters that aren't in the grid yet, because the cave was
    /// replaced.
    pub(crate) fn reset(&mut self) {
        self.pending.clear();
        if let Some(worker) = &mut self.worker {
            worker.epoch += 1;
        }
    }

    /// Put finished craters into the grid and start on the waiting ones.
    /// Returns the rock they cut loose, which is no longer in the grid.
    pub(crate) fn pump(&mut self, grid: &mut Grid) -> Vec<Island> {
        let Some(worker) = &mut self.worker else {
            let impacts = std::mem::take(&mut self.pending);
            return carve(grid, &impacts, self.crumble);
        };

        let mut islands = Vec::new();
        if let Ok(carved) = worker.results.try_recv() {
            worker.busy = false;
            if carved.epoch == worker.epoch {
                *grid.ensure_chunk(IVec3::ZERO) = carved.chunk;
                grid.bump_chunk_version(IVec3::ZERO);
                islands = carved.islands;
            }
        }
        if !worker.busy
            && !self.pending.is_empty()
            && let Some(chunk) = grid.chunk(IVec3::ZERO)
        {
            let job = Job {
                chunk: chunk.clone(),
                lights: grid.bake_lights.clone(),
                impacts: std::mem::take(&mut self.pending),
                crumble: self.crumble,
                epoch: worker.epoch,
            };
            worker.busy = worker.jobs.send(job).is_ok();
        }
        islands
    }
}

impl Job {
    fn run(self) -> Carved {
        let mut grid = Grid::new(GridTransform::identity());
        grid.bake_lights = self.lights;
        grid.chunks.insert(IVec3::ZERO, self.chunk);
        let islands = carve(&mut grid, &self.impacts, self.crumble);
        let chunk = grid.chunks.remove(&IVec3::ZERO);
        Carved {
            chunk: chunk.expect("the chunk was inserted above"),
            islands,
            epoch: self.epoch,
        }
    }
}

/// Carve a crater at every impact and take out the rock that lost its
/// support, then relight the edited part and rebuild its mips.
fn carve(grid: &mut Grid, impacts: &[IVec3], crumble: bool) -> Vec<Island> {
    if impacts.is_empty() {
        return Vec::new();
    }
    for &hit in impacts {
        grid.set_sphere_with_colfunc(hit, CRATER_RADIUS, SpanOp::Carve, |_, _, _| CRATER_COLOR);
    }

    let reach = IVec3::splat(CRATER_RADIUS as i32);
    let mut islands = Vec::new();
    if crumble {
        for &hit in impacts {
            for island in detect_islands(grid, hit - reach, hit + reach, DEFAULT_ISLAND_BUDGET) {
                // At once, so that the next impact can't find it again.
                island.extract(grid, BakeMode::PointLights);
                islands.push(island);
            }
        }
    }

    let (mut lo, mut hi) = (IVec3::MAX, IVec3::MIN);
    for &hit in impacts {
        grid.bake_bbox(hit - reach, hit + reach, BakeMode::PointLights);
        lo = lo.min(hit - reach);
        hi = hi.max(hit + reach);
    }
    for island in &islands {
        lo = lo.min(island.bbox.0);
        hi = hi.max(island.bbox.1);
    }
    // Relighting reaches a little past the edit.
    let pad = IVec3::splat(ESTNORMRAD);
    (lo, hi) = (lo - pad, hi + pad);
    if let Some(chunk) = grid.chunk_mut(IVec3::ZERO) {
        chunk.remip_bbox(lo.x, lo.y, hi.x, hi.y, MIP_LEVELS);
    }
    grid.bump_chunk_version(IVec3::ZERO);
    islands
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    const ROCK: VoxColor = VoxColor(0x80B0_8040);

    /// Pillars down to the bedrock at these x, joined by a beam at z = 100
    /// that ends at `end`.
    fn beam(pillars: &[i32], end: i32) -> Grid {
        let mut grid = Grid::new(GridTransform::identity());
        for &x in pillars {
            let (top, bottom) = (IVec3::new(x, 10, 100), IVec3::new(x, 10, 255));
            grid.set_rect(top, bottom, Some(ROCK));
        }
        let (from, to) = (IVec3::new(10, 10, 100), IVec3::new(end, 10, 100));
        grid.set_rect(from, to, Some(ROCK));
        grid
    }

    /// Pump until nothing is queued or running.
    fn finish(carver: &mut Carver, grid: &mut Grid) -> Vec<Island> {
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut islands = Vec::new();
        loop {
            islands.extend(carver.pump(grid));
            if carver.pending.is_empty() && !carver.worker.as_ref().is_some_and(|w| w.busy) {
                return islands;
            }
            assert!(Instant::now() < deadline, "the worker is stuck");
            thread::yield_now();
        }
    }

    fn carvers(crumble: bool) -> [Carver; 2] {
        [Carver::inline(crumble), Carver::background(crumble)]
    }

    fn solid(grid: &Grid, x: i32) -> bool {
        grid.voxel_solid(IVec3::new(x, 10, 100))
    }

    #[test]
    fn a_cut_beam_falls() {
        for mut carver in carvers(true) {
            let mut grid = beam(&[10], 30);
            // Removes x from 12 to 20.
            carver.enqueue(&[IVec3::new(16, 10, 100)]);
            let islands = finish(&mut carver, &mut grid);
            assert_eq!(islands.len(), 1);
            let mut xs: Vec<i32> = islands[0].voxels.iter().map(|(v, _)| v.x).collect();
            xs.sort_unstable();
            assert_eq!(xs, (21..=30).collect::<Vec<_>>());
            assert!(solid(&grid, 11));
            assert!((12..=30).all(|x| !solid(&grid, x)));
        }
    }

    /// Both craters see the same loose piece, but only one of it falls.
    #[test]
    fn a_piece_between_two_craters_falls_once() {
        for mut carver in carvers(true) {
            let mut grid = beam(&[10, 31], 31);
            carver.enqueue(&[IVec3::new(15, 10, 100), IVec3::new(26, 10, 100)]);
            let islands = finish(&mut carver, &mut grid);
            assert_eq!(islands.len(), 1);
            assert_eq!(islands[0].voxels.len(), 2);
        }
    }

    #[test]
    fn loose_rock_stays_without_crumbling() {
        for mut carver in carvers(false) {
            let mut grid = beam(&[10], 30);
            carver.enqueue(&[IVec3::new(16, 10, 100)]);
            assert!(finish(&mut carver, &mut grid).is_empty());
            assert!(!solid(&grid, 16) && solid(&grid, 25));
        }
    }

    /// A crater for a cave that was replaced must not bring the old cave
    /// back. The next job waits for it, since it has to start from the
    /// result of every job before.
    #[test]
    fn a_late_result_for_an_old_cave_is_dropped() {
        // The test plays the worker, to control when results arrive.
        let (jobs, job_queue) = channel::<Job>();
        let (result_queue, results) = channel();
        let mut carver = Carver::inline(true);
        carver.worker = Some(Worker {
            jobs,
            results,
            busy: false,
            epoch: 0,
        });
        let mut old = beam(&[10, 60], 60);
        carver.enqueue(&[IVec3::new(50, 10, 100)]);
        carver.pump(&mut old);

        carver.reset();
        let mut grid = beam(&[10, 60], 60);
        carver.enqueue(&[IVec3::new(20, 10, 100)]);
        carver.pump(&mut grid);
        let old_job = job_queue.try_recv().unwrap();
        assert!(job_queue.try_recv().is_err(), "two jobs at once");

        result_queue.send(old_job.run()).unwrap();
        carver.pump(&mut grid);
        assert!(solid(&grid, 50), "the old cave is back");
        let job = job_queue.try_recv().unwrap();
        result_queue.send(job.run()).unwrap();
        carver.pump(&mut grid);
        assert!(!solid(&grid, 20) && solid(&grid, 50));
    }

    #[test]
    fn waiting_craters_are_dropped_with_their_cave() {
        for mut carver in carvers(true) {
            carver.enqueue(&[IVec3::new(16, 10, 100)]);
            carver.reset();
            let mut grid = beam(&[10], 30);
            assert!(finish(&mut carver, &mut grid).is_empty());
            assert!(solid(&grid, 16));
        }
    }

    /// Every column of the cave at every mip level.
    fn columns(grid: &Grid) -> Vec<&[u8]> {
        let chunk = grid.chunk(IVec3::ZERO).unwrap();
        let column = |mip, i| chunk.column_data_for_mip(mip, i);
        (0..MIP_LEVELS)
            .flat_map(|mip| (0..(128 >> mip) * (128 >> mip)).map(move |i| column(mip, i)))
            .collect()
    }

    /// Relighting and mips cover the whole edit: the same as doing them
    /// from scratch.
    #[test]
    fn a_carved_cave_is_lit_like_a_new_one() {
        // The crater cuts off the end of the beam at the lower x.
        let mut grid = beam(&[60], 30);
        grid.set_rect(IVec3::new(30, 10, 100), IVec3::new(60, 10, 100), Some(ROCK));
        grid.set_rect(IVec3::new(0, 0, 104), IVec3::new(127, 127, 110), Some(ROCK));
        grid.bake_lights.push(BakeLight {
            pos: glam::Vec3::new(40.0, 14.0, 98.0),
            radius: 32.0,
            strength: 6000.0,
        });
        grid.set_rect(IVec3::new(10, 10, 100), IVec3::new(29, 10, 100), None);
        grid.bake(BakeMode::PointLights);
        let chunk = grid.chunk_mut(IVec3::ZERO).unwrap();
        chunk.generate_mips(MIP_LEVELS);
        let before = chunk.clone();
        let lights = grid.bake_lights.clone();

        for mut carver in carvers(true) {
            let mut grid = Grid::new(GridTransform::identity());
            grid.bake_lights.clone_from(&lights);
            *grid.ensure_chunk(IVec3::ZERO) = before.clone();
            carver.enqueue(&[IVec3::new(50, 10, 100), IVec3::new(100, 100, 104)]);
            let islands = finish(&mut carver, &mut grid);
            assert_eq!(islands.len(), 1);
            assert_eq!(islands[0].bbox.0.x, 30);

            let mut fresh = Grid::new(GridTransform::identity());
            fresh.bake_lights.clone_from(&lights);
            *fresh.ensure_chunk(IVec3::ZERO) = grid.chunk(IVec3::ZERO).unwrap().clone();
            fresh.bake(BakeMode::PointLights);
            let chunk = fresh.chunk_mut(IVec3::ZERO).unwrap();
            chunk.generate_mips(MIP_LEVELS);
            let differs = columns(&grid)
                .iter()
                .zip(columns(&fresh))
                .position(|(a, b)| *a != b);
            assert_eq!(differs, None);
        }
    }
}
