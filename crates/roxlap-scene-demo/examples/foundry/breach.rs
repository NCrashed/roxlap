//! A finite cistern on the far side of the aqueduct. Only committed changes
//! to the foundation grid open cells. Neither the blast key nor the status
//! of the structural solver is an input to water transport.
pub(crate) mod layout;
mod pressure;
mod surface;
use roxlap_fluids::flow::{FULL, FlowFrame, FlowWorker, FluidWorld, Pos, Species, WaterJet};
use roxlap_scene::{Grid, GridId, Scene};
use std::{collections::BTreeMap, io, num::NonZeroUsize, sync::Arc};
use surface::{Page, State};
pub use surface::{Surface, WaterView};

pub(crate) const DOMAIN: u64 = 0x4655_4e44;
enum Command {
    View,
    Step(Vec<Pos>),
    Save,
}

enum Update {
    Flight(Vec<WaterJet>),
    Record(Vec<u8>),
}
type Reply = io::Result<Update>;

// Pressure jets own the upper dam. Only the lower court and its
// excavations can acquire communicating passages under a low roof.
fn survey(w: &mut FluidWorld) {
    w.rebuild_pipes(layout::cells().filter(|p| p[2] >= layout::SILL));
}

fn apply(w: &mut FluidWorld, cmd: Command, jets: &mut Vec<WaterJet>) -> (bool, Reply) {
    match cmd {
        Command::View => (false, Ok(Update::Flight(jets.clone()))),
        Command::Step(holes) => {
            let changed = holes.iter().any(|p| p[2] >= layout::SILL - 1);
            for p in holes {
                if !w.set_open(p, true) {
                    return (false, Err(io::Error::other("blocked sluice cell")));
                }
            }
            if changed {
                survey(w);
            }
            pressure::step(w, jets);
            (true, Ok(Update::Flight(jets.clone())))
        }
        Command::Save => (false, pressure::save(w, jets).map(Update::Record)),
    }
}

struct Stone {
    grid: GridId,
    revision: u64,
    solid: Vec<Pos>,
}

impl Stone {
    fn sample(id: GridId, grid: &Grid, w: &mut FluidWorld, fresh: bool) -> io::Result<Self> {
        let mut solid = Vec::new();
        for p in layout::cells() {
            if layout::blocked(grid, p) {
                solid.push(p);
                if !w.set_open(p, false) {
                    return Err(io::Error::other("saved water overlaps a wall"));
                }
            } else {
                w.set_open(p, true);
                if fresh && layout::full(p) {
                    w.add(p, Species::Water, FULL);
                }
            }
        }
        survey(w);
        Ok(Self {
            grid: id,
            revision: grid.mutation_counter(),
            solid,
        })
    }

    fn holes(&mut self, scene: &Scene) -> Vec<Pos> {
        let grid = scene.grid(self.grid).unwrap();
        let mut holes = Vec::new();
        if self.revision != grid.mutation_counter() {
            self.revision = grid.mutation_counter();
            self.solid.retain(|&p| {
                if layout::blocked(grid, p) {
                    return true;
                }
                holes.push(p);
                false
            });
        }
        holes
    }
}

pub struct Basin {
    stone: Stone,
    worker: FlowWorker<Command, Reply, Page>,
    pages: BTreeMap<Pos, Page>,
    surface: Arc<Surface>,
    phase: bool,
}

impl Basin {
    pub fn new(scene: &Scene, record: Option<&(bool, Vec<u8>)>) -> io::Result<Self> {
        let (id, grid) = scene.grids().next().unwrap();
        let phase = record.is_some_and(|(phase, _)| *phase);
        let (mut world, attachment) = match record {
            None => (FluidWorld::for_grid(DOMAIN), Vec::new()),
            Some((_, bytes)) => {
                FluidWorld::read_checkpoint(bytes.as_slice(), DOMAIN, 1, std::env::temp_dir())?
            }
        };
        let mut jets = pressure::load(&attachment)?;
        world.set_free_fall(true);
        let stone = Stone::sample(id, grid, &mut world, record.is_none())?;
        // At most 3 × 4 resident pages, including the dry outer walks.
        // Allow a full sweep with seams and projection in one grant.
        let worker = FlowWorker::spawn_projected(
            world,
            NonZeroUsize::new(256).unwrap(),
            move |w, cmd| apply(w, cmd, &mut jets),
            surface::project,
        )?;
        let mut this = Self {
            stone,
            worker,
            pages: BTreeMap::new(),
            surface: Arc::default(),
            phase,
        };
        this.submit(Command::View)?;
        this.finish()?;
        Ok(this)
    }

    fn submit(&mut self, cmd: Command) -> io::Result<()> {
        self.worker
            .submit(cmd)
            .map_err(|_| io::Error::other("water worker unavailable"))
    }
    fn accept(&mut self, frame: FlowFrame<Reply, Page>) -> io::Result<Vec<u8>> {
        let dirty = frame.reset || !frame.pages.is_empty();
        let tick = frame.tick;
        match frame.apply_to(&mut self.pages)? {
            Update::Record(record) => Ok(record),
            Update::Flight(jets) => {
                if dirty || !jets.is_empty() || self.state().airborne > 0 {
                    self.surface = Arc::new(Surface::collect(&self.pages, jets, tick));
                }
                Ok(Vec::new())
            }
        }
    }
    fn finish(&mut self) -> io::Result<Vec<u8>> {
        let frame = self.worker.wait()?;
        self.accept(frame)
    }
    /// Physics advances at 60 Hz. Keep at most one water request in flight.
    /// The live host never waits for it. Replays consume exactly one per pair.
    pub fn advance(&mut self, scene: &Scene, live: bool) -> io::Result<()> {
        if let Some(frame) = self.worker.poll()? {
            self.accept(frame)?;
        }
        self.phase = !self.phase;
        if !self.phase && !self.worker.busy() {
            let holes = self.stone.holes(scene);
            self.submit(Command::Step(holes))?;
            if !live {
                self.finish()?;
            }
        }
        Ok(())
    }
    pub fn save(&mut self) -> io::Result<(bool, Vec<u8>)> {
        if self.worker.busy() {
            self.finish()?;
        }
        self.submit(Command::Save)?;
        Ok((self.phase, self.finish()?))
    }
    pub fn surface(&self) -> Arc<Surface> {
        self.surface.clone()
    }
    pub fn state(&self) -> State {
        self.surface.state
    }
}

#[cfg(test)]
mod tests;
