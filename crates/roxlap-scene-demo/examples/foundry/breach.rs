//! A finite cistern on the far side of the aqueduct. Only committed changes
//! to the foundation grid open cells. Neither the blast key nor the status
//! of the structural solver is an input to water transport.
mod current;
pub(crate) mod layout;
mod pressure;
mod surface;
use current::{Field, Flux};
use roxlap_fluids::flow::{FULL, FlowFrame, FlowWorker, FluidWorld, Pos, Species, WaterJet};
use roxlap_scene::{Grid, GridId, Scene};
use std::{collections::BTreeMap, io, num::NonZeroUsize, sync::Arc};
use surface::{Page, State};
pub use surface::{Surface, WaterView};

pub(crate) const DOMAIN: u64 = 0x4655_4e44;
enum Command {
    View(Flux),
    Step(Vec<Pos>),
    Save(Flux),
}

enum Update {
    Flight(Vec<WaterJet>, Flux),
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
        Command::View(flow) => (false, Ok(Update::Flight(jets.clone(), flow))),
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
            (true, Ok(Update::Flight(jets.clone(), Flux::default())))
        }
        Command::Save(flow) => (false, pressure::save(w, jets, &flow).map(Update::Record)),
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
    flux: Flux,
    field: Field,
}

fn worker(
    world: FluidWorld,
    mut jets: Vec<WaterJet>,
) -> io::Result<FlowWorker<Command, Reply, Page>> {
    // At most 3 × 4 resident pages, including the dry outer walks.
    // Allow a full sweep with seams and projection in one grant.
    FlowWorker::spawn_projected_with_flow(
        world,
        NonZeroUsize::new(256).unwrap(),
        move |w, cmd| apply(w, cmd, &mut jets),
        surface::project,
        |reply, a, b, n| {
            if let Ok(Update::Flight(_, flow)) = reply {
                flow.record(a, b, n);
            }
        },
    )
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
        let (jets, flux) = pressure::load(&attachment)?;
        world.set_free_fall(true);
        let stone = Stone::sample(id, grid, &mut world, record.is_none())?;
        let worker = worker(world, jets)?;
        let mut this = Self {
            stone,
            worker,
            pages: BTreeMap::new(),
            surface: Arc::default(),
            phase,
            field: Field::default(),
            flux: Flux::default(),
        };
        this.submit(Command::View(flux))?;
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
            Update::Flight(jets, flow) => {
                self.publish(dirty, jets, flow, tick);
                Ok(Vec::new())
            }
        }
    }
    fn publish(&mut self, dirty: bool, jets: Vec<WaterJet>, flow: Flux, tick: u64) {
        let changed = dirty || !jets.is_empty() || self.surface.has_jets();
        if changed {
            self.surface = Arc::new(Surface::collect(&self.pages, jets, tick));
        }
        if changed || self.flux != flow {
            self.surface.refresh_field(&mut self.field, &flow);
        }
        self.flux = flow;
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
        self.submit(Command::Save(self.flux.clone()))?;
        Ok((self.phase, self.finish()?))
    }
    pub fn sample(&self, point: glam::DVec3) -> Option<roxlap_physics::WaterColumn> {
        self.field.sample(point)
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
