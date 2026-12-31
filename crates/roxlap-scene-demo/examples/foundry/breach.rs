//! A finite cistern on the far side of the aqueduct. Only committed changes
//! to the foundation grid open cells. Neither the blast key nor the status
//! of the structural solver is an input to water transport.
mod current;
pub(crate) mod layout;
mod obstacles;
mod pressure;
mod surface;
use current::{Field, Flux};
use obstacles::{Cells, Obstacles, Push, Solid};
use roxlap_fluids::flow::{FULL, FlowFrame, FlowWorker, FluidWorld, Pos, Species, WaterJet};
use roxlap_physics::{BodyId, BodyState, PhysicsWorld, VoxelShape};
use roxlap_scene::{Grid, GridId, Scene};
use std::{collections::BTreeMap, io, num::NonZeroUsize, sync::Arc};
use surface::{Page, State};
pub use surface::{Surface, WaterView};

pub(crate) const DOMAIN: u64 = 0x4655_4e44;
enum Command {
    View(Flux),
    Step(Vec<Pos>, Vec<Solid>),
    Save(Flux),
}

enum Update {
    Flight(Vec<WaterJet>, Flux, Arc<Cells>, Vec<Push>),
    Record(Vec<u8>),
}
type Reply = io::Result<Update>;

// Pressure jets own the upper dam. Only the lower court and its
// excavations can acquire communicating passages under a low roof.
fn survey(w: &mut FluidWorld) {
    w.rebuild_passages(layout::cells().filter(|p| p[2] >= layout::SILL));
}

#[derive(Default)]
struct Driver {
    jets: Vec<WaterJet>,
    solids: Obstacles,
}

impl Driver {
    fn frame(&self, flow: Flux, pushes: Vec<Push>) -> Update {
        Update::Flight(self.jets.clone(), flow, self.solids.mask.clone(), pushes)
    }

    fn apply(&mut self, w: &mut FluidWorld, cmd: Command) -> (bool, Reply) {
        match cmd {
            Command::View(flow) => (false, Ok(self.frame(flow, Vec::new()))),
            Command::Step(holes, bodies) => {
                let result = self.step(w, holes, &bodies);
                (result.is_ok(), result)
            }
            Command::Save(flow) => (
                false,
                pressure::save(w, &self.jets, &flow).map(Update::Record),
            ),
        }
    }

    fn step(&mut self, w: &mut FluidWorld, holes: Vec<Pos>, bodies: &[Solid]) -> Reply {
        if !holes.is_empty() {
            self.solids.without_mask(w, |w| open_holes(w, holes))?;
        }
        let mut hits = self.solids.update(w, bodies, &mut self.jets)?;
        hits.extend(pressure::step(w, &mut self.jets));
        Ok(self.frame(Flux::default(), self.solids.pushes(hits)))
    }
}

fn open_holes(w: &mut FluidWorld, holes: Vec<Pos>) -> io::Result<()> {
    let changed = holes.iter().any(|p| p[2] >= layout::SILL - 1);
    for p in holes {
        if !w.set_open(p, true) {
            return Err(io::Error::other("blocked sluice cell"));
        }
    }
    if changed {
        survey(w);
    }
    Ok(())
}

struct Stone {
    grid: GridId,
    revision: u64,
    solid: Vec<Pos>,
}

impl Stone {
    fn sample(id: GridId, grid: &Grid, w: &mut FluidWorld, fresh: bool) -> io::Result<Self> {
        let mut solid = Vec::new();
        for p in layout::domain() {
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

// Fork includes the first well, so it wins when two inputs arrive in one step.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Gallery {
    Well,
    Fork,
}

pub struct Basin {
    stone: Stone,
    worker: FlowWorker<Command, Reply, Page>,
    pages: BTreeMap<Pos, Page>,
    surface: Arc<Surface>,
    phase: bool,
    flux: Flux,
    field: Field,
    pushes: Vec<Push>,
}

fn worker(world: FluidWorld, mut driver: Driver) -> io::Result<FlowWorker<Command, Reply, Page>> {
    // Twelve court pages and two pages of headroom under the rim.
    // Allow a full sweep with seams and projection in one grant.
    FlowWorker::spawn_projected_with_flow(
        world,
        NonZeroUsize::new(256).unwrap(),
        move |w, cmd| driver.apply(w, cmd),
        surface::project,
        |reply, a, b, n| {
            if let Ok(Update::Flight(_, flow, ..)) = reply {
                flow.record(a, b, n);
            }
        },
    )
}

impl Basin {
    pub fn cut_gallery(&self, scene: &mut Scene, gallery: Gallery) {
        layout::cut_gallery(scene.grid_mut(self.stone.grid).unwrap(), gallery);
    }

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
        let solids = Obstacles::restore(&world);
        let stone =
            solids.without_mask(&mut world, |w| Stone::sample(id, grid, w, record.is_none()))?;
        let worker = worker(world, Driver { jets, solids })?;
        let mut this = Self {
            stone,
            worker,
            pages: BTreeMap::new(),
            surface: Arc::default(),
            phase,
            field: Field::default(),
            pushes: Vec::new(),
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
            Update::Flight(jets, flow, mask, pushes) => {
                self.pushes.extend(pushes);
                self.publish(dirty, jets, flow, tick, &mask);
                Ok(Vec::new())
            }
        }
    }
    fn publish(&mut self, dirty: bool, jets: Vec<WaterJet>, flow: Flux, tick: u64, mask: &Cells) {
        let changed = dirty || !jets.is_empty() || self.surface.has_jets();
        if changed {
            let mut surface = Surface::collect(&self.pages, jets, tick);
            surface.prepare(&mut self.field, &flow, mask);
            self.surface = Arc::new(surface);
        } else if self.flux != flow {
            self.surface.refresh_field(&mut self.field, &flow, mask);
        }
        self.flux = flow;
    }
    fn finish(&mut self) -> io::Result<Vec<u8>> {
        let frame = self.worker.wait()?;
        self.accept(frame)
    }
    #[cfg(test)]
    pub fn advance(&mut self, scene: &Scene, live: bool) -> io::Result<()> {
        self.advance_with_solids(scene, live, std::iter::empty())
    }

    /// Physics advances at 60 Hz. Keep at most one water request in flight.
    /// The live host never waits for it. Replays consume exactly one per pair.
    pub fn advance_world<'a>(
        &mut self,
        scene: &Scene,
        live: bool,
        world: &mut PhysicsWorld,
        solids: impl Iterator<Item = roxlap_physics::BuoyantVoxels<'a>>,
    ) -> io::Result<()> {
        let bodies = solids.filter_map(|solid| {
            world
                .body(solid.body)
                .map(|state| (solid.body, state, solid.shape))
        });
        self.advance_with_solids(scene, live, bodies)?;
        self.push_bodies(world)
    }

    fn advance_with_solids<'a>(
        &mut self,
        scene: &Scene,
        live: bool,
        bodies: impl Iterator<Item = (BodyId, BodyState, &'a VoxelShape)>,
    ) -> io::Result<()> {
        if let Some(frame) = self.worker.poll()? {
            self.accept(frame)?;
        }
        self.phase = !self.phase;
        if !self.phase && !self.worker.busy() {
            let holes = self.stone.holes(scene);
            let solids = bodies
                .filter(|(_, body, _)| !body.suspended)
                .map(|(id, body, shape)| Solid {
                    id,
                    position: body.position,
                    rotation: body.rotation,
                    shape: shape.clone(),
                })
                .collect();
            self.submit(Command::Step(holes, solids))?;
            if !live {
                self.finish()?;
            }
        }
        Ok(())
    }
    fn push_bodies(&mut self, world: &mut PhysicsWorld) -> io::Result<()> {
        self.pushes.drain(..).try_for_each(|push| push.apply(world))
    }

    pub fn save_world(&mut self, world: &mut PhysicsWorld) -> io::Result<(bool, Vec<u8>)> {
        let record = self.save()?;
        self.push_bodies(world)?;
        Ok(record)
    }

    fn save(&mut self) -> io::Result<(bool, Vec<u8>)> {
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
