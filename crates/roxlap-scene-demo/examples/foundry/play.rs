//! Shared simulation for the window and the headless traversal tests.
mod benchmark;
mod save;
mod swim;
pub use benchmark::bench_demolition;

use crate::{
    architecture,
    props::{
        Kind, Works,
        cascade::{Arcade, Cut},
        city::{City, people::Grip},
    },
    quarry::Selection,
};
use glam::DVec3;
use roxlap_core::Camera;
use roxlap_physics::{
    Anchor, Attachment, Body, BodyId, Config, Hit, Impacts, Joint, JointId, PhysicsWorld, Shape,
    TerrainChipping, WalkerDrive,
};
use roxlap_scene::Scene;
use std::io;

const MASS: f64 = 72.;
const START: DVec3 = DVec3::new(-143., 0., 146.);
pub const SCALE: f64 = 16.;
pub(crate) const DEBRIS_STREAM: roxlap_physics::DebrisConfig = roxlap_physics::DebrisConfig {
    prefetch: 2. * SCALE,
    retain: 4. * SCALE,
    max_in_flight: 4,
};
const HALF_HEIGHT: f64 = 14.;
const REACH: f64 = 5. * SCALE;

#[derive(Clone, Copy, Default)]
pub struct Controls {
    pub forward: f64,
    pub right: f64,
    pub jump: bool,
    pub swim: f64,
    pub release: bool,
    pub terrain: TerrainActions,
    pub push: f64,
}

#[derive(Clone, Copy, Default)]
pub struct TerrainActions {
    pub demolish: bool,
    pub gallery: Option<crate::breach::Gallery>,
}

#[derive(Clone, Copy)]
enum Handle {
    Rigid(JointId),
    Resident(Grip),
}

#[derive(Clone, Copy)]
struct Drag {
    handle: Handle,
    depth: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Strike {
    pub at: DVec3,
    pub gain: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize, Debug)]
pub enum Location {
    Foundry,
    Aqueduct,
    Temple,
    City,
    Breach,
    Flood,
    Dune,
}

pub(super) fn flood_street() -> bool {
    std::env::args().any(|a| a == "--flood-street")
}

impl Location {
    // The solar disc crosses z=-1. This is authored stone at the bottom
    // of the upper chunk. Treat that row identically for drawing and cuts.
    pub fn solidity(self) -> roxlap_scene::Solidity {
        roxlap_scene::Solidity {
            bedrock_blocks: self == Self::Temple,
            ..Default::default()
        }
    }

    pub fn selected() -> Option<Self> {
        std::env::args().find_map(|arg| match arg.as_str() {
            "--temple" | "--colonnade" | "--gate" | "--collapse" => Some(Self::Temple),
            "--city" | "--colosseum" | "--festival" => Some(Self::City),
            "--cascade" => Some(Self::Aqueduct),
            "--flood" | "--flood-street" | "--dam-face" | "--flood-lake" => Some(Self::Flood),
            "--dune" | "--dune-street" | "--dune-crest" | "--dune-court" => Some(Self::Dune),
            "--breach" => Some(Self::Breach),
            "--foundry" => Some(Self::Foundry),
            _ => None,
        })
    }

    pub fn urban(self) -> bool {
        matches!(self, Self::City | Self::Flood | Self::Dune)
    }

    fn stream(self) -> roxlap_physics::DebrisConfig {
        if self.urban() {
            crate::props::city::STREAM
        } else {
            DEBRIS_STREAM
        }
    }

    fn impacts(self) -> Impacts {
        let impacts = Impacts::default();
        match self {
            Self::Temple | Self::City | Self::Flood | Self::Dune => impacts.with_terrain_loads(),
            _ => impacts,
        }
    }

    fn start(self) -> DVec3 {
        if self == Self::City {
            DVec3::new(-232., 0., 56.)
        } else if self == Self::Temple {
            DVec3::new(-179., 0., 128.)
        } else {
            START
        }
    }

    fn pitch(self) -> f64 {
        match self {
            Self::Foundry => 0.03,
            Self::Aqueduct => -0.10,
            Self::Breach => 0.322,
            Self::Flood | Self::Dune => 0.31,
            Self::Temple => -0.245,
            Self::City => 0.285,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Experiment {
    Default,
    Colonnade,
    Gate,
    Collapse,
}

impl Experiment {
    pub fn seconds(self) -> usize {
        if self == Self::Collapse { 20 } else { 10 }
    }

    fn selected(location: Location) -> Self {
        if location == Location::Temple {
            for arg in std::env::args() {
                match arg.as_str() {
                    "--gate" => return Self::Gate,
                    "--collapse" => return Self::Collapse,
                    "--colonnade" => return Self::Colonnade,
                    _ => {}
                }
            }
        }
        Self::Default
    }

    fn spawn(self, location: Location) -> (DVec3, f64, f64) {
        match self {
            Self::Colonnade => (DVec3::new(-191., -32., 128.), 0.77, -0.16),
            Self::Collapse => (DVec3::new(-191., 0., 128.), 0., -0.19),
            Self::Gate => (DVec3::new(-32., 0., 146.), 0., -0.355),
            Self::Default
                if location == Location::City && std::env::args().any(|a| a == "--colosseum") =>
            {
                (
                    DVec3::new(88., 99., 140.),
                    std::f64::consts::FRAC_PI_2,
                    -0.27,
                )
            }
            Self::Default if location == Location::Dune => crate::props::city::dune::spawn(),
            Self::Default if location == Location::Flood => {
                if std::env::args().any(|a| a == "--flood-lake") {
                    (DVec3::new(305., 0., 62.), std::f64::consts::PI, 0.07)
                } else if flood_street() {
                    (DVec3::new(-115., -5., 162.), 0., -0.08)
                } else if std::env::args().any(|a| a == "--dam-face") {
                    (DVec3::new(179., 0., 162.), 0., -0.1)
                } else {
                    (DVec3::new(-297., -198., 33.), 0.54, location.pitch())
                }
            }
            Self::Default if location == Location::Breach => {
                (DVec3::new(-153., -16., 112.), 0.196, location.pitch())
            }
            Self::Default => (location.start(), 0., location.pitch()),
        }
    }
}

// Split the borrow so contacts can also read the scene and physics world.
fn active_town<'a>(
    city: &'a mut Option<City>,
    port: &'a mut Option<crate::props::city::flood::Port>,
) -> Option<&'a mut City> {
    city.as_mut().or_else(|| port.as_mut().map(|p| &mut p.town))
}

pub struct Playground {
    journal: roxlap_physics::checkpoint::Journal,
    pub location: Location,
    pub experiment: Experiment,
    strike: Option<Strike>,
    impacts: Impacts,
    chips: TerrainChipping,
    debris: roxlap_physics::DebrisStream<Kind>,
    anchors: Vec<Anchor>,
    cooldown: u8,
    touching: bool,
    pub editing: bool,
    pub brush: i32,
    drag: Option<Drag>,
    pub scene: Scene,
    pub arcade: Option<Arcade>,
    pub city: Option<City>,
    pub port: Option<crate::props::city::flood::Port>,
    pub water: Option<crate::breach::Basin>,
    world: PhysicsWorld,
    pub works: Works,
    pub walker: BodyId,
    pub yaw: f64,
    pub pitch: f64,
    driven: bool,
}
fn walker(world: &mut PhysicsWorld, at: DVec3) -> io::Result<BodyId> {
    world.spawn(Body {
        shape: Shape::UprightCapsule {
            radius: 5.,
            half_segment: HALF_HEIGHT - 5.,
        },
        ..Body::ball(at, 5., MASS)
    })
}

fn physics_radius(mut args: impl Iterator<Item = String>) -> io::Result<f64> {
    match args.find_map(|arg| arg.strip_prefix("--physics-radius=").map(str::parse::<f64>)) {
        None => Ok(230.),
        Some(Ok(radius)) if radius.is_finite() && radius > 0. => Ok(radius),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected --physics-radius=N with a positive finite radius in scene units",
        )),
    }
}

fn fracture_budget(
    args: impl Iterator<Item = impl AsRef<str>>,
) -> io::Result<roxlap_physics::FractureBudget> {
    let mut budget = roxlap_physics::FractureBudget::default();
    for arg in args {
        let Some((name, value)) = arg.as_ref().split_once('=') else {
            continue;
        };
        let limit = match name {
            "--fractures-per-tick" => &mut budget.bodies,
            "--fracture-cells" => &mut budget.cells,
            _ => continue,
        };
        *limit = value
            .parse::<std::num::NonZeroUsize>()
            .map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("expected a positive integer for {name}"),
                )
            })?
            .get();
    }
    Ok(budget)
}

fn build_scene(
    location: Location,
    world: &mut PhysicsWorld,
) -> io::Result<(Scene, TerrainChipping, Works, Option<Arcade>)> {
    match location {
        Location::Temple => Arcade::build_temple(world)
            .map(|(scene, chips, works, arcade)| (scene, chips, works, Some(arcade))),
        Location::Dune => crate::props::city::dune::build().map(|(s, c, w)| (s, c, w, None)),
        Location::Flood => {
            let (scene, chips, mut works) = crate::props::city::flood::build()?;
            works.place_cargo(
                world,
                14.,
                &[
                    (145., 6., 169.),
                    (166., -14., 169.),
                    (66., 5., 169.),
                    (-55., 6., 169.),
                ],
            )?;
            Ok((scene, chips, works, None))
        }
        Location::City => {
            crate::props::city::build().map(|(scene, chips, works)| (scene, chips, works, None))
        }
        Location::Aqueduct => Arcade::build()
            .map(|(scene, chips, arcade)| (scene, chips, Works::default(), Some(arcade))),
        Location::Breach => {
            let (scene, chips, arcade) = Arcade::reservoir()?;
            Ok((scene, chips, Works::spillway(world)?, Some(arcade)))
        }
        Location::Foundry => {
            let scene = architecture::build();
            let chips = crate::props::stonework::configure(scene.grids().next().unwrap().0);
            Ok((scene, chips, Works::install(world)?, None))
        }
    }
}

fn destruction_options(
    args: impl IntoIterator<Item = impl AsRef<str>>,
    cores: usize,
) -> io::Result<(usize, usize)> {
    let mut workers = cores.saturating_sub(2).clamp(1, 4);
    let mut commits = 2;
    for arg in args {
        let Some((flag, value)) = arg.as_ref().split_once('=') else {
            continue;
        };
        let slot = match flag {
            "--destruction-workers" => &mut workers,
            "--destruction-commits" => &mut commits,
            _ => continue,
        };
        *slot = value
            .parse::<std::num::NonZeroUsize>()
            .map_err(|_| io::Error::other(format!("expected a positive integer for {flag}")))?
            .get();
    }
    Ok((workers, commits))
}

fn physics_world(location: Location) -> io::Result<PhysicsWorld> {
    let mut world = PhysicsWorld::with_paged_terrain(Config {
        units_per_meter: SCALE,
        max_in_flight: 4,
        solidity: location.solidity(),
    })?;
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    let (workers, commits) = destruction_options(std::env::args(), cores)?;
    world.set_destruction_workers(workers)?;
    world.set_destruction_commit_limit(commits);
    Ok(world)
}

fn apply_budgets(works: &mut Works) -> io::Result<()> {
    works.fracture_budget = fracture_budget(std::env::args())?;
    works.exact_debris = std::env::args().any(|a| a == "--exact-debris");
    works.configure_rubble(std::env::args())?;
    if std::env::args().any(|s| s == "--fixed-debris") {
        works.fix_debris_budget();
    }
    if let Some(min) =
        std::env::args().find_map(|s| s.strip_prefix("--min-shard-cells=").map(str::parse))
    {
        works.set_min_shard_cells(
            min.map_err(|_| io::Error::other("expected --min-shard-cells=N"))?,
        );
    }
    if let Some(limit) =
        std::env::args().find_map(|s| s.strip_prefix("--max-debris=").map(str::parse))
    {
        works.set_debris_budget(limit.map_err(|_| io::Error::other("expected --max-debris=N"))?);
    }
    Ok(())
}

impl Playground {
    pub fn new() -> io::Result<Self> {
        Self::open(Location::selected().unwrap_or(Location::Foundry))
    }

    pub fn open(location: Location) -> io::Result<Self> {
        let physics_radius = physics_radius(std::env::args())?;
        let mut world = physics_world(location)?;
        let (mut scene, chips, mut works, arcade) = build_scene(location, &mut world)?;
        apply_budgets(&mut works)?;
        let experiment = Experiment::selected(location);
        let (start, yaw, pitch) = experiment.spawn(location);
        let walker = walker(&mut world, start)?;
        let p = Self {
            journal: roxlap_physics::checkpoint::Journal::default(),
            drag: None,
            editing: false,
            location,
            experiment,
            water: (location == Location::Breach)
                .then(|| crate::breach::Basin::new(&scene, None))
                .transpose()?,
            port: (location == Location::Flood)
                .then(|| crate::props::city::flood::Port::new(&scene))
                .transpose()?,
            city: match location {
                Location::Dune => Some(City::tanit(&mut scene, None)?),
                Location::City => Some(City::register(&scene)?),
                _ => None,
            },
            brush: if location == Location::Foundry { 0 } else { 3 },
            strike: None,
            impacts: location.impacts(),
            chips,
            anchors: vec![Anchor {
                center: start,
                radius: physics_radius,
            }],
            debris: roxlap_physics::DebrisStream::new(location.stream())?,
            cooldown: 0,
            touching: false,
            scene,
            arcade,
            world,
            works,
            walker,
            yaw,
            pitch,
            driven: false,
        };
        Ok(p)
    }
    pub fn colonnade(&self) -> bool {
        self.experiment == Experiment::Colonnade
    }

    pub fn cut(&mut self, cut: Cut) {
        if let Some(port) = &mut self.port {
            port.cut(cut);
        }
        if let Some(city) = &mut self.city {
            if let Some(basin) = &mut city.dune {
                basin.cut(cut);
            } else if cut == Cut::Collapse {
                city.collapse();
            }
        }
        if let Some(arcade) = &mut self.arcade {
            arcade.request_cut(cut);
            // The gate can be outside the walker's sphere when viewed from
            // the steps. Keep the whole collapse active until the next reset.
            if self.location == Location::Temple
                && matches!(cut, Cut::Collapse | Cut::Gate)
                && self.anchors.len() == 1
            {
                self.anchors.push(Anchor {
                    center: Arcade::court_center(),
                    radius: self.anchors[0].radius,
                });
            }
        }
    }

    pub fn trigger_demo(&mut self, input: &mut Controls) {
        match self.experiment {
            Experiment::Colonnade => self.cut(Cut::Column),
            Experiment::Gate => self.cut(Cut::Gate),
            Experiment::Collapse => self.cut(Cut::Collapse),
            Experiment::Default if self.port.is_some() || self.location == Location::Dune => {
                self.cut(Cut::Collapse);
            }
            Experiment::Default => input.terrain.demolish = true,
        }
    }

    pub fn eruption(&self) -> Option<crate::props::city::eruption::Eruption> {
        self.city.as_ref()?.eruption(&self.works, &self.world)
    }

    pub fn wave_tick(&self) -> Option<usize> {
        self.city.as_ref().and_then(City::wave_tick)
    }

    fn town(&self) -> Option<&City> {
        self.city
            .as_ref()
            .or_else(|| self.port.as_ref().map(|p| &p.town))
    }

    pub fn take_sounds(&mut self) -> Vec<crate::sound::city::Cue> {
        active_town(&mut self.city, &mut self.port)
            .map(|city| std::mem::take(&mut city.sounds))
            .unwrap_or_default()
    }

    pub fn drawing(&mut self) -> crate::props::Drawing {
        let mut frame = self.works.drawing(&self.world);
        frame.flood = self
            .port
            .as_ref()
            .map(crate::props::city::flood::Port::sheet);
        frame.water = self.water.as_ref().map(crate::breach::Basin::surface);
        if let Some(city) = self.town() {
            frame.people = city.people.poses();
            if let Some(d) = &city.dune {
                d.draw(&mut frame);
            }
        }
        frame
    }

    fn centre(&self) -> DVec3 {
        self.world.body(self.walker).unwrap().position
    }
    pub fn camera(&self) -> Camera {
        Camera::from_yaw_pitch(
            (self.centre() - DVec3::Z * 11.).to_array(),
            self.yaw,
            self.pitch,
        )
    }
    fn target(&self) -> Option<(BodyId, Hit)> {
        let cam = self.camera();
        let hit = self
            .world
            .ray(cam.pos.into(), cam.forward.into(), REACH, Some(self.walker))?;
        Some((hit.body?, hit))
    }
    pub fn aimed(&self) -> Option<Kind> {
        self.works.kind(self.target()?.0)
    }

    pub fn fire(&mut self, heavy: bool) -> io::Result<()> {
        let cam = self.camera();
        let eye = DVec3::from_array(cam.pos);
        let dir = DVec3::from_array(cam.forward);
        // Keep the muzzle beyond the player's capsule and on this side of walls.
        let distance = 9. / dir.truncate().length().max(0.35);
        if self
            .world
            .ray(eye, dir, distance + 3., Some(self.walker))
            .is_none()
        {
            let muzzle = eye + dir * distance;
            self.works.fire(&mut self.world, muzzle, dir, heavy)?;
            // Rapier starts the sphere outside the player capsule. Cover the
            // gap to the muzzle as well when firing at arm's length.
            if let Some(city) = active_town(&mut self.city, &mut self.port) {
                city.people.new_shot();
            }
            self.sweep_ball(eye, muzzle)?;
        }
        Ok(())
    }

    fn sweep_ball(&mut self, from: DVec3, to: DVec3) -> io::Result<()> {
        if let Some(city) = active_town(&mut self.city, &mut self.port)
            && city.people.strike(&self.scene, from, to, &mut city.sounds)
        {
            self.works.hit_person(&mut self.world)?;
        }
        Ok(())
    }

    pub fn selection(&self) -> Option<Selection> {
        let cam = self.camera();
        let eye = cam.pos.into();
        let dir = cam.forward.into();
        let ground = self.scene.raycast(eye, dir, REACH);
        let limit = ground.map_or(REACH, |hit| hit.t);
        if let Some(target) = self.works.pick(&self.world, eye, dir, limit, self.brush) {
            return Some(Selection::Prop(target));
        }
        let ray = ground?;
        Some(Selection::ground(
            ray,
            dir,
            self.scene.grid(ray.grid)?.transform,
            self.brush,
        ))
    }

    pub fn edit(&mut self, add: bool) -> io::Result<bool> {
        let target = self.selection();
        if let Some(Selection::Ground(id, hit, _)) = target
            && let Some(dune) = self.city.as_mut().and_then(|c| c.dune.as_mut())
            && (add || dune.owns(id))
        {
            return Ok(dune.edit(&mut self.scene, id, hit, add));
        }
        match target {
            Some(Selection::Prop(target)) => {
                self.works.edit(&mut self.world, target, add, self.brush)
            }
            Some(Selection::Ground(id, hit, _)) if !add => {
                let grid = self.scene.grid_mut(id).unwrap();
                let quarry = roxlap_physics::TerrainBrush::new(id, &self.chips.materials);
                if self.works.is_rubble(id) {
                    return Ok(!quarry.cut(grid, hit, self.brush).is_empty());
                }
                // The course solver detaches marked temple and city masonry.
                // Other terrain keeps the ordinary island search.
                if matches!(
                    self.location,
                    Location::Temple | Location::City | Location::Flood | Location::Dune
                ) && crate::props::stonework::is_masonry(self.chips.materials.at(id, hit.cell))
                {
                    Ok(self
                        .works
                        .carve_masonry(&mut self.world, grid, quarry, hit, self.brush))
                } else {
                    self.works
                        .carve(&mut self.world, grid, quarry, hit, self.brush)
                }
            }
            _ => Ok(false),
        }
    }

    fn listen(&mut self) {
        let Some([Attachment::Local(bell, _), Attachment::Local(tongue, _)]) = self
            .works
            .bell
            .and_then(|j| self.world.joint_attachments(j))
        else {
            return;
        };
        let impulse = self.world.contact_impulse(bell, tongue) / SCALE;
        self.cooldown = self.cooldown.saturating_sub(1);
        if impulse > 0.35 && !self.touching && self.cooldown == 0 {
            self.strike = Some(Strike {
                at: self.world.body(tongue).unwrap().position,
                gain: (impulse / 5.).min(1.).sqrt() as f32,
            });
            self.cooldown = 10;
        }
        self.touching = impulse > 0.;
    }

    pub fn take_strike(&mut self) -> Option<Strike> {
        self.strike.take()
    }

    // Ordinary deposits stay terrain. Only the opt-in rigid placement
    // mode can lift an intact stone on a deliberate grab or push.
    fn interact(&mut self) -> io::Result<Option<(BodyId, DVec3)>> {
        if let Some((id, hit)) = self.target() {
            self.works.exact_contact(&mut self.world, id)?;
            return Ok(Some((id, hit.point)));
        }
        if !self.works.can_lift_rubble() {
            return Ok(None);
        }
        let cam = self.camera();
        let Some(hit) = self
            .scene
            .raycast(cam.pos.into(), cam.forward.into(), REACH)
        else {
            return Ok(None);
        };
        Ok(self
            .works
            .lift_rubble(&mut self.world, &mut self.scene, &mut self.chips, hit)?
            .map(|id| (id, hit.world)))
    }

    // Bound the pick ray before touching the rubble stream. Either the voxel
    // surface or a nearer Rapier prop can occlude a fallen resident.
    fn pick_resident(&self) -> Option<Drag> {
        let city = self.town()?;
        let camera = self.camera();
        let eye = DVec3::from_array(camera.pos);
        let dir = DVec3::from_array(camera.forward);
        let limit = self.scene.raycast(eye, dir, REACH).map_or(REACH, |h| h.t);
        let limit = self
            .world
            .ray(eye, dir, limit, Some(self.walker))
            .map_or(limit, |h| eye.distance(h.point));
        let (grip, depth) = city.people.pick(eye, dir, limit)?;
        Some(Drag {
            handle: Handle::Resident(grip),
            depth,
        })
    }

    pub fn begin_drag(&mut self) -> io::Result<()> {
        self.end_drag();
        if let Some(drag) = self.pick_resident() {
            self.drag = Some(drag);
            return Ok(());
        }
        let Some((id, point)) = self.interact()? else {
            return Ok(());
        };
        let joint = self.world.pin_at(
            id,
            point,
            Joint::PointSpring {
                stiffness: 400.,
                damping: 34.,
                max_force: 650. * SCALE,
            },
        )?;
        let depth = point.distance(self.camera().pos.into());
        self.drag = Some(Drag {
            handle: Handle::Rigid(joint),
            depth,
        });
        Ok(())
    }

    pub fn end_drag(&mut self) {
        if let Some(Drag {
            handle: Handle::Rigid(joint),
            ..
        }) = self.drag.take()
        {
            self.world.disconnect(joint);
        }
    }

    pub fn scroll(&mut self, lines: f64) {
        if self.editing {
            let max = if self.location == Location::Foundry {
                2
            } else {
                3
            };
            self.brush = (self.brush + lines.round().clamp(-1., 1.) as i32).clamp(0, max);
        } else if let Some(drag) = &mut self.drag {
            drag.depth = (drag.depth - lines * SCALE * 0.25).clamp(SCALE, REACH);
        }
    }

    pub fn drag_point(&self) -> Option<DVec3> {
        let joint = match self.drag?.handle {
            Handle::Rigid(joint) => joint,
            Handle::Resident(grip) => return grip.point(&self.town()?.people),
        };
        Some(self.world.joint_points(joint)?[1])
    }

    fn update_drag(&mut self) -> io::Result<()> {
        let Some(drag) = self.drag else { return Ok(()) };
        let cam = self.camera();
        let eye = DVec3::from_array(cam.pos);
        let goal = eye + DVec3::from_array(cam.forward) * drag.depth;
        // Allow some stretch, but release before the object leaves the active region.
        if self
            .drag_point()
            .is_none_or(|point| point.distance(eye) > REACH + SCALE)
        {
            self.end_drag();
            return Ok(());
        }
        match drag.handle {
            Handle::Rigid(joint) => {
                if !self.world.move_pin(joint, goal)? {
                    self.end_drag();
                }
            }
            Handle::Resident(grip) => grip.pull(
                &mut active_town(&mut self.city, &mut self.port).unwrap().people,
                goal,
            ),
        }
        Ok(())
    }

    pub fn can_release(&self) -> bool {
        self.works.latch.is_some()
            && (self.location == Location::Temple
                || (self.centre().x > 106.
                    && self.centre().distance(DVec3::new(
                        f64::from(architecture::HAMMER_X),
                        0.,
                        150.,
                    )) < 68.))
    }

    fn motion(&self, input: &Controls) -> WalkerDrive {
        let (s, c) = self.yaw.sin_cos();
        let dir = glam::DVec2::new(
            input.forward * c - input.right * s,
            input.forward * s + input.right * c,
        );
        WalkerDrive {
            target: dir.clamp_length_max(1.) * 3.6 * SCALE,
            ground_acceleration: 28. * SCALE,
            air_acceleration: 6. * SCALE,
            ground_reach: HALF_HEIGHT + 1.5,
        }
    }

    fn drive(&mut self, input: &mut Controls) -> io::Result<()> {
        if std::mem::take(&mut input.release)
            && self.can_release()
            && let Some(latch) = self.works.latch.take()
        {
            self.world.disconnect(latch);
        }
        let jump = if std::mem::take(&mut input.jump) {
            4.4 * SCALE
        } else {
            0.
        };
        self.propel(input, jump)?;
        self.push(std::mem::take(&mut input.push))
    }

    fn push(&mut self, push: f64) -> io::Result<()> {
        if push != 0.
            && let Some((id, point)) = self.interact()?
        {
            let impulse = DVec3::from_array(self.camera().forward) * push * 78. * SCALE;
            self.world.apply_impulse_at(id, impulse, point)?;
        }
        Ok(())
    }

    fn resolve_impacts(&mut self) -> io::Result<()> {
        self.listen();
        let hits = self.impacts.as_slice();
        if let Some(city) = active_town(&mut self.city, &mut self.port) {
            city.contact_sounds(&self.world, &self.works, &self.chips, &self.impacts);
            city.crushing
                .contacts(&mut self.world, &mut self.works, hits)
        } else if let Some(arcade) = &mut self.arcade {
            arcade.landings(&self.works, self.impacts.terrain());
            arcade
                .crushing
                .contacts(&mut self.world, &mut self.works, hits)
        } else {
            self.works.fractures(&mut self.world, hits)
        }
    }

    fn resolve_terrain_impact(&mut self) -> io::Result<()> {
        let impact = self.works.strike_terrain(
            &mut self.world,
            &mut self.scene,
            &mut self.chips,
            self.impacts.terrain(),
            self.walker,
        )?;
        if let (Some(p), Some(hit)) = (&mut self.port, &impact) {
            p.town.wake_hit(hit.grid, hit.cell);
        }
        if let (Some(city), Some(hit)) = (&mut self.city, impact) {
            city.terrain_hit(
                &mut self.world,
                &mut self.scene,
                &mut self.works,
                &self.chips.materials,
                hit,
            )?;
        }
        Ok(())
    }

    fn resolve_damage(&mut self, demolish: bool) -> io::Result<()> {
        self.resolve_impacts()?;
        self.resolve_terrain_impact()?;
        let blast = demolish.then(|| self.camera());
        if let Some(p) = &mut self.port {
            p.commands(&mut self.world, &mut self.scene, &self.chips, blast);
            p.step(
                &mut self.world,
                &mut self.scene,
                &mut self.works,
                &self.chips,
                self.anchors[0],
                self.impacts.terrain_loads(),
            )?;
        } else if let Some(city) = &mut self.city {
            city.bombard(
                &mut self.world,
                &mut self.works,
                &mut self.scene,
                &self.chips.materials,
                self.impacts.terrain(),
            )?;
            let erupting = city.wave_tick().is_some();
            city.commands(
                &mut self.world,
                &mut self.scene,
                &self.chips.materials,
                blast,
            );
            if city.wave_tick().is_none() {
                self.works.finish_piles(&self.world, erupting);
            }
            city.step(
                &mut self.world,
                &mut self.scene,
                &mut self.works,
                &self.chips,
                self.anchors[0],
                self.impacts.terrain_loads(),
            )?;
        } else if let Some(arcade) = &mut self.arcade {
            arcade.step(
                &mut self.world,
                &mut self.scene,
                &mut self.works,
                &self.chips,
                self.impacts.terrain_loads(),
                demolish,
            )?;
        } else {
            return self
                .works
                .demolish(&mut self.world, &mut self.scene, &self.chips, demolish);
        }
        self.works
            .update_rubble(&mut self.world, &mut self.scene, &mut self.chips)
    }

    pub fn debris_summary(&self) -> String {
        self.works.debris_summary(self.debris.archived())
    }

    fn prepare_input(&mut self, input: &mut Controls) -> io::Result<()> {
        // Never repeat a jump or a drive impulse on a stalled tick.
        if !self.driven {
            self.update_drag()?;
            self.drive(input)?;
            self.driven = true;
        }
        Ok(())
    }

    fn prepare_step(&mut self, input: &mut Controls) -> io::Result<bool> {
        self.anchors[0].center = self.centre();
        if let Some(p) = &self.port {
            p.anchors(&self.world, &self.works, &mut self.anchors);
        }
        if let Some(city) = &self.city {
            city.anchors(&mut self.anchors);
            if city.wave_tick().is_none() {
                self.works.pile_anchor(&mut self.anchors);
            }
            city.track_bombs(&self.works, &self.world, &mut self.anchors);
        }
        if !self
            .works
            .stream_debris(&mut self.debris, &mut self.world, &self.anchors)?
        {
            return Ok(false);
        }
        self.works
            .update_contacts(&mut self.world, self.anchors[0].center)?;
        self.prepare_input(input)?;
        // Shots and impulses affect which piles the next step can reach.
        self.works
            .stream_rubble(&self.world, &mut self.scene, &mut self.chips, &self.anchors)
    }

    pub fn tick(&mut self, input: &mut Controls) -> io::Result<bool> {
        // Scripted tours and regression tests must be independent of host timing.
        self.step_world(input, 0, false)
    }

    pub fn tick_live(&mut self, input: &mut Controls, missed: u32) -> io::Result<bool> {
        let start = std::time::Instant::now();
        let advanced = self.step_world(input, missed, true)?;
        if advanced {
            self.works.observe_destruction_time(start.elapsed());
        }
        Ok(advanced)
    }

    fn step_with_impacts(&mut self) -> io::Result<roxlap_physics::Step> {
        let port = self.port.as_ref();
        let basin = self.water.as_ref();
        if port.is_none() && basin.is_none() {
            return self
                .world
                .step_with_impacts(&self.scene, &self.anchors, &mut self.impacts);
        }
        self.world.step_with_voxel_buoyancy(
            &self.scene,
            &self.anchors,
            &mut self.impacts,
            self.works.buoyant(),
            |point| match port {
                Some(p) => p.sample(point),
                None => basin?.sample(point),
            },
        )
    }

    // Sample the projectile on both sides of the same successful physics step.
    // A tick waiting on streamed terrain has no new trajectory to test.
    fn step_bodies(&mut self) -> io::Result<bool> {
        let from = active_town(&mut self.city, &mut self.port).and_then(|city| {
            city.people.before_step(&self.works, &self.world);
            self.works.ball_position(&self.world)
        });
        if !self.step_with_impacts()?.advanced {
            return Ok(false);
        }
        if let Some(start) = from {
            self.sweep_ball(
                start,
                self.works.ball_position(&self.world).unwrap_or(start),
            )?;
        }
        if let Some(city) = active_town(&mut self.city, &mut self.port) {
            city.people
                .after_step(&self.works, &self.world, &mut city.sounds);
        }
        Ok(true)
    }

    fn step_world(&mut self, input: &mut Controls, missed: u32, live: bool) -> io::Result<bool> {
        if !self.prepare_step(input)? || !self.step_bodies()? {
            return Ok(false);
        }
        if missed > 0 {
            self.catch_up(input, missed)?;
        }
        self.step_damage_and_water(input, live)?;
        self.driven = false;
        self.respawn_if_fallen()?;
        Ok(true)
    }

    // Capture the surviving fragments and the new openings in the same tick.
    fn step_damage_and_water(&mut self, input: &mut Controls, live: bool) -> io::Result<()> {
        let actions = std::mem::take(&mut input.terrain);
        self.resolve_damage(actions.demolish)?;
        if let Some(w) = &mut self.water {
            if let Some(gallery) = actions.gallery {
                w.cut_gallery(&mut self.scene, gallery);
            }
            w.advance_world(&self.scene, live, &mut self.world, self.works.buoyant())?;
        }
        Ok(())
    }

    fn respawn_if_fallen(&mut self) -> io::Result<()> {
        if self.centre().z > 212. {
            self.end_drag();
            self.world.remove(self.walker);
            let start;
            (start, self.yaw, self.pitch) = self.experiment.spawn(self.location);
            self.walker = walker(&mut self.world, start)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
