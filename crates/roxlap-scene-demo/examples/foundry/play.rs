//! Shared simulation for the window and the headless traversal tests.
mod benchmark;
mod save;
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
    pub release: bool,
    pub demolish: bool,
    pub push: f64,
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
            "--foundry" => Some(Self::Foundry),
            _ => None,
        })
    }

    fn stream(self) -> roxlap_physics::DebrisConfig {
        if self == Self::City {
            crate::props::city::STREAM
        } else {
            DEBRIS_STREAM
        }
    }

    fn impacts(self) -> Impacts {
        let impacts = Impacts::default();
        match self {
            Self::Temple | Self::City => impacts.with_terrain_loads(),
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
            Self::Default => (location.start(), 0., location.pitch()),
        }
    }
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
    if location == Location::Temple {
        let (scene, chips, works, arcade) = Arcade::build_temple(world)?;
        Ok((scene, chips, works, Some(arcade)))
    } else if location == Location::City {
        let (scene, chips, works) = crate::props::city::build()?;
        Ok((scene, chips, works, None))
    } else if location == Location::Aqueduct {
        let (scene, chips, arcade) = Arcade::build()?;
        Ok((scene, chips, Works::default(), Some(arcade)))
    } else {
        let scene = architecture::build();
        let chips = crate::props::stonework::configure(scene.grids().next().unwrap().0);
        Ok((scene, chips, Works::install(world)?, None))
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
        let (scene, chips, mut works, arcade) = build_scene(location, &mut world)?;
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
            city: (location == Location::City)
                .then(|| City::register(&scene))
                .transpose()?,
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
        if let Some(city) = &mut self.city
            && cut == Cut::Collapse
        {
            city.collapse();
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
            Experiment::Default => input.demolish = true,
        }
    }

    pub fn eruption(&self) -> Option<crate::props::city::eruption::Eruption> {
        self.city.as_ref()?.eruption(&self.works, &self.world)
    }

    pub fn wave_tick(&self) -> Option<usize> {
        self.city.as_ref().and_then(City::wave_tick)
    }

    pub fn take_sounds(&mut self) -> Vec<crate::sound::city::Cue> {
        self.city
            .as_mut()
            .map(|city| std::mem::take(&mut city.sounds))
            .unwrap_or_default()
    }

    pub fn drawing(&mut self) -> crate::props::Drawing {
        let mut frame = self.works.drawing(&self.world);
        if let Some(city) = &self.city {
            frame.people = city.people.poses();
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
            if let Some(city) = &mut self.city {
                city.people.new_shot();
            }
            self.sweep_ball(eye, muzzle)?;
        }
        Ok(())
    }

    fn sweep_ball(&mut self, from: DVec3, to: DVec3) -> io::Result<()> {
        if let Some(city) = &mut self.city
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
        match self.selection() {
            Some(Selection::Prop(target)) => {
                self.works.edit(&mut self.world, target, add, self.brush)
            }
            Some(Selection::Ground(id, hit, _)) if !add => {
                let grid = self.scene.grid_mut(id).unwrap();
                let quarry = crate::quarry::Quarry::new(id, &self.chips.materials);
                if self.works.is_rubble(id) {
                    return Ok(!quarry.cut(grid, hit, self.brush).is_empty());
                }
                // The course solver detaches marked temple and city masonry.
                // Other terrain keeps the ordinary island search.
                if matches!(self.location, Location::Temple | Location::City)
                    && crate::props::stonework::is_masonry(self.chips.materials.at(id, hit.cell))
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
        let city = self.city.as_ref()?;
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
        let body = self.world.body(id).unwrap();
        let local = body.rotation.conjugate() * (point - body.position);
        let joint = self.world.connect(
            Attachment::World(point),
            Attachment::Local(id, local),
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
            Handle::Resident(grip) => return grip.point(&self.city.as_ref()?.people),
        };
        let [_, Attachment::Local(id, local)] = self.world.joint_attachments(joint)? else {
            return None;
        };
        let body = self.world.body(id)?;
        Some(body.position + body.rotation * local)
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
            Handle::Resident(grip) => grip.pull(&mut self.city.as_mut().unwrap().people, goal),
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
        self.world
            .drive_walker(self.walker, self.motion(input), jump)?;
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
        if let Some(city) = &mut self.city {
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
        if let Some(city) = &mut self.city {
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
        self.step_world(input, 0)
    }

    pub fn tick_live(&mut self, input: &mut Controls, missed: u32) -> io::Result<bool> {
        let start = std::time::Instant::now();
        let advanced = self.step_world(input, missed)?;
        if advanced {
            self.works.observe_destruction_time(start.elapsed());
        }
        Ok(advanced)
    }

    // Sample the projectile on both sides of the same successful physics step.
    // A tick waiting on streamed terrain has no new trajectory to test.
    fn step_bodies(&mut self) -> io::Result<bool> {
        let from = self.city.as_mut().and_then(|city| {
            city.people.before_step(&self.works, &self.world);
            self.works.ball_position(&self.world)
        });
        if !self
            .world
            .step_with_impacts(&self.scene, &self.anchors, &mut self.impacts)?
            .advanced
        {
            return Ok(false);
        }
        if let Some(start) = from {
            self.sweep_ball(
                start,
                self.works.ball_position(&self.world).unwrap_or(start),
            )?;
        }
        if let Some(city) = &mut self.city {
            city.people
                .after_step(&self.works, &self.world, &mut city.sounds);
        }
        Ok(true)
    }

    fn step_world(&mut self, input: &mut Controls, missed: u32) -> io::Result<bool> {
        if !self.prepare_step(input)? || !self.step_bodies()? {
            return Ok(false);
        }
        if missed > 0 {
            self.world
                .catch_up_walker(&self.scene, self.walker, self.motion(input), missed)?;
        }
        self.resolve_damage(std::mem::take(&mut input.demolish))?;
        self.driven = false;
        self.respawn_if_fallen()?;
        Ok(true)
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
mod tests {
    use super::*;
    fn run(p: &mut Playground, c: &mut Controls, n: usize) {
        let start = std::time::Instant::now();
        for _ in 0..n {
            while !p.tick(c).unwrap() {
                assert!(start.elapsed().as_secs() < 15);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }

    #[test]
    fn city_heavy_shot_severs_the_trunk_and_releases_the_crown() {
        let mut p = Playground::open(Location::City).unwrap();
        let mut c = Controls::default();
        let at = glam::IVec3::new(65, 448, crate::props::city::height(65, 448));
        let crown = at - glam::IVec3::Z * 21;
        let id = p.scene.grids().next().unwrap().0;
        let muzzle = at.as_dvec3() + DVec3::new(-12., 0.5, -3.2);
        p.world.remove(p.walker);
        p.walker = walker(&mut p.world, muzzle + DVec3::new(-12., 0., -12.)).unwrap();
        run(&mut p, &mut c, 10);
        assert!(p.scene.grid(id).unwrap().voxel_solid(crown));
        p.works.fire(&mut p.world, muzzle, DVec3::X, true).unwrap();
        run(&mut p, &mut c, 24);
        let g = p.scene.grid(id).unwrap();
        assert!(
            (1..=6).any(|i| !g.voxel_solid(at - glam::IVec3::Z * i)),
            "trunk intact"
        );
        assert!(!g.voxel_solid(crown), "crown stayed in terrain");
        assert!(p.eruption().is_none());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("felled.rxsave");
        p.save(&path).unwrap();
        let loaded = Playground::load(Location::City, &path).unwrap();
        assert!(!loaded.scene.grids().next().unwrap().1.voxel_solid(crown));
        assert!(loaded.works.bodies(Kind::DEBRIS).iter().any(|&id| {
            loaded
                .world
                .body(id)
                .is_some_and(|b| b.position.distance(crown.as_dvec3()) < 50.)
        }));
    }

    #[test]
    fn city_shots_excite_the_surface_before_chipping_it() {
        use crate::sound::city::Effect;
        use roxlap_audio::synth::contact::Pair;
        let mut p = Playground::open(Location::City).unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 12);
        // First house facing the street. Aim at the flask, post and roof.
        for (at, dir, pair) in [
            (
                DVec3::new(-127.5, -35., 99.5),
                DVec3::NEG_Y,
                Pair::GlassStone,
            ),
            (DVec3::new(-157.5, -35., 96.), DVec3::NEG_Y, Pair::WoodStone),
            (DVec3::new(-141., -79., 42.), DVec3::Z, Pair::CeramicStone),
        ] {
            p.take_sounds();
            p.works.fire(&mut p.world, at, dir, false).unwrap();
            run(&mut p, &mut c, 24);
            let cues = p.take_sounds();
            assert!(
                cues.iter().any(|cue| cue.effect == Effect::Strike(pair)),
                "{pair:?} {cues:?}"
            );
        }
    }

    #[test]
    fn city_shots_chip_the_unmarked_hillside() {
        let mut p = Playground::open(Location::City).unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 12);
        let id = p.scene.grids().next().unwrap().0;
        for (y, heavy) in [(12, false), (-12, true)] {
            let at = glam::IVec3::new(-231, y, crate::props::city::height(-231, y));
            assert!(p.scene.grid(id).unwrap().voxel_solid(at));
            let muzzle = at.as_dvec3() + DVec3::new(0.5, 0.5, -24.);
            p.works.fire(&mut p.world, muzzle, DVec3::Z, heavy).unwrap();
            run(&mut p, &mut c, 24);
            let g = p.scene.grid(id).unwrap();
            assert!(!g.voxel_solid(at), "shot did not cut {at:?}");
            assert!(g.voxel_solid(at + glam::IVec3::Z * 9));
            assert!(
                p.take_sounds()
                    .iter()
                    .any(|cue| cue.effect == crate::sound::city::Effect::Ball)
            );
        }
        assert!(p.works.fragments() > 0);
    }

    #[test]
    fn city_ball_hits_a_customer_above_intact_paving() {
        let mut p = Playground::open(Location::City).unwrap();
        p.world.remove(p.walker);
        p.walker = walker(&mut p.world, DVec3::new(-10., -39., 140.)).unwrap();
        p.yaw = -std::f64::consts::FRAC_PI_2;
        p.pitch = 0.12;
        let mut c = Controls::default();
        run(&mut p, &mut c, 10);
        p.take_sounds();
        p.fire(false).unwrap();
        run(&mut p, &mut c, 9);
        let ground = p.scene.grids().next().unwrap().1;
        assert!(ground.voxel_solid(glam::IVec3::new(-10, -68, 154)));
        assert!(
            p.take_sounds()
                .iter()
                .any(|cue| cue.effect == crate::sound::city::Effect::Cry)
        );
    }

    #[test]
    fn city_mouse_picks_a_downed_customer_then_lifts_and_drops_them() {
        let mut p = Playground::open(Location::City).unwrap();
        p.world.remove(p.walker);
        p.walker = walker(&mut p.world, DVec3::new(-10., -39., 140.)).unwrap();
        p.yaw = -std::f64::consts::FRAC_PI_2;
        p.pitch = 0.12;
        let mut c = Controls::default();
        run(&mut p, &mut c, 10);
        p.begin_drag().unwrap();
        assert!(p.drag_point().is_none(), "walkers are not loose props");
        let cam = p.camera();
        let eye = DVec3::from_array(cam.pos);
        let dir = DVec3::from_array(cam.forward);
        let city = p.city.as_mut().unwrap();
        city.people
            .strike(&p.scene, eye + dir * 22., eye + dir * 27., &mut city.sounds);
        p.begin_drag().unwrap();
        let start = p.drag_point().expect("downed customer under the cursor");
        p.scroll(1.);
        p.pitch = -0.55;
        run(&mut p, &mut c, 1);
        assert!(p.drag_point().unwrap().distance(start) < 6.);
        run(&mut p, &mut c, 65);
        let lifted = p.drag_point().unwrap();
        assert!(lifted.z < start.z - 9., "{start} to {lifted}");
        assert!(lifted.distance(eye) < start.distance(eye));
        p.end_drag();
        assert!(p.drag_point().is_none());
        run(&mut p, &mut c, 300);
        p.begin_drag().unwrap();
        assert!(
            p.drag_point().is_none(),
            "fell out of the original sight line"
        );
    }

    #[test]
    fn city_walker_descends_to_the_forum_without_falling_or_sliding() {
        let mut p = Playground::open(Location::City).unwrap();
        let mut c = Controls {
            forward: 1.,
            ..Default::default()
        };
        run(&mut p, &mut c, 215);
        let at = p.centre();
        assert!(
            (-55. ..-19.).contains(&at.x) && (139. ..141.).contains(&at.z),
            "{at:?}"
        );
        run(&mut p, &mut Controls::default(), 60);
        assert!(p.centre().distance(at) < 6.);
        assert_eq!(p.works.fragments(), 0);
    }

    #[test]
    fn city_walker_can_reach_the_sand_and_climb_the_east_stands() {
        let mut p = Playground::open(Location::City).unwrap();
        p.world.remove(p.walker);
        p.walker = walker(&mut p.world, DVec3::new(88., 99., 140.)).unwrap();
        p.yaw = std::f64::consts::FRAC_PI_2;
        let mut move_on = Controls {
            forward: 1.,
            ..Default::default()
        };
        for _ in 0..340 {
            if p.centre().y >= 324. {
                break;
            }
            run(&mut p, &mut move_on, 1);
        }
        // Measure the floor with the capsule at rest between strides.
        run(&mut p, &mut Controls::default(), 20);
        let sand = p.centre();
        assert!(
            (324. ..330.).contains(&sand.y) && (107. ..109.).contains(&sand.z),
            "sand {sand:?}"
        );
        p.yaw = 0.;
        run(&mut p, &mut move_on, 161);
        let top = p.centre();
        assert!(top.x > 182. && top.z < 81., "stands {top:?}");
        assert_eq!(p.works.fragments(), 0);
    }

    #[test]
    fn city_blast_from_the_lookout_keeps_the_far_temple_falling() {
        let mut p = Playground::open(Location::City).unwrap();
        run(&mut p, &mut Controls::default(), 2);
        assert_eq!(
            p.anchors.len(),
            1,
            "intact town must use only the player anchor"
        );
        let mut c = Controls {
            demolish: true,
            ..Default::default()
        };
        let start = std::time::Instant::now();
        while p.works.fragments() == 0 {
            run(&mut p, &mut c, 1);
            assert!(start.elapsed().as_secs() < 8);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        run(&mut p, &mut c, 6);
        assert_eq!(
            p.anchors.len(),
            2,
            "only the distant temple should be active"
        );
        assert!(p.works.bodies(Kind::DEBRIS).iter().any(|&id| {
            p.world
                .body(id)
                .is_some_and(|b| b.position.x > 80. && !b.suspended)
        }));
        // A visible roof should remain drawn from the overlook when the
        // temporary anchor expires. Only Rapier may suspend the pieces.
        p.works
            .stream_debris(&mut p.debris, &mut p.world, &p.anchors[..1])
            .unwrap();
        assert_eq!(p.debris.archived(), 0);
    }

    #[test]
    fn city_wave_survives_a_checkpoint_and_releases_editable_stone() {
        let mut p = Playground::open(Location::City).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("city.rxsave");
        p.cut(Cut::Collapse);
        let mut c = Controls::default();
        let intact = p.city.as_ref().unwrap().remaining(&p.scene);
        run(&mut p, &mut c, 95);
        assert_eq!(
            intact,
            p.city.as_ref().unwrap().remaining(&p.scene),
            "the vent is still firing"
        );
        p.save(&path).unwrap();
        let mut loaded = Playground::load(Location::City, &path).unwrap();
        let title = |p: &Playground| p.city.as_ref().unwrap().title();
        assert!(title(&loaded).contains("Eruption"));
        assert_eq!(loaded.eruption().unwrap().tick, 95);
        assert_eq!(loaded.eruption().unwrap().bombs.len(), 2);
        assert_eq!(
            loaded.city.as_ref().unwrap().people.poses(),
            p.city.as_ref().unwrap().people.poses()
        );
        assert!(
            loaded.take_sounds().is_empty(),
            "old one-shots must not replay"
        );
        loaded.cut(Cut::Collapse);
        assert_eq!(loaded.eruption().unwrap().tick, 95);
        run(&mut loaded, &mut c, 245);
        let left = loaded.city.as_ref().unwrap().remaining(&loaded.scene);
        assert!(title(&loaded).contains("0/23 swept"));
        assert!(
            intact > left + 100,
            "the first impacts should break roofs before the surge"
        );
        run(&mut loaded, &mut c, 165);
        assert!(title(&loaded).contains(" 2/23 swept"));
        let parts = loaded.works.bodies(Kind::DEBRIS);
        assert!(
            parts
                .iter()
                .any(|&id| loaded.works.count(id) > 100 && loaded.world.body(id).is_some())
        );
    }

    // Pending worker polls advance Rapier but cannot age a joint in the
    // new model yet. Count solved ticks and bound worker time separately.
    fn court_steps(
        p: &mut Playground,
        c: &mut Controls,
        mut steps: usize,
        mut stop: impl FnMut(&Arcade, &Works) -> bool,
    ) {
        let start = std::time::Instant::now();
        while steps > 0 {
            run(p, c, 1);
            let arcade = p.arcade.as_ref().unwrap();
            if stop(arcade, &p.works) {
                break;
            }
            assert!(start.elapsed().as_secs() < 30, "courtyard worker stalled");
            if arcade.pending() {
                std::thread::sleep(std::time::Duration::from_millis(2));
            } else {
                steps -= 1;
            }
        }
    }

    #[test]
    fn parallel_destruction_defaults_leave_room_for_the_window_and_simulation() {
        for (cores, width) in [(1, 1), (3, 1), (4, 2), (6, 4), (24, 4)] {
            assert_eq!(destruction_options(["--fresh"], cores).unwrap(), (width, 2));
        }
        assert_eq!(
            destruction_options(["--destruction-workers=1", "--destruction-commits=3"], 24)
                .unwrap(),
            (1, 3)
        );
        assert!(destruction_options(["--destruction-workers=0"], 4).is_err());
        assert!(destruction_options(["--destruction-commits=bad"], 4).is_err());
    }

    #[test]
    fn colonnade_brush_can_sever_a_different_post_without_the_preset() {
        let mut p = Playground::open(Location::Temple).unwrap();
        p.world.remove(p.walker);
        p.walker = walker(&mut p.world, DVec3::new(-104., -73., 146.)).unwrap();
        p.pitch = 0.47;
        let mut c = Controls::default();
        for _ in 0..7 {
            assert!(p.edit(false).unwrap());
            run(&mut p, &mut c, 1);
        }
        court_steps(&mut p, &mut c, 60, |a, _| a.columns().count() < 20);
        let arcade = p.arcade.as_ref().unwrap();
        assert_eq!(arcade.columns().count(), 19);
        assert!(
            arcade
                .columns()
                .all(|(at, _)| (at.x + 82.).abs() > 0.1 || (at.y + 73.).abs() > 0.1)
        );
        assert_eq!(arcade.standing(), 3);
    }

    #[test]
    fn colonnade_secondary_failure_follows_the_first_detachment() {
        let mut p = Playground::open(Location::Temple).unwrap();
        p.experiment = Experiment::Colonnade;
        let mut c = Controls::default();
        run(&mut p, &mut c, 60);
        p.trigger_demo(&mut c);
        let mut redistributed = false;
        court_steps(&mut p, &mut c, 300, |arcade, _| {
            let count = arcade.columns().count();
            if count == 19 {
                redistributed |= arcade
                    .columns()
                    .any(|(at, b)| at.y > 60. && b.utilization > 1.);
            }
            count < 19
        });
        let arcade = p.arcade.as_ref().unwrap();
        assert!(redistributed && p.works.fragments() > 0);
        assert!(arcade.columns().count() < 19);
        assert_eq!(arcade.columns().filter(|(at, _)| at.y < 0.).count(), 10);
        assert_eq!(arcade.standing(), 3);
    }

    fn at_gate() -> Playground {
        let mut p = Playground::open(Location::Temple).unwrap();
        p.experiment = Experiment::Gate;
        let (at, yaw, pitch) = p.experiment.spawn(p.location);
        p.world.remove(p.walker);
        p.walker = walker(&mut p.world, at).unwrap();
        p.yaw = yaw;
        p.pitch = pitch;
        p
    }

    #[test]
    fn mass_collapse_keeps_distant_gate_debris_falling_from_the_entrance() {
        let mut p = Playground::open(Location::Temple).unwrap();
        let start = Experiment::Collapse.spawn(Location::Temple).0;
        p.world.remove(p.walker);
        p.walker = walker(&mut p.world, start).unwrap();
        let far = DVec3::new(52., 0., 102.);
        let stone = p.world.spawn(Body::ball(far, 1., 1.)).unwrap();
        let mut input = Controls::default();
        run(&mut p, &mut input, 2);
        assert!(p.world.body(stone).unwrap().suspended);
        p.cut(Cut::Collapse);
        run(&mut p, &mut input, 6);
        let dropped = p.world.body(stone).unwrap();
        assert!(!dropped.suspended && dropped.position.z > far.z);
        assert!(!p.world.body(p.walker).unwrap().suspended);
        p.cut(Cut::Gate);
        p.cut(Cut::Collapse);
        assert_eq!(p.anchors.len(), 2, "multiple cuts share one court anchor");
    }

    #[test]
    fn temple_demolition_cuts_the_solar_disc_across_the_chunk_seam() {
        use roxlap_physics::{ChipLimits, FractureAction, TerrainDemolition};
        let mut p = Playground::open(Location::Temple).unwrap();
        let id = p.scene.grids().next().unwrap().0;
        let cells = [-2, -1, 0].map(|z| glam::IVec3::new(-54, 0, z));
        assert!(
            cells
                .iter()
                .all(|&at| p.scene.grid(id).unwrap().voxel_solid(at))
        );
        let mut cut = TerrainDemolition::new(
            &p.scene,
            id,
            cells.map(|at| (at, FractureAction::Crush)),
            ChipLimits {
                loose: 0,
                ..ChipLimits::default()
            },
        )
        .unwrap();
        cut.poll(&mut p.world, &mut p.scene, &p.chips.materials, 32)
            .unwrap()
            .unwrap();
        for at in cells {
            assert!(
                !p.scene.grid(id).unwrap().voxel_solid(at),
                "uncut disc cell at {at}"
            );
        }
    }

    #[test]
    fn collapse_streams_the_paving_and_resumes_the_front_after_a_checkpoint() {
        let mut p = Playground::open(Location::Temple).unwrap();
        p.experiment = Experiment::Collapse;
        let mut c = Controls::default();
        p.trigger_demo(&mut c);
        let id = p.scene.grids().next().unwrap().0;
        let floor = glam::IVec3::new(52, 0, 160);
        let outside = glam::IVec3::new(-200, 0, 160);
        assert!(p.scene.grid(id).unwrap().voxel_solid(floor));
        for _ in 0..220 {
            run(&mut p, &mut c, 1);
            if !p.scene.grid(id).unwrap().voxel_solid(floor) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let g = p.scene.grid(id).unwrap();
        assert!(!g.voxel_solid(floor), "X left the far foundation intact");
        assert!(g.voxel_solid(outside));
        assert!(g.voxel_solid(floor.with_z(176)));
        let path = tempfile::tempdir().unwrap();
        let slot = path.path().join("collapse");
        p.save(&slot).unwrap();
        let progress = p.arcade.as_ref().unwrap().collapse_progress().unwrap();
        let mut loaded = Playground::load(Location::Temple, &slot).unwrap();
        assert_eq!(
            loaded.arcade.as_ref().unwrap().collapse_progress(),
            Some(progress)
        );
        loaded.cut(Cut::Collapse);
        assert_eq!(
            loaded.arcade.as_ref().unwrap().collapse_progress(),
            Some(progress)
        );
        for _ in 0..150 {
            run(&mut loaded, &mut c, 1);
            if loaded.arcade.as_ref().unwrap().collapse_progress().unwrap() > progress {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        panic!("loaded collapse did not advance");
    }

    #[test]
    fn collapse_starts_at_both_wings_the_stairs_and_the_gate() {
        let mut p = Playground::open(Location::Temple).unwrap();
        p.experiment = Experiment::Collapse;
        let mut c = Controls::default();
        let id = p.scene.grids().next().unwrap().0;
        let targets = [
            [-82, 73, 146],
            [-82, -73, 146],
            [-101, 97, 68],
            [-101, -97, 68],
            [37, 43, 139],
            [-50, 20, 52],
        ]
        .map(glam::IVec3::from_array);
        let intact = |p: &Playground| {
            targets
                .iter()
                .filter(|&&q| p.scene.grid(id).unwrap().voxel_solid(q))
                .count()
        };
        assert_eq!(intact(&p), targets.len());
        p.trigger_demo(&mut c);
        let start = std::time::Instant::now();
        while intact(&p) == targets.len() {
            run(&mut p, &mut c, 1);
            assert!(start.elapsed().as_secs() < 10);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(intact(&p), 0);
        let grid = p.scene.grid(id).unwrap();
        assert!(grid.voxel_solid(glam::IVec3::new(44, 43, 139)));
        assert!(grid.voxel_solid(glam::IVec3::new(-40, 0, 48)));
        assert!(grid.voxel_solid(glam::IVec3::new(-180, 0, 142)));
    }

    #[test]
    fn shots_chip_the_courtyard_and_a_brazier() {
        let mut p = Playground::open(Location::Temple).unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 10);
        let id = p.scene.grids().next().unwrap().0;
        for (start, dir, target) in [
            (DVec3::new(-93.5, 0.5, 132.), DVec3::Z, [-94, 0, 160]),
            (DVec3::new(-101.5, 20., 151.), DVec3::Y, [-102, 39, 151]),
        ] {
            let at = glam::IVec3::from_array(target);
            assert!(p.scene.grid(id).unwrap().voxel_solid(at));
            p.works.fire(&mut p.world, start, dir, true).unwrap();
            run(&mut p, &mut c, 35);
            assert!(
                !p.scene.grid(id).unwrap().voxel_solid(at),
                "no chip at {at}"
            );
        }
        court_steps(&mut p, &mut c, 180, |_, _| false);
        let g = p.scene.grid(id).unwrap();
        assert!(
            !g.voxel_solid(glam::IVec3::new(-101, 42, 143)),
            "the weakened pedestal still carries the bowl"
        );
        assert!(!g.voxel_solid(glam::IVec3::new(-101, 42, 140)));
        assert!(g.voxel_solid(glam::IVec3::new(-101, -42, 140)));
        assert!(p.works.fragments() > 0);
    }

    #[test]
    fn observing_the_gate_does_not_break_the_gallery() {
        let mut p = at_gate();
        let mut c = Controls::default();
        court_steps(&mut p, &mut c, 600, |a, _| a.standing() < 3);
        assert_eq!(
            p.arcade.as_ref().unwrap().standing(),
            3,
            "observer {:?}",
            p.centre()
        );
        assert_eq!(p.works.fragments(), 0);
        assert!((p.centre().z - 146.).abs() < 0.5);
    }

    #[test]
    fn gate_notch_releases_stone_through_the_live_demolition_pipeline() {
        let mut p = at_gate();
        let mut c = Controls::default();
        run(&mut p, &mut c, 5);
        assert_eq!(p.arcade.as_ref().unwrap().gate_piers().count(), 2);
        let id = p.scene.grids().next().unwrap().0;
        let pier = glam::IVec3::new(37, 43, 139);
        assert!(p.scene.grid(id).unwrap().voxel_solid(pier));
        p.trigger_demo(&mut c);
        court_steps(&mut p, &mut c, 180, |_, works| works.fragments() > 0);
        let gate = p.scene.grid(id).unwrap();
        assert!(!gate.voxel_solid(pier));
        assert!(gate.voxel_solid(pier.with_z(150)));
        assert!(gate.voxel_solid(pier.with_y(-43)));
        assert!(p.works.fragments() > 0);
        assert_eq!(p.arcade.as_ref().unwrap().standing(), 3);
    }

    #[test]
    fn releasing_the_controls_on_temple_stairs_stops_the_walker() {
        let mut p = Playground::open(Location::Temple).unwrap();
        for (x, y, z, direction) in [(-142., 94., 160., 1.), (-52., 109., 126., -1.)] {
            p.world.remove(p.walker);
            p.walker = walker(&mut p.world, DVec3::new(x, y, z - HALF_HEIGHT)).unwrap();
            let mut c = Controls {
                forward: direction,
                ..Default::default()
            };
            run(&mut p, &mut c, 60);
            c.forward = 0.;
            run(&mut p, &mut c, 30);
            let stop = p.centre();
            assert!(
                stop.z + HALF_HEIGHT < z - 5. && stop.z + HALF_HEIGHT > z - 30.,
                "{stop:?}"
            );
            run(&mut p, &mut c, 240);
            assert!(
                stop.distance(p.centre()) < 0.05,
                "{stop:?} -> {:?}",
                p.centre()
            );
            // Coalesced ticks must not restart the downhill drift.
            let start = std::time::Instant::now();
            for _ in 0..15 {
                while !p.tick_live(&mut c, 5).unwrap() {
                    assert!(start.elapsed().as_secs() < 15);
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            assert!(
                stop.distance(p.centre()) < 0.05,
                "catch-up: {stop:?} -> {:?}",
                p.centre()
            );
            c.jump = true;
            run(&mut p, &mut c, 6);
            assert!(p.centre().z < stop.z - 2., "jump blocked at {stop:?}");
        }
    }

    #[test]
    fn temple_stairs_reach_all_three_storeys() {
        let mut p = Playground::open(Location::Temple).unwrap();
        for (x, y, z, end) in [
            (-142., 94., 160., 126.),
            (-52., 109., 126., 87.),
            (-150., 94., 87., 48.),
        ] {
            p.world.remove(p.walker);
            p.walker = walker(&mut p.world, DVec3::new(x, y, z - HALF_HEIGHT)).unwrap();
            let mut c = Controls {
                forward: if y > 100. { -1. } else { 1. },
                ..Controls::default()
            };
            for _ in 0..210 {
                run(&mut p, &mut c, 1);
                if (p.centre().z + HALF_HEIGHT - end).abs() < 0.25 {
                    break;
                }
            }
            assert!(
                (p.centre().z + HALF_HEIGHT - end).abs() < 0.25,
                "from {z} to {end} at {:?}",
                p.centre()
            );
        }
    }

    #[test]
    fn falling_slab_loads_the_next_gallery_on_impact_even_after_chipping() {
        let mut p = Playground::open(Location::Temple).unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 120);
        c.demolish = true;
        let mut peak = 0_f64;
        court_steps(&mut p, &mut c, 160, |arcade, works| {
            if works.secondary_hits() > 0 {
                peak = peak.max(arcade.live_newtons());
            }
            arcade.standing() < 2
        });
        assert!(
            peak > 10_000.,
            "only resting weight reached the masonry: {peak} N"
        );
        assert!(
            p.arcade.as_ref().unwrap().standing() < 2,
            "delayed second failure"
        );
    }

    #[test]
    fn temple_waits_for_a_real_landing_before_breaking_the_lower_gallery() {
        let mut p = Playground::open(Location::Temple).unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 180);
        assert_eq!(p.arcade.as_ref().unwrap().standing(), 3);
        assert_eq!(p.works.fragments(), 0);
        c.demolish = true;
        let mut detached = false;
        court_steps(&mut p, &mut c, 600, |arcade, works| {
            detached |= arcade.standing() == 2 && works.secondary_hits() == 0;
            arcade.standing() < 2
        });
        assert!(detached);
        assert!(p.works.secondary_hits() > 0);
        assert!(p.arcade.as_ref().unwrap().standing() < 2);
    }

    #[test]
    fn temple_catching_the_deck_stops_the_cascade() {
        let mut p = Playground::open(Location::Temple).unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 120);
        // Catch the first slab on an independent platform halfway down.
        let id = p.scene.grids().next().unwrap().0;
        p.scene.grid_mut(id).unwrap().set_rect(
            [-53, -23, 70].into(),
            [-28, 23, 72].into(),
            Some(architecture::paint(architecture::IRON)),
        );
        // The key press coincides with the asynchronous platform edit.
        c.demolish = true;
        court_steps(&mut p, &mut c, 320, |_, _| false);
        let arcade = p.arcade.as_ref().unwrap();
        assert_eq!(arcade.standing(), 2);
        assert!(p.works.fragments() > 0);
        assert_eq!(p.works.secondary_hits(), 0);
        // The player is still standing on the independently founded approach.
        assert!((arcade.live_newtons() - MASS * 9.81).abs() < 0.01);
        assert!(arcade.piers().all(|(_, b)| b.damage() == 0.));
    }

    #[test]
    fn temple_offering_overloads_a_sound_gallery_without_a_blast() {
        let mut p = Playground::open(Location::Temple).unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 120);
        assert!(p.can_release());
        let baseline = p.arcade.as_ref().unwrap().live_newtons();
        assert!((baseline - MASS * 9.81).abs() < 0.01);
        c.release = true;
        let mut loaded = false;
        let mut stress_ticks = 0;
        court_steps(&mut p, &mut c, 420, |arcade, _| {
            if arcade.live_newtons() - baseline > 1000. {
                stress_ticks += 1;
            }
            loaded |= arcade.live_newtons() - baseline > 1000.
                && arcade.piers().any(|(_, b)| b.utilization > 1.);
            arcade.standing() < 3
        });
        assert!(loaded && stress_ticks > 5);
        assert_eq!(p.works.secondary_hits(), 0);
        assert!(p.arcade.as_ref().unwrap().standing() < 3);
    }

    #[test]
    fn cascade_notch_breaks_only_after_overload_then_drops_every_span() {
        let mut p = Playground::open(Location::Aqueduct).unwrap();
        let mut c = Controls::default();
        p.works.set_debris_budget(0);
        run(&mut p, &mut c, 120);
        let standing = |p: &Playground| p.arcade.as_ref().unwrap().standing();
        assert_eq!(standing(&p), 7);
        assert_eq!(p.works.fragments(), 0);
        c.demolish = true;
        run(&mut p, &mut c, 1);
        assert_eq!(standing(&p), 7);
        let mut stages = vec![7];
        let mut tipped = false;
        let mut fallen = false;
        let mut spans = std::collections::HashSet::new();
        let start = std::time::Instant::now();
        let mut active = 0;
        while active < 600 {
            run(&mut p, &mut c, 1);
            let count = standing(&p);
            if Some(&count) != stages.last() {
                stages.push(count);
            }
            // Watch actual deck bodies, excluding loose chips and shafts.
            for id in p.works.bodies(Kind::DEBRIS) {
                let body = p.world.body(id).unwrap();
                if p.works.count(id) > 2000 && body.position.z < 108. {
                    spans.insert(id);
                }
                if spans.contains(&id) {
                    tipped |= body.rotation.to_axis_angle().1.abs() > 0.3;
                    fallen |= body.position.z > 120.;
                }
            }
            if count == 0 && spans.len() >= 6 && tipped && fallen {
                break;
            }
            if p.arcade.as_ref().unwrap().pending() {
                std::thread::sleep(std::time::Duration::from_millis(2));
            } else {
                active += 1;
            }
            assert!(start.elapsed().as_secs() < 30);
        }
        assert_eq!(stages.first(), Some(&7));
        assert_eq!(stages.get(1), Some(&6));
        assert_eq!(stages.last(), Some(&0));
        assert!(stages.len() >= 5, "distinct failures: {stages:?}");
        assert_eq!(spans.len(), 6, "all spans bypass the chip budget");
        assert!(tipped && fallen, "the masonry must visibly rotate and drop");
    }

    #[test]
    fn cascade_can_start_with_the_edit_brush_without_a_charge() {
        let mut p = Playground::open(Location::Aqueduct).unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 60);
        p.editing = true;
        p.scroll(-1.);
        assert_eq!(p.brush, 2);
        p.scroll(1.);
        p.scroll(1.);
        assert_eq!(p.brush, 3);
        assert!(p.edit(false).unwrap());
        run(&mut p, &mut c, 10);
        assert_eq!(p.arcade.as_ref().unwrap().standing(), 7);
        assert!(p.edit(false).unwrap());
        expect_pier_failure(&mut p, &mut c);
    }

    #[test]
    fn cascade_starts_when_a_heavy_shot_chips_the_shaft() {
        let mut p = Playground::open(Location::Aqueduct).unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 60);
        p.fire(true).unwrap();
        expect_pier_failure(&mut p, &mut c);
    }

    fn expect_pier_failure(p: &mut Playground, c: &mut Controls) {
        let start = std::time::Instant::now();
        let mut active = 0;
        while active < 600 {
            run(p, c, 1);
            let arcade = p.arcade.as_ref().unwrap();
            if arcade.standing() < 7 {
                return;
            }
            if arcade.pending() {
                // A poll of the background solver is not an overload step.
                assert!(start.elapsed().as_secs() < 30, "masonry worker stalled");
                std::thread::sleep(std::time::Duration::from_millis(2));
            } else {
                active += 1;
            }
        }
        panic!("damaged central pier never failed");
    }

    #[test]
    fn cascade_limits_accept_positive_counts() {
        let limits =
            fracture_budget(["--fractures-per-tick=3", "--fracture-cells=8000"].into_iter())
                .unwrap();
        assert_eq!((limits.bodies, limits.cells), (3, 8000));
        for arg in [
            "--fractures-per-tick=0",
            "--fractures-per-tick=bad",
            "--fracture-cells=0",
            "--fracture-cells=-1",
        ] {
            assert!(fracture_budget([arg].into_iter()).is_err());
        }
    }

    #[test]
    fn physics_radius_defaults_to_230_and_accepts_positive_scene_units() {
        let parse =
            |value: &str| physics_radius(std::iter::once(format!("--physics-radius={value}")));
        assert_eq!(physics_radius(std::iter::empty()).unwrap(), 230.);
        assert_eq!(parse("115.5").unwrap(), 115.5);
        for bad in ["", "abc", "-1", "0", "NaN", "inf"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn walk_across_loaded_planks_push_gate_and_find_balance_beam() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 180);
        let ground = |p: &Playground| {
            p.world
                .ray(DVec3::new(4., 0., 110.), DVec3::Z, 70., Some(p.walker))
                .unwrap()
        };
        let rest = ground(&p);
        assert_eq!(p.works.kind(rest.body.unwrap()), Some(Kind::DECK));
        c.forward = 1.;
        run(&mut p, &mut c, 155);
        let loaded = ground(&p);
        assert!(p.centre().x.abs() < 9. && p.centre().z < 163.);
        assert!(loaded.point.z > rest.point.z + 0.12);
        run(&mut p, &mut c, 80);
        assert!(p.centre().x > 65., "{:?}", p.centre());
        assert_eq!(p.aimed(), Some(Kind::GATE));
        c.push = 1.;
        let door = p.target().unwrap().0;
        run(&mut p, &mut c, 54);
        assert!(p.world.body(door).unwrap().rotation.to_scaled_axis().z < -1.);
        assert!(p.centre().x > 107., "{:?}", p.centre());
        p.yaw = 0.0;
        p.pitch = 0.30;
        assert_eq!(p.aimed(), Some(Kind::BALANCE));
        let beam = p.target().unwrap().0;
        c.forward = 0.;
        assert!(p.can_release());
        let cargo = p
            .world
            .ray(
                DVec3::new(f64::from(architecture::HAMMER_X), -20., 95.),
                DVec3::Z,
                60.,
                None,
            )
            .unwrap()
            .body
            .unwrap();
        assert_eq!(p.works.kind(cargo), Some(Kind::CARGO));
        let initial = p.world.body(cargo).unwrap().position.z;
        let mut peak = initial;
        let mut angle = 0_f64;
        c.release = true;
        for _ in 0..100 {
            run(&mut p, &mut c, 1);
            peak = peak.min(p.world.body(cargo).unwrap().position.z);
            angle = angle.max(p.world.body(beam).unwrap().rotation.to_scaled_axis().x);
        }
        assert!(!p.can_release());
        assert!(angle > 0.15, "{angle}");
        assert!(initial - peak > 12., "launch {}", initial - peak);
    }
    #[test]
    fn bell_and_cargo_are_reachable_and_movable_from_spawn() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 90);
        for (yaw, kind) in [(-0.61, Kind::BELL), (0.51, Kind::CARGO)] {
            p.yaw = yaw;
            assert_eq!(p.aimed(), Some(kind));
            let (id, _) = p.target().unwrap();
            let start = p.world.body(id).unwrap().position;
            c.push = if kind == Kind::BELL { -1. } else { 1. };
            run(&mut p, &mut c, 18);
            let dx = p.world.body(id).unwrap().position.x - start.x;
            if kind == Kind::BELL {
                assert!(dx < -2.);
            } else {
                assert!(dx > 2.);
            }
        }
    }

    #[test]
    fn jump_then_walk_off_the_ledge_and_respawn() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 10);
        c.jump = true;
        run(&mut p, &mut c, 20);
        assert!(p.centre().z < START.z - 10.);
        run(&mut p, &mut c, 60);
        assert!((p.centre().z - START.z).abs() < 0.1);
        c.forward = -1.;
        let first = p.walker;
        for _ in 0..110 {
            run(&mut p, &mut c, 1);
            if p.walker != first {
                break;
            }
        }
        assert!(p.world.body(first).is_none());
        assert_eq!(p.centre(), START);
    }
    #[test]
    fn bridge_settles_and_bends_gradually_under_a_walker() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        let deck = p.works.bodies(Kind::DECK);
        assert_eq!(deck.len(), 12);
        let settled = |p: &Playground| deck.iter().all(|&id| p.world.body(id).unwrap().sleeping);
        run(&mut p, &mut c, 240);
        assert!(settled(&p));
        for (ticks, forward) in [(155, 1.), (120, 0.), (75, 1.)] {
            c.forward = forward;
            for _ in 0..ticks {
                run(&mut p, &mut c, 1);
                for pair in deck.windows(2) {
                    let rotation = |i| p.world.body(pair[i]).unwrap().rotation;
                    let bend = rotation(0).angle_between(rotation(1)).abs().to_degrees();
                    assert!(bend < 10., "bend {bend}°");
                }
            }
        }
        assert!(p.centre().x > 65.);
        c.forward = 0.;
        run(&mut p, &mut c, 240);
        assert!(settled(&p));
    }

    #[test]
    fn pulling_a_plank_lifts_it_and_the_deck_settles_again() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 180);
        c.forward = 1.;
        run(&mut p, &mut c, 90);
        c.forward = 0.;
        run(&mut p, &mut c, 40);
        p.pitch = 0.49;
        assert_eq!(p.aimed(), Some(Kind::DECK));
        p.begin_drag().unwrap();
        let rest = p.drag_point().unwrap();
        p.pitch = -0.5;
        run(&mut p, &mut c, 90);
        let rise = rest.z - p.drag_point().unwrap().z;
        assert!((0.2..8.).contains(&rise));
        p.end_drag();
        run(&mut p, &mut c, 240);
        assert!(
            p.works
                .bodies(Kind::DECK)
                .into_iter()
                .all(|id| p.world.body(id).unwrap().sleeping)
        );
    }

    #[test]
    fn bell_has_a_smaller_hit_radius_and_loses_swing_after_a_pull() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 120);
        p.yaw = -0.61;
        let (id, hit) = p.target().unwrap();
        let rest = p.world.body(id).unwrap().position;
        let radius = hit.point.distance(rest);
        c.push = -1.;
        let mut swing = |ticks| {
            let mut peak = 0_f64;
            for _ in 0..ticks {
                run(&mut p, &mut c, 1);
                peak = peak.max(p.world.body(id).unwrap().position.distance(rest));
            }
            peak
        };
        let early = swing(120);
        swing(360);
        let late = swing(120);
        assert!((6.5..8.5).contains(&radius));
        assert!(early > 8. && late < early * 0.08);
    }

    #[test]
    fn temple_checkpoint_survives_restart_and_a_second_cut() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("temple");
        let visit = |p: &mut Playground, x| {
            p.world.remove(p.walker);
            p.walker = walker(&mut p.world, DVec3::new(x, 0., 146.)).unwrap();
        };
        let mut input = Controls::default();
        let mut p = Playground::open(Location::Temple).unwrap();
        p.experiment = Experiment::Colonnade;
        p.anchors[0].radius = 32.;
        visit(&mut p, -119.);
        p.works.drop_test_stone(&mut p.world, [-93, 0, 152].into());
        court_steps(&mut p, &mut input, 450, |_, w| w.rubble_count() == 1);
        let hit = p
            .scene
            .raycast([-93., 0., 152.].into(), DVec3::Z, 20.)
            .unwrap();
        assert!(p.works.is_rubble(hit.grid));
        let ground = p.scene.grids().find(|(id, _)| *id != hit.grid).unwrap().0;
        let hole = glam::IVec3::new(-104, 4, 160);
        assert!(p.scene.grid(ground).unwrap().voxel_solid(hole));
        p.scene.grid_mut(ground).unwrap().set_voxel(hole, None);
        visit(&mut p, 25.);
        run(&mut p, &mut input, 5);
        assert_eq!(p.works.cached_stones(), 1);
        p.cut(Cut::Column);
        p.save(&path).unwrap();
        drop(p);
        let mut loaded = Playground::load(Location::Temple, &path).unwrap();
        assert!(loaded.colonnade());
        assert!(loaded.arcade.as_ref().unwrap().pending());
        assert_eq!(loaded.works.cached_stones(), 1);
        assert!(!loaded.scene.grid(ground).unwrap().voxel_solid(hole));
        visit(&mut loaded, -119.);
        run(&mut loaded, &mut input, 2);
        assert!(loaded.scene.grid(hit.grid).unwrap().voxel_solid(hit.voxel));
        loaded.pitch = (23f64).atan2(26.);
        loaded.begin_drag().unwrap();
        assert!(loaded.drag_point().is_none());
        assert_eq!(loaded.works.rubble_count(), 1);
        loaded.save(&path).unwrap();
        drop(loaded);
        let p = Playground::load(Location::Temple, &path).unwrap();
        assert_eq!(p.works.fragments(), 0);
        assert_eq!(p.works.rubble_count() + p.works.cached_stones(), 1);
        assert!(p.drag_point().is_none());
        assert!(p.scene.grid(hit.grid).unwrap().voxel_solid(hit.voxel));
        assert!(Playground::load(Location::Foundry, &path).is_err());
    }

    #[test]
    fn workshop_checkpoint_preserves_dropped_weight_and_bell_links() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("workshop");
        let mut p = Playground::open(Location::Foundry).unwrap();
        p.world.remove(p.walker);
        p.walker = walker(
            &mut p.world,
            DVec3::new(f64::from(architecture::HAMMER_X) - 25., 0., 146.),
        )
        .unwrap();
        assert!(p.can_release());
        let mut input = Controls {
            release: true,
            ..Controls::default()
        };
        run(&mut p, &mut input, 5);
        assert!(p.works.latch.is_none());
        let bell = p.works.bodies(Kind::BELL)[0];
        let before = p.world.body(bell).unwrap().position;
        p.save(&path).unwrap();
        drop(p);
        let mut restored = Playground::load(Location::Foundry, &path).unwrap();
        assert!(restored.works.latch.is_none());
        let bell = restored.works.bodies(Kind::BELL)[0];
        assert_eq!(restored.world.body(bell).unwrap().position, before);
        assert!(
            restored
                .world
                .joint_attachments(restored.works.bell.unwrap())
                .is_some()
        );
        run(&mut restored, &mut input, 4);
        std::fs::write(&path, b"broken").unwrap();
        assert!(Playground::load(Location::Foundry, &path).is_err());
        run(&mut restored, &mut input, 1);
    }

    #[test]
    fn walking_away_and_back_keeps_merged_stones_in_terrain() {
        let mut p = Playground::open(Location::Temple).unwrap();
        let mut input = Controls::default();
        p.anchors[0].radius = 32.;
        let visit = |p: &mut Playground, x| {
            p.world.remove(p.walker);
            p.walker = walker(&mut p.world, DVec3::new(x, 0., 146.)).unwrap();
        };
        visit(&mut p, -119.);
        p.works.drop_test_stone(&mut p.world, [-93, 0, 152].into());
        court_steps(&mut p, &mut input, 450, |_, w| w.rubble_count() == 1);
        assert_eq!(p.works.rubble_count(), 1);
        let hit = p
            .scene
            .raycast([-93., 0., 152.].into(), DVec3::Z, 20.)
            .unwrap();
        assert!(p.works.is_rubble(hit.grid));
        visit(&mut p, 25.);
        run(&mut p, &mut input, 4);
        assert_eq!(p.works.rubble_count(), 0);
        assert!(p.debris_summary().contains("1 cached stone"));
        assert_eq!(p.scene.grid(hit.grid).unwrap().chunk_count(), 0);
        visit(&mut p, -119.);
        run(&mut p, &mut input, 1);
        assert_eq!(p.works.rubble_count(), 1);
        assert!(p.scene.grid(hit.grid).unwrap().voxel_solid(hit.voxel));
        p.pitch = (23f64).atan2(26.);
        p.begin_drag().unwrap();
        assert!(p.drag_point().is_none());
        assert_eq!(p.works.fragments(), 0);
        assert_eq!(p.works.rubble_count(), 1);
    }

    #[test]
    fn merged_rubble_stays_terrain_on_repeated_grabs_and_pushes() {
        let mut p = Playground::open(Location::Temple).unwrap();
        p.world.remove(p.walker);
        p.walker = walker(&mut p.world, DVec3::new(-119., 0., 146.)).unwrap();
        p.works.drop_test_stone(&mut p.world, [-93, 0, 152].into());
        let mut input = Controls::default();
        p.pitch = (23f64).atan2(26.);
        court_steps(&mut p, &mut input, 450, |_, w| w.rubble_count() == 1);
        assert_eq!(p.works.rubble_count(), 1);
        let cam = p.camera();
        let hit = p
            .scene
            .raycast(cam.pos.into(), cam.forward.into(), REACH)
            .unwrap();
        assert!(p.works.is_rubble(hit.grid));
        for _ in 0..3 {
            p.begin_drag().unwrap();
            assert!(p.drag_point().is_none(), "grab reconstructed a merged body");
            p.end_drag();
            for force in [1., -1.] {
                input.push = force;
                run(&mut p, &mut input, 1);
                assert_eq!(p.works.rubble_count(), 1);
                assert_eq!(p.works.fragments(), 0);
                assert!(p.scene.grid(hit.grid).unwrap().voxel_solid(hit.voxel));
            }
        }
    }

    #[test]
    fn explicitly_liftable_rubble_can_be_grabbed_dropped_and_pushed_again() {
        let mut p = Playground::open(Location::Temple).unwrap();
        p.works.configure_rubble(["--liftable-rubble"]).unwrap();
        p.world.remove(p.walker);
        p.walker = walker(&mut p.world, DVec3::new(-119., 0., 146.)).unwrap();
        p.works.drop_test_stone(&mut p.world, [-93, 0, 152].into());
        let mut input = Controls::default();
        p.pitch = (23f64).atan2(26.);
        court_steps(&mut p, &mut input, 450, |_, w| w.rubble_count() == 1);
        assert_eq!(p.works.rubble_count(), 1);
        let cam = p.camera();
        let hit = p
            .scene
            .raycast(cam.pos.into(), cam.forward.into(), REACH)
            .unwrap();
        assert!(p.works.is_rubble(hit.grid));
        p.begin_drag().unwrap();
        assert!(p.drag_point().unwrap().distance(hit.world) < 1e-6);
        assert_eq!(p.works.rubble_count(), 0);
        p.end_drag();
        court_steps(&mut p, &mut input, 450, |_, w| w.rubble_count() == 1);
        assert_eq!(p.works.rubble_count(), 1);
        input.push = 1.;
        run(&mut p, &mut input, 1);
        assert_eq!(p.works.rubble_count(), 0);
        assert_eq!(p.works.fragments(), 1);
    }

    #[test]
    fn drag_follows_the_picked_corner_with_lag_then_drops_the_crate() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 180);
        p.begin_drag().unwrap();
        assert!(p.drag_point().is_none());
        p.yaw = 0.58;
        p.pitch = -0.13;
        let (id, hit) = p.target().unwrap();
        assert_eq!(p.works.kind(id), Some(Kind::CARGO));
        let start = p.world.body(id).unwrap().position;
        p.begin_drag().unwrap();
        assert!(p.drag_point().unwrap().distance(hit.point) < 1e-6);
        p.pitch -= 0.16;
        run(&mut p, &mut c, 1);
        let rise = start.z - p.world.body(id).unwrap().position.z;
        assert!((0.001..1.).contains(&rise), "first tick {rise}");
        for _ in 0..24 {
            p.yaw -= 0.01;
            p.pitch -= 0.011;
            run(&mut p, &mut c, 1);
        }
        p.scroll(4.);
        run(&mut p, &mut c, 100);
        let eye = DVec3::from_array(p.camera().pos);
        let depth = hit.point.distance(eye) - SCALE;
        let target = eye + DVec3::from_array(p.camera().forward) * depth;
        let point = p.drag_point().unwrap();
        let held = p.world.body(id).unwrap();
        assert!(point.distance(target) < 1., "anchor {point}, goal {target}");
        assert!(
            start.z - held.position.z > 8. && start.y - held.position.y > 10.,
            "{start} to {}",
            held.position
        );
        assert!(held.rotation.to_scaled_axis().length() > 0.3);
        p.end_drag();
        p.end_drag();
        assert!(p.drag_point().is_none());
        run(&mut p, &mut c, 22);
        assert!(p.world.body(id).unwrap().position.z > held.position.z + 6.);
    }

    #[test]
    fn walking_away_from_a_pinned_bell_breaks_the_grip() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 90);
        p.yaw = -0.61;
        p.begin_drag().unwrap();
        let grip = p.drag.unwrap();
        p.scroll(100.);
        assert!(p.drag.unwrap().depth >= SCALE);
        p.scroll(-100.);
        assert_eq!(p.drag.unwrap().depth, REACH);
        p.yaw = 1.57;
        c.forward = 1.;
        run(&mut p, &mut c, 70);
        assert!(p.drag_point().is_none());
        let Handle::Rigid(joint) = grip.handle else {
            panic!("expected bell")
        };
        assert!(!p.world.disconnect(joint));
    }

    #[test]
    fn carving_the_ground_updates_the_ray_and_the_walker_collision() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 60);
        let before = p.centre();
        p.pitch = 1.45;
        p.brush = 2;
        let cam = p.camera();
        let cast = |p: &Playground| {
            p.scene
                .raycast(cam.pos.into(), cam.forward.into(), REACH)
                .unwrap()
        };
        let ground = cast(&p);
        let Some(Selection::Ground(_, hit, _)) = p.selection() else {
            panic!("missed the floor")
        };
        assert_eq!(hit.normal, glam::IVec3::NEG_Z, "{ground:?}");
        assert!(!p.edit(true).unwrap());
        assert!(p.edit(false).unwrap());
        assert_eq!(cast(&p).voxel.z, ground.voxel.z + 1);
        run(&mut p, &mut c, 4);
        let at = p
            .world
            .ray(cam.pos.into(), cam.forward.into(), REACH, Some(p.walker))
            .unwrap();
        assert!((at.point.z - cast(&p).world.z).abs() < 0.01);
        assert!(p.centre().distance(before) < 1.);
    }

    #[test]
    fn carving_and_building_change_only_the_picked_crate() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 120);
        p.yaw = 0.58;
        p.pitch = -0.13;
        let prop = |p: &Playground| match p.selection().unwrap() {
            Selection::Prop(hit) => hit,
            Selection::Ground(..) => panic!("crate occluded"),
        };
        let hit = prop(&p);
        let other = p
            .works
            .bodies(Kind::CARGO)
            .into_iter()
            .find(|&id| id != hit.body)
            .unwrap();
        let original = p.works.count(hit.body);
        assert_eq!(original, 14 * 14 * 14);
        assert!(p.edit(true).unwrap());
        let next = prop(&p);
        assert_eq!(next.hit.cell, hit.hit.cell + hit.hit.normal);
        assert_eq!(p.works.count(hit.body), original + 1);
        assert!(p.edit(false).unwrap());
        assert_eq!(prop(&p).hit.cell, hit.hit.cell);
        p.brush = 1;
        assert!(p.edit(false).unwrap());
        assert_eq!(p.works.count(hit.body), original - 9);
        assert_eq!(p.works.count(other), original);
        assert!(prop(&p).hit.distance > hit.hit.distance);
        run(&mut p, &mut c, 2);
        let (id, face) = p.target().unwrap();
        assert_eq!(id, hit.body);
        assert!(face.point.distance(p.camera().pos.into()) > hit.hit.distance);
        p.yaw = 0.;
        assert!(!p.edit(true).unwrap());
    }

    #[test]
    fn only_a_clapper_impact_rings_the_bell() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 180);
        assert!(p.take_strike().is_none());
        p.yaw = -0.61;
        c.push = -1.;
        let mut hits = Vec::new();
        for tick in 0..600 {
            run(&mut p, &mut c, 1);
            if let Some(strike) = p.take_strike() {
                hits.push((tick, strike.gain));
            }
        }
        assert!(!hits.is_empty() && hits.len() < 16);
        assert!(hits[0].0 > 0 && hits[0].0 < 60 && hits[0].1 > 0.);
        assert!(hits.last().unwrap().0 < 480);
    }

    #[test]
    fn stones_need_a_heavier_shot_than_glass() {
        for (kind, heavy, breaks) in [
            (Kind::GLASS, false, true),
            (Kind::STONE, false, false),
            (Kind::STONE, true, true),
        ] {
            let mut play = Playground::new().unwrap();
            let mut controls = Controls::default();
            run(&mut play, &mut controls, 150);
            let bodies = play.works.bodies(kind);
            assert_eq!(bodies.len(), 1);
            let start = play.world.body(bodies[0]).unwrap().position;
            play.yaw = start.y.atan2(start.x - START.x);
            play.pitch = 0.11;
            assert_eq!(play.aimed(), Some(kind));
            play.fire(heavy).unwrap();
            let mut first = None;
            for _ in 0..30 {
                run(&mut play, &mut controls, 1);
                let mut hits = play
                    .impacts
                    .as_slice()
                    .iter()
                    .filter(|h| h.body == bodies[0]);
                if first.is_none()
                    && let Some(hit) = hits.next()
                {
                    assert!(
                        hits.next().is_none(),
                        "seam split the contact at {:?}",
                        play.impacts.as_slice()
                    );
                    first = Some(*hit);
                }
            }
            let hit = first.expect("the shot should hit the panel");
            assert!(hit.normal.y < -0.99);
            assert!((if heavy { 25.0..45.0 } else { 9.0..16.0 }).contains(&hit.impulse));
            play.works.drain_fractures(&mut play.world);
            let parts = play.works.bodies(kind);
            let sizes: Vec<_> = parts.iter().map(|&id| play.works.count(id)).collect();
            assert_eq!(parts.len() > 1, breaks, "{kind:?}, {sizes:?}");
            if !breaks {
                assert_eq!(sizes, [22 * 8 * 28]);
            }
            run(&mut play, &mut controls, 150);
            assert!(play.works.bodies(kind).len() < 40);
        }
    }

    #[test]
    fn shot_takes_a_real_chip_out_of_the_quarry_and_the_hole_stays_open() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 120);
        p.yaw = -std::f64::consts::FRAC_PI_2;
        p.pitch = 0.02;
        let before = p.works.bodies(Kind::DEBRIS).len();
        let g = p.scene.grids().next().unwrap().0;
        let section = |p: &Playground| {
            (130..148)
                .flat_map(|z| (-147..=-139).map(move |x| glam::IVec3::new(x, -53, z)))
                .filter(|&v| p.scene.grid(g).unwrap().voxel_solid(v))
                .count()
        };
        let original = section(&p);
        assert_eq!(original, 162);
        p.fire(false).unwrap();
        let mut start = None;
        let mut travel = 0_f64;
        for _ in 0..40 {
            run(&mut p, &mut c, 1);
            if let Some(&id) = p.works.bodies(Kind::DEBRIS).first() {
                let state = p.world.body(id).unwrap();
                let y = *start.get_or_insert(state.position.y);
                travel = travel.max(state.position.y - y);
            }
        }
        assert!(travel > 3., "stuck chip travelled {travel}");
        let debris = p.works.bodies(Kind::DEBRIS);
        assert!(debris.len() > before);
        assert!(p.works.count(debris[before]) >= 32);
        let after = section(&p);
        assert!(after < original);
        run(&mut p, &mut c, 90);
        assert_eq!(section(&p), after);
    }

    #[test]
    fn demolition_drops_all_eight_supports_and_preserves_the_bell() {
        for slots in [0, 64] {
            let mut p = Playground::new().unwrap();
            p.works.set_debris_budget(slots);
            let mut c = Controls::default();
            run(&mut p, &mut c, 120);
            c.demolish = true;
            run(&mut p, &mut c, 1);
            assert!(p.works.bodies(Kind::DEBRIS).is_empty());
            let start = std::time::Instant::now();
            while p.works.fragments() == 0 {
                assert!(start.elapsed().as_secs() < 15);
                std::thread::sleep(std::time::Duration::from_millis(1));
                run(&mut p, &mut c, 1);
            }
            p.works.check_demolition_joints(&p.world);
            let grid = p.scene.grids().next().unwrap().1;
            for (x, y) in [
                (-143, -56),
                (-112, -56),
                (-80, -62),
                (-80, -26),
                (-54, -22),
                (-54, 22),
                (54, -22),
                (54, 22),
            ] {
                assert!(
                    !grid.voxel_solid(glam::IVec3::new(x, y, 125)),
                    "support at {x},{y}"
                );
                assert!(grid.voxel_solid(glam::IVec3::new(x, y, 155)));
            }
            let ids = p.works.bodies(Kind::DEBRIS);
            if slots == 0 {
                assert_eq!(ids.len(), 6);
            } else {
                assert!(ids.len() >= 50);
            }
            assert!(p.world.joint_attachments(p.works.bell.unwrap()).is_some());
            run(&mut p, &mut c, 90);
            assert!(
                p.world
                    .body(p.works.bodies(Kind::BELL)[0])
                    .unwrap()
                    .position
                    .z
                    > 141.
            );
        }
    }

    #[test]
    fn zero_chip_budget_still_carves_the_quarry() {
        let mut p = Playground::new().unwrap();
        p.works.set_debris_budget(0);
        let mut c = Controls::default();
        run(&mut p, &mut c, 120);
        p.yaw = -std::f64::consts::FRAC_PI_2;
        p.pitch = 0.02;
        p.fire(false).unwrap();
        run(&mut p, &mut c, 40);
        assert!(p.works.bodies(Kind::DEBRIS).is_empty());
        assert!(
            !p.scene
                .grids()
                .next()
                .unwrap()
                .1
                .voxel_solid(glam::IVec3::new(-143, -53, 136))
        );
        assert!(p.debris_summary().is_empty());
    }

    #[test]
    fn quarry_debris_leaves_and_returns_without_restoring_the_pillar() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 120);
        p.yaw = -std::f64::consts::FRAC_PI_2;
        p.pitch = 0.02;
        p.fire(false).unwrap();
        run(&mut p, &mut c, 240);
        let ids = p.works.bodies(Kind::DEBRIS);
        assert!(!ids.is_empty());
        let cells = |p: &Playground| {
            p.works
                .bodies(Kind::DEBRIS)
                .iter()
                .map(|&id| p.works.count(id))
                .sum::<u32>()
        };
        let original = cells(&p);
        let hole = |p: &Playground| {
            p.scene
                .grids()
                .next()
                .unwrap()
                .1
                .voxel_solid(glam::IVec3::new(-143, -53, 136))
        };
        assert!(!hole(&p));
        let relocate = |p: &mut Playground, pos| {
            assert!(p.world.remove(p.walker));
            p.walker = walker(&mut p.world, pos).unwrap();
        };
        // Watch a tossed flake from the opposite bank, beyond the old 115-unit radius.
        let chip = ids[0];
        let start = p.world.body(chip).unwrap().position;
        p.world.apply_impulse(chip, -DVec3::Z * 10.).unwrap();
        relocate(&mut p, DVec3::new(65., 0., 146.));
        run(&mut p, &mut c, 3);
        assert!(p.world.body(chip).expect("chip still in range").position.z < start.z);

        relocate(&mut p, DVec3::new(168., -17., 146.));
        run(&mut p, &mut c, 10);
        assert!(p.works.bodies(Kind::DEBRIS).is_empty());
        assert!(ids.iter().all(|&id| p.world.body(id).is_none()));
        assert_eq!(p.debris.archived(), ids.len());
        assert!(p.debris_summary().contains("0 live"));
        assert!(
            p.works
                .bell
                .is_some_and(|j| p.world.joint_attachments(j).is_some())
        );
        relocate(&mut p, START);
        run(&mut p, &mut c, 1);
        assert_eq!(cells(&p), original);
        assert_eq!(p.debris.archived(), 0);
        assert!(!hole(&p));
        assert!(
            p.works
                .bodies(Kind::DEBRIS)
                .iter()
                .all(|id| !ids.contains(id))
        );
    }

    #[test]
    fn a_heavy_shot_splinters_the_near_bridge_post() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 90);
        p.yaw = (-22_f64).atan2(89.);
        p.pitch = -0.18;
        let id = p.scene.grids().next().unwrap().0;
        let post = |p: &Playground| {
            (121..152)
                .flat_map(|z| (-25..=-19).map(move |y| glam::IVec3::new(-57, y, z)))
                .filter(|&v| p.scene.grid(id).unwrap().voxel_solid(v))
                .count()
        };
        let original = post(&p);
        p.fire(true).unwrap();
        run(&mut p, &mut c, 65);
        assert!(post(&p) < original);
        let debris = p.works.bodies(Kind::DEBRIS);
        assert!(
            debris
                .iter()
                .any(|&id| p.world.body(id).unwrap().position.x < -60.)
        );
    }

    #[test]
    fn swinging_the_ram_chips_the_harder_pillar() {
        let mut p = Playground::new().unwrap();
        let mut c = Controls::default();
        run(&mut p, &mut c, 90);
        p.yaw = (-45_f64).atan2(31.);
        p.pitch = 0.06;
        assert_eq!(p.aimed().unwrap().name, "Battering ram");
        c.push = -1.;
        run(&mut p, &mut c, 175);
        assert!(!p.works.bodies(Kind::DEBRIS).is_empty());
    }
}
