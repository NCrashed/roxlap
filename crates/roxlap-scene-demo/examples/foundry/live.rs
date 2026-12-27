//! The window never borrows the running Playground. Mouse look is local,
//! while clicks carry the aim at the instant they were issued.
use crate::slots::Save;
use crate::{
    play::{Controls, Location, Playground, Strike},
    props::{Drawing, Models},
    view::Hud,
};
use glam::{DVec3, IVec3};
use roxlap_core::Camera;
use roxlap_formats::vxl::Vxl;
use roxlap_physics::{BodyId, DT, Simulation, SimulationThread};
use roxlap_render::SceneRenderer;
use roxlap_scene::{DirtyExtent, GridId, Scene};
use std::{
    io,
    sync::mpsc,
    time::{Duration, Instant},
};

#[derive(Clone, Copy)]
struct Aim {
    walker: BodyId,
    yaw: f64,
    pitch: f64,
}

impl Aim {
    fn read(p: &Playground) -> Self {
        Self {
            walker: p.walker,
            yaw: p.yaw,
            pitch: p.pitch,
        }
    }

    fn apply(self, p: &mut Playground) {
        // An input packet can be in flight while the walker respawns.
        if self.walker == p.walker {
            p.yaw = self.yaw;
            p.pitch = self.pitch;
        }
    }
}

#[derive(Clone, Copy)]
pub enum Action {
    Cut(crate::props::cascade::Cut),
    Editing(bool),
    Edit(bool),
    Scroll(f64),
    Fire(bool),
    Grab,
    Drop,
    Blur,
}

#[derive(Default)]
struct Input {
    save: Option<Save>,
    actions: Vec<(Aim, Action)>,
    movement: Option<(Aim, Controls)>,
}

struct World {
    save: Option<Save>,
    play: Playground,
    controls: Controls,
}

impl World {
    fn command(&mut self, action: Action) -> io::Result<()> {
        let p = &mut self.play;
        match action {
            Action::Cut(cut) => p.cut(cut),
            Action::Editing(editing) => {
                p.end_drag();
                p.editing = editing;
            }
            Action::Edit(add) => return p.edit(add).map(|_| ()),
            Action::Scroll(lines) => p.scroll(lines),
            Action::Fire(heavy) => return p.fire(heavy),
            Action::Grab => return p.begin_drag(),
            Action::Drop => p.end_drag(),
            Action::Blur => {
                p.end_drag();
                self.controls = Controls::default();
            }
        }
        Ok(())
    }

    fn receive(&mut self, input: Input) -> io::Result<()> {
        if let Some(save) = input.save {
            self.save = Some(save);
        }
        for (aim, action) in input.actions {
            aim.apply(&mut self.play);
            self.command(action)?;
        }
        if let Some((aim, controls)) = input.movement {
            aim.apply(&mut self.play);
            self.controls.merge(controls);
        }
        Ok(())
    }
}

impl Controls {
    // Movement is a level. Button edges stay pending through empty render
    // frames and through unsuccessful terrain/streaming step attempts.
    fn merge(&mut self, next: Self) {
        self.forward = next.forward;
        self.right = next.right;
        self.jump |= next.jump;
        self.release |= next.release;
        self.demolish |= next.demolish;
        if next.push != 0. {
            self.push = next.push;
        }
    }
}

struct Chunk {
    grid: GridId,
    at: IVec3,
    extent: DirtyExtent,
    data: Option<Vxl>,
}

// Grid IDs stay fixed. Chunks can appear and disappear as rubble streams.
// Preserve the renderer's scene identity and partial upload bounds.
fn mirror(scene: &mut Scene) -> Scene {
    let mut copy = Scene::new();
    let mut grids: Vec<_> = scene.grids_mut().collect();
    grids.sort_by_key(|(id, _)| *id);
    for (id, g) in grids {
        assert_eq!(copy.add_grid(g.transform), id);
        let dst = copy.grid_mut(id).unwrap();
        dst.render_sky = g.render_sky;
        for at in g.chunks.keys().copied().collect::<Vec<_>>() {
            dst.chunks.insert(at, g.chunks[&at].packed_base());
            dst.bump_chunk_version(at);
            g.take_chunk_dirty(at);
        }
    }
    copy
}

fn terrain(scene: &mut Scene) -> Vec<Chunk> {
    let mut changed = Vec::new();
    for (grid, g) in scene.grids_mut() {
        for (at, extent) in g.take_dirty_chunks() {
            changed.push(Chunk {
                grid,
                at,
                extent,
                data: g.chunks.get(&at).map(Vxl::packed_base),
            });
        }
    }
    changed
}

impl Chunk {
    fn install(self, scene: &mut Scene) {
        let g = scene.grid_mut(self.grid).unwrap();
        let Some(data) = self.data else {
            g.chunks.remove(&self.at);
            g.bump_chunk_version(self.at);
            return;
        };
        g.chunks.insert(self.at, data);
        match self.extent {
            DirtyExtent::Full => g.bump_chunk_version(self.at),
            DirtyExtent::Bbox(lo, hi) => g.bump_chunk_version_bbox(self.at, lo, hi),
        }
    }
}

struct Frame {
    aim: Aim,
    eye: DVec3,
    hud: Hud,
    summary: String,
    fragments: usize,
    particles: usize,
    strike: Option<Strike>,
    drawing: Drawing,
    terrain: Vec<Chunk>,
}

impl Simulation for World {
    type Input = Input;
    type Frame = Frame;

    fn step(&mut self, input: Input) -> io::Result<bool> {
        self.receive(input)?;
        let advanced = self.play.tick(&mut self.controls)?;
        if advanced && let Some(save) = self.save.take() {
            save.run(&mut self.play);
        }
        Ok(advanced)
    }

    fn snapshot(&mut self) -> Frame {
        let p = &mut self.play;
        Frame {
            aim: Aim::read(p),
            eye: p.camera().pos.into(),
            hud: Hud::read(p),
            summary: p.debris_summary(),
            fragments: p.works.fragments(),
            particles: p.works.particles(),
            strike: p.take_strike(),
            drawing: p.drawing(),
            terrain: terrain(&mut p.scene),
        }
    }
}

// A camera follows the two completed walker poses. Only a new walker
// (a respawn) can override local mouse input or break interpolation.
struct CameraTrack {
    aim: Aim,
    eye: DVec3,
    previous: DVec3,
    at: Instant,
}

impl CameraTrack {
    fn new(aim: Aim, eye: DVec3) -> Self {
        Self {
            aim,
            eye,
            previous: eye,
            at: Instant::now(),
        }
    }

    fn look(&mut self, dx: f64, dy: f64) {
        self.aim.yaw += dx;
        self.aim.pitch = (self.aim.pitch + dy).clamp(-1.45, 1.45);
    }

    fn advance(&mut self, at: Instant, eye: DVec3, aim: Aim) {
        self.at = at;
        self.previous = self.eye;
        self.eye = eye;
        if aim.walker != self.aim.walker {
            self.aim = aim;
            self.previous = eye;
        }
    }

    fn sample(&self, now: Instant) -> (Camera, f64) {
        // Never extrapolate through the floor if a heavy step runs late.
        let alpha = (now.duration_since(self.at).as_secs_f64() / DT).min(1.);
        let eye = self.previous.lerp(self.eye, alpha);
        (
            Camera::from_yaw_pitch(eye.to_array(), self.aim.yaw, self.aim.pitch),
            alpha,
        )
    }
}

pub struct Live {
    saving: Option<mpsc::Receiver<io::Result<()>>>,
    thread: SimulationThread<World>,
    camera: CameraTrack,
    pub location: Location,
    pub editing: bool,
    pub scene: Scene,
    pub hud: Hud,
    pub summary: String,
    pub fragments: usize,
    pub particles: usize,
}

impl Live {
    pub fn start(
        mut play: Playground,
        models: &mut Models,
        r: &mut SceneRenderer,
    ) -> io::Result<Self> {
        let scene = mirror(&mut play.scene);
        let location = play.location;
        let editing = play.editing;
        let mut world = World {
            save: None,
            play,
            controls: Controls::default(),
        };
        let frame = world.snapshot();
        models.accept(frame.drawing, r);
        Ok(Self {
            thread: SimulationThread::spawn(world)?,
            saving: None,
            camera: CameraTrack::new(frame.aim, frame.eye),
            location,
            editing,
            scene,
            hud: frame.hud,
            summary: frame.summary,
            fragments: frame.fragments,
            particles: frame.particles,
        })
    }

    pub fn save(&mut self, path: std::path::PathBuf) {
        if !self.saving() {
            let (request, ack) = Save::new(path);
            self.thread.submit(|input| input.save = Some(request));
            self.saving = Some(ack);
        }
    }

    pub fn saving(&self) -> bool {
        self.saving.is_some()
    }

    pub fn saved(&mut self) -> Option<io::Result<()>> {
        let result = match self.saving.as_ref()?.try_recv() {
            Ok(result) => result,
            Err(mpsc::TryRecvError::Empty) => return None,
            Err(mpsc::TryRecvError::Disconnected) => Err(io::Error::other("save interrupted")),
        };
        self.saving = None;
        Some(result)
    }

    pub fn look(&mut self, dx: f64, dy: f64) {
        self.camera.look(dx, dy);
    }

    pub fn command(&mut self, action: Action) {
        self.thread.submit(|input| {
            if matches!(action, Action::Blur) {
                input.movement = None;
            }
            input.actions.push((self.camera.aim, action));
        });
    }

    pub fn completed_steps(&self) -> u64 {
        self.thread.completed_steps()
    }

    pub fn draw(
        &mut self,
        controls: Controls,
        models: &mut Models,
        r: &mut SceneRenderer,
    ) -> io::Result<Option<Strike>> {
        self.thread.submit(|input| {
            let (aim, pending) = input
                .movement
                .get_or_insert_with(|| (self.camera.aim, Controls::default()));
            *aim = self.camera.aim;
            pending.merge(controls);
        });
        let result = if let Some(sample) = self.thread.try_take()? {
            let frame = sample.data;
            self.camera.advance(sample.at, frame.eye, frame.aim);
            self.hud = frame.hud;
            self.summary = frame.summary;
            self.fragments = frame.fragments;
            self.particles = frame.particles;
            for chunk in frame.terrain {
                chunk.install(&mut self.scene);
            }
            models.accept(frame.drawing, r);
            frame.strike
        } else {
            None
        };
        let (camera, alpha) = self.camera.sample(Instant::now());
        self.hud.camera = camera;
        models.pose(alpha, r);
        Ok(result)
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        // A close immediately after F5 must not abandon the queued request.
        // Consume any last frame only here, when the renderer is going away.
        if let Some(ack) = self.saving.take() {
            while let Err(mpsc::RecvTimeoutError::Timeout) =
                ack.recv_timeout(Duration::from_millis(100))
            {
                if self.thread.try_take().is_err() {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architecture::{JADE, paint};
    use roxlap_scene::GridTransform;

    #[test]
    fn camera_uses_local_look_interpolates_skipped_steps_and_snaps_on_respawn() {
        use roxlap_physics::{Body, Config, PhysicsWorld};
        use std::time::Duration;
        let mut world = PhysicsWorld::new(Config::default()).unwrap();
        let body = || Body::ball(DVec3::ZERO, 1., 1.);
        let spawn = Aim {
            walker: world.spawn(body()).unwrap(),
            yaw: 0.,
            pitch: 0.,
        };
        let mut track = CameraTrack::new(spawn, DVec3::ZERO);
        track.look(0.25, 0.6);
        let at = Instant::now();
        track.advance(at, DVec3::X, spawn);
        track.advance(at, DVec3::X * 4., spawn);
        let (camera, alpha) = track.sample(at + Duration::from_secs_f64(DT * 0.5));
        assert!((alpha - 0.5).abs() < 1e-6);
        assert!((camera.pos[0] - 2.5).abs() < 1e-6);
        assert_eq!(
            camera.forward,
            Camera::from_yaw_pitch([0.; 3], 0.25, 0.6).forward
        );
        assert_eq!(
            track.sample(at + Duration::from_secs(2)).0.pos,
            [4., 0., 0.]
        );
        track.look(0., -5.);
        assert!((track.aim.pitch + 1.45).abs() < 1e-9);
        let fresh = Aim {
            walker: world.spawn(body()).unwrap(),
            ..spawn
        };
        track.advance(at, DVec3::Y, fresh);
        let (reset, _) = track.sample(at);
        assert_eq!(reset.pos, DVec3::Y.to_array());
        assert_eq!(reset.forward, DVec3::X.to_array());
    }

    #[test]
    fn dirty_chunks_are_consumed_once_with_the_accumulated_bounds() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let a = IVec3::new(1, 2, 3);
        let b = a + IVec3::X * 9;
        let grid = scene.grid_mut(id).unwrap();
        grid.set_voxel(a, Some(paint(JADE)));
        grid.set_voxel(-a, Some(paint(JADE)));
        let mut render = mirror(&mut scene);
        let copy = render.grid_mut(id).unwrap();
        assert!(copy.voxel_solid(a) && copy.voxel_solid(-a));
        assert_eq!(copy.take_chunk_dirty(IVec3::ZERO), Some(DirtyExtent::Full));
        assert!(terrain(&mut scene).is_empty());

        let grid = scene.grid_mut(id).unwrap();
        grid.set_voxel(a, None);
        grid.set_voxel(b, Some(paint(JADE)));
        assert!(copy.voxel_solid(a) && !copy.voxel_solid(b));
        let mut updates = terrain(&mut scene);
        assert_eq!(updates.len(), 1);
        assert!(terrain(&mut scene).is_empty());
        updates.pop().unwrap().install(&mut render);
        let copy = render.grid_mut(id).unwrap();
        assert!(!copy.voxel_solid(a) && copy.voxel_solid(b) && copy.voxel_solid(-a));
        assert_eq!(
            copy.take_chunk_dirty(IVec3::ZERO),
            Some(DirtyExtent::Bbox(a - 1, b + 1))
        );
    }

    #[test]
    fn a_streamed_chunk_leaves_the_render_mirror_and_can_return_at_the_same_key() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::identity());
        let at = IVec3::new(1, 2, 3);
        scene.grid_mut(id).unwrap().set_voxel(at, Some(paint(JADE)));
        let mut render = mirror(&mut scene);
        let grid = scene.grid_mut(id).unwrap();
        let data = grid.chunks.remove(&IVec3::ZERO).unwrap();
        grid.bump_chunk_version(IVec3::ZERO);
        for update in terrain(&mut scene) {
            update.install(&mut render);
        }
        assert_eq!(render.grid(id).unwrap().chunk_count(), 0);
        let grid = scene.grid_mut(id).unwrap();
        grid.chunks.insert(IVec3::ZERO, data);
        grid.bump_chunk_version(IVec3::ZERO);
        for update in terrain(&mut scene) {
            update.install(&mut render);
        }
        let g = render.grid(id).unwrap();
        assert_eq!(g.voxel_color(at), Some(paint(JADE)));
        assert!(g.chunk_version(IVec3::ZERO) >= 3);
        assert!(terrain(&mut scene).is_empty());
    }

    #[test]
    fn held_axes_replace_but_button_edges_survive_a_fast_renderer() {
        let mut input = Controls::default();
        input.merge(Controls {
            jump: true,
            release: true,
            forward: 1.,
            push: -1.,
            ..Controls::default()
        });
        input.merge(Controls {
            demolish: true,
            right: -1.,
            ..Controls::default()
        });
        assert!(input.jump && input.release && input.demolish);
        assert_eq!((input.forward, input.right, input.push), (0., -1., -1.));
        input.merge(Controls {
            push: 1.,
            ..Controls::default()
        });
        assert_eq!((input.right, input.push), (0., 1.));
    }

    #[test]
    fn commands_keep_their_aim_and_order_and_blur_stops_motion() {
        let mut sim = World {
            save: None,
            play: Playground::open(Location::Foundry).unwrap(),
            controls: Controls::default(),
        };
        let old = Aim::read(&sim.play);
        let after = Aim {
            yaw: 0.9,
            pitch: 0.15,
            ..old
        };
        sim.receive(Input {
            save: None,
            actions: vec![
                (old, Action::Editing(true)),
                (old, Action::Scroll(1.)),
                (old, Action::Editing(false)),
            ],
            movement: Some((
                after,
                Controls {
                    forward: 1.,
                    jump: true,
                    ..Controls::default()
                },
            )),
        })
        .unwrap();
        assert_eq!(sim.play.brush, 1);
        assert!(!sim.play.editing);
        assert_eq!((sim.play.yaw, sim.play.pitch), (0.9, 0.15));
        assert!(sim.controls.jump);
        sim.command(Action::Blur).unwrap();
        assert_eq!(sim.controls.forward, 0.);
        assert!(!sim.controls.jump);
    }
}
