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
    missed: u32,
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
    fn spawn(self) -> io::Result<SimulationThread<Self>> {
        SimulationThread::spawn_coalescing(self, |input, missed| {
            input.missed = missed.min(roxlap_physics::WalkerDrive::MAX_CATCH_UP);
        })
    }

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

// Physics and picking retain separate, editable grids. The render mirror
// keeps their IDs and traces the union once per camera or shadow ray.
type Layers = Option<(GridId, GridId)>;

fn mirror(scene: &mut Scene, layers: Layers) -> Scene {
    let mut copy = Scene::new();
    let mut grids: Vec<_> = scene.grids().collect();
    grids.sort_by_key(|(id, _)| *id);
    for (id, g) in grids {
        assert_eq!(copy.add_grid(g.transform), id);
        let dst = copy.grid_mut(id).unwrap();
        dst.render_sky = g.render_sky;
        dst.gpu_residency_hint = g.gpu_residency_hint;
    }
    for change in collect_terrain(scene, layers, true) {
        change.install(&mut copy);
    }
    copy
}

fn union(a: DirtyExtent, b: DirtyExtent) -> DirtyExtent {
    match (a, b) {
        (DirtyExtent::Bbox(lo, hi), DirtyExtent::Bbox(l, h)) => {
            DirtyExtent::Bbox(lo.min(l), hi.max(h))
        }
        _ => DirtyExtent::Full,
    }
}

fn terrain(scene: &mut Scene, layers: Layers) -> Vec<Chunk> {
    collect_terrain(scene, layers, false)
}

fn collect_terrain(scene: &mut Scene, layers: Layers, initial: bool) -> Vec<Chunk> {
    let mut changes = std::collections::HashMap::new();
    for (id, g) in scene.grids_mut() {
        let grid = layers
            .filter(|&(_, pile)| id == pile)
            .map_or(id, |(base, _)| base);
        let mut dirty = g.take_dirty_chunks();
        if initial {
            dirty.clear();
            dirty.extend(g.chunks.keys().map(|&at| (at, DirtyExtent::Full)));
        }
        for (at, extent) in dirty {
            changes
                .entry((grid, at))
                .and_modify(|e| *e = union(*e, extent))
                .or_insert(extent);
        }
    }
    changes
        .into_iter()
        .map(|((grid, at), extent)| {
            let get = |id| scene.grid(id).unwrap().chunk(at);
            let top = layers
                .filter(|&(base, _)| grid == base)
                .and_then(|(_, pile)| get(pile));
            let data = match (get(grid), top) {
                (Some(base), Some(overlay)) => Some(composite(base, overlay)),
                (base, overlay) => base.or(overlay).map(Vxl::packed_base),
            };
            Chunk {
                grid,
                at,
                extent,
                data,
            }
        })
        .collect()
}

// The two solids share a lattice. Insert only the occupied runs of the
// sparse rubble chunk. The VXL editor keeps openings under overhangs.
fn composite(base: &Vxl, pile: &Vxl) -> Vxl {
    use roxlap_formats::edit::{MAXZDIM, SpanOp, Vspan, expandrle, set_spans_with_colfunc};
    let mut result = base.packed_base();
    let mut spans = Vec::new();
    let mut runs = [0; MAXZDIM as usize + 2];
    for i in 0..pile.vsid * pile.vsid {
        if pile.column_is_empty(i as usize) {
            continue;
        }
        expandrle(pile.column_data(i as usize), &mut runs);
        for &[top, bottom] in runs
            .as_chunks::<2>()
            .0
            .iter()
            .take_while(|r| r[0] < MAXZDIM)
        {
            spans.push(Vspan {
                x: i % pile.vsid,
                y: i / pile.vsid,
                z0: top as u8,
                z1: (bottom - 1) as u8,
            });
            if bottom == MAXZDIM {
                break;
            }
        }
    }
    result.reserve_edit_capacity(spans.len() * 32 + 4096);
    set_spans_with_colfunc(&mut result, &spans, SpanOp::Insert, |x, y, z| {
        pile.voxel_color(x as u32, y as u32, z as u32)
            .unwrap_or(roxlap_scene::VoxColor::BEDROCK_FALLBACK)
    });
    result.packed_base()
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
    sounds: Vec<crate::sound::city::Cue>,
    drawing: Drawing,
    terrain: Vec<Chunk>,
}

impl Simulation for World {
    type Input = Input;
    type Frame = Frame;

    fn step(&mut self, input: Input) -> io::Result<bool> {
        let missed = input.missed;
        self.receive(input)?;
        let advanced = self.play.tick_live(&mut self.controls, missed)?;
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
            sounds: p.take_sounds(),
            drawing: p.drawing(),
            terrain: terrain(&mut p.scene, p.works.rubble_grids()),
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
    span: f64,
    tick: u64,
}

impl CameraTrack {
    fn new(aim: Aim, eye: DVec3) -> Self {
        Self {
            aim,
            eye,
            previous: eye,
            at: Instant::now(),
            span: DT,
            tick: 0,
        }
    }

    fn look(&mut self, dx: f64, dy: f64) {
        self.aim.yaw += dx;
        self.aim.pitch = (self.aim.pitch + dy).clamp(-1.45, 1.45);
    }

    fn advance(&mut self, tick: u64, at: Instant, eye: DVec3, aim: Aim) {
        // Estimate the cost of one physics update even if a slow renderer
        // skipped several snapshots. Bound added latency after a stall.
        let steps = tick.saturating_sub(self.tick).max(1);
        let elapsed = at.saturating_duration_since(self.at).as_secs_f64();
        self.span = (elapsed / steps as f64).clamp(DT, 0.1);
        self.tick = tick;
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
        let elapsed = now.saturating_duration_since(self.at).as_secs_f64();
        let alpha = (elapsed / self.span).min(1.);
        // Interpolating identical endpoints can introduce sub-ulp jitter.
        let eye = if self.previous == self.eye {
            self.eye
        } else {
            self.previous.lerp(self.eye, alpha)
        };
        (
            Camera::from_yaw_pitch(eye.to_array(), self.aim.yaw, self.aim.pitch),
            alpha,
        )
    }
}

// A moving ash front or changing sky also invalidates the frame. Terrain
// edits also cover changes to the temple's lamps. The renderer checks sizes.
#[derive(Default)]
struct CachedView {
    stable: bool,
    last: Option<(Camera, bool)>,
}

impl CachedView {
    fn reusable(&mut self, camera: Camera, shadows: bool) -> bool {
        let next = self.stable.then_some((camera, shadows));
        let previous = std::mem::replace(&mut self.last, next);
        self.stable && previous == next
    }
}

pub struct Live {
    cached: CachedView,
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
    pub sounds: Vec<crate::sound::city::Cue>,
}

impl Live {
    pub fn start(
        mut play: Playground,
        models: &mut Models,
        r: &mut SceneRenderer,
    ) -> io::Result<Self> {
        let scene = mirror(&mut play.scene, play.works.rubble_grids());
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
            cached: CachedView::default(),
            thread: world.spawn()?,
            saving: None,
            camera: CameraTrack::new(frame.aim, frame.eye),
            location,
            editing,
            scene,
            hud: frame.hud,
            summary: frame.summary,
            fragments: frame.fragments,
            particles: frame.particles,
            sounds: frame.sounds,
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

    fn accept(
        &mut self,
        sample: roxlap_physics::SimulationFrame<Frame>,
        models: &mut Models,
        renderer: &mut SceneRenderer,
    ) -> Option<Strike> {
        let frame = sample.data;
        self.camera
            .advance(sample.tick, sample.at, frame.eye, frame.aim);
        self.hud = frame.hud;
        self.summary = frame.summary;
        self.fragments = frame.fragments;
        self.particles = frame.particles;
        self.sounds = frame.sounds;
        let clean = frame.terrain.is_empty();
        for chunk in frame.terrain {
            chunk.install(&mut self.scene);
        }
        self.cached.stable =
            models.accept(frame.drawing, renderer) && clean && self.hud.eruption.is_none();
        frame.strike
    }

    pub fn render(
        &mut self,
        renderer: &mut SceneRenderer,
        sky: &mut crate::view::Atmosphere,
        shadows: bool,
    ) -> bool {
        if self.cached.reusable(self.hud.camera, shadows) && renderer.redraw_last_scene(&self.scene)
        {
            return true;
        }
        crate::view::render(
            renderer,
            sky,
            &mut self.scene,
            self.location,
            &self.hud.camera,
            shadows,
            self.hud.eruption.as_ref(),
        );
        false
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
        self.sounds.clear();
        let result = self
            .thread
            .try_take()?
            .and_then(|sample| self.accept(sample, models, r));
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
    fn reuse_requires_two_stable_views_and_stops_immediately_on_change() {
        let mut view = CachedView::default();
        let mut cam = Camera::default();
        assert!(!view.reusable(cam, true));
        view.stable = true;
        assert!(!view.reusable(cam, true));
        assert!(view.reusable(cam, true));
        cam.pos[0] += 0.001;
        assert!(!view.reusable(cam, true));
        assert!(!view.reusable(cam, false));
        assert!(view.reusable(cam, false));
        view.stable = false;
        assert!(!view.reusable(cam, false));
        view.stable = true;
        assert!(!view.reusable(cam, false));
    }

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
        track.advance(1, at, DVec3::X, spawn);
        let at = at + Duration::from_millis(50);
        track.advance(4, at, DVec3::X * 4., spawn);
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
        let late = at + Duration::from_millis(50);
        track.advance(5, late, DVec3::X * 7., spawn);
        let (halfway, alpha) = track.sample(late + Duration::from_millis(25));
        assert_eq!(halfway.pos, [5.5, 0., 0.]);
        assert_eq!(alpha, 0.5);
        assert_eq!(
            track.sample(late + Duration::from_secs(1)).0.pos,
            [7., 0., 0.]
        );
        track.look(0., -5.);
        assert!((track.aim.pitch + 1.45).abs() < 1e-9);
        let fresh = Aim {
            walker: world.spawn(body()).unwrap(),
            ..spawn
        };
        track.advance(6, late, DVec3::Y, fresh);
        let (reset, _) = track.sample(late);
        assert_eq!(reset.pos, DVec3::Y.to_array());
        assert_eq!(reset.forward, DVec3::X.to_array());
    }

    #[test]
    fn render_mirror_reserves_the_footprint_of_the_empty_court_rubble_layer() {
        let mut play = Playground::open(crate::play::Location::Temple).unwrap();
        let mirror = mirror(&mut play.scene, play.works.rubble_grids());
        let (id, grid) = mirror
            .grids()
            .find(|(id, _)| play.works.is_rubble(*id))
            .unwrap();
        assert_eq!(grid.chunk_count(), 0);
        assert_eq!(grid.gpu_residency_hint, Some(([-2, -2, 0], [4, 4, 1])));
        assert_eq!(
            grid.gpu_residency_hint,
            play.scene.grid(id).unwrap().gpu_residency_hint
        );
    }

    #[test]
    fn rubble_and_terrain_share_one_render_grid_through_edits_and_eviction() {
        let mut scene = Scene::new();
        let base = scene.add_grid(GridTransform::identity());
        let pile = scene.add_grid(GridTransform::identity());
        let layers = Some((base, pile));
        let p = IVec3::new(-3, 4, 91);
        let rock = paint(0xbd_61_22);
        let leaf = paint(JADE);
        scene
            .grid_mut(base)
            .unwrap()
            .set_rect(p, p + IVec3::Z * 5, Some(rock));
        scene
            .grid_mut(pile)
            .unwrap()
            .set_voxel(p - IVec3::Z, Some(leaf));
        let mut view = mirror(&mut scene, layers);
        assert!(view.grid(pile).unwrap().chunks.is_empty());
        assert_eq!(
            view.grid(base).unwrap().voxel_color(p - IVec3::Z),
            Some(leaf)
        );
        assert_eq!(view.grid(base).unwrap().voxel_color(p), Some(rock));
        assert!(!scene.grid(base).unwrap().voxel_solid(p - IVec3::Z));
        assert!(terrain(&mut scene, layers).is_empty());
        scene.grid_mut(base).unwrap().set_voxel(p, None);
        scene
            .grid_mut(pile)
            .unwrap()
            .set_voxel(p - IVec3::Z * 4, Some(leaf));
        let changes = terrain(&mut scene, layers);
        assert_eq!(changes.len(), 1);
        assert!(matches!(changes[0].extent,DirtyExtent::Bbox(a,b) if a.z<=87 && b.z>=91));
        for change in changes {
            change.install(&mut view);
        }
        let g = view.grid(base).unwrap();
        assert!(!g.voxel_solid(p));
        assert_eq!(g.voxel_color(p - IVec3::Z * 4), Some(leaf));
        assert!(!g.voxel_solid(p - IVec3::Z * 3));
        assert!(g.voxel_solid(p + IVec3::Z));
        for id in [pile, base] {
            let at = IVec3::NEG_X;
            let g = scene.grid_mut(id).unwrap();
            g.chunks.remove(&at).unwrap();
            g.bump_chunk_version(at);
            for change in terrain(&mut scene, layers) {
                change.install(&mut view);
            }
            assert!(!view.grid(base).unwrap().voxel_solid(p - IVec3::Z));
            assert_eq!(
                view.grid(base).unwrap().voxel_solid(p + IVec3::Z),
                id == pile
            );
        }
    }

    #[test]
    fn rubble_only_chunks_stay_visible_after_the_base_streams_out() {
        let mut scene = Scene::new();
        let base = scene.add_grid(GridTransform::identity());
        let pile = scene.add_grid(GridTransform::identity());
        let layers = Some((base, pile));
        let p = IVec3::new(1, 2, 3);
        scene
            .grid_mut(pile)
            .unwrap()
            .set_voxel(p, Some(paint(JADE)));
        let mut view = mirror(&mut scene, layers);
        assert!(view.grid(base).unwrap().voxel_solid(p));
        scene
            .grid_mut(base)
            .unwrap()
            .set_voxel(p + IVec3::Z, Some(paint(0xa6_b1_92)));
        scene
            .grid_mut(pile)
            .unwrap()
            .bump_chunk_version(IVec3::ZERO);
        let changes = terrain(&mut scene, layers);
        assert_eq!(changes.len(), 1);
        assert_eq!(changes[0].extent, DirtyExtent::Full);
        for change in changes {
            change.install(&mut view);
        }
        assert!(view.grid(base).unwrap().voxel_solid(p + IVec3::Z));
        let g = scene.grid_mut(base).unwrap();
        g.chunks.remove(&IVec3::ZERO);
        g.bump_chunk_version(IVec3::ZERO);
        for change in terrain(&mut scene, layers) {
            change.install(&mut view);
        }
        let g = view.grid(base).unwrap();
        assert_eq!(g.voxel_color(p), Some(paint(JADE)));
        assert!(!g.voxel_solid(p + IVec3::Z));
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
        let mut render = mirror(&mut scene, None);
        let copy = render.grid_mut(id).unwrap();
        assert!(copy.voxel_solid(a) && copy.voxel_solid(-a));
        assert_eq!(copy.take_chunk_dirty(IVec3::ZERO), Some(DirtyExtent::Full));
        assert!(terrain(&mut scene, None).is_empty());

        let grid = scene.grid_mut(id).unwrap();
        grid.set_voxel(a, None);
        grid.set_voxel(b, Some(paint(JADE)));
        assert!(copy.voxel_solid(a) && !copy.voxel_solid(b));
        let mut updates = terrain(&mut scene, None);
        assert_eq!(updates.len(), 1);
        assert!(terrain(&mut scene, None).is_empty());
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
        let mut render = mirror(&mut scene, None);
        let grid = scene.grid_mut(id).unwrap();
        let data = grid.chunks.remove(&IVec3::ZERO).unwrap();
        grid.bump_chunk_version(IVec3::ZERO);
        for update in terrain(&mut scene, None) {
            update.install(&mut render);
        }
        assert_eq!(render.grid(id).unwrap().chunk_count(), 0);
        let grid = scene.grid_mut(id).unwrap();
        grid.chunks.insert(IVec3::ZERO, data);
        grid.bump_chunk_version(IVec3::ZERO);
        for update in terrain(&mut scene, None) {
            update.install(&mut render);
        }
        let g = render.grid(id).unwrap();
        assert_eq!(g.voxel_color(at), Some(paint(JADE)));
        assert!(g.chunk_version(IVec3::ZERO) >= 3);
        assert!(terrain(&mut scene, None).is_empty());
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
            missed: 0,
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

    #[test]
    fn walking_and_jumping_keep_wall_time_when_the_world_slows_down() {
        fn travel(hz: u32) -> [DVec3; 10] {
            let mut sim = World {
                save: None,
                play: Playground::open(Location::Foundry).unwrap(),
                controls: Controls::default(),
            };
            let until = Instant::now() + Duration::from_secs(8);
            let step = |sim: &mut World, missed| {
                while !sim
                    .step(Input {
                        missed,
                        ..Input::default()
                    })
                    .unwrap()
                {
                    assert!(Instant::now() < until);
                    std::thread::sleep(Duration::from_millis(1));
                }
            };
            for _ in 0..15 {
                step(&mut sim, 0);
            }
            let start = DVec3::from(sim.play.camera().pos);
            sim.controls.forward = 1.;
            sim.controls.jump = true;
            std::array::from_fn(|_| {
                for _ in 0..hz / 10 {
                    step(&mut sim, 60 / hz - 1);
                }
                DVec3::from(sim.play.camera().pos) - start
            })
        }
        let normal = travel(60);
        assert!(normal[3].z < -15. && normal[9].x > 45.);
        for hz in [20, 10] {
            let busy = travel(hz);
            for (fast, slow) in normal.iter().zip(busy).take(9) {
                assert!(slow.distance(*fast) < 0.1, "{hz} Hz {fast:?} {slow:?}");
            }
            // Both walks cross a page seam immediately after touchdown.
            // Compare forward speed separately from sub-voxel contact corrections.
            assert!((busy[9].x - normal[9].x).abs() < 0.1);
            assert!(busy[9].z.abs() < 0.6 && busy[9].y.abs() < 0.3);
        }
    }

    #[test]
    fn run_across_the_landing_while_the_temple_collapses() {
        let mut sim = World {
            save: None,
            play: Playground::open(Location::Temple).unwrap(),
            controls: Controls::default(),
        };
        sim.play.cut(crate::props::cascade::Cut::Collapse);
        let start = Instant::now();
        while sim.play.works.fragments() < 15 {
            sim.step(Input::default()).unwrap();
            std::thread::sleep(Duration::from_millis(2));
            assert!(start.elapsed() < Duration::from_secs(30));
        }
        let eye = DVec3::from(sim.play.camera().pos);
        sim.controls.right = 1.;
        sim.controls.jump = true;
        let mut max_height: f64 = 0.;
        let mut steps = 0;
        while steps < 10 {
            if sim
                .step(Input {
                    missed: 5,
                    ..Input::default()
                })
                .unwrap()
            {
                max_height = max_height.max(eye.z - sim.play.camera().pos[2]);
                steps += 1;
            }
            assert!(start.elapsed() < Duration::from_secs(30));
        }
        let displacement = DVec3::from(sim.play.camera().pos) - eye;
        eprintln!(
            "10 Hz collapse, peak height {max_height:.2}, displacement {displacement:?}, {} fragments",
            sim.play.works.fragments()
        );
        assert!((15.0..16.5).contains(&max_height));
        assert!(displacement.y > 45. && displacement.z.abs() < 1.);
    }
}
