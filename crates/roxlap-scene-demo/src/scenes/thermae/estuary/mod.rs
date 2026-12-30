//! An editable canal with a bounded moving window of fluid pages.
mod banks;
mod region;
#[cfg(test)]
mod tests;
mod water;

use crate::scene_api::{CameraPose, CameraRig, DemoScene, SceneCtx, SceneInput};
use region::{Action, Change, FAR, HOME, Region};
use roxlap_fluids::flow::{FlowWorker, FluidWorld};
use roxlap_render::SceneRenderer;
use roxlap_scene::TerrainMirror;
use std::{collections::VecDeque, io, num::NonZeroUsize, path::PathBuf};
use water::Water;
use winit::{event::MouseButton, keyboard::KeyCode};

fn camera(index: usize) -> CameraPose {
    let pos = match index {
        1 => [77., 48., 85.],
        2 => FAR,
        _ => HOME,
    };
    super::cascades::look_at(pos, [pos[0] - 25., 16., 152.])
}

fn save_path() -> PathBuf {
    let var = |name| {
        std::env::var_os(name)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    };
    var("ROXLAP_ESTUARY_SAVE").unwrap_or_else(|| {
        var("XDG_DATA_HOME")
            .or_else(|| var("LOCALAPPDATA"))
            .or_else(|| var("HOME").map(|p| p.join(".local/share")))
            .unwrap_or_else(std::env::temp_dir)
            .join("roxlap/estuary.rxf")
    })
}
struct Request {
    cam: [f64; 3],
    action: Action,
    step: bool,
}

struct Live {
    worker: FlowWorker<Request, io::Result<Change>, water::Runs>,
    mirror: TerrainMirror,
    water: Water,
    queue: VecDeque<Request>,
    last_cam: [f64; 3],
    remaining: f64,
    tick: u64,
    parked: usize,
    slices: usize,
    message: String,
}

impl Live {
    fn new(r: &mut SceneRenderer) -> io::Result<Self> {
        let path = save_path();
        eprintln!("Estuary checkpoint {}", path.display());
        let (mut owner, w, mirror) = Region::start(path)?;
        let worker = FlowWorker::spawn_projected(
            w,
            NonZeroUsize::new(120).unwrap(),
            move |w, req: Request| {
                let reply = owner.apply(w, req.cam, req.action);
                (req.step && reply.is_ok(), reply)
            },
            water::project,
        )?;
        let mut live = Self {
            worker,
            mirror,
            water: Water::new(r),
            queue: VecDeque::new(),
            last_cam: HOME,
            remaining: 0.,
            tick: 0,
            parked: 0,
            slices: 0,
            message: "Lock closed".into(),
        };
        let action = if std::env::var("ROXLAP_ESTUARY").as_deref() == Ok("burst") {
            Action::Breach
        } else {
            Action::None
        };
        live.enqueue(HOME, action);
        live.submit(HOME, false)?;
        Ok(live)
    }

    fn enqueue(&mut self, cam: [f64; 3], action: Action) {
        self.queue.push_back(Request {
            cam,
            action,
            step: false,
        });
    }

    fn submit(&mut self, cam: [f64; 3], running: bool) -> io::Result<()> {
        if self.worker.busy() {
            return Ok(());
        }
        let req = if let Some(cmd) = self.queue.pop_front() {
            cmd
        } else {
            let step = running && self.remaining >= FluidWorld::STEP;
            if step {
                self.remaining -= FluidWorld::STEP;
            } else if region::window(cam) == region::window(self.last_cam) {
                return Ok(());
            }
            Request {
                cam,
                action: Action::None,
                step,
            }
        };
        self.last_cam = req.cam;
        self.worker
            .submit(req)
            .map_err(|_| io::Error::other("fluid worker offline"))
    }

    fn advance(&mut self, ctx: &mut SceneCtx, dt: f64, running: bool) -> io::Result<()> {
        if running {
            self.remaining = (self.remaining + dt).min(2. * FluidWorld::STEP);
        }
        if let Some(frame) = self.worker.poll()? {
            self.tick = frame.tick;
            self.slices = frame.slices;
            let start = std::time::Instant::now();
            let count = frame.pages.len();
            let change = self.water.present(ctx.renderer, frame)?;
            if std::env::var_os("ROXLAP_ESTUARY_PROFILE").is_some() {
                eprintln!(
                    "profile {} {count} {} {}",
                    self.tick,
                    self.slices,
                    start.elapsed().as_micros()
                );
            }
            if let Some(mirror) = change.replace {
                self.mirror = mirror;
                self.remaining = 0.;
            }
            self.mirror.apply(change.delta)?;
            self.parked = change.parked;
            if !change.message.is_empty() {
                self.message = change.message.into();
                eprintln!(
                    "Estuary {} at tick {}, {} live, {} parked",
                    self.message,
                    self.tick,
                    self.water.count(),
                    self.parked
                );
            }
        }
        self.submit(ctx.cam.pos, running)
    }

    fn edit(&mut self, cam: &CameraRig, build: bool) {
        let dir: glam::DVec3 = cam.camera().forward.into();
        let Some(hit) = self.mirror.scene().raycast(cam.pos.into(), dir, 400.) else {
            return;
        };
        let center = if build {
            (hit.world - dir * 1.5).floor().as_ivec3()
        } else {
            hit.voxel
        };
        self.enqueue(cam.pos, Action::Edit { center, build });
    }
}

// Honour a queued save even if the player switches scenes immediately.
impl Drop for Live {
    fn drop(&mut self) {
        while self.worker.busy() || !self.queue.is_empty() {
            if self.submit(self.last_cam, false).is_err() {
                break;
            }
            let Ok(frame) = self.worker.wait() else {
                break;
            };
            if let Err(err) = frame.reply {
                eprintln!("Estuary on exit: {err}");
            }
        }
    }
}

#[derive(Default)]
pub struct Estuary {
    live: Option<Live>,
    paused: bool,
    view: usize,
}

impl Estuary {
    fn key(&mut self, ctx: &mut SceneCtx, key: KeyCode) {
        let Some(live) = &mut self.live else {
            return;
        };
        if matches!(key, KeyCode::KeyX | KeyCode::KeyR | KeyCode::KeyC) {
            self.view = if key == KeyCode::KeyC {
                (self.view + 1) % 3
            } else {
                0
            };
            *ctx.cam = CameraRig::from_pose(camera(self.view));
        }
        let action = match key {
            KeyCode::KeyP => {
                self.paused = !self.paused;
                return;
            }
            KeyCode::KeyR => Action::Reset,
            KeyCode::KeyX => Action::Breach,
            KeyCode::F5 => Action::Save,
            KeyCode::F9 => Action::Load,
            _ => return,
        };
        live.enqueue(ctx.cam.pos, action);
    }
}
impl DemoScene for Estuary {
    fn name(&self) -> &'static str {
        "Estuary"
    }
    fn controls(&self) -> &'static str {
        "X Breach   L/R Dig/Build   C Travel   P Pause   F5 Save   F9 Load   R Reset"
    }
    fn start_pose(&self) -> CameraPose {
        camera(0)
    }
    fn enter(&mut self, ctx: &mut SceneCtx) {
        ctx.renderer.clear_sprites();
        self.live = Some(Live::new(ctx.renderer).expect("start canal simulation"));
    }
    fn exit(&mut self, _: &mut SceneCtx) {
        *self = Self::default();
    }
    fn on_input(&mut self, ctx: &mut SceneCtx, ev: &SceneInput) {
        match ev {
            SceneInput::Key {
                code,
                pressed: false,
            } => self.key(ctx, *code),
            SceneInput::Mouse {
                button: button @ (MouseButton::Left | MouseButton::Right),
                pressed: true,
            } => {
                self.live
                    .as_mut()
                    .unwrap()
                    .edit(ctx.cam, *button == MouseButton::Right);
            }
            _ => {}
        }
    }
    fn update(&mut self, ctx: &mut SceneCtx, dt: f64) {
        ctx.cam.fly_free(ctx.input, dt);
        let live = self.live.as_mut().unwrap();
        if let Err(error) = live.advance(ctx, dt, !self.paused) {
            live.message = error.to_string();
            self.paused = true;
        }
    }
    fn render(&mut self, ctx: &mut SceneCtx) {
        super::cascades::render_valley(ctx, self.live.as_mut().unwrap().mirror.scene_mut());
    }
    fn draw_hud(&self, ctx: &egui::Context, fps: f64) -> bool {
        let live = self.live.as_ref().unwrap();
        let state = if self.paused { "PAUSED" } else { "FLOW" };
        let title = format!(
            "ESTUARY   {state}   {} live   {} disk    {fps:.0} fps",
            live.water.count(),
            live.parked
        );
        let detail = format!(
            "Tick {}   {} slices   {}",
            live.tick,
            live.slices,
            live.message.chars().take(29).collect::<String>()
        );
        super::cascades::draw_panel(ctx, &title, &detail, self.controls())
    }
}
