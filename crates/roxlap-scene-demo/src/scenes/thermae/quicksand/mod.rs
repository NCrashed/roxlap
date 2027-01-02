//! Quicksand — a pressure-sensitive spring court and a pair of loaded crates.
mod art;
mod display;
#[cfg(test)]
mod input_tests;
mod pit;
#[cfg(test)]
mod tests;

use super::{
    cascades::{draw_panel, look_at, render_valley},
    hall::FLOOR,
};
use crate::scene_api::{CameraPose, CameraRig, DemoScene, InputState, SceneCtx, SceneInput};
use display::Display;
use pit::{Controls, Pit};
use roxlap_scene::Scene;
use winit::keyboard::KeyCode;

struct Court {
    pit: Pit,
    scene: Scene,
    display: Display,
    elapsed: f64,
    cycle: bool,
    winch: bool,
}

fn controls(input: InputState, yaw: f32, winch: bool) -> Controls {
    let v = f32::from(input.forward) - f32::from(input.back);
    let u = f32::from(input.right) - f32::from(input.left);
    let (s, c) = yaw.sin_cos();
    let n = u.hypot(v).max(1.);
    Controls {
        wish: [(v * c - u * s) / n, (v * s + u * c) / n],
        struggle: input.up,
        spread: input.down,
        winch,
    }
}

fn cycle(pit: &mut Pit) -> Controls {
    let t = pit.tick;
    pit.spring = (174..390).contains(&t);
    Controls {
        wish: match t {
            60..160 => [0., -1.],
            610..880 => [0., 1.],
            _ => [0.; 2],
        },
        struggle: (170..360).contains(&t),
        spread: (590..900).contains(&t),
        winch: (680..860).contains(&t),
    }
}
impl Court {
    fn advance(&mut self, dt: f64, c: Controls) {
        self.elapsed += dt.min(0.15);
        while self.elapsed >= 1. / 60. {
            let cmd = if self.cycle { cycle(&mut self.pit) } else { c };
            self.pit.step(cmd);
            self.elapsed -= 1. / 60.;
        }
    }
}

fn camera(view: u8) -> CameraPose {
    let (pos, aim) = match view {
        1 => ([20., 61., 141.], [0., 0., 169.]),
        2 => ([-52., 62., 150.], [-28., 0., 170.]),
        3 => ([0., 20., -4.], [0., 0., 180.]),
        _ => ([0., 159., 84.], [0., -5., 166.]),
    };
    look_at(pos, aim)
}

fn orbit(cam: &mut CameraRig, view: u8, pit: &Pit) {
    let (x, y, h, r) = match view {
        1 => (
            pit.person.pos[0],
            pit.person.pos[1],
            11. - pit.person.depth * 8.,
            67.,
        ),
        2 => (-28., 0., 10., 70.),
        3 => (0., 0., 0., 185.),
        _ => (0., -5., 14., 184.),
    };
    cam.pitch = cam.pitch.clamp(0.06, 1.55);
    let target = [x as f64, y as f64, FLOOR as f64 - h as f64];
    let d = cam.camera().forward;
    cam.pos = std::array::from_fn(|i| target[i] - d[i] * r);
}

#[derive(Default)]
pub struct Quicksand {
    court: Option<Court>,
    view: u8,
    paused: bool,
    scan: f32,
}

impl DemoScene for Quicksand {
    fn name(&self) -> &'static str {
        "Quicksand"
    }
    fn controls(&self) -> &'static str {
        "WASD Walk  Space Struggle  Shift Spread  X Spring  E Haul  C View  P Pause  R Reset"
    }
    fn start_pose(&self) -> CameraPose {
        camera(0)
    }
    fn enter(&mut self, ctx: &mut SceneCtx) {
        self.scan = ctx.renderer.gpu_mip_scan_dist();
        if self.scan > 0. {
            ctx.renderer.set_gpu_mip_scan_dist(self.scan.max(360.));
        }
        let mut pit = Pit::new();
        let mode = std::env::var("ROXLAP_QUICKSAND").unwrap_or_default();
        pit.spring = mode == "open";
        let scene = art::build();
        let display = Display::new(ctx.renderer);
        self.court = Some(Court {
            pit,
            scene,
            display,
            elapsed: 0.,
            cycle: mode == "cycle",
            winch: false,
        });
    }
    fn exit(&mut self, ctx: &mut SceneCtx) {
        ctx.renderer.set_gpu_mip_scan_dist(self.scan);
        *self = Self::default();
    }
    fn on_input(&mut self, ctx: &mut SceneCtx, ev: &SceneInput) {
        let SceneInput::Key { code, pressed } = *ev else {
            return;
        };
        let court = self.court.as_mut().unwrap();
        match code {
            KeyCode::KeyE => {
                court.cycle = false;
                court.winch = pressed;
            }
            KeyCode::KeyX if !pressed => {
                court.cycle = false;
                court.pit.spring = !court.pit.spring;
            }
            KeyCode::KeyP if !pressed => self.paused = !self.paused,
            KeyCode::KeyC if !pressed => {
                self.view = (self.view + 1) % 4;
                *ctx.cam = CameraRig::from_pose(camera(self.view));
            }
            KeyCode::KeyR if !pressed => {
                court.pit = Pit::new();
                court.elapsed = 0.;
                court.cycle = false;
                court.winch = false;
                self.paused = false;
                self.view = 0;
                *ctx.cam = CameraRig::from_pose(camera(0));
            }
            _ => {}
        }
    }
    fn update(&mut self, ctx: &mut SceneCtx, dt: f64) {
        let court = self.court.as_mut().unwrap();
        let cmd = controls(ctx.input, ctx.cam.yaw as f32, court.winch);
        if cmd.wish != [0.; 2] || cmd.struggle || cmd.spread {
            court.cycle = false;
        }
        if !self.paused {
            court.advance(dt, cmd);
        }
        orbit(ctx.cam, self.view, &court.pit);
        court.display.sync(ctx.renderer, &court.pit);
    }
    fn render(&mut self, ctx: &mut SceneCtx) {
        render_valley(ctx, &mut self.court.as_mut().unwrap().scene);
    }
    fn draw_hud(&self, ctx: &egui::Context, fps: f64) -> bool {
        let p = &self.court.as_ref().unwrap().pit;
        let mode = if self.paused {
            "PAUSED"
        } else if p.spring {
            "SPRING ON"
        } else {
            "SPRING OFF"
        };
        let title = format!(
            "QUICKSAND    {mode}    Pressure {:.0}%    {fps:.0} fps",
            100. * p.pressure()
        );
        let [a, b, c] = p.sunk.map(|z| 100. * z);
        let depth = format!(
            "cm    You {:.0}    Crate {a:.0}    Board {b:.0}    Stone {c:.0}",
            100. * p.person.depth
        );
        draw_panel(ctx, &title, &depth, self.controls())
    }
}
