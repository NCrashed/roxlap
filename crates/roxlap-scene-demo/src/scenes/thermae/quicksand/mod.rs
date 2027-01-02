//! Two experiments share a court, a walker and an orbiting camera.
mod art;
mod display;
#[cfg(test)]
mod input_tests;
mod oobleck;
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

enum Trial {
    Sand(Pit, Display),
    Starch(oobleck::Bath, oobleck::Apparatus),
}
struct Court {
    trial: Trial,
    scene: Scene,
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
    fn reset(&mut self) {
        match &mut self.trial {
            Trial::Sand(p, _) => *p = Pit::new(),
            Trial::Starch(b, _) => *b = oobleck::Bath::new(),
        }
        self.elapsed = 0.;
        self.cycle = false;
        self.winch = false;
    }

    fn operate(&mut self, code: KeyCode, pressed: bool) {
        match (&mut self.trial, code, pressed) {
            (Trial::Sand(..), KeyCode::KeyE, _) => self.winch = pressed,
            (Trial::Sand(p, _), KeyCode::KeyX, false) => p.spring = !p.spring,
            (Trial::Starch(b, _), KeyCode::KeyB, false) => b.drop_ball(oobleck::HIGH),
            (Trial::Starch(b, _), KeyCode::KeyN, false) => b.drop_ball(oobleck::LOW),
            (Trial::Starch(b, _), KeyCode::KeyX, false) => b.drop_pair(),
            (Trial::Starch(b, _), KeyCode::KeyV, false) => b.release(),
            _ => return,
        }
        self.cycle = false;
    }

    fn advance(&mut self, dt: f64, c: Controls) {
        self.elapsed += dt.min(0.15);
        while self.elapsed >= 1. / 60. {
            match &mut self.trial {
                Trial::Sand(p, _) => {
                    let cmd = if self.cycle { cycle(p) } else { c };
                    p.step(cmd);
                }
                Trial::Starch(b, _) => oobleck::step(b, c, self.cycle),
            }
            self.elapsed -= 1. / 60.;
        }
    }
}

fn camera(view: u8) -> CameraPose {
    let (pos, aim) = match view {
        1 => ([20., 61., 141.], [0., 0., 169.]),
        2 => ([-52., 62., 150.], [-28., 0., 170.]),
        5 => ([24., 97., 116.], [0., 0., 166.]),
        6 => ([-36., 52., 100.], [0., 0., 175.]),
        4 => ([4., 113., 137.], [0., -6., 164.]),
        3 => ([0., 20., -4.], [0., 0., 180.]),
        _ => ([0., 159., 84.], [0., -5., 166.]),
    };
    look_at(pos, aim)
}

fn orbit(cam: &mut CameraRig, view: u8, person: &pit::Person, core: f32) {
    let (x, y, h, r) = match view {
        1 => (person.pos[0], person.pos[1], 11. - person.depth * 8., 67.),
        2 => (-28., 0., 10., 70.),
        3 => (0., 0., 0., 185.),
        5 => (0., 0., -12. + 35. * core, 90. + 38. * core),
        6 => (0., 0., -13. + 33. * core, 78. + 32. * core),
        4 => (0., -6., 16., 126.),
        _ => (0., -5., 14., 184.),
    };
    cam.pitch = cam.pitch.clamp(0.06, 1.55);
    let target = [x as f64, y as f64, FLOOR as f64 - h as f64];
    let d = cam.camera().forward;
    cam.pos = std::array::from_fn(|i| target[i] - d[i] * f64::from(r));
}

#[derive(Default)]
pub struct Quicksand {
    court: Option<Court>,
    starch: bool,
    view: u8,
    paused: bool,
    scan: f32,
}

impl Quicksand {
    pub fn oobleck() -> Self {
        Self {
            starch: true,
            ..Self::default()
        }
    }
    fn ball_trial(&self) -> bool {
        matches!(
            self.court.as_ref().map(|c| &c.trial),
            Some(Trial::Starch(b, _)) if b.ball.is_some()
        )
    }
    fn angle(&self) -> u8 {
        match self.view {
            0 | 1 if self.ball_trial() => 5 + self.view,
            2 if self.starch => 4,
            _ => self.view,
        }
    }
}

impl DemoScene for Quicksand {
    fn name(&self) -> &'static str {
        if self.starch { "Oobleck" } else { "Quicksand" }
    }
    fn controls(&self) -> &'static str {
        if self.ball_trial() {
            return "B Drop 3.2m  N Drop 4cm  X Presses  V Spread  C View  P Pause  R Bath";
        }
        if self.starch {
            return "WASD Walk  Shift Run  Space Stamp  X Press  V Spill  B Ball  C View  P Pause  R Reset";
        }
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
        let env = if self.starch {
            "ROXLAP_OOBLECK"
        } else {
            "ROXLAP_QUICKSAND"
        };
        let mode = std::env::var(env).unwrap_or_default();
        let (trial, scene) = if self.starch {
            let mut bath = oobleck::Bath::new();
            match mode.as_str() {
                "cycle" | "spread" => bath.release(),
                "ball" => bath.drop_ball(oobleck::HIGH),
                _ => {}
            }
            (
                Trial::Starch(bath, oobleck::Apparatus::new(ctx.renderer)),
                oobleck::build(),
            )
        } else {
            let mut pit = Pit::new();
            pit.spring = mode == "open";
            (Trial::Sand(pit, Display::new(ctx.renderer)), art::build())
        };
        self.court = Some(Court {
            trial,
            scene,
            elapsed: 0.,
            cycle: mode == "cycle",
            winch: false,
        });
    }
    fn exit(&mut self, ctx: &mut SceneCtx) {
        ctx.renderer.set_gpu_mip_scan_dist(self.scan);
        *self = Self {
            starch: self.starch,
            ..Self::default()
        };
    }
    fn on_input(&mut self, ctx: &mut SceneCtx, ev: &SceneInput) {
        let SceneInput::Key { code, pressed } = *ev else {
            return;
        };
        let was_ball = self.ball_trial();
        let court = self.court.as_mut().unwrap();
        match code {
            KeyCode::KeyP if !pressed => self.paused = !self.paused,
            KeyCode::KeyC if !pressed => {
                self.view = (self.view + 1) % 4;
                *ctx.cam = CameraRig::from_pose(camera(self.angle()));
            }
            KeyCode::KeyR if !pressed => {
                court.reset();
                self.paused = false;
                self.view = 0;
                *ctx.cam = CameraRig::from_pose(camera(0));
            }
            _ => court.operate(code, pressed),
        }
        if was_ball != self.ball_trial() {
            self.view = 0;
            *ctx.cam = CameraRig::from_pose(camera(self.angle()));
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
        let angle = self.angle();
        let court = self.court.as_mut().unwrap();
        let (person, core) = match &mut court.trial {
            Trial::Sand(p, d) => {
                d.sync(ctx.renderer, p);
                (&p.person, 0.)
            }
            Trial::Starch(b, d) => {
                d.sync(ctx.renderer, b);
                (&b.person, b.solid_fraction())
            }
        };
        orbit(ctx.cam, angle, person, core);
    }
    fn render(&mut self, ctx: &mut SceneCtx) {
        render_valley(ctx, &mut self.court.as_mut().unwrap().scene);
    }
    fn draw_hud(&self, ctx: &egui::Context, fps: f64) -> bool {
        let p = match &self.court.as_ref().unwrap().trial {
            Trial::Sand(p, _) => p,
            Trial::Starch(b, _) => return oobleck::hud(ctx, b, self.paused, fps, self.controls()),
        };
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
