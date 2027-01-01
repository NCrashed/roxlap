//! A reversible hourglass with a dry granular solver in the bulb's local frame.
mod case;
mod glass;
mod sand;

use super::cascades::{draw_panel, look_at, render_valley};
use crate::scene_api::{CameraPose, CameraRig, DemoScene, SceneCtx, SceneInput};
use case::{CENTRE, Display};
use glass::{Glass, HZ};
use roxlap_scene::Scene;
use std::f32::consts::PI;
use winit::keyboard::KeyCode;

fn camera(view: u8) -> CameraPose {
    let z = CENTRE as f64;
    match view {
        1 => look_at([24., 84., z + 11.], [0., 0., z + 23.]),
        2 => look_at([-49., 81., z - 29.], [0., 0., z - 17.]),
        _ => look_at([47., 201., z - 19.], [0., 0., z + 2.]),
    }
}

struct Live {
    scene: Scene,
    display: Display,
    glass: Glass,
    elapsed: f64,
    turn: f32,
}
impl Live {
    fn update(&mut self, ctx: &mut SceneCtx, dt: f64) {
        if self.turn > 0. {
            self.turn = (self.turn - dt as f32 / 0.85).max(0.);
            let a = 1. - self.turn;
            let smooth = a * a * (3. - 2. * a);
            let angle = if self.glass.inverted {
                1. + smooth
            } else {
                smooth
            };
            self.display.turn(ctx.renderer, PI * angle);
            if self.turn == 0. {
                self.glass.invert();
                self.display.refresh(ctx.renderer, &self.glass);
            }
            return;
        }
        self.elapsed += dt.min(0.15);
        let mut changed = false;
        while self.elapsed >= 1. / HZ {
            self.elapsed -= 1. / HZ;
            self.glass.step();
            let m = self.glass.movement;
            changed |= m.fallen > 0 || m.slid > 0;
        }
        if changed {
            self.display.refresh(ctx.renderer, &self.glass);
        }
    }
}

#[derive(Default)]
pub struct Hourglass {
    live: Option<Live>,
    paused: bool,
    view: u8,
    cutaway: bool,
}
fn aperture(key: KeyCode) -> Option<i32> {
    [
        KeyCode::Digit0,
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
    ]
    .iter()
    .position(|&k| k == key)
    .map(|i| i as i32)
}

impl DemoScene for Hourglass {
    fn name(&self) -> &'static str {
        "Hourglass"
    }
    fn controls(&self) -> &'static str {
        "X Flip    0 Close    1–3 Flow    G Glass    C View    P Pause    R Reset"
    }
    fn start_pose(&self) -> CameraPose {
        camera(0)
    }
    fn enter(&mut self, ctx: &mut SceneCtx) {
        ctx.renderer.clear_sprites();
        let glass = Glass::new();
        self.live = Some(Live {
            scene: case::build(),
            display: Display::new(ctx.renderer, &glass),
            glass,
            elapsed: 0.,
            turn: 0.,
        });
    }
    fn exit(&mut self, _: &mut SceneCtx) {
        *self = Self::default();
    }
    fn on_input(&mut self, ctx: &mut SceneCtx, ev: &SceneInput) {
        let SceneInput::Key {
            code,
            pressed: false,
        } = ev
        else {
            return;
        };
        let Some(v) = &mut self.live else {
            return;
        };
        if let Some(size) = aperture(*code) {
            v.glass.set(size);
            return;
        }
        match code {
            KeyCode::KeyX if v.turn == 0. => v.turn = 1.,
            KeyCode::KeyP => self.paused = !self.paused,
            KeyCode::KeyG => {
                self.cutaway = !self.cutaway;
                v.display.cutaway(ctx.renderer, self.cutaway);
            }
            KeyCode::KeyC => {
                self.view = (self.view + 1) % 3;
                *ctx.cam = CameraRig::from_pose(camera(self.view));
            }
            KeyCode::KeyR => {
                v.glass = Glass::new();
                v.turn = 0.;
                v.elapsed = 0.;
                self.paused = false;
                self.view = 0;
                self.cutaway = false;
                v.display.cutaway(ctx.renderer, false);
                v.display.turn(ctx.renderer, 0.);
                v.display.refresh(ctx.renderer, &v.glass);
                *ctx.cam = CameraRig::from_pose(camera(0));
            }
            _ => {}
        }
    }
    fn update(&mut self, ctx: &mut SceneCtx, dt: f64) {
        ctx.cam.fly_free(ctx.input, dt);
        if !self.paused {
            self.live.as_mut().unwrap().update(ctx, dt);
        }
    }
    fn render(&mut self, ctx: &mut SceneCtx) {
        render_valley(ctx, &mut self.live.as_mut().unwrap().scene);
    }
    fn draw_hud(&self, ctx: &egui::Context, fps: f64) -> bool {
        let v = self.live.as_ref().unwrap();
        let g = &v.glass;
        let bore = if self.paused {
            "PAUSED"
        } else {
            ["CLOSED", "FINE", "MEDIUM", "WIDE"][g.aperture as usize]
        };
        let reading = &v.display.reading;
        let slope = reading
            .slope
            .map_or_else(|| "—".to_owned(), |angle| format!("{angle:.0}°"));
        let title = format!(
            "HOURGLASS   {bore}    {:.1} s    {fps:.0} fps",
            g.running as f64 / HZ
        );
        let delta = reading.error;
        let rates = format!(
            "Caught {:5.1}%   Slope {slope}   Active {}   Δ {delta}",
            reading.caught, g.movement.active
        );
        draw_panel(ctx, &title, &rates, self.controls())
    }
}
