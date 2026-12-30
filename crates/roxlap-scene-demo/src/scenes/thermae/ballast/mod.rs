//! A sealed displacement experiment in the Thermae courtyard.
mod surface;
mod tank;
#[cfg(test)]
mod tests;
mod yard;

use super::cascades::{draw_panel, look_at, render_valley};
use crate::scene_api::{CameraPose, CameraRig, DemoScene, SceneCtx, SceneInput};
use roxlap_fluids::flow::{FULL, FluidWorld};
use roxlap_render::SceneRenderer;
use roxlap_scene::Scene;
use surface::Display;
use tank::{CELL_METRES, SCALE, Tank};
use winit::keyboard::KeyCode;

fn camera(side: bool) -> CameraPose {
    let pos = if side {
        [9., 123., 141.]
    } else {
        [64., 137., 69.]
    };
    look_at(pos, [0., 0., if side { 138. } else { 129. }])
}

struct Live {
    scene: Scene,
    tank: Tank,
    display: Display,
    elapsed: f64,
    take: bool,
}
impl Live {
    fn new(r: &mut SceneRenderer) -> Self {
        r.clear_sprites();
        let tank = Tank::new();
        Self {
            scene: yard::build(),
            display: Display::new(r, &tank),
            tank,
            elapsed: 0.,
            take: std::env::var("ROXLAP_BALLAST").as_deref() == Ok("take"),
        }
    }
    fn reset(&mut self) {
        self.take = false;
        self.elapsed = 0.;
        self.tank = Tank::new();
        self.display.reset(&self.tank);
    }
    fn drop_crate(&mut self) {
        self.tank.drop_crate();
        self.display.reset(&self.tank);
    }
    fn recording(&mut self) {
        match self.tank.water.tick_number() {
            15 => self.drop_crate(),
            85 | 245 => self.tank.toggle(),
            _ => {}
        }
    }
    fn advance(&mut self, dt: f64) {
        if self.take {
            self.elapsed = FluidWorld::STEP;
        } else {
            self.elapsed += dt.min(0.15);
        }
        while self.elapsed >= FluidWorld::STEP {
            if !self.tank.step(&self.scene) {
                self.elapsed = FluidWorld::STEP;
                break;
            }
            self.elapsed -= FluidWorld::STEP;
            self.display.advance(&self.tank);
            if self.take {
                self.recording();
            }
        }
    }
}

#[derive(Default)]
pub struct Ballast {
    live: Option<Live>,
    paused: bool,
    side: bool,
}
impl DemoScene for Ballast {
    fn name(&self) -> &'static str {
        "Ballast"
    }
    fn controls(&self) -> &'static str {
        "X  Lower / raise piston     B  Drop crate     C  View     P  Pause     R  Reset"
    }
    fn start_pose(&self) -> CameraPose {
        camera(false)
    }
    fn enter(&mut self, ctx: &mut SceneCtx) {
        self.live = Some(Live::new(ctx.renderer));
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
        match code {
            KeyCode::KeyX => v.tank.toggle(),
            KeyCode::KeyB => v.drop_crate(),
            KeyCode::KeyP => self.paused = !self.paused,
            KeyCode::KeyC => {
                self.side = !self.side;
                *ctx.cam = CameraRig::from_pose(camera(self.side));
            }
            KeyCode::KeyR => {
                v.reset();
                self.paused = false;
                self.side = false;
                *ctx.cam = CameraRig::from_pose(camera(false));
            }
            _ => {}
        }
    }
    fn update(&mut self, ctx: &mut SceneCtx, dt: f64) {
        ctx.cam.fly_free(ctx.input, dt);
        let live = self.live.as_mut().unwrap();
        if !self.paused {
            live.advance(dt);
        }
        live.display
            .show(ctx.renderer, (live.elapsed / FluidWorld::STEP) as f32);
    }
    fn render(&mut self, ctx: &mut SceneCtx) {
        render_valley(ctx, &mut self.live.as_mut().unwrap().scene);
    }
    fn draw_hud(&self, ctx: &egui::Context, fps: f64) -> bool {
        let t = &self.live.as_ref().unwrap().tank;
        let state = if self.paused { "PAUSED" } else { "SEALED" };
        let stock = t.water.inventory().water as f64 / f64::from(FULL) * CELL_METRES.powi(3);
        let title = format!("BALLAST   {state}    {stock:.2} m³ water    {fps:.0} fps");
        let detail = match t.rejected {
            Some(e) => format!(
                "Blocked {:?}   {:.1} L rejected",
                e.reason,
                e.rejected.water as f64 / f64::from(FULL) * CELL_METRES.powi(3) * 1000.
            ),
            None => format!(
                "Depth {:.2} m     Crate centre {:.2} m",
                t.level() * CELL_METRES,
                (f64::from(super::hall::FLOOR) - t.crate_z()) / SCALE
            ),
        };
        draw_panel(ctx, &title, &detail, self.controls())
    }
}
