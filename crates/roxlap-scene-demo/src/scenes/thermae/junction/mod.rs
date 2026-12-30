//! A cutaway distribution gallery with live pressure meters.
mod circuit;
#[cfg(test)]
mod tests;
mod yard;

use super::cascades::{draw_panel, look_at, render_valley};
use crate::scene_api::{CameraPose, CameraRig, DemoScene, SceneCtx, SceneInput};
use circuit::Circuit;
use roxlap_fluids::flow::{FULL, FluidWorld};
use roxlap_scene::Scene;
use winit::keyboard::KeyCode;
use yard::Display;

fn camera(plan: bool) -> CameraPose {
    let pos = if plan {
        [0., 48., -9.]
    } else {
        [17., 169., 56.]
    };
    look_at(pos, [0., -2., if plan { 164. } else { 142. }])
}

struct Live {
    scene: Scene,
    rig: Circuit,
    display: Display,
    previous: [f64; 3],
    current: [f64; 3],
    elapsed: f64,
    take: bool,
}
impl Live {
    fn new(ctx: &mut SceneCtx) -> Self {
        ctx.renderer.clear_sprites();
        let rig = Circuit::default();
        let current = rig.levels();
        Self {
            scene: yard::build(),
            rig,
            display: Display::new(ctx.renderer),
            previous: current,
            current,
            elapsed: 0.,
            take: std::env::var("ROXLAP_JUNCTION").as_deref() == Ok("take"),
        }
    }

    fn advance(&mut self, dt: f64) {
        self.elapsed += if self.take {
            FluidWorld::STEP
        } else {
            dt.min(0.15)
        };
        while self.elapsed >= FluidWorld::STEP {
            self.elapsed -= FluidWorld::STEP;
            if self.take {
                self.rig.tour();
            }
            self.rig.step();
            self.previous = self.current;
            self.current = self.rig.levels();
            self.display.advance(&self.rig);
        }
    }
}

#[derive(Default)]
pub struct Junction {
    live: Option<Live>,
    paused: bool,
    plan: bool,
}

fn valve_index(code: KeyCode) -> Option<usize> {
    match code {
        KeyCode::Digit1 => Some(0),
        KeyCode::Digit2 => Some(1),
        KeyCode::Digit3 => Some(2),
        KeyCode::KeyX => Some(3),
        _ => None,
    }
}

impl DemoScene for Junction {
    fn name(&self) -> &'static str {
        "Junction"
    }
    fn controls(&self) -> &'static str {
        "1 Left   2 Right   3 Bypass   X Inlet   U Pump   C View   P Pause   R Reset"
    }
    fn start_pose(&self) -> CameraPose {
        camera(false)
    }
    fn enter(&mut self, ctx: &mut SceneCtx) {
        self.live = Some(Live::new(ctx));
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
        if let Some(i) = valve_index(*code) {
            v.rig.toggle(i);
            return;
        }
        match code {
            KeyCode::KeyU => v.rig.pump = !v.rig.pump,
            KeyCode::KeyP => self.paused = !self.paused,
            KeyCode::KeyC => {
                self.plan = !self.plan;
                *ctx.cam = CameraRig::from_pose(camera(self.plan));
            }
            KeyCode::KeyR => {
                v.rig = Circuit::default();
                v.current = v.rig.levels();
                v.previous = v.current;
                v.elapsed = 0.;
                v.take = false;
                v.display.reset();
                self.paused = false;
            }
            _ => {}
        }
    }
    fn update(&mut self, ctx: &mut SceneCtx, dt: f64) {
        ctx.cam.fly_free(ctx.input, dt);
        let v = self.live.as_mut().unwrap();
        if !self.paused {
            v.advance(dt);
        }
        let alpha = v.elapsed / FluidWorld::STEP;
        let levels =
            std::array::from_fn(|i| v.previous[i] + (v.current[i] - v.previous[i]) * alpha);
        let clock = v.rig.world.tick_number() as f32 + alpha as f32;
        v.display.draw(ctx.renderer, &v.rig, levels, clock);
    }
    fn render(&mut self, ctx: &mut SceneCtx) {
        render_valley(ctx, &mut self.live.as_mut().unwrap().scene);
    }
    fn draw_hud(&self, ctx: &egui::Context, fps: f64) -> bool {
        let v = self.live.as_ref().unwrap();
        let c = &v.rig;
        let [head, l, r] = v.current;
        let pump = if self.paused {
            "PAUSED"
        } else if c.pump {
            "PUMP ON"
        } else {
            "PUMP OFF"
        };
        let title = format!("JUNCTION   {pump}    {l:.1}  /  {head:.1}  /  {r:.1}    {fps:.0} fps");
        let flow = |i: usize| {
            let [a, b] = circuit::VALVES[i];
            if c.open(i) {
                format!(
                    "{:+.1}",
                    c.flux(a, b) as f64 / f64::from(FULL) / FluidWorld::STEP
                )
            } else {
                "shut".to_owned()
            }
        };
        let rates = format!(
            "Flow/s   I {}   II {}   III {}   X {}",
            flow(0),
            flow(1),
            flow(2),
            flow(3)
        );
        draw_panel(ctx, &title, &rates, self.controls())
    }
}
