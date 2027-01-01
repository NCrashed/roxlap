mod art;
mod bin;
mod display;
mod effects;
mod latch;
#[cfg(feature = "foundry-audio")]
mod sound;
#[cfg(test)]
mod tests;
mod yard;

use super::{
    cascades::{draw_panel, look_at, render_valley},
    hall::FLOOR,
};
use crate::scene_api::{CameraPose, CameraRig, DemoScene, SceneCtx, SceneInput};
use bin::{Bin, R, SILL, TOP};
use display::Display;
use latch::{CENTRES, Locks};
use roxlap_fluids::granular::Bulk;
use roxlap_scene::Scene;
use winit::{event::MouseButton, keyboard::KeyCode};

fn camera(view: u8, which: usize) -> CameraPose {
    let x = f64::from(CENTRES[which]);
    match view {
        1 => look_at([x + 31., 95., 110.], [x, 10., 123.]),
        2 => look_at([x - 21., 76., 152.], [x, 0., 158.]),
        _ => look_at([32., 167., 106.], [0., 6., 134.]),
    }
}

fn target(cam: &CameraRig) -> Option<(usize, i32, i32)> {
    let [x, y, z] = cam.pos;
    let [dx, dy, dz] = cam.camera().forward;
    if dy >= -0.001 || y < 15. {
        return None;
    }
    let t = (15. - y) / dy;
    let layer = ((z + t * dz - f64::from(FLOOR)) / 2.).floor() as i32;
    if !(TOP..SILL).contains(&layer) {
        return None;
    }
    CENTRES.iter().enumerate().find_map(|(i, &cx)| {
        let col = ((x + t * dx - f64::from(cx)) / 2.).round();
        (col.abs() <= f64::from(R)).then_some((i, col as i32, layer))
    })
}

struct Yard {
    scene: Scene,
    locks: Locks,
    bins: [Bin; 2],
    displays: [Display; 2],
    effects: effects::Effects,
    elapsed: f64,
}
impl Yard {
    fn new(ctx: &mut SceneCtx) -> Self {
        ctx.renderer.clear_sprites();
        let mut scene = yard::build();
        let locks = Locks::new(&mut scene);
        let bins = [Bulk::Wheat, Bulk::Sand].map(Bin::new);
        let displays =
            std::array::from_fn(|i| Display::new(ctx.renderer, CENTRES[i] as f32, &bins[i]));
        Self {
            scene,
            locks,
            bins,
            displays,
            effects: effects::Effects::new(ctx.renderer),
            elapsed: 0.,
        }
    }
    fn advance(&mut self, dt: f64) {
        self.elapsed += dt.min(0.15);
        while self.elapsed >= roxlap_physics::DT {
            self.elapsed -= roxlap_physics::DT;
            self.locks.step(&mut self.scene, &mut self.bins);
            self.effects
                .particles
                .update_with_scene(roxlap_physics::DT, &self.scene);
            for (i, b) in self.bins.iter_mut().enumerate() {
                b.step();
                self.effects.step(i, b);
            }
        }
    }
}

#[derive(Default)]
pub struct Granary {
    yard: Option<Yard>,
    selected: usize,
    view: u8,
    cutaway: bool,
    paused: bool,
}

impl Granary {
    fn operate(&mut self, key: KeyCode) {
        let y = self.yard.as_mut().unwrap();
        let b = &mut y.bins[self.selected];
        match key {
            KeyCode::KeyE => b.toggle_gate(),
            KeyCode::KeyT => b.toggle_tip(),
            KeyCode::KeyX => b.drill(0, -23),
            KeyCode::KeyB => y.locks.unbrace(&mut y.scene, self.selected),
            KeyCode::KeyP => self.paused = !self.paused,
            KeyCode::KeyG => self.cutaway = !self.cutaway,
            _ => {}
        }
    }

    fn key(&mut self, ctx: &mut SceneCtx, key: KeyCode) {
        match key {
            KeyCode::Digit1 => self.selected = 0,
            KeyCode::Digit2 => self.selected = 1,
            KeyCode::KeyC => self.view = (self.view + 1) % 3,
            KeyCode::KeyR => {
                *self = Self::default();
                self.enter(ctx);
            }
            _ => return self.operate(key),
        }
        *ctx.cam = CameraRig::from_pose(camera(self.view, self.selected));
    }
}

impl DemoScene for Granary {
    fn name(&self) -> &'static str {
        "Granary"
    }
    fn controls(&self) -> &'static str {
        "1/2 Bay  E Gate  T Tip  LMB/X Cut  B Brace  G Open view  C Cam  P Pause  R Reset"
    }
    fn start_pose(&self) -> CameraPose {
        camera(0, 0)
    }
    fn enter(&mut self, ctx: &mut SceneCtx) {
        self.yard = Some(Yard::new(ctx));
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
                button: MouseButton::Left,
                pressed: true,
            } => {
                if let Some((i, x, z)) = target(ctx.cam) {
                    self.selected = i;
                    self.yard.as_mut().unwrap().bins[i].drill(x, z);
                }
            }
            _ => {}
        }
    }
    fn update(&mut self, ctx: &mut SceneCtx, dt: f64) {
        ctx.cam.fly_free(ctx.input, dt);
        let y = self.yard.as_mut().unwrap();
        #[cfg(feature = "foundry-audio")]
        y.effects.sound.listen(ctx.cam.camera());
        if !self.paused {
            y.advance(dt);
        }
        y.effects.particles.sync(ctx.renderer);
        for (i, d) in y.displays.iter_mut().enumerate() {
            d.sync(ctx.renderer, &y.bins[i], i == self.selected, self.cutaway);
        }
    }
    fn render(&mut self, ctx: &mut SceneCtx) {
        render_valley(ctx, &mut self.yard.as_mut().unwrap().scene);
    }
    fn draw_hud(&self, ctx: &egui::Context, fps: f64) -> bool {
        let y = self.yard.as_ref().unwrap();
        let b = &y.bins[self.selected];
        let name = ["1 WHEAT", "2 SAND"][self.selected];
        let state = if self.paused {
            "PAUSED"
        } else if b.jammed {
            "JAMMED"
        } else if b.broken {
            "FAILED"
        } else if y.locks.braced[self.selected] {
            "BRACED"
        } else {
            "FREE"
        };
        let title = format!(
            "{name}    Gate {}/5   {state}   {:.1} kN   {fps:.0} fps",
            b.gate,
            b.read.loads.front_n / 1000.
        );
        let load = format!(
            "Out {:.1} kg   Cart {:.1} kg   Spill+air {:.1} kg",
            b.kg(b.initial - b.read.bin),
            b.kg(b.read.cart),
            b.kg(b.read.loose)
        );
        draw_panel(ctx, &title, &load, self.controls())
    }
}

#[cfg(test)]
mod aim_tests {
    use super::camera;
    use super::{CameraRig, target};
    #[test]
    fn the_close_view_picks_the_selected_bay_but_the_cart_and_rear_do_not() {
        for i in [0, 1] {
            let mut cam = CameraRig::from_pose(camera(1, i));
            let (which, x, z) = target(&cam).unwrap();
            assert_eq!(which, i);
            assert_eq!(x, 1);
            assert_eq!(z, -29);
            cam.pos[1] = -20.;
            assert_eq!(target(&cam), None);
            assert_eq!(target(&CameraRig::from_pose(camera(2, i))), None);
        }
        assert_eq!(target(&CameraRig::from_pose(camera(0, 0))), None);
    }
}
