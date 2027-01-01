//! Oasis and Delta share a cistern, editable banks and a settling lagoon.
mod art;
mod land;
#[cfg(test)]
mod tests;
mod wadi;
mod water;

use super::cascades::{draw_panel, look_at, render_valley};
use crate::scene_api::{CameraPose, CameraRig, DemoScene, SceneCtx, SceneInput};
use glam::DVec3;
use roxlap_fluids::flow::FULL;
use roxlap_render::SceneRenderer;
use roxlap_scene::{GridId, Scene};
use wadi::{Inventory, RATE, Wadi};
use winit::{event::MouseButton, keyboard::KeyCode};

fn camera(view: u8) -> CameraPose {
    match view {
        1 => look_at([60., -7., 80.], [0., -73., 120.]),
        2 => look_at([-64., 167., 106.], [1., 51., 154.]),
        3 => look_at([5., 46., -227.], [0., 17., 145.]),
        _ => look_at([100., 299., -14.], [0., 21., 138.]),
    }
}

struct Basin {
    scene: Scene,
    walls: GridId,
    ground: land::Ground,
    water: water::Water,
    wadi: Wadi,
    inventory: Inventory,
    remaining: f64,
    cycle: bool,
    dirty: bool,
}

impl Basin {
    fn new(r: &mut SceneRenderer, mode: &str, delta: bool) -> Self {
        let mut wadi = if delta { Wadi::delta() } else { Wadi::new() };
        wadi.gate = mode == "open";
        let (mut scene, walls) = art::build(&wadi);
        let ground = land::Ground::new(&mut scene);
        let mut water = water::Water::new(r);
        water.sample(&wadi, true);
        let inventory = wadi.inventory();
        Self {
            scene,
            walls,
            ground,
            water,
            wadi,
            inventory,
            remaining: 0.,
            cycle: mode == "cycle",
            dirty: true,
        }
    }
    fn toggle(&mut self) {
        self.wadi.gate = !self.wadi.gate;
        art::gate(self.scene.grid_mut(self.walls).unwrap(), self.wadi.gate);
    }
    fn tool(&mut self, cam: &CameraRig, take: bool) {
        let direction = DVec3::from(cam.camera().forward);
        let Some(hit) = self.scene.raycast(cam.pos.into(), direction, 640.) else {
            return;
        };
        if hit.grid == self.ground.id
            && let Some(p) = land::address(hit.world + direction * 0.01)
        {
            self.wadi.shovel(p, take);
            self.water.sample(&self.wadi, true);
            self.dirty = true;
        }
    }
    fn advance(&mut self, r: &mut SceneRenderer, dt: f64) {
        self.remaining += dt.min(0.15);
        while self.remaining >= 1. / RATE {
            if self.cycle && matches!(self.wadi.tick, 45 | 525) {
                self.toggle();
            }
            self.wadi.step();
            self.water.sample(&self.wadi, false);
            self.remaining -= 1. / RATE;
            self.dirty = true;
        }
        if self.dirty {
            self.ground.sync(&mut self.scene, &self.wadi.cells);
            let m = self.wadi.inventory();
            debug_assert_eq!(m.total(), self.inventory.total());
            self.water.present(r, &self.wadi, m.tank);
            self.inventory = m;
            self.dirty = false;
        }
    }
}

#[derive(Default)]
pub struct Oasis {
    basin: Option<Basin>,
    delta: bool,
    paused: bool,
    totals: bool,
    view: u8,
    mip_scan: f32,
}

fn readout(m: &Inventory, totals: bool) -> String {
    let volume = |q: u64| q as f64 / f64::from(FULL) / 64.;
    if totals {
        let [water, sand] = m.total().map(volume);
        return format!("Total m³    Water {water:.4}    Sand {sand:.4}");
    }
    format!(
        "m³  Tank {:.1}  Pores {:.1}  Silt {:.2}  Bag {:.2}",
        volume(m.tank),
        volume(m.pores),
        volume(m.silt),
        volume(m.bag.into())
    )
}
impl Oasis {
    pub fn delta() -> Self {
        Self {
            delta: true,
            ..Self::default()
        }
    }
    fn key(&mut self, ctx: &mut SceneCtx, code: KeyCode) {
        let b = self.basin.as_mut().unwrap();
        match code {
            KeyCode::KeyX => {
                b.cycle = false;
                b.toggle();
            }
            KeyCode::KeyV => self.totals = !self.totals,
            KeyCode::KeyF => b.wadi.pump = !b.wadi.pump,
            KeyCode::KeyC => {
                self.view = (self.view + 1) % 4;
                *ctx.cam = CameraRig::from_pose(camera(self.view));
            }
            KeyCode::KeyP => self.paused = !self.paused,
            KeyCode::KeyR => {
                ctx.renderer.clear_sprites();
                *b = Basin::new(ctx.renderer, "", self.delta);
                self.paused = false;
                self.view = 0;
                *ctx.cam = CameraRig::from_pose(camera(0));
            }
            _ => {}
        }
    }
}
impl DemoScene for Oasis {
    fn name(&self) -> &'static str {
        if self.delta { "Delta" } else { "Oasis" }
    }
    fn controls(&self) -> &'static str {
        "X Sluice  F Pump  L/R Dig/Pour  C Camera  V Totals  P Pause  R Reset"
    }
    fn start_pose(&self) -> CameraPose {
        camera(0)
    }
    fn enter(&mut self, ctx: &mut SceneCtx) {
        self.mip_scan = ctx.renderer.gpu_mip_scan_dist();
        if self.mip_scan > 0. {
            ctx.renderer.set_gpu_mip_scan_dist(self.mip_scan.max(400.));
        }
        let mode = std::env::var(if self.delta {
            "ROXLAP_DELTA"
        } else {
            "ROXLAP_OASIS"
        })
        .unwrap_or_default();
        self.basin = Some(Basin::new(ctx.renderer, &mode, self.delta));
    }
    fn exit(&mut self, ctx: &mut SceneCtx) {
        ctx.renderer.set_gpu_mip_scan_dist(self.mip_scan);
        *self = Self {
            delta: self.delta,
            ..Self::default()
        };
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
            } => self
                .basin
                .as_mut()
                .unwrap()
                .tool(ctx.cam, *button == MouseButton::Left),
            _ => {}
        }
    }
    fn update(&mut self, ctx: &mut SceneCtx, dt: f64) {
        self.basin
            .as_mut()
            .unwrap()
            .advance(ctx.renderer, if self.paused { 0. } else { dt });
        ctx.cam.fly_free(ctx.input, dt);
    }
    fn render(&mut self, ctx: &mut SceneCtx) {
        render_valley(ctx, &mut self.basin.as_mut().unwrap().scene);
    }
    fn draw_hud(&self, ctx: &egui::Context, fps: f64) -> bool {
        let b = self.basin.as_ref().unwrap();
        let m = &b.inventory;
        let sluice = if self.paused {
            "PAUSED"
        } else if b.wadi.gate {
            "OPEN"
        } else {
            "SHUT"
        };
        let pump = if b.wadi.pump { "ON" } else { "OFF" };
        let name = self.name().to_ascii_uppercase();
        let title = format!("{name}    SLUICE {sluice}    PUMP {pump}    {fps:.0} fps");
        let text = readout(m, self.totals);
        draw_panel(ctx, &title, &text, self.controls())
    }
}
