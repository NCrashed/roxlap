//! Buried Courtyard — a finite sand ridge and an editable house.
mod dust;
mod house;
mod oasis;
mod plot;
use roxlap_scene_demo::sand as surface;
#[cfg(test)]
mod tests;
mod walk;

use super::{
    cascades::{draw_panel, look_at, render_valley},
    hall::FLOOR,
};
use crate::scene_api::{CameraPose, CameraRig, DemoScene, SceneCtx, SceneInput};
use glam::DVec3;
use plot::{Edit, PITCH, Plot, RATE};
use roxlap_fluids::granular::FULL;
use roxlap_scene::{GridId, Scene};
use winit::{event::MouseButton, keyboard::KeyCode};

fn camera(view: u8) -> CameraPose {
    match view {
        1 => look_at([22., 112., 132.], [-13., -18., 154.]),
        2 => look_at([-49., -99., 145.], [-3., -24., 161.]),
        3 => look_at([12., -47., 65.], [-16., 95., 162.]),
        4 => look_at([-32., 49., -180.], [-11., 46., 153.]),
        _ => look_at([115., 270., 36.], [-7., 23., 142.]),
    }
}

struct Yard {
    scene: Scene,
    walls: GridId,
    surface: surface::Surface,
    plot: Plot,
    region: Option<[i32; 2]>,
    elapsed: f64,
    room: f64,
}

fn volume(q: u64) -> f64 {
    q as f64 / f64::from(FULL) / 64.
}
fn cell(pos: DVec3) -> [i32; 3] {
    ((pos - DVec3::Z * f64::from(FLOOR)) / f64::from(PITCH))
        .floor()
        .as_ivec3()
        .to_array()
}

impl Yard {
    fn new(plot: Plot) -> Self {
        let (mut scene, walls) = oasis::build(plot.shell);
        let surface = surface::Surface::new(&mut scene, plot::LO, plot::DIMS, FLOOR, PITCH)
            .with_motion(&mut scene);
        let mut y = Self {
            scene,
            walls,
            surface,
            plot,
            region: None,
            elapsed: 0.,
            room: 0.,
        };
        y.publish();
        y
    }
    fn publish(&mut self) {
        self.room = volume(self.plot.inside());
        self.surface.sync(&mut self.scene, &self.plot.sand);
    }
    fn advance(&mut self, dt: f64, pos: [f64; 3]) {
        let [x, y, _] = cell(pos.into());
        let page = [x.div_euclid(8), y.div_euclid(8)];
        if self.region != Some(page) {
            self.plot.focus(page.map(|n| n * 8 + 4));
            self.region = Some(page);
        }
        let mut dirty = false;
        self.elapsed += dt.min(0.15);
        while self.elapsed >= 1. / RATE {
            let moved = self.plot.step();
            dirty |= moved;
            self.surface.step(
                &mut self.scene,
                &self.plot.sand,
                &self.plot.transfers,
                moved,
            );
            self.elapsed -= 1. / RATE;
        }
        if dirty {
            self.room = volume(self.plot.inside());
        }
    }
    fn change(&mut self, edit: Edit) -> &'static str {
        if !self.plot.change(edit) {
            return "Sand blocks door";
        }
        house::stamp(self.scene.grid_mut(self.walls).unwrap(), self.plot.shell);
        match edit {
            Edit::Door => {
                if self.plot.shell.open {
                    "Door open"
                } else {
                    "Door shut"
                }
            }
            Edit::Breach => "Wall breached",
            Edit::Roof => "Roof cut",
        }
    }

    fn tool(&mut self, cam: &CameraRig, take: bool) -> &'static str {
        let dir = DVec3::from(cam.camera().forward);
        let Some(hit) = self.scene.raycast(cam.pos.into(), dir, 640.) else {
            return "Out of range";
        };
        if take {
            if hit.grid != self.surface.id {
                return "Aim at sand";
            }
            self.plot.scoop(cell(hit.world + dir * 0.05));
        } else {
            if self.plot.bag == 0 {
                return "Shovel empty";
            }
            self.plot.drop(cell(hit.world - dir * 0.05));
        }
        self.room = volume(self.plot.inside());
        self.surface.edit(&mut self.scene, &self.plot.sand);
        if take { "Dug sand" } else { "Poured sand" }
    }
}

#[derive(Default)]
pub struct Courtyard {
    yard: Option<Yard>,
    dust: Option<dust::Dust>,
    spray: surface::SprayView,
    mip_scan: f32,
    view: u8,
    paused: bool,
    walker: Option<roxlap_scene::CharacterBody>,
    message: &'static str,
}

fn path() -> std::path::PathBuf {
    super::save_path("ROXLAP_COURTYARD_SAVE", "courtyard.rxs")
}

impl Courtyard {
    fn file(&mut self, save: bool) -> std::io::Result<()> {
        if save {
            self.yard.as_ref().unwrap().plot.save(&path())?;
            self.message = "Saved";
        } else {
            self.yard = Some(Yard::new(Plot::load(&path())?));
            self.walker = None;
            self.dust = None;
            self.spray = surface::SprayView::default();
            self.message = "Loaded";
        }
        Ok(())
    }
    fn operate(&mut self, key: KeyCode) {
        let yard = self.yard.as_mut().unwrap();
        self.message = match key {
            KeyCode::KeyX => {
                yard.plot.wind = if yard.plot.wind == 0 { -1 } else { 0 };
                "Wind changed"
            }
            KeyCode::KeyZ => {
                yard.plot.wind = if yard.plot.wind == 1 { -1 } else { 1 };
                "Wind changed"
            }
            KeyCode::KeyE => yard.change(Edit::Door),
            KeyCode::KeyB => yard.change(Edit::Breach),
            KeyCode::KeyH => yard.change(Edit::Roof),
            _ => return,
        };
    }
    fn key(&mut self, cam: &mut CameraRig, key: KeyCode) {
        match key {
            KeyCode::KeyR => {
                *self = Self {
                    mip_scan: self.mip_scan,
                    ..Self::default()
                };
                self.yard = Some(Yard::new(Plot::new()));
                *cam = CameraRig::from_pose(camera(0));
            }
            KeyCode::KeyC => {
                self.view = (self.view + 1) % 5;
                self.walker = None;
                *cam = CameraRig::from_pose(camera(self.view));
            }
            KeyCode::KeyG => {
                if self.walker.take().is_none() {
                    self.walker = Some(walk::body(cam));
                }
            }
            KeyCode::KeyP => self.paused = !self.paused,
            KeyCode::F5 | KeyCode::F9 => {
                if let Err(e) = self.file(key == KeyCode::F5) {
                    self.message = "File error";
                    eprintln!("Courtyard {}: {e}", path().display());
                }
            }
            _ => self.operate(key),
        }
    }
}

impl DemoScene for Courtyard {
    fn name(&self) -> &'static str {
        "Buried Courtyard"
    }
    fn controls(&self) -> &'static str {
        "X Wind  Z Reverse  E Door  B Wall  H Roof  L/R Dig/Pour  G Walk  C Cam  F5/9  P  R"
    }
    fn start_pose(&self) -> CameraPose {
        camera(0)
    }
    fn enter(&mut self, ctx: &mut SceneCtx) {
        // At the overview distance a coarse shadow voxel covers several
        // moving sand cells. Keep the whole yard on the fine grid.
        self.mip_scan = ctx.renderer.gpu_mip_scan_dist();
        if self.mip_scan > 0. {
            ctx.renderer.set_gpu_mip_scan_dist(self.mip_scan.max(360.));
        }
        self.dust = Some(dust::Dust::new(ctx.renderer));
        let mut plot = Plot::new();
        if let Ok(mode) = std::env::var("ROXLAP_COURTYARD") {
            if mode == "open" {
                plot.change(Edit::Door);
            }
            if matches!(mode.as_str(), "open" | "wind") {
                plot.wind = -1;
            }
        }
        self.yard = Some(Yard::new(plot));
    }
    fn exit(&mut self, ctx: &mut SceneCtx) {
        ctx.renderer.set_gpu_mip_scan_dist(self.mip_scan);
        *self = Self::default();
    }
    fn on_input(&mut self, ctx: &mut SceneCtx, ev: &SceneInput) {
        match ev {
            SceneInput::Key {
                code,
                pressed: false,
            } => self.key(ctx.cam, *code),
            SceneInput::Mouse {
                button: button @ (MouseButton::Left | MouseButton::Right),
                pressed: true,
            } => {
                self.message = self
                    .yard
                    .as_mut()
                    .unwrap()
                    .tool(ctx.cam, *button == MouseButton::Left);
            }
            _ => {}
        }
    }
    fn update(&mut self, ctx: &mut SceneCtx, dt: f64) {
        let y = self.yard.as_mut().unwrap();
        y.advance(if self.paused { 0. } else { dt }, ctx.cam.pos);
        let dust = self
            .dust
            .get_or_insert_with(|| dust::Dust::new(ctx.renderer));
        if !self.paused {
            dust.update(ctx.renderer, y, dt.min(0.1));
        }
        self.spray.draw(
            ctx.renderer,
            y.surface.spray(),
            (y.elapsed * RATE) as f32,
            ctx.cam.pos,
        );
        if let Some(body) = &mut self.walker {
            walk::advance(body, &y.scene, y.surface.id, ctx.cam, ctx.input, dt);
        } else {
            ctx.cam.fly_free(ctx.input, dt);
        }
    }
    fn render(&mut self, ctx: &mut SceneCtx) {
        render_valley(ctx, &mut self.yard.as_mut().unwrap().scene);
    }
    fn draw_hud(&self, ctx: &egui::Context, fps: f64) -> bool {
        let y = self.yard.as_ref().unwrap();
        let state = if self.paused {
            "PAUSED"
        } else {
            match y.plot.wind {
                -1 => "WIND TO HOUSE",
                1 => "WIND TO RIDGE",
                _ => "CALM",
            }
        };
        let gate = if y.plot.shell.open { "OPEN" } else { "SHUT" };
        let title = format!("COURTYARD    {state}    DOOR {gate}    {fps:.0} fps");
        let text = format!(
            "Room {:.2} m³   Shovel {:.2} m³   {}",
            y.room,
            volume(y.plot.bag),
            self.message
        );
        draw_panel(ctx, &title, &text, self.controls())
    }
}
