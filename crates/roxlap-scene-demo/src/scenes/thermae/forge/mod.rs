//! A seaside smithy in section. Vents are genuine boundary conditions
//! for the heated room. The viewing cut has no effect on the flow.
mod effects;
mod gas;
mod house;
mod model;
mod shop;
#[cfg(test)]
mod tests;
use super::{
    cascades::{draw_panel, look_at},
    hall,
};
use crate::scene_api::{
    CameraPose, CameraRig, DemoScene, SceneCtx, SceneInput, frame_params, opticast_settings,
};
use model::Outlet::{self, Door, Flue, Roof, Wall};
use roxlap_fluids::flow::{FULL, FluidWorld};
use roxlap_render::{Backend, DirectionalLight, LightRig, PointLight};
use roxlap_scene::Scene;
use winit::keyboard::KeyCode;

fn camera(view: u8) -> CameraPose {
    match view {
        1 => look_at([9., 87., 143.], [3., 0., 155.]),
        2 => look_at([-59., 98., 18.], [-5., 0., 135.]),
        _ => look_at([19., 149., 116.], [0., 0., 138.]),
    }
}

struct Live {
    scene: Scene,
    rig: model::Forge,
    fx: effects::Effects,
    elapsed: f64,
    take: bool,
    frame: u32,
}
impl Live {
    fn new(ctx: &mut SceneCtx) -> Self {
        ctx.renderer.clear_sprites();
        let mut v = Self {
            scene: house::build(),
            rig: model::Forge::default(),
            fx: effects::Effects::new(ctx.renderer),
            elapsed: 0.,
            take: std::env::var("ROXLAP_FORGE").as_deref() == Ok("take"),
            frame: 0,
        };
        for _ in 0..110 {
            v.step();
        }
        v
    }
    fn step(&mut self) {
        self.rig.step();
        self.fx.advance(&self.rig);
    }
    fn change(&mut self, p: Outlet) {
        if matches!(p, Roof | Wall) {
            if self.rig.open(p) {
                return;
            }
            self.fx.fracture(p, self.rig.world.tick_number() as f32);
        }
        self.rig.change(p);
        house::change(&mut self.scene, &self.rig, p);
    }
    fn control(&mut self, code: KeyCode) {
        match code {
            KeyCode::KeyE => self.change(Door),
            KeyCode::KeyF => self.change(Flue),
            KeyCode::KeyB => self.change(Roof),
            KeyCode::KeyX => self.change(Wall),
            KeyCode::KeyG => self.rig.gust(),
            KeyCode::KeyV => self.rig.quench(),
            KeyCode::KeyH => self.rig.fire = !self.rig.fire,
            _ => {}
        }
    }
    fn tour(&mut self, ctx: &mut SceneCtx) {
        const SCRIPT: [(u32, KeyCode); 9] = [
            (48, KeyCode::KeyE),
            (92, KeyCode::KeyE),
            (100, KeyCode::KeyV),
            (148, KeyCode::KeyF),
            (215, KeyCode::KeyB),
            (235, KeyCode::KeyG),
            (260, KeyCode::KeyV),
            (298, KeyCode::KeyX),
            (353, KeyCode::KeyH),
        ];
        if let Some((_, key)) = SCRIPT.iter().find(|(t, _)| *t == self.frame) {
            self.control(*key);
        }
        let view = match self.frame {
            85..=179 => 1,
            202..=336 => 2,
            _ => 0,
        };
        *ctx.cam = CameraRig::from_pose(camera(view));
        self.frame += 1;
    }
    fn advance(&mut self, ctx: &mut SceneCtx, dt: f64) {
        if self.take {
            self.tour(ctx);
            self.step();
            return;
        }
        self.elapsed += dt.min(0.1);
        while self.elapsed >= FluidWorld::STEP {
            self.elapsed -= FluidWorld::STEP;
            self.step();
        }
    }
    fn lights(&self) -> [PointLight; 2] {
        let t = self.rig.world.tick_number() as f32 + (self.elapsed / FluidWorld::STEP) as f32;
        let lamp = |x, y, h, color, intensity, radius| PointLight {
            position: [x, y, hall::FLOOR as f32 - h],
            color,
            intensity,
            radius,
            casts_shadow: false,
        };
        let hearth = if self.rig.fire {
            4.3 + 0.38 * (t * 0.49).sin()
        } else {
            0.
        };
        let sky = if self.rig.open(Door) { 1.5 } else { 0. };
        [
            lamp(-18., 2., 24., [1., 0.27, 0.038], hearth, 55.),
            lamp(29., -16., 17., [0.57, 0.88, 1.], sky, 36.),
        ]
    }
}

#[derive(Default)]
pub struct Forge {
    live: Option<Live>,
    paused: bool,
    view: u8,
}

impl DemoScene for Forge {
    fn name(&self) -> &'static str {
        "Forge"
    }
    fn controls(&self) -> &'static str {
        "E Door  F Flue  V Quench  G Wind  H Fire  B Roof  X Wall  C View  P Pause  R Reset"
    }
    fn start_pose(&self) -> CameraPose {
        camera(0)
    }
    fn enter(&mut self, ctx: &mut SceneCtx) {
        self.live = Some(Live::new(ctx));
    }
    fn exit(&mut self, ctx: &mut SceneCtx) {
        ctx.renderer.set_density_field(None);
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
            KeyCode::KeyP => self.paused = !self.paused,
            KeyCode::KeyC => {
                self.view = (self.view + 1) % 3;
                *ctx.cam = CameraRig::from_pose(camera(self.view));
            }
            KeyCode::KeyR => {
                *v = Live::new(ctx);
                v.take = false;
                self.paused = false;
            }
            _ => v.control(*code),
        }
    }
    fn update(&mut self, ctx: &mut SceneCtx, dt: f64) {
        ctx.cam.fly_free(ctx.input, dt);
        let v = self.live.as_mut().unwrap();
        if !self.paused {
            v.advance(ctx, dt);
        }
        v.fx.draw(ctx.renderer, &v.rig, (v.elapsed / FluidWorld::STEP) as f32);
    }
    fn render(&mut self, ctx: &mut SceneCtx) {
        let v = self.live.as_mut().unwrap();
        let aspect = ctx.size.0 as f32 / ctx.size.1 as f32;
        let mut settings = opticast_settings(ctx.size, ctx.scan_dist)
            .with_fov_y(0.8_f32.max(2. * (0.55 / aspect).atan()));
        settings.mip_scan_dist = 340;
        let mut frame = frame_params(ctx.engine, &settings, ctx.scan_dist);
        frame.fog_max_scan_dist = 1500;
        let points = v.lights();
        let sun = DirectionalLight {
            direction: [0.54, -0.62, 0.57],
            color: [1., 0.93, 0.79],
            intensity: 1.04,
            casts_shadow: ctx.renderer.backend() == Backend::Gpu,
        };
        frame.lights = Some(LightRig {
            sun: Some(sun),
            points: &points,
            spots: &[],
            ambient: [0.4, 0.42, 0.48],
            shadow_strength: 0.74,
            shadow_bias_voxels: 1.5,
            shadow_max_dist: 260.,
            bands: 0,
            shadow_tint: [0.14, 0.2, 0.31],
        });
        ctx.renderer.render(&mut v.scene, &ctx.cam.camera(), &frame);
    }
    fn draw_hud(&self, ctx: &egui::Context, fps: f64) -> bool {
        let f = &self.live.as_ref().unwrap().rig;
        let (title, rates) = meters(f, self.paused, fps);
        draw_panel(ctx, &title, &rates, self.controls())
    }
}

fn meters(f: &model::Forge, paused: bool, fps: f64) -> (String, String) {
    let state = if paused {
        "PAUSED"
    } else if f.fire {
        "LIT"
    } else {
        "OFF"
    };
    let label = |p| if f.open(p) { "open" } else { "shut" };
    let wind = if f.wind { "wind" } else { "calm" };
    let title = format!(
        "FORGE  {state}   {:.0}°C  Door {}  Flue {}  {wind}  {fps:.0} fps",
        f.iron.temperature_c(),
        label(Door),
        label(Flue)
    );
    let m = f.world.inventory();
    let cells = |v: u64| v as f32 / FULL as f32;
    let rates = format!(
        "Draft {:+.1}   Smoke {:.1}   Steam {:.2}   Rain {:.2}",
        f.air(Flue) + f.air(Roof) + f.air(Wall),
        cells(m.smoke),
        cells(m.steam),
        cells(f.condensed)
    );
    (title, rates)
}

#[cfg(test)]
mod hud_tests {
    use super::*;
    #[test]
    fn readings_fit_the_panel_when_the_fire_is_off_but_the_iron_is_hot() {
        let mut f = model::Forge::default();
        for _ in 0..80 {
            f.step();
        }
        f.fire = false;
        f.gust();
        f.change(Door);
        let (header, rates) = meters(&f, false, 144.);
        assert!(header.contains("OFF") && header.contains("430°C"));
        assert!(header.contains("wind") && header.contains("Door shut"));
        assert!(header.chars().count() <= 57 && rates.len() <= 57);
        assert!(meters(&f, true, 60.).0.contains("PAUSED"));
        assert!(rates.contains("Steam 0.00"));
    }
}
