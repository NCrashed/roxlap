//! Stirling and atmospheric steam experiments in a Roman seaside bathhouse.
mod beam;
mod hall;
mod instruments;
mod parts;
mod plant;

use crate::scene_api::{
    CameraPose, DemoScene, SceneCtx, SceneInput, frame_params, opticast_settings,
};
use plant::{Bench, Mode, STEP};
use roxlap_fluids::{Newcomen, Phase, Stroke};
use roxlap_render::{Backend, DirectionalLight, LightRig, PointLight};
use roxlap_scene::Scene;

use winit::keyboard::KeyCode;

#[derive(Default)]
struct Steam {
    pump: Newcomen,
    last: Option<Stroke>,
    delivering: bool,
    stalled: bool,
}

impl Steam {
    fn control(&mut self, key: KeyCode) {
        let p = &mut self.pump;
        match key {
            KeyCode::KeyB => p.held = !p.held,
            KeyCode::KeyH => p.firing = !p.firing,
            KeyCode::KeyI => p.spraying = !p.spraying,
            KeyCode::KeyL => p.load_pa = Self::next_load(p.load_pa),
            _ => {}
        }
    }

    fn next_load(pa: u32) -> u32 {
        match pa {
            45_000 => 65_000,
            65_000 => 95_000,
            95_000 => 30_000,
            _ => 45_000,
        }
    }

    fn step(&mut self) {
        let pushing = self.pump.phase() == Phase::Power;
        let before = self.pump.piston();
        if let Some(result) = self.pump.tick() {
            self.last = Some(result);
        }
        self.delivering = self.pump.piston() < before;
        self.stalled = pushing && !self.delivering;
    }
}

#[derive(Default)]
pub struct Thermae {
    steam: Option<Steam>,
    hall: Option<Scene>,
    parts: Option<parts::Parts>,
    bench: Bench,
    remaining: f64,
    elapsed: f64,
    paused: bool,
}

impl Thermae {
    fn firing(&self) -> bool {
        self.steam
            .as_ref()
            .map_or(self.bench.mode == Mode::Heat, |s| {
                s.pump.firing && s.pump.phase() == Phase::Boiler
            })
    }

    fn lights(&self) -> [PointLight; 2] {
        let lamp = |x, color, intensity| PointLight {
            position: [x, 22., hall::FLOOR as f32 - 33.],
            color,
            intensity,
            radius: 51.,
            casts_shadow: false,
        };
        let fire = if self.firing() {
            3. + 0.25 * (self.elapsed as f32 * 11.).sin()
        } else {
            0.
        };
        let blue = if self.bench.mode == Mode::Cool {
            2.7
        } else {
            0.65
        };
        [
            lamp(-69., [1., 0.35, 0.07], fire),
            lamp(69., [0.12, 0.85, 1.], blue),
        ]
    }

    fn control(&mut self, key: KeyCode) {
        if let Some(steam) = &mut self.steam {
            steam.control(key);
        } else if key == KeyCode::KeyB {
            self.bench.brake = !self.bench.brake;
        }
    }

    fn reset(&mut self) {
        self.steam = self.steam.as_ref().map(|_| Steam::default());
        self.bench = Bench::default();
        self.elapsed = 0.;
        self.remaining = 0.;
        self.paused = false;
    }

    fn install(&mut self, ctx: &mut SceneCtx) {
        let steam = self.steam.is_some();
        ctx.renderer.clear_sprites();
        hall::install(self.hall.as_mut().unwrap(), steam);
        self.parts = Some(parts::Parts::install(ctx.renderer, steam));
    }

    fn select(&mut self, ctx: &mut SceneCtx, mode: Option<Mode>) {
        let steam = mode.is_none();
        if self.steam.is_some() != steam {
            self.steam = steam.then(Steam::default);
            self.bench = Bench::default();
            self.remaining = 0.;
            self.install(ctx);
        }
        if let Some(mode) = mode {
            self.bench.mode = mode;
        }
    }

    fn advance(&mut self, dt: f64) {
        if self.paused {
            return;
        }
        self.remaining += dt.min(0.25);
        while self.remaining >= STEP {
            if let Some(steam) = &mut self.steam {
                steam.step();
            } else {
                self.bench.step();
            }
            self.remaining -= STEP;
            self.elapsed += STEP;
        }
    }
}

impl DemoScene for Thermae {
    fn name(&self) -> &'static str {
        "Thermae"
    }
    fn controls(&self) -> &'static str {
        if self.steam.is_some() {
            "1 Stirling  H Fire  I Spray  L Load  B Lock  P Pause  R Reset"
        } else {
            "1 Heat  2 Coast  3 Cool  4 Steam  B Brake  P Pause  R Reset"
        }
    }
    fn start_pose(&self) -> CameraPose {
        CameraPose {
            pos: [44., 179., 86.],
            yaw: -1.83,
            pitch: 0.226,
        }
    }
    fn enter(&mut self, ctx: &mut SceneCtx) {
        self.reset();
        self.hall = Some(hall::build());
        self.steam = std::env::var("ROXLAP_THERMAE")
            .is_ok_and(|s| s.eq_ignore_ascii_case("steam"))
            .then(Steam::default);
        self.install(ctx);
    }

    fn exit(&mut self, _: &mut SceneCtx) {
        *self = Self::default();
    }

    fn on_input(&mut self, ctx: &mut SceneCtx, ev: &SceneInput) {
        let SceneInput::Key { code, pressed } = ev else {
            return;
        };
        // Toggle on release so keyboard auto-repeat cannot invert the state twice.
        match (code, pressed) {
            (KeyCode::Digit1, true) => self.select(ctx, Some(Mode::Heat)),
            (KeyCode::Digit2, true) => self.select(ctx, Some(Mode::Coast)),
            (KeyCode::Digit3, true) => self.select(ctx, Some(Mode::Cool)),
            (KeyCode::Digit4, true) => self.select(ctx, None),
            (KeyCode::KeyP, false) => self.paused = !self.paused,
            (KeyCode::KeyR, true) => {
                self.reset();
                *ctx.cam = crate::scene_api::CameraRig::from_pose(self.start_pose());
            }
            (_, false) => self.control(*code),
            _ => {}
        }
    }

    fn update(&mut self, ctx: &mut SceneCtx, dt: f64) {
        ctx.cam.fly_free(ctx.input, dt);
        self.advance(dt);
        let firing = self.firing();
        if let Some(parts) = &mut self.parts {
            parts.update(
                ctx.renderer,
                &self.bench,
                self.steam.as_ref(),
                firing,
                self.elapsed as f32,
            );
        }
    }

    fn render(&mut self, ctx: &mut SceneCtx) {
        let aspect = ctx.size.0 as f32 / ctx.size.1 as f32;
        let mut settings = opticast_settings(ctx.size, ctx.scan_dist)
            .with_fov_y(0.87_f32.max(2. * (0.59 / aspect).atan()));
        settings.mip_scan_dist = 260;
        let mut frame = frame_params(ctx.engine, &settings, ctx.scan_dist);
        frame.fog_max_scan_dist = 1500;
        let points = self.lights();
        let sun = DirectionalLight {
            direction: [0.54, -0.62, 0.57],
            color: [1., 0.92, 0.78],
            intensity: 1.04,
            casts_shadow: ctx.renderer.backend() == Backend::Gpu,
        };
        frame.lights = Some(LightRig {
            sun: Some(sun),
            points: &points,
            spots: &[],
            ambient: [0.39, 0.42, 0.49],
            shadow_strength: 0.78,
            shadow_bias_voxels: 1.5,
            shadow_max_dist: 230.,
            bands: 0,
            shadow_tint: [0.14, 0.2, 0.31],
        });
        ctx.renderer
            .render(self.hall.as_mut().unwrap(), &ctx.cam.camera(), &frame);
    }

    fn draw_hud(&self, ctx: &egui::Context, fps: f64) -> bool {
        instruments::paint(ctx, self, fps);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presentation_rate_does_not_change_the_cycle() {
        let mut a = Thermae::default();
        let mut b = Thermae::default();
        for _ in 0..180 {
            a.advance(1. / 30.);
            for _ in 0..4 {
                b.advance(STEP);
            }
        }
        assert_eq!(a.bench.angle, b.bench.angle);
        assert_eq!(a.bench.sample.kelvin(), b.bench.sample.kelvin());
        assert!(a.bench.speed > 0.);
    }

    #[test]
    fn pause_does_not_queue_catch_up_and_reset_recovers_the_hot_start() {
        let mut demo = Thermae::default();
        demo.bench.mode = Mode::Cool;
        demo.advance(0.1);
        let before = demo.bench.angle;
        demo.paused = true;
        demo.advance(20.);
        demo.paused = false;
        demo.advance(0.);
        assert_eq!(demo.bench.angle, before);
        demo.reset();
        assert_eq!(demo.bench.angle, 0.);
        assert_eq!(demo.bench.mode, Mode::Heat);
        assert_eq!(demo.bench.speed, 0.);
        assert_eq!(demo.remaining, 0.);
    }

    #[test]
    fn steam_pauses_resets_and_only_meters_completed_strokes() {
        let mut demo = Thermae {
            steam: Some(Steam::default()),
            ..Thermae::default()
        };
        for _ in 0..410 {
            demo.advance(STEP);
        }
        let steam = demo.steam.as_ref().unwrap();
        assert!(steam.last.is_none());
        assert_eq!(demo.bench.speed, 0.);
        demo.paused = true;
        demo.advance(0.25);
        assert!(demo.steam.as_ref().unwrap().last.is_none());
        demo.paused = false;
        demo.advance(STEP);
        let steam = demo.steam.as_mut().unwrap();
        assert!((steam.last.unwrap().efficiency() - 0.011_679_473).abs() < 1e-8);
        steam.control(KeyCode::KeyL);
        assert_eq!(steam.pump.load_pa, 65_000);
        steam.control(KeyCode::KeyL);
        assert_eq!(steam.pump.load_pa, 95_000);
        for _ in 0..20 {
            demo.advance(0.25);
        }
        assert_eq!(demo.steam.as_ref().unwrap().pump.piston(), 1.);
        assert!(demo.steam.as_ref().unwrap().stalled);
        demo.control(KeyCode::KeyL);
        demo.advance(STEP);
        assert!(demo.steam.as_ref().unwrap().delivering);
        assert!(!demo.steam.as_ref().unwrap().stalled);
        demo.reset();
        let steam = demo.steam.as_ref().unwrap();
        assert_eq!(steam.pump.load_pa, 45_000);
        assert!(steam.last.is_none());
    }
}
