//! Thermal machines and hydraulic experiments in a Roman seaside bathhouse.
pub mod ballast;
mod bath;
mod beam;
mod boiler;
pub mod cascades;
pub mod courtyard;
mod desert;
pub mod estuary;
pub mod forge;
pub mod granary;
mod hall;
pub mod hourglass;
mod instruments;
pub mod junction;
pub mod oasis;
mod parts;
mod plant;
pub mod quicksand;
use roxlap_scene_demo::{pond, pool};
mod works;

use crate::scene_api::{
    CameraPose, DemoScene, SceneCtx, SceneInput, frame_params, opticast_settings,
};
use plant::{Bench, Mode, STEP};
use roxlap_fluids::{Newcomen, Phase, Stroke, flow::FluidWorld};
use roxlap_render::{Backend, DirectionalLight, LightRig, PointLight};
use roxlap_scene::Scene;
use winit::keyboard::KeyCode;

fn save_path(variable: &str, file: &str) -> std::path::PathBuf {
    use std::path::PathBuf;
    let var = |name| {
        std::env::var_os(name)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    };
    var(variable).unwrap_or_else(|| {
        var("XDG_DATA_HOME")
            .or_else(|| var("LOCALAPPDATA"))
            .or_else(|| var("HOME").map(|p| p.join(".local/share")))
            .unwrap_or_else(std::env::temp_dir)
            .join("roxlap")
            .join(file)
    })
}

#[derive(Default)]
struct Steam {
    pump: Newcomen,
    last: Option<Stroke>,
    delivering: bool,
    stalled: bool,
    strokes: u64,
    exhaust: boiler::Exhaust,
}

impl Steam {
    fn continuous() -> Self {
        Self {
            pump: Newcomen::continuous(),
            ..Self::default()
        }
    }

    fn firing(&self) -> bool {
        self.pump.firing
            && self
                .pump
                .supply()
                .map_or_else(|| self.pump.phase() == Phase::Boiler, |s| !s.low_water())
    }

    fn control(&mut self, key: KeyCode) {
        let p = &mut self.pump;
        match key {
            KeyCode::KeyB => p.held = !p.held,
            KeyCode::KeyH => p.firing = !p.firing,
            KeyCode::KeyI => p.spraying = !p.spraying,
            KeyCode::KeyL => p.load_pa = Self::next_load(p.load_pa),
            _ => {
                if let Some(supply) = p.supply_mut() {
                    boiler::control(supply, key);
                }
            }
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
            self.strokes += 1;
        }
        if let Some(s) = self.pump.supply() {
            self.exhaust.push(s.last());
        }
        self.delivering = self.pump.piston() < before;
        self.stalled = pushing && !self.delivering;
    }
}

enum Equipment {
    Motors(Box<parts::Parts>),
    Water(Box<works::Works>),
}

#[derive(Default)]
pub struct Thermae {
    steam: Option<Steam>,
    hall: Option<Scene>,
    parts: Option<Equipment>,
    bench: Bench,
    remaining: f64,
    elapsed: f64,
    paused: bool,
}

impl Thermae {
    fn bath(&self) -> Option<&bath::Bath> {
        match &self.parts {
            Some(Equipment::Water(w)) => Some(&w.bath),
            _ => None,
        }
    }

    fn firing(&self) -> bool {
        if let Some(b) = self.bath() {
            return b.burning();
        }
        self.steam
            .as_ref()
            .map_or(self.bench.mode == Mode::Heat, Steam::firing)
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
            lamp(
                if self.bath().is_some() { 28. } else { -69. },
                [1., 0.35, 0.07],
                fire,
            ),
            lamp(69., [0.12, 0.85, 1.], blue),
        ]
    }

    fn control(&mut self, key: KeyCode) {
        if let Some(Equipment::Water(w)) = &mut self.parts {
            if matches!(key, KeyCode::F5 | KeyCode::F9) {
                if w.checkpoint(key == KeyCode::F9) {
                    self.elapsed = w.bath.world.tick_number() as f64 * FluidWorld::STEP;
                    self.remaining = 0.;
                }
            } else {
                w.control(key);
            }
        } else if let Some(steam) = &mut self.steam {
            steam.control(key);
        } else if key == KeyCode::KeyB {
            self.bench.brake = !self.bench.brake;
        }
    }

    fn reset(&mut self) {
        if let Some(Equipment::Water(w)) = &mut self.parts {
            w.reset();
        }
        self.steam = self.steam.as_ref().map(|s| {
            if s.pump.supply().is_some() {
                Steam::continuous()
            } else {
                Steam::default()
            }
        });
        self.bench = Bench::default();
        self.elapsed = 0.;
        self.remaining = 0.;
        self.paused = false;
    }

    fn install(&mut self, ctx: &mut SceneCtx) {
        ctx.renderer.clear_sprites();
        ctx.renderer.set_density_field(None);
        let build = match &self.steam {
            Some(s) if s.pump.supply().is_some() => boiler::build,
            Some(_) => beam::build,
            None => hall::engine,
        };
        hall::install(self.hall.as_mut().unwrap(), build);
        self.parts = Some(Equipment::Motors(Box::new(parts::Parts::install(
            ctx.renderer,
            self.steam.as_ref(),
        ))));
    }

    fn water(&mut self, ctx: &mut SceneCtx, circulating: bool) {
        if self.bath().is_some() {
            return;
        }
        self.steam = None;
        self.bench = Bench::default();
        self.remaining = 0.;
        ctx.renderer.clear_sprites();
        ctx.renderer.set_density_field(None);
        hall::install(self.hall.as_mut().unwrap(), works::build);
        let mut works = works::Works::install(ctx.renderer);
        if circulating {
            works.bath.start_circulation();
        }
        self.parts = Some(Equipment::Water(Box::new(works)));
    }

    fn stirling(&mut self, ctx: &mut SceneCtx, mode: Mode) {
        if self.steam.take().is_some() || self.bath().is_some() {
            self.bench = Bench::default();
            self.remaining = 0.;
            self.install(ctx);
        }
        self.bench.mode = mode;
    }

    fn engine(&mut self, ctx: &mut SceneCtx, continuous: bool) {
        if self
            .steam
            .as_ref()
            .is_some_and(|s| s.pump.supply().is_some() == continuous)
        {
            return;
        }
        self.steam = Some(if continuous {
            Steam::continuous()
        } else {
            Steam::default()
        });
        self.bench = Bench::default();
        self.remaining = 0.;
        self.install(ctx);
    }

    fn press(&mut self, ctx: &mut SceneCtx, key: KeyCode) {
        match key {
            KeyCode::Digit1 => self.stirling(ctx, Mode::Heat),
            KeyCode::Digit2 => self.stirling(ctx, Mode::Coast),
            KeyCode::Digit3 => self.stirling(ctx, Mode::Cool),
            KeyCode::Digit4 => self.engine(ctx, false),
            KeyCode::Digit5 => self.water(ctx, false),
            KeyCode::Digit6 => self.engine(ctx, true),
            KeyCode::KeyR => {
                self.reset();
                *ctx.cam = crate::scene_api::CameraRig::from_pose(self.start_pose());
            }
            _ => {}
        }
    }

    fn advance(&mut self, dt: f64) {
        if self.paused {
            return;
        }
        self.remaining += dt.min(0.25);
        let step = if self.bath().is_some() {
            FluidWorld::STEP
        } else {
            STEP
        };
        while self.remaining >= step {
            if let Some(Equipment::Water(w)) = &mut self.parts {
                w.tick();
            } else if let Some(steam) = &mut self.steam {
                steam.step();
            } else {
                self.bench.step();
            }
            self.remaining -= step;
            self.elapsed += step;
        }
    }
}

impl DemoScene for Thermae {
    fn name(&self) -> &'static str {
        "Thermae"
    }
    fn controls(&self) -> &'static str {
        if self.bath().is_some() {
            "G Gate  V Valve  U Pump  H Fire  C Cool  F Flue  P Pause  R Reset  F5/F9 Save/Load"
        } else if self
            .steam
            .as_ref()
            .is_some_and(|s| s.pump.supply().is_some())
        {
            "U Feed  V Main  X Pipe  H Fire  I Spray  L Load  B Lock  P Pause  R Reset  4 Batch"
        } else if self.steam.is_some() {
            "1 Stirling  5 Water  6 Boiler  H Fire  I Spray  L Load  B Lock  P Pause  R Reset"
        } else {
            "1 Heat  2 Coast  3 Cool  4 Steam  5 Water  6 Boiler  B Brake  P Pause  R Reset"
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
        *self = Self::default();
        self.hall = Some(hall::build());
        let preset = std::env::var("ROXLAP_THERMAE").unwrap_or_default();
        match preset.to_ascii_lowercase().as_str() {
            "water" => self.water(ctx, false),
            "flood" => self.water(ctx, true),
            "steamroom" => {
                self.water(ctx, false);
                if let Some(Equipment::Water(w)) = &mut self.parts {
                    w.bath.fire = true;
                    w.bath.cool = true;
                }
            }
            "steam" => self.engine(ctx, false),
            "boiler" => self.engine(ctx, true),
            _ => self.install(ctx),
        }
    }

    fn exit(&mut self, ctx: &mut SceneCtx) {
        ctx.renderer.set_density_field(None);
        *self = Self::default();
    }

    fn on_input(&mut self, ctx: &mut SceneCtx, ev: &SceneInput) {
        let SceneInput::Key { code, pressed } = ev else {
            return;
        };
        // Toggle on release so keyboard auto-repeat cannot invert the state twice.
        if *pressed {
            self.press(ctx, *code);
        } else if *code == KeyCode::KeyP {
            self.paused = !self.paused;
        } else {
            self.control(*code);
        }
    }

    fn update(&mut self, ctx: &mut SceneCtx, dt: f64) {
        ctx.cam.fly_free(ctx.input, dt);
        self.advance(dt);
        let firing = self.firing();
        let time = self.elapsed as f32;
        match &mut self.parts {
            Some(Equipment::Motors(parts)) => {
                parts.update(ctx.renderer, &self.bench, self.steam.as_ref(), firing, time);
            }
            Some(Equipment::Water(w)) => w.update(ctx.renderer, time),
            None => {}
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

#[cfg(test)]
mod boiler_tests {
    use super::*;
    #[test]
    fn closing_the_main_vents_steam_and_reset_restores_the_live_supply() {
        let mut scene = Thermae {
            steam: Some(Steam::continuous()),
            ..Default::default()
        };
        scene.control(KeyCode::KeyV);
        let mut vented = false;
        for _ in 0..1800 {
            scene.advance(STEP);
            let s = scene.steam.as_ref().unwrap();
            vented |= s.pump.supply().unwrap().last().relief_kg > 0.;
            assert_eq!(s.pump.piston(), 0.);
        }
        assert!(vented);
        scene.control(KeyCode::KeyU);
        scene.control(KeyCode::KeyX);
        let b = scene.steam.as_ref().unwrap().pump.supply().unwrap();
        assert!(!b.feed_open && b.ruptured && !b.valve_open);
        scene.reset();
        let b = scene.steam.as_ref().unwrap().pump.supply().unwrap();
        assert!(b.feed_open && !b.ruptured && b.valve_open);
        assert!(scene.controls().contains("Feed"));
    }
}
