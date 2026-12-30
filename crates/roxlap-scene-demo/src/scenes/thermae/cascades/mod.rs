//! Cascades — breach a hilltop reservoir above a terraced sanctuary.
mod basin;
mod effects;
mod surface;
mod valley;
mod wheel;

use super::{hall, parts, pool};
use crate::scene_api::{
    CameraPose, CameraRig, DemoScene, SceneCtx, SceneInput, frame_params, opticast_settings,
};
use basin::{BAYS, Basin, CREST, DAM, TOP};
use effects::Effects;
use roxlap_fluids::flow::{FULL, FluidWorld};
use roxlap_render::{Backend, DirectionalLight, LightRig, SceneRenderer};
use roxlap_scene::Scene;
use surface::Water;
use valley::SIZE;
use winit::{event::MouseButton, keyboard::KeyCode};

#[derive(Default)]
pub struct Cascades {
    live: Option<Valley>,
    mip_scan: f32,
    paused: bool,
    frame_step: bool,
    view: usize,
    remaining: f64,
}

struct Valley {
    scene: Scene,
    basin: Basin,
    water: Water,
    effects: Effects,
    wheels: [wheel::Wheel; 2],
    tick: u64,
    drawn: Option<u64>,
    burst: Option<u64>,
    reserve: u64,
    total: u64,
}

fn camera(index: usize) -> CameraPose {
    let (pos, focus) = match index {
        1 => ([-120., 131., 24.], [5., -42., 94.]),
        2 => ([24., 73., 99.], [53., 6., 138.]),
        3 => ([0., 70., -159.], [0., -13., 125.]),
        _ => ([74., 226., -78.], [0., -15., 105.]),
    };
    let d = glam::DVec3::from_array(focus) - glam::DVec3::from_array(pos);
    CameraPose {
        pos,
        yaw: d.y.atan2(d.x),
        pitch: (d.z / d.length()).asin(),
    }
}

impl Valley {
    fn new(scene: Scene, r: &mut SceneRenderer) -> Self {
        r.clear_sprites();
        let basin = Basin::default();
        Self {
            scene,
            water: Water::new(r),
            effects: Effects::new(r),
            wheels: wheel::Wheel::pair(r),
            tick: 0,
            drawn: None,
            burst: None,
            reserve: basin.stored(),
            total: basin.water(),
            basin,
        }
    }
    fn cut(&mut self, x: i32, h: i32) {
        let grid = self.scene.grids().next().unwrap().0;
        let n = valley::cut(self.scene.grid_mut(grid).unwrap(), &mut self.basin, x, h);
        if n > 0 {
            self.effects.smash(x, h, n);
            self.drawn = None;
        }
    }
    fn break_bay(&mut self, centre: i32) {
        for dx in -3i32..=3 {
            self.cut(centre + dx, CREST + (dx.abs() - 1).max(0));
        }
    }
    fn chisel(&mut self, cam: &CameraRig) {
        let dir = cam.camera().forward.into();
        let Some(hit) = self.scene.raycast(cam.pos.into(), dir, 600.) else {
            return;
        };
        let [x, y, z] = hit.voxel.to_array();
        let h = (hall::FLOOR - z - 1).div_euclid(SIZE);
        if (y + 3).div_euclid(SIZE) == DAM && (CREST..TOP).contains(&h) {
            self.cut((x + 3).div_euclid(SIZE), h);
        }
    }
    fn breach(&mut self, key: KeyCode) {
        match key {
            KeyCode::KeyX => {
                if self.burst.is_none_or(|t| t > self.tick) {
                    self.burst = Some(self.tick);
                }
            }
            KeyCode::Digit1 => self.break_bay(BAYS[0]),
            KeyCode::Digit2 => self.break_bay(BAYS[1]),
            KeyCode::Digit3 => self.break_bay(BAYS[2]),
            _ => {}
        }
    }
    fn step(&mut self) {
        if let Some(start) = self.burst {
            match self.tick.checked_sub(start) {
                Some(0) => self.break_bay(BAYS[1]),
                Some(12) => self.break_bay(BAYS[0]),
                Some(24) => {
                    self.break_bay(BAYS[2]);
                    self.burst = None;
                }
                _ => {}
            }
        }
        self.basin.tick();
        self.reserve = self.basin.stored();
        for wheel in &mut self.wheels {
            wheel.step(&self.basin);
        }
        debug_assert_eq!(self.total, self.basin.water());
        self.effects
            .particles
            .update_with_scene(FluidWorld::STEP, &self.scene);
        self.tick += 1;
    }
    fn present(&mut self, r: &mut SceneRenderer) {
        if self.drawn != Some(self.tick) {
            self.water
                .draw(r, &self.basin, &mut self.effects, self.tick);
            self.effects.particles.sync(r);
            for wheel in &self.wheels {
                wheel.draw(r);
            }
            self.drawn = Some(self.tick);
        }
    }
}

impl Cascades {
    fn reset(&mut self, ctx: &mut SceneCtx) {
        let mut scene = self.live.take().unwrap().scene;
        let grid = scene.grids().next().unwrap().0;
        valley::wall(scene.grid_mut(grid).unwrap());
        self.live = Some(Valley::new(scene, ctx.renderer));
        self.remaining = 0.;
        self.view = 0;
        self.paused = false;
        *ctx.cam = CameraRig::from_pose(camera(0));
    }
    fn key(&mut self, ctx: &mut SceneCtx, key: KeyCode) {
        let v = self.live.as_mut().unwrap();
        match key {
            KeyCode::KeyU => v.basin.pump = !v.basin.pump,
            KeyCode::KeyP => self.paused = !self.paused,
            KeyCode::KeyR => self.reset(ctx),
            KeyCode::KeyC => {
                self.view = (self.view + 1) % 4;
                *ctx.cam = CameraRig::from_pose(camera(self.view));
            }
            _ => v.breach(key),
        }
    }
}

impl DemoScene for Cascades {
    fn name(&self) -> &'static str {
        "Cascades"
    }
    fn controls(&self) -> &'static str {
        "X Break dam    1 2 3 Bays    Click Cut    U Pump    C Camera    P Pause    R Reset"
    }
    fn start_pose(&self) -> CameraPose {
        camera(0)
    }
    fn enter(&mut self, ctx: &mut SceneCtx) {
        self.mip_scan = ctx.renderer.gpu_mip_scan_dist();
        if self.mip_scan > 0. {
            ctx.renderer.set_gpu_mip_scan_dist(self.mip_scan.max(360.));
        }
        let mut valley = Valley::new(valley::build(), ctx.renderer);
        let mode = std::env::var("ROXLAP_CASCADES").unwrap_or_default();
        // One 30 Hz tick per rendered frame for offline gallery captures.
        self.frame_step = mode == "take";
        if self.frame_step || mode == "burst" {
            valley.burst = Some(45);
        }
        self.live = Some(valley);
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
            } => self.key(ctx, *code),
            SceneInput::Mouse {
                button: MouseButton::Left,
                pressed: true,
            } => self.live.as_mut().unwrap().chisel(ctx.cam),
            _ => {}
        }
    }
    fn update(&mut self, ctx: &mut SceneCtx, dt: f64) {
        ctx.cam.fly_free(ctx.input, dt);
        let v = self.live.as_mut().unwrap();
        if !self.paused {
            self.remaining += if self.frame_step {
                FluidWorld::STEP
            } else {
                dt.min(0.2)
            };
            while self.remaining >= FluidWorld::STEP {
                v.step();
                self.remaining -= FluidWorld::STEP;
            }
        }
        v.present(ctx.renderer);
    }
    fn render(&mut self, ctx: &mut SceneCtx) {
        let aspect = ctx.size.0 as f32 / ctx.size.1 as f32;
        let mut settings = opticast_settings(ctx.size, ctx.scan_dist.max(680))
            .with_fov_y(0.81_f32.max(2. * (0.62 / aspect).atan()));
        settings.mip_scan_dist = 340;
        let mut frame = frame_params(ctx.engine, &settings, ctx.scan_dist);
        frame.fog_max_scan_dist = 1360;
        let sun = DirectionalLight {
            direction: [0.54, -0.62, 0.57],
            color: [1., 0.92, 0.78],
            intensity: 1.04,
            casts_shadow: ctx.renderer.backend() == Backend::Gpu,
        };
        frame.lights = Some(LightRig {
            sun: Some(sun),
            points: &[],
            spots: &[],
            ambient: [0.42, 0.47, 0.54],
            shadow_strength: 0.78,
            shadow_bias_voxels: 1.5,
            shadow_max_dist: 280.,
            bands: 0,
            shadow_tint: [0.14, 0.2, 0.31],
        });
        ctx.renderer.render(
            &mut self.live.as_mut().unwrap().scene,
            &ctx.cam.camera(),
            &frame,
        );
    }
    fn draw_hud(&self, ctx: &egui::Context, fps: f64) -> bool {
        use egui::{Align2, Color32 as Color, FontId, Id, LayerId, Order, Rect, vec2};
        let v = self.live.as_ref().unwrap();
        let area = ctx.content_rect();
        let p = ctx.layer_painter(LayerId::new(Order::Background, Id::unique("cascades")));
        let scale = (area.width() / 780.).clamp(0.6, 1.35);
        let dark = Color::from_rgba_unmultiplied(11, 26, 34, 230);
        let header = Rect::from_min_size(area.min + vec2(9., 9.), vec2(490., 31.) * scale);
        let state = if self.paused {
            "PAUSED"
        } else if v.basin.pump {
            "PUMP ON"
        } else {
            "GRAVITY"
        };
        let title = format!(
            "CASCADES   {}   LAKE {:4.0}   TOTAL {:.0}    {fps:.0} fps",
            state,
            v.reserve as f64 / f64::from(FULL),
            v.total as f64 / f64::from(FULL)
        );
        let strip = Rect::from_center_size(
            area.center_bottom() - vec2(0., 24. * scale),
            vec2(724., 32.) * scale,
        );
        for (rect, s, color) in [
            (header, title.as_str(), Color::from_rgb(125, 238, 238)),
            (strip, self.controls(), Color::from_rgb(255, 235, 191)),
        ] {
            p.rect_filled(rect, 5., dark);
            p.text(
                rect.center(),
                Align2::CENTER_CENTER,
                s,
                FontId::monospace(14. * scale),
                color,
            );
        }
        p.circle_filled(area.center(), 1.7, Color::WHITE);
        true
    }
}
