//! Cascades — breach a hilltop reservoir above a terraced sanctuary.
mod basin;
mod cargo;
mod effects;
mod freight;
mod store;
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
    cargo: cargo::Cargo,
    freight: freight::Freight,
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
        4 => ([-59., 98., 13.], [-114., 54., 158.]),
        _ => ([65., 236., -96.], [-12., -5., 113.]),
    };
    look_at(pos, focus)
}
pub(super) fn look_at(pos: [f64; 3], focus: [f64; 3]) -> CameraPose {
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
            cargo: cargo::Cargo::new(),
            freight: freight::Freight::new(r),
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
    fn interact(&mut self, key: KeyCode, r: &mut SceneRenderer) {
        match key {
            KeyCode::KeyU => self.basin.pump = !self.basin.pump,
            KeyCode::KeyG => self.toggle_brace(r),
            KeyCode::KeyB => {
                self.cargo.drop_crates();
                self.drawn = None;
            }
            _ => self.breach(key),
        }
    }
    fn toggle_brace(&mut self, r: &mut SceneRenderer) {
        if !self.basin.breached {
            self.basin.braced = !self.basin.braced;
            self.freight.set_braces(r, self.basin.braced);
        }
    }

    fn gate_readout(&self) -> String {
        let b = &self.basin;
        if b.breached {
            let depth = f64::from(b.depth(-20, 10)) * basin::CELL_METRES;
            format!("GATE OPEN   Store depth {depth:.2} m    B Cargo   F Store")
        } else {
            let latch = if b.braced { "BRACED" } else { "SHUT" };
            format!(
                "GATE {latch}  {:3.0} / {:.0} kN   G Brace   B Cargo   F Store",
                b.thrust() / 1000.,
                basin::STRENGTH / 1000.
            )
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
    fn advance_water(&mut self) {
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
    }
    fn step(&mut self) -> bool {
        if self.cargo.ready() {
            self.advance_water();
        }
        if !self.cargo.advance(&self.basin, &mut self.scene) {
            return false;
        }
        self.effects
            .particles
            .update_with_scene(FluidWorld::STEP, &self.scene);
        self.cargo.splashes(&self.basin, |x, y, h| {
            for _ in 0..10 {
                self.effects.splash(x, y, h);
            }
        });
        self.tick += 1;
        true
    }
    fn present(&mut self, r: &mut SceneRenderer) {
        if self.drawn != Some(self.tick) {
            self.water
                .draw(r, &self.basin, &mut self.effects, self.tick);
            self.effects.particles.sync(r);
            self.freight.draw(&self.cargo, r);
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
        store::door(scene.grid_mut(grid).unwrap(), true);
        self.live = Some(Valley::new(scene, ctx.renderer));
        self.remaining = 0.;
        self.set_view(ctx, 0);
        self.paused = false;
    }
    fn set_view(&mut self, ctx: &mut SceneCtx, index: usize) {
        self.view = index;
        *ctx.cam = CameraRig::from_pose(camera(index));
    }
    fn key(&mut self, ctx: &mut SceneCtx, key: KeyCode) {
        match key {
            KeyCode::KeyP => self.paused = !self.paused,
            KeyCode::KeyR => self.reset(ctx),
            KeyCode::KeyC => self.set_view(ctx, (self.view + 1) % 5),
            KeyCode::KeyF => self.set_view(ctx, if self.view == 4 { 0 } else { 4 }),
            _ => self.live.as_mut().unwrap().interact(key, ctx.renderer),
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
        self.frame_step = matches!(mode.as_str(), "take" | "store");
        if mode == "store" {
            self.set_view(ctx, 4);
        }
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
                if !v.step() {
                    self.remaining = FluidWorld::STEP;
                    break;
                }
                self.remaining -= FluidWorld::STEP;
            }
        }
        v.present(ctx.renderer);
    }
    fn render(&mut self, ctx: &mut SceneCtx) {
        render_valley(ctx, &mut self.live.as_mut().unwrap().scene);
    }
    fn draw_hud(&self, ctx: &egui::Context, fps: f64) -> bool {
        let v = self.live.as_ref().unwrap();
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
        let load = v.gate_readout();
        draw_panel(ctx, &title, &load, self.controls())
    }
}

pub(super) fn render_valley(ctx: &mut SceneCtx, scene: &mut Scene) {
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
    ctx.renderer.render(scene, &ctx.cam.camera(), &frame);
}

pub(super) fn draw_panel(ctx: &egui::Context, title: &str, load: &str, controls: &str) -> bool {
    use egui::{Align2, Color32 as Color, FontId, Id, LayerId, Order, Rect, vec2};
    let area = ctx.content_rect();
    let p = ctx.layer_painter(LayerId::new(Order::Background, Id::unique("cascades")));
    let scale = (area.width() / 780.).clamp(0.6, 1.35);
    let dark = Color::from_rgba_unmultiplied(11, 26, 34, 230);
    let header = Rect::from_min_size(area.min + vec2(9., 9.), vec2(490., 31.) * scale);
    let gauge = header.translate(vec2(0., 34.) * scale);
    let strip = Rect::from_center_size(
        area.center_bottom() - vec2(0., 24. * scale),
        vec2(724., 32.) * scale,
    );
    for (rect, s, color) in [
        (header, title, Color::from_rgb(125, 238, 238)),
        (gauge, load, Color::from_rgb(255, 195, 118)),
        (strip, controls, Color::from_rgb(255, 235, 191)),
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
