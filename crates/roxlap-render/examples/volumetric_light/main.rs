//! GPU single scattering. Tab changes the lighting, Space toggles shafts,
//! left/right move the camera. Pass --capture to export four PPM frames.
//! cargo run --release -p roxlap-render --example volumetric_light

mod temple;

use std::io::Write;
use std::sync::Arc;

use roxlap_core::{Camera, opticast::OpticastSettings};
use roxlap_render::{
    BackendPreference, DirectionalLight, FrameParams, LightRig, Material, PointLight,
    RenderOptions, Rgb, SceneRenderer, SpotLight, VolumetricLight,
};
use roxlap_scene::Scene;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

struct Viewer {
    renderer: SceneRenderer,
    window: Arc<Window>,
    scene: Scene,
    fills: Vec<PointLight>,
    night: bool,
    shafts: bool,
    offset: f64,
}

// ANCHOR: moon_beam
fn moon_beam(side: f32) -> SpotLight {
    SpotLight {
        position: [41.0, side * 33.0, 117.0],
        direction: [-0.45, -side * 0.64, 1.0],
        color: [0.35, 0.75, 1.0],
        intensity: 36.0,
        radius: 158.0,
        inner_angle_deg: 3.0,
        outer_angle_deg: 7.2,
        casts_shadow: true,
    }
}

// ANCHOR_END: moon_beam

fn fill_lights() -> Vec<PointLight> {
    let mut lights = vec![
        PointLight {
            position: [24.0, -21.0, 98.0],
            color: [0.65, 0.74, 1.0],
            radius: 102.0,
            intensity: 1.25,
            casts_shadow: false,
        },
        PointLight {
            position: [75.0, 0.0, 105.0],
            color: [1.0, 0.60, 0.29],
            radius: 71.0,
            intensity: 2.1,
            casts_shadow: false,
        },
    ];
    for side in [-1.0, 1.0] {
        for x in [-48.0, 3.0, 54.0] {
            lights.push(PointLight {
                position: [x, side * 38.0, 188.0],
                color: [1.0, 0.38, 0.09],
                radius: 35.0,
                intensity: 2.4,
                casts_shadow: false,
            });
        }
        lights.push(PointLight {
            position: [39.0, side * 30.0, 114.0],
            color: [0.29, 0.62, 1.0],
            radius: 55.0,
            intensity: 2.2,
            casts_shadow: false,
        });
    }
    lights
}

impl Viewer {
    fn new(event_loop: &ActiveEventLoop) -> Self {
        let window = Arc::new(
            event_loop
                .create_window(
                    Window::default_attributes()
                        .with_title(
                            "Roxlap | Tab: sunset / moonlight    Space: shafts    Arrows: move",
                        )
                        .with_inner_size(PhysicalSize::new(960, 540)),
                )
                .unwrap(),
        );
        let size = window.inner_size();
        let mut renderer = SceneRenderer::try_new(
            window.clone(),
            (size.width, size.height),
            &RenderOptions {
                backend: BackendPreference::RequireGpu,
                gpu_chunk_upload_budget: 0,
                gpu_mip_scan_dist: 0.0,
                ..RenderOptions::default()
            },
        )
        .expect("volumetric light requires the GPU renderer");
        eprintln!("GPU {:?}", renderer.adapter_info());
        renderer.define_material(1, Material::glow(190));
        renderer
            .set_terrain_materials(&[(temple::MOON.rgb_part(), 1), (temple::FIRE.rgb_part(), 1)]);
        Self {
            renderer,
            window,
            scene: temple::build(),
            fills: fill_lights(),
            night: false,
            shafts: true,
            offset: 0.0,
        }
    }

    fn draw(&mut self) {
        let size = self.window.inner_size();
        let settings =
            OpticastSettings::for_oracle_framebuffer(size.width.max(1), size.height.max(1))
                .with_fov_y(53f32.to_radians());
        let mut frame = FrameParams::new(&settings);
        let spots = [moon_beam(-1.0), moon_beam(1.0)];
        let sun = DirectionalLight {
            direction: [-0.52, 1.0, 0.84],
            color: [1.0, 0.57, 0.22],
            intensity: 3.2,
            casts_shadow: true,
        };
        frame.sky_color = if self.night {
            Rgb(0x00_0b_16_38)
        } else {
            Rgb(0x00_ff_af_63)
        };
        frame.lights = Some(LightRig {
            sun: (!self.night).then_some(sun),
            spots: if self.night { &spots } else { &[] },
            points: &self.fills,
            ambient: if self.night {
                [0.10, 0.16, 0.32]
            } else {
                [0.26, 0.20, 0.29]
            },
            shadow_strength: 1.0,
            ..LightRig::default()
        });
        // ANCHOR: scattering
        frame.volumetric_light = self.shafts.then_some(VolumetricLight {
            density: if self.night { 0.005 } else { 0.007 },
            max_distance: 220.0,
            steps: 48,
        });
        // ANCHOR_END: scattering
        let camera = if self.night {
            Camera::look_at([-118.0, self.offset, 166.0], [60.0, 0.0, 161.0])
        } else {
            Camera::look_at([-106.0, 26.0 + self.offset, 169.0], [0.0, -36.0, 153.0])
        };
        self.renderer.render(&mut self.scene, &camera, &frame);
        self.renderer.present();
    }

    fn capture(&mut self) {
        for (night, name) in [(false, "sunset"), (true, "moonlight")] {
            self.night = night;
            for (enabled, suffix) in [(true, "on"), (false, "off")] {
                self.shafts = enabled;
                self.renderer.request_capture();
                self.draw();
                let (pixels, w, h) = self.renderer.take_capture().expect("native GPU capture");
                let path = format!("{name}-{suffix}.ppm");
                let mut out = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
                write!(out, "P6\n{w} {h}\n255\n").unwrap();
                for pixel in pixels {
                    out.write_all(&pixel.to_be_bytes()[1..]).unwrap();
                }
                out.flush().unwrap();
            }
        }
    }
}

#[derive(Default)]
struct App(Option<Viewer>);

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let mut viewer = Viewer::new(event_loop);
        if std::env::args().any(|arg| arg == "--capture") {
            viewer.capture();
            event_loop.exit();
        }
        self.0 = Some(viewer);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(v) = &mut self.0 else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                v.renderer.resize(size.width.max(1), size.height.max(1));
                v.window.request_redraw();
            }
            WindowEvent::RedrawRequested => v.draw(),
            WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => {
                match event.logical_key {
                    Key::Named(NamedKey::Escape) => event_loop.exit(),
                    Key::Named(NamedKey::Tab) if !event.repeat => v.night = !v.night,
                    Key::Named(NamedKey::Space) if !event.repeat => v.shafts = !v.shafts,
                    Key::Named(NamedKey::ArrowLeft) => v.offset = (v.offset - 3.0).max(-26.0),
                    Key::Named(NamedKey::ArrowRight) => v.offset = (v.offset + 3.0).min(26.0),
                    _ => return,
                }
                v.window.request_redraw();
            }
            _ => {}
        }
    }

    fn exiting(&mut self, _: &ActiveEventLoop) {
        if let Some(viewer) = &mut self.0 {
            viewer.renderer.wait_idle();
        }
    }
}

fn main() {
    EventLoop::new()
        .unwrap()
        .run_app(&mut App::default())
        .unwrap();
}
