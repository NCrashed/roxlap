//! roxlap-cave-demo — a procedural cave to fly through.
//!
//! The game itself is in `roxlap-cave-common`, shared with the browser
//! version. This opens a window and passes on input.
//!
//! Controls:
//! - Click → grab the cursor to look around, then fire plasma bullets.
//!   They carve craters, and rock that loses its support falls and
//!   shatters. Pieces over about 4096 voxels stay put.
//! - `W`/`A`/`S`/`D` → move.
//! - `Space` / `LShift` → up / down.
//! - `LCtrl` → fly faster.
//! - `V` → switch between flying and walking. The lower third of the cave
//!   is flooded: a walking player swims there, `Space` strokes up and
//!   `LShift` dives.
//! - `F` → switch between the blue and the magenta cave.
//! - `R` → next seed.
//! - `Esc` → release the cursor, or exit if it is free.
//!
//! Environment:
//! - `ROXLAP_GPU=1` → render on the GPU, if there is a usable one.
//! - `ROXLAP_NO_CRUMBLE=1` → rock without support stays where it is.

use std::sync::Arc;
use std::time::Instant;

use roxlap_cave_common::{Carver, CaveGame, Key, Preset};
use roxlap_core::OpticastSettings;
use roxlap_render::{BackendPreference, RenderOptions, SceneRenderer};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

const WIDTH: u32 = 800;
const HEIGHT: u32 = 600;

struct App {
    /// Before `window`, so that it is dropped first: the renderer's GPU
    /// surface was made from the window.
    renderer: Option<SceneRenderer>,
    window: Option<Arc<Window>>,
    game: CaveGame,
    grabbed: bool,
    last_frame: Option<Instant>,
}

impl App {
    fn new() -> Self {
        let carver = Carver::background(!env_flag("ROXLAP_NO_CRUMBLE"));
        #[allow(unused_mut)]
        let mut game = CaveGame::new(Preset::Blue, carver);
        #[cfg(feature = "audio")]
        if let Err(e) = game.enable_audio() {
            eprintln!("roxlap-cave-demo: audio disabled ({e})");
        }
        Self {
            renderer: None,
            window: None,
            game,
            grabbed: false,
            last_frame: None,
        }
    }

    /// Drop the renderer once the GPU is idle, then the window. Otherwise
    /// the screen can keep showing stale pictures after an exit.
    fn teardown(&mut self) {
        if let Some(renderer) = &mut self.renderer {
            renderer.wait_idle();
        }
        self.renderer = None;
        self.window = None;
    }

    fn redraw(&mut self) {
        let (Some(window), Some(renderer)) = (&self.window, &mut self.renderer) else {
            return;
        };
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return;
        }
        let now = Instant::now();
        let last = self.last_frame.replace(now).unwrap_or(now);
        self.game.update(renderer, (now - last).as_secs_f64());
        let settings = OpticastSettings::for_oracle_framebuffer(size.width, size.height);
        self.game.render(renderer, &settings);
    }

    fn set_grabbed(&mut self, grabbed: bool) {
        let Some(window) = &self.window else {
            return;
        };
        if grabbed {
            // X11 only supports Confined; Wayland and macOS only Locked.
            let result = window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));
            if result.is_err() {
                return;
            }
        } else {
            let _ = window.set_cursor_grab(CursorGrabMode::None);
        }
        window.set_cursor_visible(!grabbed);
        self.grabbed = grabbed;
    }

    /// Keys that do something once when pressed.
    fn press(&mut self, event_loop: &ActiveEventLoop, code: KeyCode) {
        match code {
            KeyCode::Escape if self.grabbed => self.set_grabbed(false),
            KeyCode::Escape => event_loop.exit(),
            KeyCode::KeyV => {
                let mode = self.game.player.toggle_walk();
                eprintln!("cave-demo: movement = {mode:?}");
            }
            KeyCode::KeyF | KeyCode::KeyR => {
                let Some(renderer) = &mut self.renderer else {
                    return;
                };
                if code == KeyCode::KeyF {
                    self.game.next_preset(renderer);
                } else {
                    self.game.next_seed(renderer);
                }
                let (preset, seed) = self.game.cave();
                eprintln!("cave-demo: preset = {preset:?}, seed = {seed}");
            }
            _ => {}
        }
    }
}

/// Whether the environment variable is set to anything but `0`.
fn env_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v != "0" && !v.is_empty())
}

fn movement_key(code: KeyCode) -> Option<Key> {
    Some(match code {
        KeyCode::KeyW => Key::Forward,
        KeyCode::KeyS => Key::Back,
        KeyCode::KeyA => Key::Left,
        KeyCode::KeyD => Key::Right,
        KeyCode::Space => Key::Up,
        KeyCode::ShiftLeft => Key::Down,
        KeyCode::ControlLeft => Key::Fast,
        _ => return None,
    })
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let attrs = Window::default_attributes()
            .with_title("roxlap-cave-demo")
            .with_inner_size(LogicalSize::new(WIDTH, HEIGHT));
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let size = window.inner_size();
        let options = RenderOptions {
            backend: if env_flag("ROXLAP_GPU") {
                BackendPreference::PreferGpu
            } else {
                BackendPreference::Cpu
            },
            ..RenderOptions::default()
        };
        let mut renderer = SceneRenderer::new(window.clone(), (size.width, size.height), &options);
        match renderer.adapter_info() {
            Some(info) => eprintln!("roxlap-render: GPU backend — {info}"),
            None => eprintln!("roxlap-render: CPU backend"),
        }
        self.game.attach(&mut renderer);
        self.window = Some(window);
        self.renderer = Some(renderer);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) if size.width > 0 && size.height > 0 => {
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(size.width, size.height);
                }
            }
            WindowEvent::Focused(false) => self.game.player.release_all(),
            WindowEvent::RedrawRequested => {
                self.redraw();
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } => {
                if !self.grabbed {
                    self.set_grabbed(true);
                } else if let Some(renderer) = &mut self.renderer {
                    self.game.fire(renderer);
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state,
                        repeat: false,
                        ..
                    },
                ..
            } => {
                if let Some(key) = movement_key(code) {
                    self.game.player.set_key(key, state.is_pressed());
                } else if state.is_pressed() {
                    self.press(event_loop, code);
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta: (dx, dy) } = event
            && self.grabbed
        {
            self.game.player.look(dx, dy);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.teardown();
    }

    /// `resumed` sets everything up again.
    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        self.teardown();
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Shows the renderer's warnings, such as a fallback to the CPU.
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    event_loop.run_app(&mut App::new())?;
    Ok(())
}
