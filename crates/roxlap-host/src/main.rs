//! roxlap-host — a demo of the CPU engine on its own: one voxel world,
//! sprites, an animated figure and a sky, drawn with `roxlap-core` into a
//! window (winit and softbuffer).
//!
//! Despite the name this is **not** a helper for hosting the engine. To put
//! roxlap in your own window, depend on `roxlap-render` and start from its
//! `quickstart` example.
//!
//! `roxlap-host` shows a small open scene, `roxlap-host oracle` a large
//! cave.
//!
//! Controls:
//! - Click: capture the mouse to look around. `Esc`: release it, or quit.
//! - `W` `A` `S` `D`: fly. `Space` / `Shift`: up / down. `Ctrl`: faster.
//! - `L`: baked light on or off.
//! - `Y`: the sky picture or a checkerboard.
//! - `F`: save the frame and camera to `roxlap-capture.{ppm,txt}`.
//!
//! `ROXLAP_HOST_SPRITE_NO_Z` draws sprites on top of everything, and
//! `ROXLAP_HOST_SPRITE_DEBUG` logs how many pixels each one covers.

mod capture;
mod sky;
mod sprites;
mod view;
mod world;

use std::collections::HashSet;
use std::num::NonZeroU32;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

use glam::{DVec2, DVec3};
use roxlap_core::Camera;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

use view::View;
use world::World;

const WINDOW_SIZE: LogicalSize<u32> = LogicalSize::new(800, 600);

/// Voxels per second.
const SPEED: f64 = 64.0;
const FAST: f64 = 4.0;
/// Radians per pixel of mouse movement.
const MOUSE_SPEED: f64 = 0.0025;
/// Looking straight up or down would leave no direction for "right".
const MAX_PITCH: f64 = 88.0 * std::f64::consts::PI / 180.0;
/// Longest time one frame may cover, so that a stall is no big jump.
const MAX_FRAME_SECONDS: f64 = 0.1;

struct App {
    window: Option<Rc<Window>>,
    surface: Option<softbuffer::Surface<Rc<Window>, Rc<Window>>>,
    view: View,
    at: DVec3,
    /// 0 looks along +x.
    yaw: f64,
    /// 0 is level, positive looks down.
    pitch: f64,
    held: HashSet<KeyCode>,
    mouse_captured: bool,
    lit: bool,
    save_frame: bool,
    started: Instant,
    last_frame: Instant,
}

impl App {
    fn new(world: World) -> Self {
        let now = Instant::now();
        Self {
            window: None,
            surface: None,
            at: world.start,
            view: View::new(world),
            yaw: 0.0,
            pitch: 0.0,
            held: HashSet::new(),
            mouse_captured: false,
            lit: false,
            save_frame: false,
            started: now,
            last_frame: now,
        }
    }

    fn camera(&self) -> Camera {
        Camera::from_yaw_pitch(self.at.to_array(), self.yaw, self.pitch)
    }

    fn toggle_light(&mut self) {
        self.lit = !self.lit;
        let started = Instant::now();
        self.view.world.set_lit(self.lit);
        let state = if self.lit { "on" } else { "off" };
        eprintln!("light {state} in {:.0?}", started.elapsed());
    }

    /// The direction of the held keys, at most 1 long.
    fn direction(&self) -> DVec3 {
        use KeyCode::{KeyA, KeyD, KeyS, KeyW, ShiftLeft, ShiftRight, Space};
        let held = |keys: &[KeyCode]| f64::from(keys.iter().any(|key| self.held.contains(key)));
        let camera = self.camera();
        let forward = DVec3::from(camera.forward) * (held(&[KeyW]) - held(&[KeyS]));
        let right = DVec3::from(camera.right) * (held(&[KeyD]) - held(&[KeyA]));
        let down = DVec3::Z * (held(&[ShiftLeft, ShiftRight]) - held(&[Space]));
        (forward + right + down).normalize_or_zero()
    }

    fn fly(&mut self) {
        let now = Instant::now();
        let seconds = (now - self.last_frame).as_secs_f64().min(MAX_FRAME_SECONDS);
        self.last_frame = now;
        let fast = [KeyCode::ControlLeft, KeyCode::ControlRight]
            .iter()
            .any(|key| self.held.contains(key));
        let speed = if fast { SPEED * FAST } else { SPEED };
        let step = self.direction() * speed * seconds;
        self.at = self.view.world.fly(self.at, step);
    }

    fn frame(&mut self) {
        let Some(window) = &self.window else {
            return;
        };
        let size = window.inner_size();
        let (Some(width), Some(height)) =
            (NonZeroU32::new(size.width), NonZeroU32::new(size.height))
        else {
            return;
        };
        self.fly();
        let camera = self.camera();
        let Some(surface) = &mut self.surface else {
            return;
        };
        surface.resize(width, height).expect("softbuffer: resize");
        let mut pixels = surface.buffer_mut().expect("softbuffer: buffer");
        let size = size.into();
        let seconds = self.started.elapsed().as_secs_f32();
        self.view.draw(&mut pixels, size, &camera, seconds);
        if std::mem::take(&mut self.save_frame) {
            let (at, yaw, pitch) = (self.at, self.yaw, self.pitch);
            match capture::write(Path::new(""), &pixels, size, &camera, yaw, pitch) {
                Ok(()) => {
                    eprintln!("saved roxlap-capture.* at {at:.4}, yaw {yaw:.6}, pitch {pitch:.6}");
                }
                Err(e) => eprintln!("could not save the frame: {e}"),
            }
        }
        pixels.present().expect("softbuffer: present");
    }

    fn capture_mouse(&mut self, capture: bool) {
        let Some(window) = &self.window else {
            return;
        };
        if capture {
            // Not every system has both of these.
            let grabbed = window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));
            self.mouse_captured = grabbed.is_ok();
        } else {
            let _ = window.set_cursor_grab(CursorGrabMode::None);
            self.mouse_captured = false;
        }
        window.set_cursor_visible(!self.mouse_captured);
    }

    fn press(&mut self, key: KeyCode, event_loop: &ActiveEventLoop) {
        match key {
            KeyCode::Escape if self.mouse_captured => self.capture_mouse(false),
            KeyCode::Escape => event_loop.exit(),
            KeyCode::KeyF => self.save_frame = true,
            KeyCode::KeyL => self.toggle_light(),
            KeyCode::KeyY => self.view.show_checkerboard = !self.view.show_checkerboard,
            key => {
                self.held.insert(key);
            }
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let attributes = Window::default_attributes()
            .with_title("roxlap-host")
            .with_inner_size(WINDOW_SIZE);
        let window = Rc::new(
            event_loop
                .create_window(attributes)
                .expect("winit: create_window"),
        );
        let context = softbuffer::Context::new(window.clone()).expect("softbuffer: context");
        let surface =
            softbuffer::Surface::new(&context, window.clone()).expect("softbuffer: surface");
        self.window = Some(window);
        self.surface = Some(surface);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(key),
                        state,
                        repeat: false,
                        ..
                    },
                ..
            } => match state {
                ElementState::Pressed => self.press(key, event_loop),
                ElementState::Released => {
                    self.held.remove(&key);
                }
            },
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Left,
                ..
            } if !self.mouse_captured => self.capture_mouse(true),
            // Releases in another window never arrive here.
            WindowEvent::Focused(false) => {
                self.held.clear();
                self.capture_mouse(false);
            }
            WindowEvent::RedrawRequested => self.frame(),
            _ => {}
        }
    }

    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if let DeviceEvent::MouseMotion { delta } = event
            && self.mouse_captured
        {
            let turn = DVec2::from(delta) * MOUSE_SPEED;
            self.yaw += turn.x;
            self.pitch = (self.pitch + turn.y).clamp(-MAX_PITCH, MAX_PITCH);
        }
    }

    fn about_to_wait(&mut self, _: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let world = match std::env::args().nth(1).as_deref() {
        None => World::test_scene(),
        Some("oracle") => World::oracle(),
        Some(other) => return Err(format!("unknown world {other:?}, expected `oracle`").into()),
    };
    let mut app = App::new(world);
    app.toggle_light();
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Poll);
    event_loop.run_app(&mut app)?;
    Ok(())
}
