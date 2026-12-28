//! roxlap-cave-web — the cave demo in a browser canvas.
//!
//! The game itself is in `roxlap-cave-common`, shared with the desktop
//! version. This sets up the canvas and passes on input from keyboard,
//! mouse and touch. The picture comes from WebGPU, or from the CPU
//! renderer where there is none.
//!
//! Craters are carved within the frame, not on a worker thread as on the
//! desktop.
//!
//! The `audio` feature adds sound. Browsers only allow it from the first
//! click or touch on.

#![cfg(target_arch = "wasm32")]

use std::cell::RefCell;
use std::rc::Rc;

use glam::DVec2;
use roxlap_cave_common::{Carver, CaveGame, Key, Preset};
use roxlap_core::OpticastSettings;
use roxlap_render::{Backend, BackendPreference, RenderOptions, SceneRenderer};
use wasm_bindgen::prelude::*;
use web_sys::{Document, EventTarget, HtmlCanvasElement, KeyboardEvent, MouseEvent, TouchEvent};

// Sets up the thread pool that the page's JavaScript starts.
pub use wasm_bindgen_rayon::init_thread_pool;

/// Picture size with WebGPU.
const GPU_SIZE: (u32, u32) = (640, 512);
/// Picture size on the CPU, which is too slow in a browser for more. The
/// page scales it up to the same size on screen.
const CPU_SIZE: (u32, u32) = (320, 256);
const FOV_Y_DEGREES: f32 = 70.0;

/// Finger movement, in canvas pixels, that tilts the virtual joystick
/// fully.
const STICK_RADIUS: f64 = 60.0;
/// A touch that is this short and moves this little is a tap, which fires.
const TAP_MS: f64 = 250.0;
const TAP_DISTANCE: f64 = 16.0;

/// Frames to wait for the result of a pick. On WebGPU it arrives late.
const PICK_FRAMES: u8 = 30;
/// Frames between two frame time logs.
const LOG_FRAMES: u32 = 60;

type Shared = Rc<RefCell<State>>;
type FrameCallback = Rc<RefCell<Option<Closure<dyn FnMut(f64)>>>>;

struct State {
    game: CaveGame,
    renderer: SceneRenderer,
    settings: OpticastSettings,
    last_frame_ms: f64,
    touches: Vec<Finger>,
    /// Frames left to wait for a pick.
    pick: Option<u8>,
}

/// A finger on the canvas.
#[derive(Clone, Copy)]
struct Finger {
    id: i32,
    /// Fingers that land on the left half steer, the others look around.
    steers: bool,
    start: DVec2,
    last: DVec2,
    start_ms: f64,
}

impl State {
    fn fire(&mut self) {
        self.game.fire(&mut self.renderer);
    }

    fn next_preset(&mut self) {
        self.game.next_preset(&mut self.renderer);
    }

    fn next_seed(&mut self) {
        self.game.next_seed(&mut self.renderer);
    }

    /// Only works inside a click or touch handler.
    #[cfg_attr(not(feature = "audio"), allow(clippy::unused_self))]
    fn enable_audio(&mut self) {
        #[cfg(feature = "audio")]
        if let Err(e) = self.game.enable_audio() {
            warn(&format!("audio disabled ({e})"));
        }
    }

    fn frame(&mut self, now_ms: f64) {
        let dt = (now_ms - self.last_frame_ms) / 1000.0;
        self.last_frame_ms = now_ms;
        self.game.update(&mut self.renderer, dt);
        self.game.render(&mut self.renderer, &self.settings);
        self.poll_pick();
    }

    /// Log what is in the middle of the picture, once the result is there.
    fn poll_pick(&mut self) {
        let Some(frames_left) = self.pick else {
            return;
        };
        let (x, y) = (self.settings.xres / 2, self.settings.yres / 2);
        let camera = self.game.player.camera();
        if let Some(hit) = self.renderer.pick(self.game.scene(), &camera, x, y) {
            let [wx, wy, wz] = hit.world;
            log(&format!(
                "pick → world ({wx:.1}, {wy:.1}, {wz:.1}), voxel {}",
                hit.voxel
            ));
            self.pick = None;
        } else if frames_left == 0 {
            log("pick → nothing (sky?)");
            self.pick = None;
        } else {
            self.pick = Some(frames_left - 1);
        }
    }

    /// A key that does something once when pressed. Returns whether it is
    /// one of the game's.
    fn press(&mut self, code: &str) -> bool {
        match code {
            "KeyF" => self.next_preset(),
            "KeyR" => self.next_seed(),
            "KeyP" => self.pick = Some(PICK_FRAMES),
            "KeyV" => {
                let mode = self.game.player.toggle_walk();
                log(&format!("movement = {mode:?} (walk to swim)"));
            }
            _ => return false,
        }
        true
    }

    fn touch_start(&mut self, id: i32, at: DVec2, on_left: bool, now_ms: f64) {
        self.touches.push(Finger {
            id,
            steers: on_left,
            start: at,
            last: at,
            start_ms: now_ms,
        });
    }

    fn touch_move(&mut self, id: i32, at: DVec2) {
        let Some(finger) = self.touches.iter_mut().find(|f| f.id == id) else {
            return;
        };
        let moved = at - std::mem::replace(&mut finger.last, at);
        if finger.steers {
            let tilt = (at - finger.start) / STICK_RADIUS;
            let tilt = tilt.clamp(DVec2::NEG_ONE, DVec2::ONE);
            // Up on the screen is forward.
            self.game.player.set_stick(DVec2::new(tilt.x, -tilt.y));
        } else {
            self.game.player.look(moved.x, moved.y);
        }
    }

    fn touch_end(&mut self, id: i32, now_ms: f64) {
        let Some(i) = self.touches.iter().position(|f| f.id == id) else {
            return;
        };
        let finger = self.touches.remove(i);
        if finger.steers {
            self.game.player.set_stick(DVec2::ZERO);
        } else if now_ms - finger.start_ms <= TAP_MS
            && finger.last.distance(finger.start) <= TAP_DISTANCE
        {
            self.fire();
        }
    }
}

/// Runs when the page has loaded the module.
#[wasm_bindgen(start)]
pub fn auto_start() {
    console_error_panic_hook::set_once();
    let threads = window().navigator().hardware_concurrency() as usize;
    let threads = threads.clamp(1, 16);
    log(&format!("starting {threads} worker thread(s)"));
    wasm_bindgen_futures::spawn_local(async move {
        let pool = wasm_bindgen_futures::JsFuture::from(init_thread_pool(threads));
        let result = match pool.await {
            Ok(_) => start().await,
            Err(e) => Err(e),
        };
        if let Err(e) = result {
            web_sys::console::error_2(&"roxlap-cave-web: start failed".into(), &e);
        }
    });
}

async fn start() -> Result<(), JsValue> {
    let document = window().document().ok_or("no document")?;
    let canvas: HtmlCanvasElement = document
        .get_element_by_id("roxlap-canvas")
        .ok_or("no #roxlap-canvas element")?
        .dyn_into()
        .map_err(|_| "#roxlap-canvas is not a <canvas>")?;
    canvas.set_width(GPU_SIZE.0);
    canvas.set_height(GPU_SIZE.1);

    let started_ms = now();
    let mut game = CaveGame::new(Preset::Blue, Carver::inline(true));
    let generated_ms = now() - started_ms;

    let options = RenderOptions {
        backend: BackendPreference::PreferGpu,
        ..RenderOptions::default()
    };
    let mut renderer =
        SceneRenderer::new_from_canvas_async(canvas.clone(), GPU_SIZE, &options).await;
    let (backend, (width, height)) = match renderer.backend() {
        Backend::Gpu => ("WebGPU", GPU_SIZE),
        Backend::Cpu => ("CPU", CPU_SIZE),
    };
    if (width, height) != GPU_SIZE {
        canvas.set_width(width);
        canvas.set_height(height);
        renderer.resize(width, height);
    }
    let mut settings = OpticastSettings::for_oracle_framebuffer(width, height);
    if renderer.backend() == Backend::Cpu {
        // Nothing past the fog is visible, and stopping there is faster.
        settings.max_scan_dist = game.fog_distance();
    }
    let settings = settings.with_fov_y(FOV_Y_DEGREES.to_radians());
    game.attach(&mut renderer);
    log(&format!(
        "cave ready in {generated_ms:.0} ms, renderer = {backend} {}",
        renderer.adapter_info().unwrap_or_default()
    ));

    let state = Rc::new(RefCell::new(State {
        game,
        renderer,
        settings,
        last_frame_ms: now(),
        touches: Vec::new(),
        pick: None,
    }));
    listen_to_keyboard(&document, &state)?;
    listen_to_mouse(&document, &canvas, &state)?;
    listen_to_touch(&canvas, &state)?;
    listen_to_buttons(&document, &state)?;
    run_frames(state);
    Ok(())
}

/// Call `handler` for every `event` on `target`, as long as the page lives.
fn listen<E: wasm_bindgen::convert::FromWasmAbi + 'static>(
    target: &EventTarget,
    event: &str,
    handler: impl FnMut(E) + 'static,
) -> Result<(), JsValue> {
    let handler = Closure::<dyn FnMut(E)>::new(handler);
    target.add_event_listener_with_callback(event, handler.as_ref().unchecked_ref())?;
    handler.forget();
    Ok(())
}

fn listen_to_keyboard(document: &Document, state: &Shared) -> Result<(), JsValue> {
    let shared = state.clone();
    listen(document, "keydown", move |event: KeyboardEvent| {
        let mut state = shared.borrow_mut();
        let code = event.code();
        let known = if let Some((key, button)) = movement_key(&code) {
            state.game.player.set_button(key, button, true);
            true
        } else {
            // A held key repeats, but should act only once.
            !event.repeat() && state.press(&code)
        };
        if known {
            event.prevent_default();
        }
    })?;
    let shared = state.clone();
    listen(document, "keyup", move |event: KeyboardEvent| {
        if let Some((key, button)) = movement_key(&event.code()) {
            let player = &mut shared.borrow_mut().game.player;
            player.set_button(key, button, false);
            event.prevent_default();
        }
    })?;
    // The page doesn't hear about keys released in another window.
    let shared = state.clone();
    listen(&window(), "blur", move |_: web_sys::Event| {
        let mut state = shared.borrow_mut();
        state.game.player.release_all();
        state.touches.clear();
    })
}

/// The control, and which of its two buttons this is.
fn movement_key(code: &str) -> Option<(Key, u8)> {
    Some(match code {
        "KeyW" => (Key::Forward, 0),
        "ArrowUp" => (Key::Forward, 1),
        "KeyS" => (Key::Back, 0),
        "ArrowDown" => (Key::Back, 1),
        "KeyA" => (Key::Left, 0),
        "ArrowLeft" => (Key::Left, 1),
        "KeyD" => (Key::Right, 0),
        "ArrowRight" => (Key::Right, 1),
        "Space" => (Key::Up, 0),
        "ShiftLeft" => (Key::Down, 0),
        "ShiftRight" => (Key::Down, 1),
        "ControlLeft" => (Key::Fast, 0),
        "ControlRight" => (Key::Fast, 1),
        _ => return None,
    })
}

/// The first click captures the mouse, later ones fire.
fn listen_to_mouse(
    document: &Document,
    canvas: &HtmlCanvasElement,
    state: &Shared,
) -> Result<(), JsValue> {
    let captured = {
        let (document, canvas) = (document.clone(), canvas.clone());
        move || document.pointer_lock_element().as_ref() == Some(&*canvas)
    };
    let (shared, target, is_captured) = (state.clone(), canvas.clone(), captured.clone());
    listen(canvas, "click", move |_: MouseEvent| {
        let mut state = shared.borrow_mut();
        if is_captured() {
            state.fire();
        } else {
            target.request_pointer_lock();
            state.enable_audio();
        }
    })?;
    let shared = state.clone();
    listen(document, "mousemove", move |event: MouseEvent| {
        if captured() {
            let (dx, dy) = (event.movement_x(), event.movement_y());
            let mut state = shared.borrow_mut();
            state.game.player.look(f64::from(dx), f64::from(dy));
        }
    })
}

fn listen_to_touch(canvas: &HtmlCanvasElement, state: &Shared) -> Result<(), JsValue> {
    let (shared, target) = (state.clone(), canvas.clone());
    listen(canvas, "touchstart", move |event: TouchEvent| {
        event.prevent_default();
        let mut state = shared.borrow_mut();
        state.enable_audio();
        let middle = f64::from(target.width()) / 2.0;
        for (id, at) in changed_touches(&event, &target) {
            state.touch_start(id, at, at.x < middle, now());
        }
    })?;
    let (shared, target) = (state.clone(), canvas.clone());
    listen(canvas, "touchmove", move |event: TouchEvent| {
        event.prevent_default();
        for (id, at) in changed_touches(&event, &target) {
            shared.borrow_mut().touch_move(id, at);
        }
    })?;
    for name in ["touchend", "touchcancel"] {
        let (shared, target) = (state.clone(), canvas.clone());
        listen(canvas, name, move |event: TouchEvent| {
            event.prevent_default();
            for (id, _) in changed_touches(&event, &target) {
                shared.borrow_mut().touch_end(id, now());
            }
        })?;
    }
    Ok(())
}

/// The id and canvas position of every finger that changed.
fn changed_touches(event: &TouchEvent, canvas: &HtmlCanvasElement) -> Vec<(i32, DVec2)> {
    let rect = canvas.get_bounding_client_rect();
    let corner = DVec2::new(rect.left(), rect.top());
    let size = DVec2::new(rect.width(), rect.height());
    let pixels = DVec2::new(canvas.width().into(), canvas.height().into());
    let touches = event.changed_touches();
    (0..touches.length())
        .filter_map(|i| touches.get(i))
        .map(|touch| {
            let at = DVec2::new(touch.client_x().into(), touch.client_y().into());
            (touch.identifier(), (at - corner) * pixels / size)
        })
        .collect()
}

/// The buttons under the canvas, for phones.
fn listen_to_buttons(document: &Document, state: &Shared) -> Result<(), JsValue> {
    let bind = |id, action: fn(&mut State)| {
        let Some(button) = document.get_element_by_id(id) else {
            return Ok(());
        };
        let shared = state.clone();
        listen(&button, "click", move |_: MouseEvent| {
            action(&mut shared.borrow_mut());
        })
    };
    bind("fire-btn", State::fire)?;
    bind("preset-btn", State::next_preset)?;
    bind("seed-btn", State::next_seed)
}

/// Draw a frame whenever the browser wants one.
fn run_frames(state: Shared) {
    // The callback asks for its own next call, so it has to reach itself.
    let callback: FrameCallback = Rc::default();
    let next = callback.clone();
    let mut frames = 0;
    let mut total_ms = 0.0;
    *callback.borrow_mut() = Some(Closure::new(move |now_ms: f64| {
        let start_ms = now();
        state.borrow_mut().frame(now_ms);
        total_ms += now() - start_ms;
        frames += 1;
        if frames == LOG_FRAMES {
            let mean = total_ms / f64::from(frames);
            log(&format!("mean {mean:.1} ms over {frames} frames"));
            (frames, total_ms) = (0, 0.0);
        }
        request_frame(&next);
    }));
    request_frame(&callback);
}

fn request_frame(callback: &FrameCallback) {
    if let Some(callback) = &*callback.borrow() {
        let _ = window().request_animation_frame(callback.as_ref().unchecked_ref());
    }
}

fn window() -> web_sys::Window {
    web_sys::window().expect("runs in a page")
}

/// Milliseconds since the page was opened.
fn now() -> f64 {
    window().performance().map_or(0.0, |p| p.now())
}

fn log(message: &str) {
    web_sys::console::log_1(&format!("roxlap-cave-web: {message}").into());
}

#[cfg(feature = "audio")]
fn warn(message: &str) {
    web_sys::console::warn_1(&format!("roxlap-cave-web: {message}").into());
}
