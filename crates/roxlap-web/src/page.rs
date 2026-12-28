//! The browser side: canvas, events and the frame loop.

use std::cell::RefCell;
use std::rc::Rc;

use glam::{DVec2, DVec3};
use roxlap_core::OpticastSettings;
use roxlap_render::{Backend, BackendPreference, FrameParams, RenderOptions, SceneRenderer};
use roxlap_scene::{Rgb, Scene};
use wasm_bindgen::prelude::*;
use web_sys::{Document, EventTarget, HtmlCanvasElement, KeyboardEvent, MouseEvent, TouchEvent};

use crate::bench::Bench;
use crate::fly::{FlyCamera, Key};
use crate::world;

const WIDTH: u32 = 640;
const HEIGHT: u32 = 512;
const FOV_Y_DEGREES: f32 = 60.0;
/// How far one can see, in voxels.
const VIEW_DISTANCE: i32 = 768;
const SKY: Rgb = Rgb(0x0087_ceeb);

/// Frames between two frame time logs.
const LOG_FRAMES: u32 = 60;

type Shared = Rc<RefCell<State>>;
type FrameCallback = Rc<RefCell<Option<Closure<dyn FnMut(f64)>>>>;

struct State {
    scene: Scene,
    renderer: SceneRenderer,
    settings: OpticastSettings,
    camera: FlyCamera,
    last_frame_ms: f64,
    /// The running benchmark, started with B.
    bench: Option<Bench>,
}

impl State {
    fn frame(&mut self, now_ms: f64) {
        self.camera.update((now_ms - self.last_frame_ms) / 1000.0);
        self.last_frame_ms = now_ms;
        let mut frame = FrameParams::new(&self.settings);
        frame.sky_color = SKY;
        frame.draw_sprites = false;
        self.renderer
            .render(&mut self.scene, &self.camera.camera(), &frame);
        self.renderer.present();
    }

    fn start_bench(&mut self) {
        if self.bench.is_none() {
            log("bench started");
            self.bench = Some(Bench::default());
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
        let pool = wasm_bindgen_futures::JsFuture::from(crate::init_thread_pool(threads));
        let result = match pool.await {
            Ok(_) => start().await,
            Err(e) => Err(e),
        };
        if let Err(e) = result {
            web_sys::console::error_2(&"roxlap-web: start failed".into(), &e);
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
    canvas.set_width(WIDTH);
    canvas.set_height(HEIGHT);

    let started_ms = now();
    let scene = world::build();
    let built_ms = now() - started_ms;

    let options = RenderOptions {
        backend: BackendPreference::PreferGpu,
        ..RenderOptions::default()
    };
    let renderer =
        SceneRenderer::new_from_canvas_async(canvas.clone(), (WIDTH, HEIGHT), &options).await;
    let backend = match renderer.backend() {
        Backend::Gpu => "WebGPU",
        Backend::Cpu => "CPU",
    };
    log(&format!(
        "world ready in {built_ms:.0} ms, renderer = {backend} {}",
        renderer.adapter_info().unwrap_or_default()
    ));

    let mut settings = OpticastSettings::for_oracle_framebuffer(WIDTH, HEIGHT);
    settings.max_scan_dist = VIEW_DISTANCE;
    settings.mip_levels = 4;
    settings.mip_scan_dist = 64;
    let state = Rc::new(RefCell::new(State {
        scene,
        renderer,
        settings: settings.with_fov_y(FOV_Y_DEGREES.to_radians()),
        // Outside the world, looking in.
        camera: FlyCamera::new(
            DVec3::new(256.0, -30.0, 90.0),
            std::f64::consts::FRAC_PI_2,
            0.2,
        ),
        last_frame_ms: now(),
        bench: None,
    }));
    listen_to_keyboard(&document, &state)?;
    listen_to_mouse(&document, &canvas, &state)?;
    listen_to_touch(&canvas, &state)?;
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
        if let Some(key) = Key::from_code(&code) {
            state.camera.set_key(key, true);
        } else if code == "KeyB" {
            // A held key repeats, but should start only one.
            if !event.repeat() {
                state.start_bench();
            }
        } else {
            return;
        }
        event.prevent_default();
    })?;
    let shared = state.clone();
    listen(document, "keyup", move |event: KeyboardEvent| {
        if let Some(key) = Key::from_code(&event.code()) {
            shared.borrow_mut().camera.set_key(key, false);
            event.prevent_default();
        }
    })?;
    // The page doesn't hear about keys released in another window.
    let shared = state.clone();
    listen(&window(), "blur", move |_: web_sys::Event| {
        shared.borrow_mut().camera.release_all();
    })
}

/// A click captures the mouse, which then turns the camera.
fn listen_to_mouse(
    document: &Document,
    canvas: &HtmlCanvasElement,
    state: &Shared,
) -> Result<(), JsValue> {
    let target = canvas.clone();
    listen(canvas, "click", move |_: MouseEvent| {
        target.request_pointer_lock();
    })?;
    let (page, canvas, shared) = (document.clone(), canvas.clone(), state.clone());
    listen(document, "mousemove", move |event: MouseEvent| {
        if page.pointer_lock_element().as_ref() == Some(&*canvas) {
            let moved = DVec2::new(event.movement_x().into(), event.movement_y().into());
            shared.borrow_mut().camera.look(moved);
        }
    })
}

/// Fingers that start on the left half steer, the others look around.
fn listen_to_touch(canvas: &HtmlCanvasElement, state: &Shared) -> Result<(), JsValue> {
    let (shared, target) = (state.clone(), canvas.clone());
    listen(canvas, "touchstart", move |event: TouchEvent| {
        event.prevent_default();
        let middle = f64::from(target.width()) / 2.0;
        for (id, at) in changed_touches(&event, &target) {
            shared
                .borrow_mut()
                .camera
                .touch_start(id, at, at.x < middle);
        }
    })?;
    let (shared, target) = (state.clone(), canvas.clone());
    listen(canvas, "touchmove", move |event: TouchEvent| {
        event.prevent_default();
        for (id, at) in changed_touches(&event, &target) {
            shared.borrow_mut().camera.touch_move(id, at);
        }
    })?;
    for name in ["touchend", "touchcancel"] {
        let (shared, target) = (state.clone(), canvas.clone());
        listen(canvas, name, move |event: TouchEvent| {
            event.prevent_default();
            for (id, _) in changed_touches(&event, &target) {
                shared.borrow_mut().camera.touch_end(id);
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

/// Draw a frame whenever the browser wants one.
fn run_frames(state: Shared) {
    // The callback asks for its own next call, so it has to reach itself.
    let callback: FrameCallback = Rc::default();
    let next = callback.clone();
    let mut frames = 0;
    let mut total_ms = 0.0;
    *callback.borrow_mut() = Some(Closure::new(move |now_ms: f64| {
        let start_ms = now();
        let mut shared = state.borrow_mut();
        shared.frame(now_ms);
        let frame_ms = now() - start_ms;
        if let Some(summary) = shared.bench.as_mut().and_then(|bench| bench.add(frame_ms)) {
            log(&summary);
            shared.bench = None;
        }
        total_ms += frame_ms;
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
    web_sys::console::log_1(&format!("roxlap-web: {message}").into());
}
