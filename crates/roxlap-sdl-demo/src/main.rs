//! SDL3 host demo for the roxlap scene-graph engine.
//!
//! Its whole reason to exist: prove that [`roxlap_render::SceneRenderer`]
//! is decoupled from any one windowing library. The renderer binds to
//! whatever [`HasWindowHandle`] / [`HasDisplayHandle`] provider the host
//! passes — winit (`roxlap-scene-demo`), SDL3 (this crate), GLFW, a
//! custom surface, … The engine sees only the two `raw-window-handle`
//! traits plus an explicit pixel size.
//!
//! What this binary does:
//!   * stands up an SDL3 window (no SDL renderer — softbuffer/wgpu own
//!     presentation),
//!   * wraps its raw handles in a tiny `Send + Sync` adapter (SDL
//!     windows are `!Send`/`!Sync`; wgpu's `Surface<'static>` needs
//!     `Send + Sync`),
//!   * builds a trivial two-shape scene,
//!   * runs a WASD + mouse-look fly-camera loop, handing each frame to
//!     `SceneRenderer::render`.
//!
//! `ROXLAP_GPU=1` asks for the wgpu backend; it falls back to the CPU
//! softbuffer path automatically if GPU init fails.

use roxlap_render::Rgb;
use roxlap_render::VoxColor;
use std::sync::Arc;
use std::time::Instant;

use glam::{DVec3, Vec2};
use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
    RawWindowHandle, WindowHandle,
};
use roxlap_core::Camera;
use roxlap_core::opticast::OpticastSettings;
use roxlap_render::{BackendPreference, FrameParams, RenderOptions, SceneRenderer};
use roxlap_scene::{GridTransform, Scene};

use sdl3::event::{Event, WindowEvent};
use sdl3::keyboard::{KeyboardState, Scancode};

const WIDTH: u32 = 960;
const HEIGHT: u32 = 600;

/// Voxel colours are voxlap-format `0x80_RR_GG_BB` — high byte is the
/// flat shading intensity, low 24 bits are RGB (matches the
/// `roxlap-scene-demo` terrain palette).
const GRASS: VoxColor = VoxColor(0x80_4d_8a_3a);
const STONE: VoxColor = VoxColor(0x80_7a_7a_82);
const DOME: VoxColor = VoxColor(0x80_40_60_c0);

/// Sky colour (`0x00_RR_GG_BB`, the framebuffer's native packing).
/// Both backends honour this: the CPU paints it flat, and the GPU
/// backend mirrors it onto its sky texture (since 0.7 — no manual
/// `set_sky_panorama` needed).
const SKY: Rgb = Rgb(0x00_8f_bc_d4);

/// Mouse-look sensitivity (radians per pixel of relative motion).
const LOOK_SENS: f64 = 0.0025;
/// Fly speed in voxels per second.
const MOVE_SPEED: f64 = 90.0;

/// `Send + Sync` raw-handle adapter around an SDL3 window.
///
/// SDL's `Window` implements `HasWindowHandle`/`HasDisplayHandle`, but
/// it is `!Send`/`!Sync` (an SDL window is bound to the thread that
/// created it). wgpu's `Surface<'static>` — which `roxlap-render`'s GPU
/// backend stores — requires `Send + Sync`, so we cannot hand it the
/// SDL window directly.
///
/// Instead we snapshot the two raw handles (Wayland or Win32 pointers,
/// X11 IDs, …; all `Copy` and `'static`) once at startup and re-lend them through the
/// `Has*Handle` traits. The adapter owns no SDL state, so making it
/// `Send + Sync` is sound **as long as the backing SDL window outlives
/// it** — which `main` guarantees by keeping the `Window` alive for the
/// whole program and dropping the renderer first.
struct SdlWindowHandle {
    window: RawWindowHandle,
    display: RawDisplayHandle,
}

// SAFETY: the adapter holds only `Copy` raw handles, no SDL-owned
// resources. It is only ever touched from the main thread; the raw
// handles stay valid because `main` keeps the SDL `Window` alive past
// the renderer (and thus past every clone of this adapter).
unsafe impl Send for SdlWindowHandle {}
unsafe impl Sync for SdlWindowHandle {}

impl HasWindowHandle for SdlWindowHandle {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        // SAFETY: `self.window` was produced by SDL's own
        // `HasWindowHandle` impl and remains valid for as long as the
        // backing window lives (see the type's invariant above).
        Ok(unsafe { WindowHandle::borrow_raw(self.window) })
    }
}

impl HasDisplayHandle for SdlWindowHandle {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        // SAFETY: as `window_handle`, for the display connection.
        Ok(unsafe { DisplayHandle::borrow_raw(self.display) })
    }
}

/// Build a `Camera` (voxlap basis) from a yaw/pitch fly-camera pose:
/// +z is down, yaw rotates in the xy plane, positive pitch looks
/// downward. Delegates to the canonical [`Camera::from_yaw_pitch`]
/// (never hand-roll the basis — a left-handed one silently culls
/// every sprite).
fn camera_for_yaw_pitch(pos: [f64; 3], yaw: f64, pitch: f64) -> Camera {
    Camera::from_yaw_pitch(pos, yaw, pitch)
}

/// Fly-camera pose advanced from input each frame.
struct FlyCam {
    pos: DVec3,
    yaw: f64,
    pitch: f64,
}

impl FlyCam {
    fn camera(&self) -> Camera {
        camera_for_yaw_pitch(self.pos.to_array(), self.yaw, self.pitch)
    }

    /// Apply mouse-look deltas (relative-mouse motion, in pixels).
    fn look(&mut self, motion: Vec2) {
        let turn = motion.as_dvec2() * LOOK_SENS;
        self.yaw += turn.x;
        // +z is down, so mouse-up (negative dy) pitches the view up.
        self.pitch = (self.pitch + turn.y).clamp(-1.45, 1.45);
    }

    /// Integrate WASD + Space/Shift movement from the live keyboard
    /// state. Horizontal motion follows the camera's yaw; Space/Shift
    /// fly straight up/down (-z is up).
    fn fly(&mut self, ks: &KeyboardState, dt: f64) {
        let cam = self.camera();
        // Flatten to the horizontal plane so looking down doesn't slow or
        // sink the camera.
        let level = |v| DVec3::from_array(v).with_z(0.0).normalize_or_zero();
        let fwd = level(cam.forward);
        let right = level(cam.right);
        let mut step = DVec3::ZERO;
        if ks.is_scancode_pressed(Scancode::W) {
            step += fwd;
        }
        if ks.is_scancode_pressed(Scancode::S) {
            step -= fwd;
        }
        if ks.is_scancode_pressed(Scancode::D) {
            step += right;
        }
        if ks.is_scancode_pressed(Scancode::A) {
            step -= right;
        }
        if ks.is_scancode_pressed(Scancode::Space) {
            step -= DVec3::Z;
        }
        if ks.is_scancode_pressed(Scancode::LShift) {
            step += DVec3::Z;
        }
        self.pos += step.normalize_or_zero() * MOVE_SPEED * dt;
    }
}

/// Build the per-frame [`FrameParams`] and hand the scene to the
/// renderer. `settings` is borrowed by `FrameParams`, so it lives in
/// the caller's stack frame and is threaded in here.
fn render_frame(
    renderer: &mut SceneRenderer,
    scene: &mut Scene,
    camera: &Camera,
    settings: &OpticastSettings,
) {
    // QE.2 — `FrameParams::new` + overrides; both backends project
    // from `settings` (one FOV, one scan budget).
    let mut frame = FrameParams::new(settings);
    frame.sky_color = SKY;
    frame.fog_color = SKY;
    frame.fog_max_scan_dist = settings.max_scan_dist;
    frame.draw_sprites = false;
    renderer.render(scene, camera, &frame);
    // render() composites but doesn't present — finish the frame.
    renderer.present();
}

/// A minimal scene: a flat grass plain spanning ~3×3 chunks, a stone
/// monument, and a blue dome — enough to see the opticast renderer
/// working without pulling in the full scene-demo's terrain/streaming.
fn build_scene() -> Scene {
    use glam::IVec3;

    let mut scene = Scene::new();
    let ground = scene.add_grid(GridTransform::at(DVec3::ZERO));
    let g = scene.grid_mut(ground).expect("ground grid present");

    // Ground slab. Grid-local voxel coords; +z is down, so the surface
    // (z = 210) sits below the camera and the slab fills down toward the
    // bedrock placeholder at z = 255.
    g.set_rect(
        IVec3::new(-192, -192, 210),
        IVec3::new(191, 191, 254),
        Some(GRASS),
    );
    // Stone monument poking up out of the plain.
    g.set_rect(
        IVec3::new(40, 40, 150),
        IVec3::new(75, 95, 210),
        Some(STONE),
    );
    // Blue dome bump.
    g.set_sphere(IVec3::new(-30, 70, 205), 34, Some(DOME));

    scene
}

fn main() -> Result<(), String> {
    // QE.2b - surface the facade's log-facade warnings (GPU-init
    // fallback) on stderr; RUST_LOG overrides.
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    let sdl = sdl3::init().map_err(|e| e.to_string())?;
    let video = sdl.video().map_err(|e| e.to_string())?;

    // A plain window — no SDL renderer. softbuffer (CPU) or wgpu (GPU)
    // owns the surface via the raw handle.
    let window = video
        .window("roxlap-sdl-demo", WIDTH, HEIGHT)
        .position_centered()
        .resizable()
        // The renderer works in physical pixels. Without this, a scaled
        // display would stretch a smaller surface and blur the image.
        .high_pixel_density()
        .build()
        .map_err(|e| e.to_string())?;

    // Snapshot the raw handles once and wrap them Send + Sync. `window`
    // stays alive in this scope (declared before `renderer`, so it
    // drops *after* it) — keeping the handles valid for the surface.
    let handle = Arc::new(SdlWindowHandle {
        window: window.window_handle().map_err(|e| e.to_string())?.as_raw(),
        display: window.display_handle().map_err(|e| e.to_string())?.as_raw(),
    });

    // QE.7b - BackendPreference replaces want_gpu.
    let backend = if std::env::var_os("ROXLAP_GPU").is_some_and(|v| v != "0" && !v.is_empty()) {
        BackendPreference::PreferGpu
    } else {
        BackendPreference::Cpu
    };
    let opts = RenderOptions {
        backend,
        clear_sky: SKY,
        ..RenderOptions::default()
    };
    let (init_w, init_h) = window.size_in_pixels();
    let mut renderer = SceneRenderer::new(handle, (init_w, init_h), &opts);
    eprintln!(
        "roxlap-sdl-demo: backend = {:?}{}",
        renderer.backend(),
        renderer
            .adapter_info()
            .map(|i| format!(" ({i})"))
            .unwrap_or_default(),
    );

    let mut scene = build_scene();

    // Fly-camera pose: above the plain (smaller z = higher), looking +y
    // and pitched down so the ground fills the view.
    let mut cam = FlyCam {
        pos: DVec3::new(0.0, -160.0, 120.0),
        yaw: std::f64::consts::FRAC_PI_2, // +y
        pitch: 0.28,                      // look down
    };

    // Relative mouse mode = FPS-style look (cursor hidden + locked).
    sdl.mouse().set_relative_mouse_mode(&window, true);

    let mut event_pump = sdl.event_pump().map_err(|e| e.to_string())?;
    let mut last = Instant::now();

    'run: loop {
        for event in event_pump.poll_iter() {
            match event {
                Event::Quit { .. }
                | Event::KeyDown {
                    scancode: Some(Scancode::Escape),
                    ..
                } => break 'run,
                Event::Window {
                    win_event: WindowEvent::PixelSizeChanged(w, h),
                    ..
                } => {
                    #[allow(clippy::cast_sign_loss)]
                    renderer.resize(w.max(1) as u32, h.max(1) as u32);
                }
                Event::MouseMotion { xrel, yrel, .. } => cam.look(Vec2::new(xrel, yrel)),
                _ => {}
            }
        }

        let now = Instant::now();
        let dt = (now - last).as_secs_f64();
        last = now;
        cam.fly(&event_pump.keyboard_state(), dt);

        let (w, h) = window.size_in_pixels();
        if w == 0 || h == 0 {
            continue;
        }
        let settings = OpticastSettings::for_oracle_framebuffer(w, h);
        render_frame(&mut renderer, &mut scene, &cam.camera(), &settings);
    }

    // Clean teardown: drain in-flight GPU work + release any acquired frame
    // before the device/surface drop, so quitting never yanks the swapchain
    // mid-submission (the leftover-triangles/flicker symptom of an unclean
    // exit). `renderer` then drops here, before `window` — the surface
    // releases the raw handles while the SDL window is still alive.
    renderer.wait_idle();
    Ok(())
}
