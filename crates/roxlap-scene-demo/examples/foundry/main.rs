//! The Sun Foundry. Walk the suspended deck and push or pull the machinery.
//! cargo run --release -p roxlap-scene-demo --example foundry
mod architecture;
mod edit;
mod live;
mod play;
mod props;
mod quality;
mod quarry;
mod recorder;
mod slots;
mod sound;
mod view;

use live::{Action, Live};
use play::{Controls, Playground};
use roxlap_render::{BackendPreference, RenderOptions, SceneRenderer};
use std::{
    collections::HashSet,
    sync::Arc,
    time::{Duration, Instant},
};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{DeviceEvent, DeviceId, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Window, WindowId},
};

struct Meter {
    since: Instant,
    frames: u32,
    last_reused: bool,
    reused: u32,
}
impl Meter {
    // Limit only idle presentations to 120 Hz. The event loop is still
    // available for mouse look and other input during this interval.
    fn idle_deadline(&self, last: Instant, now: Instant) -> Option<Instant> {
        let deadline = last + Duration::from_secs_f64(1. / 120.);
        (self.last_reused && now < deadline).then_some(deadline)
    }

    fn update(
        &mut self,
        window: &Window,
        renderer: &SceneRenderer,
        shadows: bool,
        automatic: bool,
        summary: &str,
        recording: Option<&str>,
    ) {
        self.frames += 1;
        self.reused += u32::from(self.last_reused);
        let elapsed = self.since.elapsed().as_secs_f64();
        if elapsed >= 1. {
            let (w, h) = renderer.logical_dims();
            let fps = f64::from(self.frames) / elapsed;
            let sun = if shadows { "on" } else { "off" };
            let mode = if automatic { "Auto" } else { "Fixed" };
            let cached = if self.reused == 0 {
                String::new()
            } else {
                format!(" ({} reused)", self.reused)
            };
            let rec = recording.map_or_else(String::new, |s| format!("  ·  {s}"));
            window.set_title(&format!("The Sun Foundry{rec}   |   {:?}   {fps:.0} FPS{cached}   |   {w} × {h} {mode}  [− / + / 0]    Shadows {sun}  [L]{}",renderer.backend(), summary));
            self.frames = 0;
            self.reused = 0;
            self.since = Instant::now();
        }
    }
}

impl Controls {
    fn action(&mut self, key: KeyCode) -> bool {
        match key {
            KeyCode::KeyE => self.push = 1.,
            KeyCode::KeyQ => self.push = -1.,
            KeyCode::Space => self.jump = true,
            KeyCode::KeyF => self.release = true,
            KeyCode::KeyB => self.demolish = true,
            _ => return false,
        }
        true
    }
}

fn court_cut(key: KeyCode) -> Option<props::cascade::Cut> {
    use props::cascade::Cut;
    match key {
        KeyCode::KeyC => Some(Cut::Column),
        KeyCode::KeyG => Some(Cut::Gate),
        KeyCode::KeyX => Some(Cut::Collapse),
        _ => None,
    }
}

// A hidden window can be smaller than the requested client area on
// tiling desktops. Pin the ray grid separately for comparable GPU runs.
fn bench_size<'a>(args: impl IntoIterator<Item = &'a str>) -> Option<(u32, u32)> {
    let value = args
        .into_iter()
        .find_map(|s| s.strip_prefix("--bench-size="))?;
    let (w, h) = value.split_once('x')?;
    let size = (w.parse().ok()?, h.parse().ok()?);
    matches!(size, (1..=8192, 1..=8192)).then_some(size)
}

fn bench_seconds<'a>(args: impl IntoIterator<Item = &'a str>, default: usize) -> usize {
    args.into_iter()
        .find_map(|s| s.strip_prefix("--bench-seconds="))
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

fn benchmark_input<'a>(
    experiment: play::Experiment,
    flags: impl IntoIterator<Item = &'a str>,
) -> (KeyCode, usize) {
    use play::Experiment;
    let key = match experiment {
        Experiment::Gate => return (KeyCode::KeyG, experiment.seconds()),
        Experiment::Collapse => return (KeyCode::KeyX, experiment.seconds()),
        Experiment::Colonnade => KeyCode::KeyC,
        Experiment::Default => KeyCode::KeyB,
    };
    for flag in flags {
        match flag {
            "--bench-blast" => return (KeyCode::KeyB, 20),
            "--bench-x" => return (KeyCode::KeyX, 20),
            _ => {}
        }
    }
    (key, experiment.seconds())
}

fn destination(key: KeyCode, current: play::Location) -> play::Location {
    use play::Location;
    match (key, current) {
        (KeyCode::F2, Location::Aqueduct)
        | (KeyCode::F3, Location::Temple)
        | (KeyCode::F4, Location::City) => Location::Foundry,
        (KeyCode::F2, _) => Location::Aqueduct,
        (KeyCode::F3, _) => Location::Temple,
        (KeyCode::F4, _) => Location::City,
        _ => current,
    }
}

struct Viewer<S = Playground> {
    play: S,
    screen: Screen,
}

struct Screen {
    slots: slots::Slots,
    notice: slots::Notice,
    models: props::Models,
    renderer: SceneRenderer,
    sky: view::Atmosphere,
    window: Arc<Window>,
    gui: egui::Context,
    controls: Controls,
    keys: HashSet<KeyCode>,
    mouse: bool,
    painting: Option<(MouseButton, Instant)>,
    #[cfg(feature = "foundry-audio")]
    playback: Option<sound::Playback>,
    hud: bool,
    last: Instant,
    quality: roxlap_render::DynamicResolution,
    bench_size: Option<(u32, u32)>,
    shadows: bool,
    meter: Meter,
    recorder: recorder::Recorder,
}

impl Viewer {
    fn new(events: &ActiveEventLoop) -> Self {
        let interactive = !std::env::args().any(|a| {
            matches!(
                a.as_str(),
                "--bench" | "--bench-fragments" | "--tour" | "--capture"
            )
        });
        let audible = sound::wants_playback(interactive, std::env::args());
        #[cfg(not(feature = "foundry-audio"))]
        if audible {
            eprintln!(
                "Foundry built without audio. Rebuild with --features foundry-audio to hear the scene."
            );
        }
        let window = Arc::new(
            events
                .create_window(
                    Window::default_attributes()
                        .with_visible(interactive)
                        .with_title("The Sun Foundry   |   Roxlap Physics")
                        .with_inner_size(PhysicalSize::new(1088, 612)),
                )
                .unwrap(),
        );
        let size = window.inner_size();
        let backend = if std::env::args().any(|a| a == "--cpu") {
            BackendPreference::Cpu
        } else {
            BackendPreference::PreferGpu
        };
        let mut renderer = SceneRenderer::try_new(
            window.clone(),
            (size.width, size.height),
            &RenderOptions {
                backend,
                gpu_chunk_upload_budget: 0,
                gpu_mip_scan_dist: 0.,
                ..RenderOptions::default()
            },
        )
        .expect("open renderer");
        eprintln!(
            "Foundry {:?} {:?}",
            renderer.backend(),
            renderer.adapter_info()
        );
        let slots = slots::Slots::new();
        let (mut play, notice) = or_exit(slots.start(interactive));
        let sky = view::setup(&mut renderer, play.location);
        let models = play.works.register(&mut renderer);
        let cpu = renderer.backend() == roxlap_render::Backend::Cpu;
        let quality = quality::initial(
            renderer.is_low_power(),
            std::env::args().any(|a| a == "--native"),
            cpu || std::env::args().any(|a| a == "--fixed-resolution"),
        );
        Self {
            play,
            screen: Screen {
                slots,
                notice: slots::Notice::new(notice),
                models,
                quality,
                bench_size: None,
                shadows: !cpu && !std::env::args().any(|a| a == "--no-shadows"),
                recorder: recorder::Recorder::default(),
                meter: Meter {
                    since: Instant::now(),
                    frames: 0,
                    last_reused: false,
                    reused: 0,
                },
                window,
                renderer,
                sky,
                gui: egui::Context::default(),
                controls: Controls::default(),
                keys: HashSet::new(),
                mouse: false,
                painting: None,
                #[cfg(feature = "foundry-audio")]
                playback: audible.then(sound::Playback::open).flatten(),
                hud: true,
                last: Instant::now(),
            },
        }
    }
    fn start(mut self) -> Viewer<Live> {
        let play = or_exit(Live::start(
            self.play,
            &mut self.screen.models,
            &mut self.screen.renderer,
        ));
        self.screen.last = Instant::now();
        Viewer {
            play,
            screen: self.screen,
        }
    }

    fn sync(&mut self) {
        self.screen
            .models
            .accept(self.play.drawing(), &mut self.screen.renderer);
        self.screen.models.pose(1., &mut self.screen.renderer);
    }

    fn render(&mut self) {
        self.render_from(self.play.camera());
    }

    fn render_from(&mut self, camera: roxlap_core::Camera) {
        let event = self.play.eruption();
        view::render(
            &mut self.screen.renderer,
            &mut self.screen.sky,
            &mut self.play.scene,
            self.play.location,
            &camera,
            self.screen.shadows,
            event.as_ref(),
        );
    }

    // Keep rendering and device waits outside the host publication timer.
    fn fragment_frame(&mut self) {
        self.render();
        self.screen.renderer.present();
        self.screen.renderer.wait_idle();
    }

    fn bench_fragments(&mut self) {
        self.advance(180);
        self.sync();
        self.screen
            .renderer
            .set_render_resolution(roxlap_render::RenderResolution::Scale(0.35));
        for _ in 0..3 {
            self.fragment_frame();
        }
        self.play.trigger_demo(&mut self.screen.controls);
        let deadline = Instant::now() + Duration::from_secs(30);
        let (count, step, first) = loop {
            let start = Instant::now();
            self.advance(1);
            let step = start.elapsed();
            let start = Instant::now();
            self.sync();
            let sync = start.elapsed();
            let count = self.play.works.fragments();
            if count > 0 {
                break (count, step, sync);
            }
            assert!(
                Instant::now() < deadline,
                "demolition produced no fragments"
            );
            std::thread::sleep(Duration::from_millis(10));
        };
        self.fragment_frame();
        let mut peak = Duration::ZERO;
        for _ in 0..24 {
            self.advance(1);
            let start = Instant::now();
            self.sync();
            peak = peak.max(start.elapsed());
            self.fragment_frame();
        }
        eprintln!(
            "fragments={count} step={step:?} first_sync={first:?} next_24_peak_sync={peak:?}"
        );
    }

    fn bench(mut self) {
        self.advance(180);
        if self.play.arcade.is_some() || self.play.city.is_some() {
            let experiment = self.play.experiment;
            self.start().bench_cascade(experiment);
            return;
        }
        let mut times = Vec::new();
        // Keep the bell swinging instead of timing a fully sleeping scene.
        self.play.yaw = -0.61;
        self.screen.controls.push = 1.;
        self.advance(1);
        self.play.yaw = 0.;
        for _ in 0..300 {
            let start = Instant::now();
            self.advance(1);
            times.push(start.elapsed());
        }
        times.sort_unstable();
        eprintln!("physics median {:?}, p95 {:?}", times[149], times[284]);
        self.start().bench_window();
    }

    fn advance(&mut self, ticks: usize) {
        let start = Instant::now();
        for _ in 0..ticks {
            while !self.play.tick(&mut self.screen.controls).unwrap() {
                assert!(start.elapsed() < Duration::from_secs(30));
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }

    // Walk into the court and follow the falling storeys down to the rubble.
    fn follow_galleries(&mut self, index: usize) {
        let [x, _, eye] = self.play.camera().pos;
        self.screen.controls.forward = if index > 53 && x < -103. { 0.58 } else { 0. };
        let height = match self.play.arcade.as_ref().unwrap().standing() {
            3 => return,
            2 => 78.,
            1 => 112.,
            _ => 147.,
        };
        let target = (height - eye).atan2(-40. - x);
        self.play.pitch += (target - self.play.pitch) * 0.065;
    }

    fn cascade_tour(&mut self, dir: &std::path::Path) {
        let mut settled = 0;
        for index in 0..self.play.experiment.seconds() * 30 {
            if self.play.location == play::Location::Temple
                && self.play.experiment == play::Experiment::Default
            {
                self.follow_galleries(index);
            }
            if index == 30 {
                self.play.trigger_demo(&mut self.screen.controls);
            }
            self.advance(2);
            self.capture(&dir.join(format!("{index:04}.png")));
            if self.play.experiment != play::Experiment::Collapse
                && self.play.arcade.as_ref().unwrap().standing() == 0
            {
                settled += 1;
                if settled == 120 {
                    return;
                }
            }
        }
    }

    // Repeatable gallery run. Drive the real walker through the same controls
    // as the window. Only successful physics steps count towards a frame.
    fn tour(&mut self, dir: &std::path::Path) {
        std::fs::create_dir(dir).expect("choose a new directory for the tour");
        self.advance(180);
        if self.play.city.is_some()
            && std::env::args().any(|a| matches!(a.as_str(), "--colosseum" | "--festival"))
        {
            self.arena_tour(dir);
        } else if self.play.city.is_some() {
            self.city_tour(dir);
        } else if self.play.arcade.is_some() {
            self.cascade_tour(dir);
        } else {
            self.foundry_tour(dir);
        }
    }

    // Each route films the same running world. Keep the walker on the
    // causeway so the camera never doubles as a moving physics anchor.
    fn arena_tour(&mut self, dir: &std::path::Path) {
        let camera_at = if std::env::args().any(|a| a == "--festival") {
            props::city::festival_camera
        } else {
            props::city::tour_camera
        };
        let mut mix = sound::city::Mix::new(900);
        self.play.take_sounds();
        for i in 0..900 {
            if i == 310 {
                self.play.cut(props::cascade::Cut::Collapse);
            }
            self.advance(2);
            let camera = camera_at(f64::from(i) / 30.);
            mix.add(camera, self.play.wave_tick(), self.play.take_sounds());
            self.capture_from(&dir.join(format!("{i:04}.png")), camera);
        }
        mix.save(dir).expect("write arena sound");
    }

    // Turn back to the crater, then follow the first salvo over the pass.
    // Only the recorded tour steers the camera.
    fn city_tour(&mut self, dir: &std::path::Path) {
        use props::cascade::Cut;
        let mut mix = sound::city::Mix::new(900);
        self.play.take_sounds();
        for i in 0..900 {
            let time = f64::from(i) / 30.;
            let ease = |start: f64, duration: f64| {
                let t = ((time - start) / duration).clamp(0., 1.);
                t * t * (3. - 2. * t)
            };
            let look_back = ease(0.65, 2.4) - ease(5.35, 2.2);
            self.play.yaw = -std::f64::consts::PI * look_back
                - 0.46 * (ease(6., 1.4) - ease(7.6, 1.8))
                + 0.26 * (ease(8., 1.8) - ease(10., 1.5))
                - 0.09 * ease(13., 3.);
            self.play.pitch = 0.285 - 0.63 * ease(0.8, 2.) - 0.24 * ease(3., 1.7)
                + 0.82 * ease(6., 2.2)
                + 0.095 * ease(10., 2.)
                - 0.36 * ease(21., 5.);
            if i == 90 {
                self.play.cut(Cut::Collapse);
            }
            self.screen.controls.forward = if time > 19. && self.play.camera().pos[0] < -47. {
                0.58
            } else {
                0.
            };
            self.advance(2);
            mix.add(
                self.play.camera(),
                self.play.wave_tick(),
                self.play.take_sounds(),
            );
            self.capture(&dir.join(format!("{i:04}.png")));
        }
        mix.save(dir).expect("write city sound");
    }

    fn tour_action(&mut self, index: i32) {
        match index {
            44 => self.screen.controls.push = -1.,
            118 | 122 | 126 | 130 | 134 | 146 | 150 | 154 | 158 => {
                self.play.brush = 2;
                self.play.edit(index < 140).unwrap();
            }
            174 => self.play.begin_drag().unwrap(),
            198 => self.play.end_drag(),
            343 => self.screen.controls.push = 1.,
            _ => {}
        }
    }

    fn foundry_tour(&mut self, dir: &std::path::Path) {
        let mut recording = sound::Recording::new(470);
        for index in 0..470 {
            // Pause the camera to grow a boss on the top crate and cut it back.
            let frame = index - (index - 114_i32).clamp(0, 60);
            let ease = |start: f64, duration: f64| {
                let t = ((f64::from(frame) - start) / duration).clamp(0., 1.);
                t * t * (3. - 2. * t)
            };
            let aim_crate = ease(68., 46.) - ease(143., 23.);
            let lift = ease(115., 17.) - ease(143., 23.);
            self.play.yaw =
                -0.61 * (ease(12., 28.) - ease(68., 46.)) + 0.58 * aim_crate + 0.23 * lift;
            self.play.pitch = 0.03 - 0.16 * aim_crate - 0.27 * lift
                + 0.29 * (ease(178., 28.) - ease(218., 31.))
                - 0.045 * ease(300., 19.);
            self.tour_action(index);
            self.screen.controls.forward =
                f64::from((166..280).contains(&frame) || (301..336).contains(&frame));
            self.screen.controls.release = frame == 355;
            for step in 0..2 {
                self.advance(1);
                if let Some(hit) = self.play.take_strike() {
                    recording.add(index as usize * 2 + step, hit);
                }
            }
            self.capture(&dir.join(format!("{index:04}.png")));
        }
        recording.save(dir).expect("write tour audio");
    }

    fn capture(&mut self, path: &std::path::Path) {
        self.capture_from(path, self.play.camera());
    }

    fn capture_from(&mut self, path: &std::path::Path, camera: roxlap_core::Camera) {
        self.sync();
        self.screen.renderer.request_capture();
        self.render_from(camera);
        self.screen.renderer.present();
        let (pixels, w, h) = self.screen.renderer.take_capture().expect("native capture");
        let out = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
        let mut encoder = png::Encoder::new(out, w, h);
        encoder.set_color(png::ColorType::Rgb);
        let bytes: Vec<_> = pixels
            .into_iter()
            .flat_map(|p| {
                let [_, r, g, b] = p.to_be_bytes();
                [r, g, b]
            })
            .collect();
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&bytes)
            .unwrap();
    }
}

impl Viewer<Live> {
    fn grab(&mut self, grab: bool) {
        self.screen.mouse = if grab {
            self.screen
                .window
                .set_cursor_grab(CursorGrabMode::Locked)
                .or_else(|_| self.screen.window.set_cursor_grab(CursorGrabMode::Confined))
                .is_ok()
        } else {
            self.screen.painting = None;
            self.play.command(Action::Drop);
            let _ = self.screen.window.set_cursor_grab(CursorGrabMode::None);
            false
        };
        self.screen.window.set_cursor_visible(!self.screen.mouse);
    }
    fn look(&mut self, dx: f64, dy: f64) {
        self.play.look(dx, dy);
    }
    fn keyboard(&mut self, events: &ActiveEventLoop, event: &winit::event::KeyEvent) {
        let PhysicalKey::Code(key) = event.physical_key else {
            return;
        };
        if !event.state.is_pressed() {
            self.screen.keys.remove(&key);
        } else if key == KeyCode::Escape {
            events.exit();
        } else if self.screen.keys.insert(key) {
            self.press(key);
        }
    }

    fn press(&mut self, key: KeyCode) {
        if self.screen.controls.action(key) {
            return;
        }
        if let Some(cut) = court_cut(key) {
            self.play.command(Action::Cut(cut));
            return;
        }
        if key == KeyCode::KeyV {
            self.screen.painting = None;
            self.play.editing = !self.play.editing;
            self.play.command(Action::Editing(self.play.editing));
        } else {
            self.scene_key(key);
        }
    }

    fn scene_key(&mut self, key: KeyCode) {
        match key {
            KeyCode::F5 => self.save(),
            KeyCode::F9 => self.restore(self.play.location, true),
            KeyCode::KeyR => self.replace_playground(or_exit(Playground::open(self.play.location))),
            KeyCode::F2 | KeyCode::F3 | KeyCode::F4 => {
                self.restore(destination(key, self.play.location), false);
            }
            _ => self.view_key(key),
        }
    }

    fn replace_playground(&mut self, mut next: Playground) {
        self.screen.painting = None;
        self.screen.notice = slots::Notice::new("");
        #[cfg(feature = "foundry-audio")]
        if let Some(playback) = &mut self.screen.playback {
            playback.reset();
        }
        self.screen.renderer.clear_sprites();
        if next.location != self.play.location || next.location == play::Location::City {
            self.screen.sky = view::setup(&mut self.screen.renderer, next.location);
        }
        self.screen.models = next.works.register(&mut self.screen.renderer);
        self.play = or_exit(Live::start(
            next,
            &mut self.screen.models,
            &mut self.screen.renderer,
        ));
        self.screen.controls = Controls::default();
        self.screen.quality.reset_timing();
        self.screen.last = Instant::now();
    }

    fn view_key(&mut self, key: KeyCode) {
        match key {
            KeyCode::Minus | KeyCode::NumpadSubtract => self.screen.quality.manual(-1),
            KeyCode::Equal | KeyCode::NumpadAdd => self.screen.quality.manual(1),
            KeyCode::Digit0 | KeyCode::Numpad0 => self.screen.quality.resume(),
            KeyCode::KeyL => {
                self.screen.shadows = !self.screen.shadows;
                self.screen.quality.reset_timing();
            }
            KeyCode::F10 => {
                let size = self.screen.window.inner_size();
                self.screen
                    .recorder
                    .toggle((size.width, size.height), |options| {
                        #[cfg(feature = "foundry-audio")]
                        if let Some(playback) = &mut self.screen.playback {
                            return playback
                                .capture_mix()
                                .map(|mix| options.with_audio(mix))
                                .ok_or_else(|| {
                                    std::io::Error::other("Audio not ready · retry F10")
                                });
                        }
                        Ok(options)
                    });
            }
            KeyCode::KeyH => self.screen.hud = !self.screen.hud,
            KeyCode::Tab => self.grab(!self.screen.mouse),
            _ => {}
        }
    }

    fn brush_button(&mut self, button: MouseButton, pressed: bool) {
        if pressed && matches!(button, MouseButton::Left | MouseButton::Right) {
            self.play
                .command(Action::Edit(button == MouseButton::Right));
            self.screen.painting = Some((button, Instant::now() + Duration::from_millis(330)));
        } else if self
            .screen
            .painting
            .is_some_and(|(active, _)| active == button)
        {
            self.screen.painting = None;
        }
    }

    fn wheel(&mut self, delta: MouseScrollDelta) {
        if self.screen.mouse {
            let lines = match delta {
                MouseScrollDelta::LineDelta(_, y) => f64::from(y),
                MouseScrollDelta::PixelDelta(point) => point.y / 40.,
            };
            self.play.command(Action::Scroll(lines));
        }
    }

    fn button(&mut self, button: MouseButton, down: bool) {
        if down && !self.screen.mouse {
            self.grab(true);
        }
        let pressed = down && self.screen.mouse;
        if self.play.editing {
            return self.brush_button(button, pressed);
        }
        match (button, pressed) {
            (MouseButton::Right, true) => {
                let heavy = [KeyCode::ShiftLeft, KeyCode::ShiftRight]
                    .iter()
                    .any(|key| self.screen.keys.contains(key));
                self.play.command(Action::Fire(heavy));
            }
            (MouseButton::Left, true) => self.play.command(Action::Grab),
            (MouseButton::Left, false) => self.play.command(Action::Drop),
            _ => {}
        }
    }

    fn update_controls(&mut self, now: Instant) {
        let elapsed = (now - self.screen.last).as_secs_f64().min(0.1);
        self.screen.last = now;
        let axis = |a, b| {
            f64::from(self.screen.keys.contains(&a)) - f64::from(self.screen.keys.contains(&b))
        };
        self.screen.controls.forward = axis(KeyCode::KeyW, KeyCode::KeyS);
        self.screen.controls.right = axis(KeyCode::KeyD, KeyCode::KeyA);
        self.look(
            axis(KeyCode::ArrowRight, KeyCode::ArrowLeft) * elapsed * 1.8,
            axis(KeyCode::ArrowDown, KeyCode::ArrowUp) * elapsed * 1.4,
        );
        if let Some((button, next)) = &mut self.screen.painting
            && now >= *next
        {
            self.play
                .command(Action::Edit(*button == MouseButton::Right));
            *next = now + Duration::from_millis(115);
        }
    }

    fn update_game(&mut self) {
        let strike = or_exit(self.play.draw(
            std::mem::take(&mut self.screen.controls),
            &mut self.screen.models,
            &mut self.screen.renderer,
        ));
        #[cfg(feature = "foundry-audio")]
        if let Some(playback) = &mut self.screen.playback {
            playback.update(
                self.play.terrain.scene(),
                &self.play.hud.camera,
                strike,
                self.play.hud.eruption.as_ref().map(|event| event.tick),
                &self.play.sounds,
            );
        }
        #[cfg(not(feature = "foundry-audio"))]
        let _ = strike;
    }

    fn draw(&mut self) {
        let now = Instant::now();
        // Presenting an unchanged view says nothing about the cost of a new one.
        if !self.screen.meter.last_reused && self.screen.bench_size.is_none() {
            self.screen.quality.observe(now - self.screen.last);
        }
        self.update_controls(now);
        self.update_game();
        let size = self.screen.window.inner_size();
        let resolution = match self.screen.bench_size {
            Some((w, h)) => roxlap_render::RenderResolution::Fixed { w, h },
            None => self.screen.quality.resolution(size.height),
        };
        self.screen.renderer.set_render_resolution(resolution);
        self.screen
            .recorder
            .request_frame(&mut self.screen.renderer);
        self.screen.meter.last_reused = self.play.render(
            &mut self.screen.renderer,
            &mut self.screen.sky,
            self.screen.shadows,
        );
        self.screen.meter.update(
            &self.screen.window,
            &self.screen.renderer,
            self.screen.shadows,
            self.screen.quality.automatic(),
            &self.play.summary,
            self.screen.recorder.status(),
        );
        let notice = self.save_notice().or_else(|| self.screen.recorder.status());
        if self.screen.hud {
            view::overlay(
                &self.screen.gui,
                &mut self.screen.renderer,
                &self.play.hud,
                notice,
                self.screen.mouse,
                [size.width, size.height],
            );
        } else {
            self.screen.renderer.present();
        }
        self.screen.recorder.submit_frame(&mut self.screen.renderer);
    }

    fn warm_up_window(&mut self) {
        for _ in 0..5 {
            self.draw();
        }
        if self.screen.quality.automatic() {
            // Let the two initial timing windows settle before triggering the cut.
            let start = Instant::now();
            while start.elapsed() < Duration::from_millis(1300) {
                self.draw();
            }
        }
        self.screen.renderer.wait_idle();
    }

    fn bench_cascade(&mut self, experiment: play::Experiment) {
        let flags: Vec<_> = std::env::args().collect();
        self.screen.bench_size = bench_size(flags.iter().map(String::as_str));
        let pan = flags.iter().any(|a| a == "--bench-pan");
        self.warm_up_window();
        self.screen.last = Instant::now();
        let intact = flags.iter().any(|a| a == "--intact");
        let (key, seconds) = benchmark_input(experiment, flags.iter().map(String::as_str));
        if !intact {
            self.press(key);
        }
        eprintln!(
            "Foundry cascade {:?}, shadows={}, intact={intact}, key={key:?}",
            self.screen.renderer.logical_dims(),
            self.screen.shadows
        );
        let mut frames = Vec::new();
        let sweep = Instant::now();
        let mut yaw = 0.;
        for second in 1..=bench_seconds(flags.iter().map(String::as_str), seconds) {
            let start = Instant::now();
            let mut peak = 0;
            let mut particles = 0;
            let first_tick = self.play.completed_steps();
            let mut reused = 0;
            frames.clear();
            loop {
                let t = Instant::now();
                if pan {
                    let next = 0.14 * (sweep.elapsed().as_secs_f64() * 1.5).sin();
                    self.look(next - yaw, 0.);
                    yaw = next;
                }
                self.draw();
                reused += usize::from(self.screen.meter.last_reused);
                frames.push(t.elapsed());
                peak = peak.max(self.play.fragments);
                particles = particles.max(self.play.particles);
                if start.elapsed() >= Duration::from_secs(1) {
                    break;
                }
            }
            self.screen.renderer.wait_idle();
            let duration = start.elapsed().as_secs_f64();
            let fps = frames.len() as f64 / duration;
            let hz = (self.play.completed_steps() - first_tick) as f64 / duration;
            let (w, h) = self.screen.renderer.logical_dims();
            frames.sort_unstable();
            let p95 = frames[(frames.len() * 95).div_ceil(100) - 1];
            let worst = frames[frames.len() - 1];
            let hitches = frames.len() - frames.partition_point(|&d| d < Duration::from_millis(40));
            let foundation = self
                .play
                .hud
                .foundation
                .map_or_else(String::new, |(id, n)| {
                    let grid = self.play.terrain.scene().grid(id).unwrap();
                    let left = props::cascade::Arcade::remaining_masonry(grid);
                    format!(", foundation {n}%, {left} masonry cells")
                });
            eprintln!(
                "sample {second:2}, {fps:.1} fps, p95 {p95:?}, peak {peak} fragments, {particles} particles, {w}×{h}, {hz:.1} ticks/s, {reused} reused{foundation}, max {worst:?}, {hitches} frames >=40ms"
            );
        }
    }

    fn bench_window(&mut self) {
        self.warm_up_window();
        let start = Instant::now();
        for _ in 0..24 {
            self.draw();
        }
        self.screen.renderer.wait_idle();
        let seconds = start.elapsed().as_secs_f64();
        eprintln!(
            "window {:?} {:.1} fps, {:.2} ms/frame",
            self.screen.renderer.logical_dims(),
            24. / seconds,
            seconds * 1000. / 24.
        );
    }
}

#[derive(Default)]
struct App(Option<Viewer<Live>>);
impl ApplicationHandler for App {
    fn resumed(&mut self, events: &ActiveEventLoop) {
        if self.0.is_some() {
            return;
        }
        let mut v = Viewer::new(events);
        let mut args = std::env::args_os();
        if std::env::args().any(|a| a == "--bench-fragments") {
            v.bench_fragments();
            events.exit();
        } else if std::env::args().any(|a| a == "--bench") {
            v.bench();
            events.exit();
        } else if args.any(|a| a == "--tour") {
            let dir = args.next().expect("--tour requires a new output directory");
            v.tour(std::path::Path::new(&dir));
            events.exit();
        } else if std::env::args().any(|a| a == "--capture") {
            v.advance(180);
            v.capture(std::path::Path::new("foundry.png"));
            events.exit();
        } else {
            self.0 = Some(v.start());
        }
    }
    fn device_event(&mut self, _: &ActiveEventLoop, _: DeviceId, event: DeviceEvent) {
        if let Some(v) = &mut self.0
            && v.screen.mouse
            && let DeviceEvent::MouseMotion { delta: (x, y) } = event
        {
            v.look(x * 0.0025, y * 0.0025);
            if v.screen.meter.last_reused {
                v.screen.window.request_redraw();
            }
        }
    }
    fn window_event(&mut self, events: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
        let Some(v) = &mut self.0 else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => events.exit(),
            WindowEvent::Resized(size) => {
                v.screen.quality.reset_timing();
                v.screen
                    .renderer
                    .resize(size.width.max(1), size.height.max(1));
            }
            WindowEvent::Focused(false) => {
                v.screen.quality.reset_timing();
                v.grab(false);
                v.screen.keys.clear();
                v.screen.controls = Controls::default();
                v.play.command(Action::Blur);
            }
            WindowEvent::MouseInput { button, state, .. } => {
                v.button(button, state.is_pressed());
            }
            WindowEvent::MouseWheel { delta, .. } => v.wheel(delta),
            WindowEvent::KeyboardInput { event, .. } => {
                v.keyboard(events, &event);
            }
            WindowEvent::RedrawRequested => v.draw(),
            _ => {}
        }
    }
    fn about_to_wait(&mut self, events: &ActiveEventLoop) {
        let Some(v) = &self.0 else { return };
        let screen = &v.screen;
        if let Some(deadline) = screen.meter.idle_deadline(screen.last, Instant::now()) {
            events.set_control_flow(ControlFlow::WaitUntil(deadline));
        } else {
            events.set_control_flow(ControlFlow::Wait);
            screen.window.request_redraw();
        }
    }

    fn exiting(&mut self, _: &ActiveEventLoop) {
        if let Some(v) = &mut self.0 {
            v.screen.recorder.shutdown();
            v.screen.renderer.wait_idle();
        }
    }
}

fn or_exit<T>(result: std::io::Result<T>) -> T {
    result.unwrap_or_else(|error| {
        eprintln!("Foundry — {error}");
        std::process::exit(1)
    })
}

#[test]
fn benchmark_duration_can_include_settling_after_the_eruption() {
    assert_eq!(bench_seconds(["--bench-x", "--bench-seconds=55"], 20), 55);
    for flag in [
        "--bench-size=640x360",
        "--bench-seconds=0",
        "--bench-seconds=-1",
    ] {
        assert_eq!(bench_seconds([flag], 10), 10);
    }
}

fn main() {
    if std::env::args().any(|a| matches!(a.as_str(), "--bench-demolition" | "--bench-wave")) {
        or_exit(play::bench_demolition());
        return;
    }
    EventLoop::new()
        .unwrap()
        .run_app(&mut App::default())
        .unwrap();
}

#[test]
fn startup_resolution_respects_the_backend_and_explicit_native_mode() {
    for (cpu, low_power, expected) in [(false, false, 360), (false, true, 180), (true, true, 180)] {
        let q = quality::initial(low_power, false, cpu);
        assert_eq!(q.height(), Some(expected));
        assert_eq!(q.automatic(), !cpu);
        let native = quality::initial(low_power, true, cpu);
        assert_eq!(native.height(), None);
        assert!(!native.automatic());
    }
}

#[test]
fn blast_input_is_independent_of_movement_and_reset() {
    let mut input = Controls::default();
    assert!(!input.action(KeyCode::KeyR));
    assert!(input.action(KeyCode::KeyB));
    assert!(input.demolish && !input.release);
    assert!(input.action(KeyCode::KeyF));
    assert!(input.action(KeyCode::Space));
    assert!(input.action(KeyCode::KeyQ));
    assert!(input.push < 0.);
    assert!(input.action(KeyCode::KeyE));
    assert!(input.push > 0. && input.jump && input.release && input.demolish);
}

#[test]
fn reset_keeps_the_court_and_the_scene_keys_toggle_independently() {
    use play::Location::{Aqueduct, Foundry, Temple};
    assert_eq!(destination(KeyCode::F3, Foundry), Temple);
    assert_eq!(destination(KeyCode::KeyR, Temple), Temple);
    assert_eq!(destination(KeyCode::F2, Temple), Aqueduct);
    assert_eq!(destination(KeyCode::F3, Aqueduct), Temple);
    assert_eq!(destination(KeyCode::F3, Temple), Foundry);
    assert_eq!(destination(KeyCode::F2, Aqueduct), Foundry);
}

#[test]
fn the_window_bench_uses_the_selected_demolition_key() {
    use play::Experiment::{Collapse, Colonnade, Default, Gate};
    use props::cascade::Cut;
    assert!(matches!(court_cut(KeyCode::KeyX), Some(Cut::Collapse)));
    assert!(matches!(court_cut(KeyCode::KeyG), Some(Cut::Gate)));
    assert!(matches!(court_cut(KeyCode::KeyC), Some(Cut::Column)));
    assert!(court_cut(KeyCode::KeyB).is_none());
    assert_eq!(benchmark_input(Collapse, []), (KeyCode::KeyX, 20));
    assert_eq!(benchmark_input(Gate, ["--bench-x"]), (KeyCode::KeyG, 10));
    assert_eq!(benchmark_input(Default, []), (KeyCode::KeyB, 10));
    assert_eq!(benchmark_input(Default, ["--bench-x"]), (KeyCode::KeyX, 20));
    assert_eq!(benchmark_input(Colonnade, []), (KeyCode::KeyC, 10));
    assert_eq!(
        benchmark_input(Colonnade, ["--bench-blast"]),
        (KeyCode::KeyB, 20)
    );
    assert_eq!(
        benchmark_input(Colonnade, ["--fresh", "--bench-x"]),
        (KeyCode::KeyX, 20)
    );
}

#[test]
fn benchmark_pixels_do_not_depend_on_the_desktop_size() {
    assert_eq!(bench_size(["--bench-size=1920x1016"]), Some((1920, 1016)));
    assert_eq!(bench_size(["--native"]), None);
    assert_eq!(bench_size(["--bench-size=0x1016"]), None);
    assert_eq!(bench_size(["--bench-size=1080p"]), None);
}

#[test]
fn only_identical_frames_wait_for_the_idle_refresh() {
    let now = Instant::now();
    let mut meter = Meter {
        since: now,
        frames: 0,
        last_reused: false,
        reused: 0,
    };
    assert_eq!(meter.idle_deadline(now, now), None);
    meter.last_reused = true;
    let deadline = meter.idle_deadline(now, now).unwrap();
    assert!(deadline > now && deadline - now < Duration::from_millis(10));
    assert_eq!(meter.idle_deadline(now, deadline), None);
}

#[test]
fn the_city_is_reachable_from_every_starting_scene() {
    use play::Location::{Aqueduct, City, Foundry, Temple};
    for from in [Aqueduct, Foundry, Temple] {
        assert_eq!(destination(KeyCode::F4, from), City);
    }
    assert_eq!(destination(KeyCode::F4, City), Foundry);
}
