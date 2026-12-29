//! Window dimensions and the scene's pixel grid are independent. The HUD stays native.
use crate::Startup;
use roxlap_render::{
    BackendPreference, GpuBackends, RenderError, RenderOptions, RenderResolution, SceneRenderer,
};
use std::sync::Arc;
use winit::{
    dpi::{LogicalSize, PhysicalSize, Size},
    window::{Fullscreen, Window, WindowAttributes},
};

/// Scene resolution, independent of the window and HUD.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Detail {
    /// Pick one of the application's [`AutoWidths`] based on the actual adapter.
    Auto,
    /// Cap the horizontal resolution, preserving aspect ratio.
    Width(u32),
    /// Render at the physical window resolution.
    Native,
}

impl Detail {
    fn parse(value: &str) -> Option<Self> {
        match value {
            "native" => Some(Self::Native),
            _ => value
                .parse()
                .ok()
                .filter(|w| (240..=7680).contains(w))
                .map(Self::Width),
        }
    }
}

/// Application-specific pixel budgets for automatic detail.
#[derive(Clone, Copy, Debug)]
pub struct AutoWidths {
    /// Maximum width on discrete GPUs.
    pub normal: u32,
    /// Maximum width on CPU and lower-power adapters.
    pub low_power: u32,
}

/// Shared CLI and native dialog settings. Defaults to borderless and automatic.
#[derive(Clone, Copy, Debug)]
pub struct Display {
    /// Renderer preference, including automatic CPU fallback.
    pub backend: BackendPreference,
    /// Allowed graphics APIs when starting the GPU backend.
    pub api: GpuBackends,
    /// No requested window size means borderless fullscreen on the current monitor.
    pub window_size: Option<Size>,
    /// Scene resolution policy.
    pub detail: Detail,
    /// Width caps used only for automatic detail.
    pub auto: AutoWidths,
}

impl Default for Display {
    fn default() -> Self {
        Self {
            backend: BackendPreference::PreferGpu,
            api: GpuBackends::default(),
            window_size: None,
            detail: Detail::Auto,
            auto: AutoWidths {
                normal: 768,
                low_power: 360,
            },
        }
    }
}

fn resolution(value: &str) -> Option<PhysicalSize<u32>> {
    let (w, h) = value.split_once('x')?;
    let size = PhysicalSize::new(w.parse().ok()?, h.parse().ok()?);
    (matches!(size.width, 800..=7680) && matches!(size.height, 480..=4320)).then_some(size)
}

fn gpu_api(api: Option<&str>) -> Result<GpuBackends, &'static str> {
    match api {
        Some("dx12") => Ok(GpuBackends::DX12),
        Some("vulkan") => Ok(GpuBackends::VULKAN),
        _ => Err("Expected --gpu-api dx12 or vulkan"),
    }
}

impl Display {
    /// Read display arguments in order. Unknown game flags are ignored.
    ///
    /// # Errors
    /// Returns a usage hint for a missing or invalid display value.
    pub fn parse<'a>(args: impl IntoIterator<Item = &'a str>) -> Result<Self, &'static str> {
        let mut settings = Self::default();
        let mut args = args.into_iter();
        while let Some(flag) = args.next() {
            match flag {
                "--resolution" => {
                    let size = args
                        .next()
                        .and_then(resolution)
                        .ok_or("Expected --resolution WIDTHxHEIGHT (800x480 to 7680x4320)")?;
                    settings.window_size = Some(size.into());
                }
                "--gpu-api" => {
                    settings.api = gpu_api(args.next())?;
                }
                "--render-width" => {
                    settings.detail = args
                        .next()
                        .and_then(Detail::parse)
                        .ok_or("Expected --render-width 240..7680 or native")?;
                }
                _ => settings.select(flag),
            }
        }
        Ok(settings)
    }

    fn select(&mut self, flag: &str) {
        match flag {
            "--cpu" => self.backend = BackendPreference::Cpu,
            "--gpu" => self.backend = BackendPreference::RequireGpu,
            "--auto" => self.backend = BackendPreference::PreferGpu,
            "--fullscreen" => self.window_size = None,
            "--windowed" => {
                self.window_size
                    .get_or_insert(LogicalSize::new(1280, 720).into());
            }
            _ => {}
        }
    }

    /// Create winit attributes for the chosen monitor mode and title.
    #[must_use]
    pub fn window(self, title: &str) -> WindowAttributes {
        let window = WindowAttributes::default().with_title(title);
        match self.window_size {
            None => window.with_fullscreen(Some(Fullscreen::Borderless(None))),
            Some(Size::Physical(size)) => window
                .with_inner_size(size)
                .with_min_inner_size(PhysicalSize::new(800, 480)),
            Some(Size::Logical(size)) => window
                .with_inner_size(size)
                .with_min_inner_size(LogicalSize::new(800, 480)),
        }
    }

    /// Start a renderer using the selected API, backend and scene resolution.
    /// The display selection takes precedence over `options.backend`. Progress
    /// and the actual adapter, window and scene sizes go to the startup log.
    ///
    /// # Errors
    /// Returns the renderer error if the requested backend cannot start.
    pub fn renderer(
        self,
        window: &Arc<Window>,
        mut options: RenderOptions,
        startup: &Startup,
    ) -> Result<SceneRenderer, RenderError> {
        let size = window.inner_size();
        options.backend = self.backend;
        let mut renderer = SceneRenderer::try_new_with_diagnostics(
            window.clone(),
            size.into(),
            &options,
            self.api,
            |stage| startup.gpu(stage),
            |error| {
                startup
                    .log
                    .report(format_args!("GPU init failed ({error}), switching to CPU"));
            },
        )?;
        self.resize(&mut renderer, size);
        let (w, h) = renderer.logical_dims();
        startup.log.report(format_args!(
            "Renderer {:?} {:?}, window {}x{}, scene {w}x{h}",
            renderer.backend(),
            renderer.adapter_info(),
            size.width,
            size.height
        ));
        Ok(renderer)
    }

    /// Compute scene dimensions for the actual window and adapter.
    #[must_use]
    pub fn grid(self, size: PhysicalSize<u32>, low_power: bool) -> (u32, u32) {
        let limit = match self.detail {
            Detail::Auto if low_power => self.auto.low_power,
            Detail::Auto => self.auto.normal,
            Detail::Width(pixels) => pixels,
            Detail::Native => return (size.width.max(1), size.height.max(1)),
        };
        let width = size.width.max(1).min(limit.max(1));
        let height = (size.height as f64 * width as f64 / size.width.max(1) as f64).round() as u32;
        (width, height.max(1))
    }

    /// Apply the chosen detail after creating or resizing a renderer.
    pub fn resize(self, renderer: &mut SceneRenderer, size: PhysicalSize<u32>) {
        let (w, h) = self.grid(size, renderer.is_low_power());
        renderer.set_render_resolution(RenderResolution::Fixed { w, h });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_render::BackendPreference::*;
    #[test]
    fn native_detail_tracks_the_actual_window_without_a_width_cap() {
        let options = Display::parse(["--render-width", "native"]).unwrap();
        for (w, h) in [
            (1366, 768),
            (2560, 1440),
            (3440, 1440),
            (3840, 2160),
            (5120, 2880),
        ] {
            for low in [true, false] {
                assert_eq!(options.grid(PhysicalSize::new(w, h), low), (w, h));
            }
        }
        assert_eq!(options.grid(PhysicalSize::new(0, 0), false), (1, 1));
        let fixed = Display::parse(["--render-width", "2560"]).unwrap();
        assert_eq!(
            fixed.grid(PhysicalSize::new(3840, 2160), false),
            (2560, 1440)
        );
        assert_eq!(fixed.grid(PhysicalSize::new(1600, 900), true), (1600, 900));
    }

    #[test]
    fn defaults_use_the_actual_adapter_and_fill_the_current_monitor() {
        let options = Display::parse([]).unwrap();
        assert_eq!(options.backend, PreferGpu);
        assert!(matches!(
            options.window("Test").fullscreen,
            Some(winit::window::Fullscreen::Borderless(None))
        ));
        assert_eq!(options.window("Test").inner_size, None);
        let size = PhysicalSize::new(1280, 720);
        assert_eq!(options.grid(size, false), (768, 432));
        assert_eq!(options.grid(size, true), (360, 203));
    }

    #[test]
    fn windowed_keeps_the_logical_default_or_an_explicit_physical_size() {
        let window = Display::parse(["--windowed"]).unwrap().window("Test");
        assert_eq!(window.fullscreen, None);
        assert_eq!(window.inner_size, Some(LogicalSize::new(1280, 720).into()));
        assert_eq!(
            window.min_inner_size,
            Some(LogicalSize::new(800, 480).into())
        );
        for flags in [
            &["--resolution", "960x540"][..],
            &["--windowed", "--resolution", "960x540"],
            &["--resolution", "960x540", "--windowed"],
        ] {
            let window = Display::parse(flags.iter().copied())
                .unwrap()
                .window("Test");
            assert_eq!(window.fullscreen, None);
            assert_eq!(window.inner_size, Some(PhysicalSize::new(960, 540).into()));
            assert_eq!(
                window.min_inner_size,
                Some(PhysicalSize::new(800, 480).into())
            );
        }
    }

    #[test]
    fn last_screen_mode_wins_independently_of_render_options() {
        let fullscreen = Display::parse([
            "--resolution",
            "960x540",
            "--fullscreen",
            "--cpu",
            "--render-width",
            "288",
        ])
        .unwrap();
        assert!(matches!(
            fullscreen.window("Test").fullscreen,
            Some(winit::window::Fullscreen::Borderless(None))
        ));
        assert_eq!(fullscreen.window("Test").inner_size, None);
        assert_eq!(fullscreen.backend, Cpu);
        assert_eq!(
            fullscreen.grid(PhysicalSize::new(2560, 1440), true),
            (288, 162)
        );
        let windowed = Display::parse(["--fullscreen", "--windowed"]).unwrap();
        assert_eq!(windowed.window("Test").fullscreen, None);
    }

    #[test]
    fn renderer_overrides_can_follow_the_linux_wrapper_and_other_game_flags() {
        for (flag, expected) in [("--auto", PreferGpu), ("--cpu", Cpu), ("--gpu", RequireGpu)] {
            let options = Display::parse(["--cpu", "--temple", flag, "--silent"]).unwrap();
            assert_eq!(options.backend, expected);
        }
    }

    #[test]
    fn diagnostic_launchers_use_only_the_requested_graphics_api() {
        for (api, expected) in [("dx12", GpuBackends::DX12), ("vulkan", GpuBackends::VULKAN)] {
            let d = Display::parse([
                "--auto",
                "--gpu",
                "--gpu-api",
                api,
                "--resolution",
                "960x540",
                "--render-width",
                "288",
            ])
            .unwrap();
            assert_eq!(d.api, expected);
            assert_eq!(d.backend, RequireGpu);
            assert_eq!(d.grid(PhysicalSize::new(960, 540), true), (288, 162));
        }
        assert!(Display::parse(["--gpu-api", "missing"]).is_err());
        assert_eq!(Display::default().api, GpuBackends::default());
    }

    #[test]
    fn explicit_detail_survives_resize_and_preserves_aspect_ratio() {
        let options = Display::parse(["--resolution", "960x540", "--render-width", "288"]).unwrap();
        let size = PhysicalSize::new(960, 540);
        assert_eq!(options.window("Test").inner_size, Some(size.into()));
        assert_eq!(options.grid(size, true), (288, 162));
        assert_eq!(
            options.grid(PhysicalSize::new(1024, 768), false),
            (288, 216)
        );
        assert_eq!(options.grid(PhysicalSize::new(240, 150), false), (240, 150));
        assert_eq!(options.grid(PhysicalSize::new(0, 0), false), (1, 1));
        assert_eq!(options.grid(PhysicalSize::new(0, 3), false), (1, 3));
    }

    #[test]
    fn window_only_keeps_automatic_detail_and_validates_bounds() {
        for size in ["800x480", "1920x1080", "3840x2160"] {
            let opt = Display::parse(["--resolution", size]).unwrap();
            assert_eq!(opt.grid(resolution(size).unwrap(), true).0, 360);
        }
        for bad in [
            "",
            "800",
            "wxyz",
            "799x480",
            "800x479",
            "99999x1080",
            "1280x99999",
        ] {
            assert!(Display::parse(["--resolution", bad]).is_err());
        }
        for bad in ["", "0", "239", "99999", "high"] {
            assert!(Display::parse(["--render-width", bad]).is_err());
        }
        assert!(Display::parse(["--resolution"]).is_err());
        assert!(Display::parse(["--render-width"]).is_err());
    }
}
