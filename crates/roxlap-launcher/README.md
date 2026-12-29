# roxlap-launcher

Native startup for winit games. Games opt into this crate independently of
`roxlap-render`. The renderer stays usable with SDL, GLFW and custom windows.

## Choose a display

Create the winit event loop first so the process has its normal DPI settings.
The game decides when to ask for settings. This example skips the dialog when
any command-line argument is present. Escape or closing the dialog cancels
startup cleanly.

```rust,no_run
use roxlap_launcher::{Display, SettingsDialog};
use winit::event_loop::EventLoop;

fn choose(args: &[String]) -> Result<Option<Display>, Box<dyn std::error::Error>> {
    #[cfg(windows)]
    if args.is_empty() {
        let menu = SettingsDialog { title: "My game", ..SettingsDialog::default() };
        return Ok(menu.choose()?);
    }
    Ok(Some(Display::parse(args.iter().map(String::as_str))?))
}

let events = EventLoop::new()?;
let args: Vec<_> = std::env::args().skip(1).collect();
let Some(display) = choose(&args)? else { return Ok(()); };
// Pass display to your ApplicationHandler.
# Ok::<(), Box<dyn std::error::Error>>(())
```

| Flags | Meaning |
| --- | --- |
| `--auto`, `--gpu`, `--cpu` | Prefer GPU with CPU fallback (default), require the GPU backend, or use the CPU renderer. |
| `--gpu-api dx12`, `--gpu-api vulkan` | Restrict the API used by a GPU attempt. |
| `--fullscreen`, `--windowed` | Borderless on the current monitor (default) or a logical 1280×720 window. |
| `--resolution 960x540` | Physical window dimensions from 800×480 to 7680×4320. |
| `--render-width 480`, `--render-width native` | Cap scene width at 240–7680 pixels or use the whole window. The HUD stays native. |

Unknown flags are left to the host. Pass only display arguments if your own
options can take a display flag as a value. Automatic detail uses the actual
adapter and caps scene width at 768 pixels on discrete cards and 360 otherwise.
Set `display.auto` to change those budgets. The GPU backend may itself be
software. Check `SceneRenderer::is_software_adapter()` for hardware-only games.

## Before the first frame

```rust,no_run
use roxlap_launcher::{Display, GpuLabels, ShaderWarmup, Startup, StartupLog};
use roxlap_render::RenderOptions;
use std::sync::Arc;
# fn open(el: &winit::event_loop::ActiveEventLoop, display: Display) -> Result<(), Box<dyn std::error::Error>> {
let log = StartupLog::stderr();
let boot = Startup::new(log.clone(), GpuLabels::default());
boot.report("Creating window");
let window = Arc::new(el.create_window(display.window("My game"))?);
let mut renderer = display.renderer(&window, RenderOptions::default(), &boot)?;
// Submit your splash frame here.
drop(boot);
let warmup = renderer.shader_loader()
    .map(|loader| ShaderWarmup::start(loader, log.clone()))
    .transpose()?;
// Keep the job in the application, poll progress() and finished() on redraw,
// then call finish() before rendering the scene.
let size = window.inner_size();
renderer.resize(size.width, size.height);
display.resize(&mut renderer, size);
# Ok(())
# }
```

`StartupLog::new` accepts a host sink. `log.with_file(path)?` mirrors subsequent
messages to a fresh file. Create its parent directory first. Clones share a
monotonic clock. The log includes the selected adapter, CPU fallback reason,
actual scene dimensions and shader timings. Forward host errors and first-frame
milestones with `log.report(...)`. The crate installs no global hooks.

## Windows

The two dialogs use in-memory Win32 templates. There is no resource script,
build script or graphics device required. Customize the labels, presets and
hint through `SettingsDialog`. Use `windows::show_error` for fatal errors.

```rust,no_run
# #[cfg(windows)]
# fn watch(boot: roxlap_launcher::Startup) -> roxlap_launcher::Startup {
use roxlap_launcher::windows::ProgressDialog;
let options = ProgressDialog { title: "My game", ..ProgressDialog::default() };
boot.with_dialog(options, |action| eprintln!("Requested {action:?}"))
# }
```

Attach the progress window only for GPU attempts. It has its own message pump
and appears after 800 ms by default. Keep the guard until the splash is ready.
On a fast launch the dialog stays hidden. A diagnostic host can opt into a
retry button and deadline with `ProgressDialog::retry`. Cancel and retry invoke
the host callback on the worker thread. The callback decides how to respond
if the driver has blocked the main thread. The crate never exits the process.
