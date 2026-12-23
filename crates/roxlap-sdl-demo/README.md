# roxlap-sdl-demo

An **SDL3** host for the roxlap scene-graph engine.

It exists to demonstrate one thing: [`roxlap-render`](../roxlap-render)
is not tied to winit. The renderer binds to whatever
[`raw-window-handle`](https://docs.rs/raw-window-handle) provider you
hand it — winit (see [`roxlap-scene-demo`](../roxlap-scene-demo)), SDL3
(this crate), GLFW, or your own surface. The engine only ever sees the
two `raw-window-handle` traits plus an explicit pixel size.

## Run

```sh
nix develop          # provides SDL3 + the toolchain
cargo run -p roxlap-sdl-demo
# GPU (wgpu) backend, falls back to CPU softbuffer automatically:
ROXLAP_GPU=1 cargo run -p roxlap-sdl-demo
```

Without Nix, install the SDL3 development libraries first so the `sdl3`
crate can find them via `pkg-config`: `apt install libsdl3-dev` (where
your distribution packages it) or `brew install sdl3`. Otherwise the
crate's `build-from-source` feature compiles SDL3 itself (needs CMake).

### Controls

| Key            | Action                |
| -------------- | --------------------- |
| `W` `A` `S` `D` | Move (horizontal)    |
| `Space` / `Shift` | Fly up / down      |
| Mouse          | Look (relative mode)  |
| `Esc`          | Quit                  |

## How the binding works

`roxlap-render`'s `SceneRenderer::new` is generic:

```rust
pub fn new<W>(window: Arc<W>, size: (u32, u32), opts: &RenderOptions) -> Self
where
    W: HasWindowHandle + HasDisplayHandle + Send + Sync + 'static,
```

winit's `Window` satisfies these bounds directly. SDL3's window does
**not** — it is `!Send`/`!Sync` (bound to its creating thread), while
wgpu's `Surface<'static>` requires `Send + Sync`. So this demo snapshots
the window's two raw handles once and wraps them in a small
`Send + Sync` adapter (`SdlWindowHandle` in [`src/main.rs`](src/main.rs)).

The adapter owns no SDL state — only `Copy` raw handles — so the
`unsafe impl Send + Sync` is sound **as long as the backing SDL window
outlives it**. `main` guarantees that by keeping the `Window` alive for
the whole program and dropping the renderer first. The same pattern
applies to any window provider whose handle type isn't already
`Send + Sync`.

Presentation is owned entirely by the renderer: the SDL window is
created *without* an SDL renderer, and softbuffer (CPU) / wgpu (GPU)
draws straight to its surface via the raw handle.

The window is created with `high_pixel_density`, and every size handed to
the renderer comes from `size_in_pixels` / `PixelSizeChanged`: SDL3's
`size` and `Resized` are in window coordinates, which differ from pixels on
scaled displays.

Raw handles are available on Wayland and X11 (Linux), Win32 and AppKit.
Other SDL video drivers, such as KMSDRM, make the `sdl3` crate panic.
