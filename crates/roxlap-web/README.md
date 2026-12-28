# roxlap-web

Browser demo of the roxlap engine, rendered through the
[`roxlap-render`](../roxlap-render) facade (since 0.9.0): the
WebGPU compute marcher (`roxlap-gpu`) when the browser has
WebGPU, otherwise the CPU renderer presented via a WebGL2
blit. Both backends compile to `wasm32-unknown-unknown` with
WebAssembly SIMD (`simd128`) and a wasm-bindgen-rayon worker
pool (SharedArrayBuffer + COOP/COEP); the demo flies a
procedural terraced-hills voxel world on a `<canvas>`. The
resolved backend is logged to the devtools console.

## Quick start

The flake dev shell (`nix develop`) ships
[`trunk`](https://trunkrs.dev/) and `wasm-bindgen-cli` already.
From the repo root:

```sh
nix develop
cd crates/roxlap-web
trunk serve         # opens http://localhost:8080
```

Trunk rebuilds the page when a source file changes.

For a production deploy:

```sh
trunk build --release
# dist/ now contains index.html + the wasm + JS shim.
# Upload the directory to any static host.
```

`trunk build --release` runs `wasm-opt` on the wasm output to shrink it.

### Cross-origin isolation (required for wasm threads)

R10.X.2's `wasm-bindgen-rayon` thread pool relies on
`SharedArrayBuffer`, which the browser only enables when the
page is **cross-origin isolated**. The static host serving
`dist/` must attach two response headers to the HTML and wasm:

```
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Trunk's dev server attaches these automatically (see
`Trunk.toml` `[serve.headers]`). For production:

* **Cloudflare Pages**: add a `_headers` file at the dist root.
* **Netlify**: `netlify.toml` `[[headers]]` block.
* **GitHub Pages**: not currently supported — needs a custom
  domain + Cloudflare in front, or use a different host.
* **Custom nginx / caddy / traefik**: add the headers per the
  upstream docs.

Without these headers, the demo loads but `initThreadPool`
hangs at the worker spawn step.

## Controls

| key | action |
|---|---|
| W / A / S / D / arrows | translate camera (horizontal plane) |
| Space / Shift | translate camera up / down |
| click canvas | request pointer lock for mouse-look |
| mouse | yaw + pitch (pointer-lock active) |
| Esc | release pointer lock |
| **B** | run a 300-frame bench, dump min / p50 / mean / p99 / max ms + fps to console |

The devtools **Console** logs:

- `world ready in N ms, renderer = …` at the start.
- `mean M ms over 60 frames` about once a second.
- `bench: 300 frames | min … | p50 … | mean … | p99 … | max … ms — N fps` after pressing B.

## Performance

Press `B` for the frame times on your machine. On WebGPU they only cover
the work on the CPU side, not the drawing itself. The CPU renderer uses
WebAssembly SIMD (enabled in `.cargo/config.toml`) and one worker thread per
CPU core, up to 16.

## Browser support

Requires WebAssembly SIMD (`simd128`):

- Chrome / Edge 91+ (May 2021)
- Firefox 89+ (June 2021)
- Safari 16.4+ (March 2023)

Older browsers can't load the page's wasm.
