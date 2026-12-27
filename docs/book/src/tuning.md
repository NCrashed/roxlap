# Performance & tuning

Both renderers are per-pixel ray-marchers, so nearly every knob in
this chapter bounds one of two quantities:

```text
frame cost ≈ (pixels marched) × (steps per ray)
```

Pixels are bounded by the render pipeline
([chapter 5](render-pipeline.md)); steps per ray by scan distances
and mip ladders (below); and everything else is about not doing
per-frame work you don't need.

## Bounding the ray

`OpticastSettings` (built per frame, passed via `FrameParams`) owns
the CPU marcher's budget:

- **`max_scan_dist`** — the hard ray-length cap, in voxels. The
  single biggest lever; pair it with `FrameParams::fog_max_scan_dist`
  ([chapter 4](rendering.md)) so the cutoff reads as atmosphere
  instead of a wall.
- **`mip_levels` / `mip_scan_dist`** — the CPU mip ladder: rays
  beyond `mip_scan_dist` step through progressively coarser copies of
  the world, so distance costs logarithmically instead of linearly.
  The demos run `mip_levels = 6`, `mip_scan_dist = 64`. Per-grid
  opt-out: `Grid::mip_levels_override` (small rotated object grids
  don't benefit).

The GPU marcher takes its step budget from the same `settings`
(`FrameParams::gpu_outer_steps` derives it) and has its own LOD
distance: `RenderOptions::gpu_mip_scan_dist` — rays farther than this
sample coarser chunk mips (2× frame-rate at the horizon in the GPU.11
measurements).

## Measuring a shadowed view

Start with the intact colonnade. Keep the adapter, camera, shadows and
internal resolution fixed across builds, then repeat with a cut.

```sh
cargo build --release -p roxlap-scene-demo --example foundry
target/release/examples/foundry --colonnade --bench --intact --fixed-resolution
target/release/examples/foundry --colonnade --bench --fixed-resolution --masonry-seed=1
cargo test --release -p roxlap-gpu --test perf_probe -- --nocapture
```

Check the dimensions printed by the benchmark. Low-power adapters start
at a smaller size. The window benchmark reports ten one-second samples.
Compare the slowest intervals and p95 alongside FPS and physics ticks/s.
The headless probe includes readback. It checks colour and depth equality
on the same floor using an unused translucent mapping to force the layered
pipeline. It also checks a visible glass surface and a switch back to opaque.

### Repeated cuts in editable terrain

In a resident GPU grid with only mip zero on the CPU, the first local edit
packs the live columns without copying the edit arena. The renderer retains
up to four recently edited chunks per resident. It skips caching chunks
wider than 128 columns or with more than 1 MiB of packed slab data including
mips. Each retained entry also holds decoded masks, offsets and colours.

Subsequent cuts regenerate the affected mip columns and rebase the packed
colour offsets. The complete result is uploaded because one newly exposed
wall can shift the colours of all later columns. Chunk replacement, eviction
and other writes to the same slot invalidate the entry. Streamed detail
continues to use its own page cache. When calling `refresh_chunk_edit`
directly, include neighbouring columns whose faces changed in the rectangle.
Use `refresh_chunk` for full replacements.

### Why the position of lighting matters

Neighbouring pixels often reach a column on different iterations of the
voxel loop. Starting a second march towards the sun at each hit can leave
most lanes waiting while each group of rays runs its own shadow test.
See NVIDIA's [control flow guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#control-flow).
The GPU renderer now returns the exact cell address, face, distance and
fog-of-war state from the opaque march. Neighbours finish the primary
loop before fetching colours and tracing shadows, within the same dispatch.
This works for moving cameras and freshly edited terrain without a history
buffer or a cache invalidation rule.

A mapped glow can still stop at the first voxel. A mapped alpha, additive
or volume material needs the layered pipeline because more cells may
contribute along the ray. There, every ray still marches to the first solid
cell and looks up its material once. Only rays that end on a translucent
cell march again to blend the layers. Sprites work the same way, so hidden
sprite voxels are never lit. Only mapped terrain materials count. Defining
glass for sprites alone keeps the opaque terrain path available. WGSL
[override constants](https://www.w3.org/TR/WGSL/#override-declarations)
let the driver specialize these paths at pipeline creation. Each family
compiles on its first use. A game that introduces translucent terrain
mid-level can warm that palette during loading to avoid a compilation
pause. The first frame of a family prepares both shadow settings.

### Reference measurements

The following paired release runs used Vulkan on an RTX 3070 Laptop
with NVK, fixed 640×360 internal resolution and real sun shadows.
Values are median **terrain pass** times from a temporary build with
[wgpu timestamp queries](https://docs.rs/wgpu/latest/wgpu/enum.QueryType.html#variant.Timestamp).
Each pair used three seconds per build after warm-up. Sprite rendering,
presentation and physics are outside this timing.

| View | Lighting inside the march | Opaque lighting after the march |
|---|---:|---:|
| Foundry workshop | 12.40 ms | 3.51 ms |
| Aqueduct | 11.28 ms | 3.18 ms |
| Temple | 25.37 ms | 6.44 ms |
| Colonnade | 23.45 ms | 5.34 ms |
| Colonnade, camera sweeping ±0.32 rad | 33.83 ms | 6.73 ms |

Four stationary RGB captures matched byte for byte. In a separate
ten-second release run without timestamp instrumentation, the intact
colonnade averaged 30.6 FPS before and 128.4 FPS after the change. The
median of the ten one-second p95 samples fell from 40.7 to 16.1 ms.
Desktop load and driver clocks varied between runs. These are local
observations, with no frame-rate guarantee.
During a collapse, check ticks/s again. If they fall below 60 while
reducing resolution has little effect, time the simulation and sprite
updates separately before changing the lighting budget.

## Bounding the world

- **Streaming radii** ([chapter 3](scene-graph.md)): `r_active` is
  simulation/render breadth, `r_evict − r_active` is the hysteresis.
  The World demo runs (256, 384).
- **Upload budgets** (GPU backend, `RenderOptions`):
  `gpu_chunk_upload_budget` caps dirty-chunk installs per frame
  (small = bounded frame spikes, more pop-in when flying fast);
  `gpu_clip_upload_budget` does the same for clip registration.
- **Threads**: CPU rendering parallelises over rayon internally —
  bound the pool with the standard `RAYON_NUM_THREADS`. Streaming
  generation has its own pool: `Scene::set_streaming_threads(n)`.

## Lessons the engine already paid for

The PF/PR performance series distilled into host-side rules:

- **Never read env vars (or any syscall-ish config) per frame.** The
  single worst cliff in roxlap's history was an `env::var_os` inside a
  per-step loop; the recovery series it headlined took the engine-only
  frame rate from ~12 to ~47 FPS. Cache at startup; the engine does
  the same with its own overrides.
- **Batch bulk transforms** — `set_sprite_instance_transforms`
  (plural) over per-instance calls in a loop
  ([chapter 7](sprites.md)).
- **Re-light the edit, not the world** — `bake_bbox` after
  runtime carves ([chapter 6](lighting.md)).
- **Let quiet frames stay quiet.** Change detection is version-based:
  don't touch chunks (or bump versions) you didn't modify, and the
  engine's dirty-poll and re-mip sweeps skip themselves.

## Engine environment variables

The library crates read five variables, all **init-time** overrides
of `RenderOptions` / adapter selection (never per frame — see above):

<!-- Source of truth: grep -rhoE '"ROXLAP_[A-Z_0-9]+"' crates/ --include='*.rs' | sort -u,
     keeping the ones read inside roxlap-render / roxlap-gpu (the rest are
     demo-host conveniences — see the demo tour). Re-verify at stage closes. -->

| Variable | Overrides | Meaning |
|---|---|---|
| `ROXLAP_GPU_MIP_SCAN_DIST` | `RenderOptions::gpu_mip_scan_dist` | GPU LOD distance (world units) |
| `ROXLAP_GPU_CHUNK_BUDGET` | `RenderOptions::gpu_chunk_upload_budget` | Dirty-chunk installs per frame (`0` = unbounded) |
| `ROXLAP_GPU_CLIP_BUDGET` | `RenderOptions::gpu_clip_upload_budget` | Clip-upload staging flushes (`0` = unbounded) |
| `ROXLAP_GPU_POWER` | `GpuRendererSettings::power_preference` | `low` \| `high` adapter preference — also the escape hatch when a discrete-GPU driver misbehaves |
| `ROXLAP_GPU_SPRITE_LOD_PX` | `RenderOptions::gpu_sprite_lod_px` | Sprite mip-LOD threshold, screen px (`1.0` = CPU-identical; raise for distant-sprite speed) |

(`ROXLAP_GPU` itself — the backend switch you've seen in every example
— is a *demo convention*, not an engine variable: the examples read it
and pick a `BackendPreference`. Your game should expose its own
setting.) A `RenderConfig` consolidation of these into one struct is
on the quality-stage backlog (QE-C6); until then the env overrides
win over the corresponding `RenderOptions` fields.

## CPU or GPU?

Feature parity is queryable — `supports()` and the [`Feature`
rustdoc table](https://docs.rs/roxlap-render)
([chapter 4](rendering.md)). Both backends can be limited by pixel count.
Check fixed logical resolution ([chapter 5](render-pipeline.md)) at two
sizes on the same view to estimate the benefit of scaling. Measure with `RequireGpu` on
rigs where a silent CPU fallback would corrupt the numbers.

## Further reading

- [`PORTING-PERF.md`](https://github.com/NCrashed/roxlap/blob/master/docs/porting/PORTING-PERF.md)
  — the PF series: what got 12.8× raycasts and 23× bbox re-bakes.
- [`PORTING-QUALITY.md`](https://github.com/NCrashed/roxlap/blob/master/docs/porting/PORTING-QUALITY.md)
  — the QE backlog, including the `RenderConfig` consolidation.
