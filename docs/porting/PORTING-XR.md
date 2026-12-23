# roxlap — VR / OpenXR rendering (Substage XR)

Start-of-stage brief for running roxlap scenes in a **VR headset** through
**OpenXR**: editable, good-looking voxel worlds seen in stereo at headset
refresh rates. The tag is **XR**. A fresh-context session should read this
top to bottom before touching code.

**Status: RESEARCH ONLY (2026-12-10).** Nothing is implemented. Decisions
below are proposals; the "Open questions" section lists what has to be
settled before XR.0 starts.

Companion docs: [PORTING-GPU.md](PORTING-GPU.md) (the WGPU compute renderer
this builds on), [PORTING-PIPELINE.md](PORTING-PIPELINE.md) (render scale /
SSAA / the march-vs-logical split, the seam foveation hangs off),
[PORTING-BILLBOARD.md](PORTING-BILLBOARD.md) (billboard facing, which stereo
changes), [PORTING-PERF.md](PORTING-PERF.md).

## Why

The question asked: can the engine be adapted to modern VR to make editable,
beautiful voxel worlds? Short answer: **yes, on the GPU backend**, and nothing
in the architecture is in the way — but the stage is mostly a **performance**
stage, with a smaller amount of plumbing in front of it.

What already fits:

- **The GPU renderer is a per-pixel compute raycaster** (`scene_dda.wgsl`).
  Stereo is two cameras, or one dispatch with the eye index in `gid.z` over
  shared scene residency. There is no raster pipeline to duplicate.
- **There is already a per-pixel depth** (world-t as `f32` bits in
  `depth_buffer`, `scene_dda.wgsl:211-213`, written at `:1762`). Converted to
  projection depth it can be submitted with `XR_KHR_composition_layer_depth`,
  which lets the runtime reproject positionally — the safety net when a frame
  is late.
- **The march grid is already decoupled from the output** (RP.0:
  `render_dims()` vs `logical_dims()`, `RenderResolution::Scale`). Foveated
  rendering is the same idea with a spatially varying density, and a
  raycaster does it without VRS hardware: fewer rays in the periphery.
- **Editing, lighting and materials are in place**: incremental chunk
  refresh, `Scene::raycast` (controller pointer), destruction, water,
  sun/point/spot lights with shadows, emissive, transparency, per-grid voxel
  scale.

What does **not** carry over: the **CPU backend**. It is far too slow for
stereo at 72–90 Hz and is out of scope; XR is GPU-only, and a host without a
usable GPU gets no VR mode rather than a fallback.

## Performance budget (the headline problem)

Recorded numbers (CA perf round, NVK, RTX 3070, `860×520` = 0.447 Mpx):

| Scene | fps | rays/s |
|---|---|---|
| Decks (cutaway, heavy shadows) | ~127 | ~57 M |
| World | ~366 | ~164 M |

A Quest 3 eye is about `2064×2208` ≈ 4.56 Mpx. Two eyes at 90 Hz is
≈ **820 M rays/s** — a gap of **5× (World) to 14× (Decks)** if rendered
naively at full resolution.

Levers, roughly multiplicative:

| Lever | Approximate gain |
|---|---|
| Render scale ~0.7 | ×2 |
| Fixed foveation (no eye tracking) | ×1.5–2 |
| Eye-tracked foveation | a further ×2–3 |
| Depth reprojection, render at half rate | ×2 |
| 72 Hz instead of 90 Hz | ×1.25 |
| Proprietary NVIDIA driver / stronger GPU | ×1.5–3 |

Shadow rays are a large share of the Decks cost and are the first candidate
for caching across frames.

### Single-view resolution sweep

The [I Stand Here measurements](PORTING-PERF.md#i-stand-here-gpu-measurements-2026-12-24-landed)
used the optimized bay scene on an RTX 3070 Laptop (NVK). This separate
sweep used a symmetric desktop camera at the proposed eye aspect ratio,
20 warm-up frames and 50 measured frames. Times cover terrain and sprites
only. There was no headset, stereo dispatch or compositor in the test.

| Linear scale | Rays per view | GPU median | GPU p95 |
|---|---|---:|---:|
| 0.25 | 516×552 | 3.64 ms | 3.71 ms |
| 0.50 | 1032×1104 | 10.57 ms | 11.88 ms |
| 0.70 | 1445×1546 | 19.99 ms | 20.45 ms |
| 1.00 | 2064×2208 | 40.31 ms | 43.01 ms |

At 90 Hz both eyes share 11.11 ms. Two serial full-resolution views
would cost roughly 81 ms just for these passes. Even half scale leaves
too little time for a second eye. In XR.4, measure fixed foveation against
this sweep, budget GPU time for resolve and composition, and check central
detail and peripheral stability in motion. Keep sky uploads and simulation
once per stereo pair. Reprofile with asymmetric eye poses and the runtime's
recommended swapchain size before choosing a shipping scale.

## Engine work

1. **Asymmetric per-eye projection.** Ray generation builds a symmetric
   pinhole from `fov_y_rad` and the aspect (`scene_dda.wgsl:1725-1727`,
   `sprite_model_dda.wgsl:583`). OpenXR hands out four angles per eye
   (`XrFovf`: left/right/up/down). Replace the pair with four tangents, and
   carry the same change into picking (`pixel_ray`, `last_fov_y_rad`),
   `view_ray` / `project_point` (`roxlap-render/src/lib.rs:4682`, `:2617`) and
   the line/image overlays. A symmetric FOV must stay byte-identical.
2. **Render into an external target.** `render_scene`
   (`roxlap-gpu/src/lib.rs:1821`) acquires its own frame from the
   `wgpu::Surface` (`acquire_frame`, `:1742`) and `present` (`:2441`) presents
   it. XR needs "render into this texture view / array layer", because the
   OpenXR swapchain owns the images. Useful outside VR too (offscreen
   capture, render-to-texture).
3. **New crate `roxlap-xr`.** The `openxr` crate creates the Vulkan instance
   and device through `XR_KHR_vulkan_enable2`; wgpu adopts them via
   `wgpu-hal` (`from_hal` / `create_device_from_hal`), and each swapchain
   image is wrapped as a wgpu texture. Vulkan only — it is the one route with
   working prior art, and the only one needed on Linux. Known trap: wgpu
   prefers BGRA8 while runtimes commonly offer RGBA8, and sRGB vs linear has
   to be chosen explicitly.
4. **Depth submission.** Convert world-t to the runtime's projection depth
   and submit with `XR_KHR_composition_layer_depth`.
5. **Stereo in one pass.** One dispatch for both eyes (`gid.z` = eye) sharing
   culling, sprite visible sets and fog lookups; per-eye cameras differ only
   by the IPD offset and FOV.
6. **Foveation.** First fixed (a radial ray-density map), then eye-tracked
   (`XR_EXT_eye_gaze_interaction`). The reconstruction fill for skipped
   pixels is the design question.
7. **Shimmer / temporal stability.** In VR the head never holds still, so
   distant voxel shimmer is far more visible and more tiring than on a
   monitor. There is no TAA (RP deliberately left it out) and SSAA is
   unaffordable here. Options: TAA with depth reprojection, or LOD chosen by
   the pixel cone's width. This is the biggest risk to "beautiful".
8. **Billboards in stereo.** A card that faces each eye separately shows a
   different orientation per eye, and stereo fusion fails. Billboards must
   face the **head** (centre eye) — the view-plane modes from 0.33.0 should
   use the head's forward axis. Flat cards read poorly in stereo regardless;
   KV6 sprites are the main path for characters.
9. **HUD.** egui goes to an OpenXR **quad layer** in world space, not into
   the eye images.
10. **Voxel scale.** "Beautiful" at arm's length means voxels around 1–2 cm,
    one to two orders of magnitude more data than today's scenes. Memory,
    streaming radius and mip/LOD have to be budgeted for that before content
    is authored.

Out of scope: **WebXR**. The WebGPU–WebXR binding is still not broadly
available; revisit when it is.

## Hardware for development

The development host is NixOS; the runtime is **Monado / WiVRn** (open,
OpenXR-conformant) rather than SteamVR.

- **Start with Meta Quest 3** (~$500–600) + **WiVRn**. The best-supported
  headset on Linux (WiVRn, ALVR, Steam Link). Cheap, proven; the edit–run
  loop is "run on the PC, look in the headset over Wi-Fi".
- **Steam Frame later, for foveation work.** It has eye tracking exposed to
  developers through `XR_EXT_eye_gaze_interaction`, which is the lever that
  matters most for a raycaster, and runs SteamOS (Linux). Downsides at the
  time of writing: ~$1059+, waitlist only, and WiVRn support only since
  release 26.11 (2026-11-28), marked "initial".
- **Not recommended:** Apple Vision Pro (no OpenXR, no Vulkan); DisplayPort
  headsets with base stations, e.g. Bigscreen Beyond 2e (more expensive, more
  friction on Linux).

**Check the host before buying.** The current machine is a PRIME laptop
(RTX 3070) on **NVK**, which already had explicit-sync trouble. Two risks:

- WiVRn encodes video on the GPU, and NVK has no NVENC. A software x264
  fallback exists; Vulkan Video encode on NVK is **unverified**.
- NVK is slower than the proprietary driver.

The proprietary NVIDIA driver, or a desktop AMD GPU (VAAPI encode works out
of the box), is the more realistic VR host.

## Sub-substage roadmap (proposed)

| Stage | Scope | Gate |
|---|---|---|
| **XR.0** | Asymmetric four-tangent projection through ray generation, picking, `view_ray`/`project_point`, overlays. | Symmetric FOV byte-identical; round-trip `project_point ∘ view_ray` holds for asymmetric FOVs on both GPU paths. |
| **XR.1** | Render into an external texture view / array layer instead of the surface. | Surface path unchanged; headless render-to-texture test matches the surface output. |
| **XR.2** | `roxlap-xr`: OpenXR session, Vulkan adoption via `wgpu-hal`, swapchains, a minimal headset demo. | First image in the headset (Quest 3 + WiVRn); format/sRGB handled. |
| **XR.3** | Depth layer submission; single-pass stereo. | Runtime reprojection visibly holds when frames are dropped. |
| **XR.4** | Fixed foveation + profiling to 72/90 Hz on the World scene. | Frame time under budget at the target rate. |
| **XR.5** | Temporal stability (TAA or cone LOD). | Shimmer judged acceptable in the headset (user visual pass). |
| **XR.6** | Eye-tracked foveation; controller pointer editing via `Scene::raycast`; HUD quad layer. | Edit loop usable in VR. |

Each sub-stage stays green on `cargo test/clippy/build --workspace`; anything
that touches the desktop path must be byte-identical when XR is unused.

## Open questions

- Which host GPU and driver XR development runs on (see "Check the host").
- Target refresh rate: 72 Hz first, or 90 Hz from the start.
- Foveation reconstruction: nearest fill, bilinear, or temporal.
- TAA vs cone LOD for shimmer — possibly both.
- Target voxel size for VR content, which drives the memory budget.
- How VR relates to the game concept, which is isometric: a separate demo /
  editor mode, or a game feature.

## References

- [gfx-rs/wgpu #602 — Support for OpenXR](https://github.com/gfx-rs/wgpu/issues/602)
- [philpax/wgpu-openxr-example](https://github.com/philpax/wgpu-openxr-example) (2022, outdated but minimal)
- [matthewjberger/wgpu-example](https://github.com/matthewjberger/wgpu-example) (current; desktop VR + Quest targets)
- [SolidCraft OpenXR proposal](https://github.com/tangency-labs/solidcraft/issues/2172) (`wgpu-hal` adoption plan)
- [ArchWiki — Virtual reality](https://wiki.archlinux.org/title/Virtual_reality)
- [Monado vs SteamVR on Linux](https://everyvr.net/blog/monado-vs-steamvr)
- [PC Gamer — Steam Frame review](https://www.pcgamer.com/hardware/vr-hardware/valve-steam-frame-review/)
- [Steam Frame specs comparison](https://kimono-oyaji.com/en/steamframe-compare-en/)
