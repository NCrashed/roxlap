# roxlap-scene-demo

Interactive showcase of the [`roxlap-scene`](../roxlap-scene)
scene-graph engine: a free-flying camera over a procedurally-
generated planet surface with rotated multi-chunk voxel grids in
the sky.

## Foundry as an engine example

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --city --fresh
```

Omit `--city` for the workshop. Use `--cascade` for the aqueduct,
`--colonnade` for the temple or `--breach` for the [Sun Dam](../roxlap-fluids/README.md#sun-dam).
Press **F6** to visit Sun Dam. **F7** or `--flood` opens
[Kallipolis](../roxlap-fluids/README.md#kallipolis) at the city overlook.
Use `--dam-face --fresh` to start within reach of the dam. The [walkthrough](../roxlap-physics/README.md#walk-through-the-sun-foundry)
covers controls, saves, destruction and profiling.

| To build | Engine API | Where Foundry uses it |
| --- | --- | --- |
| A simulation on a worker thread | [`SimulationThread`](../roxlap-physics/src/simulation.rs) and [`Scene::terrain_mirror`](../roxlap-scene/src/mirror.rs) | [World and Live](examples/foundry/live.rs) |
| The same brush on terrain and moving objects | [`VoxelHit`](../roxlap-scene/src/brush.rs) from a terrain ray or `VoxelShape::pick` | [Ground selection](examples/foundry/quarry.rs) and [prop editing](examples/foundry/edit.rs) |
| Water released by a structural failure | [`FluidWorld::set_open` and `FlowWorker`](../roxlap-fluids/README.md#sun-dam) | [Sampling the dam and saving its water](examples/foundry/breach.rs) |
| A city flood with structural damage | [`Floodplain`](../roxlap-fluids/src/surge.rs) and `Destruction::apply_force` | [Surveying openings and loading piers](examples/foundry/props/city/flood/river.rs) |
| Detaching unsupported terrain after a cut | [`TerrainBrush::detach_neighbors` and `detach`](../roxlap-physics/src/chips/plan/brush.rs) | [Workshop cuts](examples/foundry/props.rs) and [pine roots](examples/foundry/props/city/trees.rs) |
| Splitting an edited body while keeping the main volume | [`VoxelVolume::apply_split` and `VolumeSplit::detached_cells`](../roxlap-physics/src/geometry/fracture.rs) | [Tile invalidation and fragments](examples/foundry/edit.rs) |
| Editing an object without replacing its whole model | [`VoxelSource`](../roxlap-scene/src/voxel_source.rs), [`VoxelTiles`](../roxlap-render/src/tiles.rs) and [`TiledSprites`](../roxlap-render/src/tiles/instances.rs) | [Strokes](examples/foundry/edit.rs) and [render updates](examples/foundry/props/presentation.rs) |
| Pulling a body by a picked corner | [`PhysicsWorld::pin_at`, `move_pin` and `joint_points`](../roxlap-physics/src/joint.rs) | [Grab and release](examples/foundry/play.rs) |
| Camera motion and frame cues | [`tour::Pose`, `ease` and `cues`](../roxlap-render/src/tour.rs) | [Workshop script](examples/foundry/tours.rs) and [festival shots](examples/foundry/props/city/arena.rs) |
| Adaptive destruction detail | [`SimulationBudget`](../roxlap-physics/src/budget.rs) | [Fragment limits and overrides](examples/foundry/props/budget.rs) |
| Verlet joints on moving voxel shapes | [`MovingSupports` and `JointContacts`](../roxlap-physics/src/supports.rs) | [Skeleton and friction](examples/foundry/props/city/people/ragdoll.rs) |
| Finishing piles outside the player radius | [`SettlingPass` and `SettlingConfig`](../roxlap-physics/src/settling.rs) | [Debris filter and extra anchor](examples/foundry/props/rubble.rs) |
| Recovering an audio output after device loss | [`output::Output` and `DeviceWorker`](../roxlap-audio/src/output.rs) | [Playback and the scene sound bank](examples/foundry/sound.rs) |
| Automatic internal resolution | [`DynamicResolution`](../roxlap-render/src/resolution.rs) | [Presets](examples/foundry/quality.rs) and [frame timing](examples/foundry/main.rs) |
| Material sounds from solver contacts | [`impact::Thresholds` and `impact::Bank`](../roxlap-audio/src/impact.rs) | [Surface mapping](examples/foundry/props/city/contacts.rs) and [playback](examples/foundry/sound/city.rs) |
| Native MP4 clips with optional game audio | [`roxlap_capture::Recorder`](../roxlap-capture/src/lib.rs) | [F10 notifications and paths](examples/foundry/recorder.rs) and [frame loop](examples/foundry/main.rs) |
| Settled fragments that become editable terrain | [`RubbleLayer::pack_next` and `RubbleBudget`](../roxlap-physics/README.md#integrating-a-pile) | [Placement rules](examples/foundry/props/rubble.rs) |

### Keeping simulation and presentation independent

Feed one completed tick's elapsed time to `SimulationBudget::observe`.
The default four pressure levels let a game choose cheaper work when the
simulation runs late. Foundry changes fragment thresholds and preserves
the fixed time step. Call `SettlingPass::start` after a collapse. Each tick,
pass eligible body states lazily to `advance` and append `anchor()` to the
next step's normal anchors while it returns `Some`.

For one-way contacts, clear `MovingSupports` once per tick and add the
before and after poses of each moving shape. Build contacts once per
skeleton and reuse them through all constraint iterations. The game
defines joint radii, maximum travel, bones and friction.

### Presenting a changing world

Create the mirror once after loading the scene. The simulation owns the
source and the publisher. The window owns the mirror. With a single grid
use `world.terrain_mirror([])?`. For two aligned layers, pass their IDs.

```rust
let (mut publisher, mut view) = world.terrain_mirror([(ground, rubble)])?;
// On the simulation thread, when a frame slot becomes available
let delta = publisher.capture(&mut world)?;
// Send the owned delta with the frame. On the window thread
view.apply(delta)?;
let render_scene = view.scene_mut();
```

Simulation queries still see two grids. Rendering visits one combined grid.
A delta replaces each affected chunk once and preserves the dirty bounds for
partial GPU refresh. Only the publisher should drain the source grid's dirty
extents. If the window skips a frame, defer capture until the next free slot.
Deliver captured changes in order. Recreate the pair after changing the grid
set or losing a nonempty delta. Water, sprites and game state travel separately.

### Editing a moving model

Keep one `VoxelTiles` per object on the simulation side. Supply a
`VoxelVolume`, a slice of `(IVec3, VoxColor)` pairs or your own `VoxelSource`.
Use a stable local pivot even when adding cells at negative coordinates.
For custom storage, implement `cells_in_box` with a spatial index to avoid
scanning the whole object after each stroke.

```rust
// At creation, pick the same pivot as the physics body.
let mut tiles = VoxelTiles::new(pivot, &materials);
// After a stroke, pass the coordinates of every added, removed or painted cell.
tiles.changed(edited_cells);
if let Some(delta) = tiles.publish(&volume, backend) {
    updates.insert(id, delta);
}
// On the render thread, keep one TiledSprites collection across frames.
sprites.apply(renderer, updates);
sprites.set_pose(renderer, id, transform);
```

Publish even before the first edit to display the initial shape. When many
objects start with the same model, pair `VoxelTiles::shared` with
`sprites.attach(renderer, id, model)`. The first edit detaches that instance.
Send each published batch in order. Use `tiles.rebuild()` after losing a batch
or replacing the volume, including when it becomes empty. Call `sprites.retain`
to remove retired IDs and `sprites.clear` before dropping the collection.

### Picking and frame timing

For terrain, call `VoxelHit::from_ray(ray, direction, transform)` with the hit
grid's transform. A picked physics shape already returns a `VoxelHit`.
Use `hit.outline(radius)` for the preview and `hit.face_cells(radius)` or
`hit.adjacent_cells(radius)` to cut or build. Coordinates are local to the
grid or volume. The game decides which cells may change and how to colour
newly exposed surfaces. Terrain editing works with `roxlap-scene` alone.

Feed elapsed frame time to `DynamicResolution::observe` after a fresh draw.
Skip cached redraws, reset timing after a pause and pass
`quality.resolution(window_height)` to the renderer. Foundry targets 60 Hz
with a 360-pixel automatic ceiling. The 450 and 540 presets and native size
are available manually. A fixed benchmark size bypasses automatic sampling.

### Recording gameplay

Add `roxlap-capture` to a native game and put FFmpeg with `libx264` on
`PATH`. Keep one `Recorder` in the window state. Choose the output size
once. Changes to the renderer's resolution are letterboxed to fit the clip.

For a custom audio backend enable `roxlap-audio/capture` and
`roxlap-capture/audio`. Split `MixTap::new()` into the device tap and host
control. In each output callback call `tap.buffer(sample_rate)` and push
the final stereo pairs into that writer before sample conversion.
Use `control.capture()` inside `recorder.toggle(|| ...)` to attach the
reader via `options.with_audio(mix)`. The callback never waits for FFmpeg.
If a screenshot needs the renderer's one readback slot, skip requesting a
video frame on that draw.

```rust
let mut options = RecordingOptions::new("clips", (1280, 720));
options.prefix = "replay".into();
options.fps = 60;
recorder.start(options)?;

// Every draw, including while a previous clip is finishing
if let Some(result) = recorder.poll() {
    println!("Saved {}", result?.display());
}
recorder.request_frame(renderer);
draw_and_present(renderer);
recorder.submit_frame(renderer);
```

For Kira enable both `roxlap-audio/kira` and `roxlap-capture/audio`. Call
`options.with_audio(mix)` before starting with a fresh reader from
`KiraAudio::capture_mix()`. The tap records the game
mix without microphone or system audio. A silent recording needs no audio
device. The capture slot belongs to the recorder between the two frame calls.
Call `recorder.stop()` on the second key press and keep polling until the
worker returns the path or an error. On exit, call `recorder.finish()` to
join a pending encode and collect its result. See the [F10 walkthrough](../roxlap-physics/README.md#record-live-gameplay)
for file locations and encoder requirements.

### Running the scenarios

[Gameplay](examples/foundry/play.rs) owns scene selection, input, budgets
and the order of simulation steps. Its [scenario tests](examples/foundry/play/tests)
exercise the workshop, city, structures, damage and persistence. For example,
run the city scenarios without a window with the following command.

```sh
cargo test --release -p roxlap-scene-demo --example foundry -- play::tests::city
```

## Vision (full-power demo)

Once the scene-graph stage closes (S7 in
[`PORTING-SCENE.md`](../../docs/porting/PORTING-SCENE.md)) the demo will
showcase every load-bearing capability of the engine:

- **Streamed planet surface** — effectively infinite procedural
  terrain (Worley + Perlin), grass / dirt / stone material based
  on slope and depth, hills, valleys, caves. Chunks load and
  evict around the camera.
- **Rotated, moving ships** — multi-chunk voxel grids in the sky,
  each with its own `DQuat` orientation. Ships drift, rotate,
  and approach the planet; the per-grid raycast composes them
  into the same framebuffer as the planet.
- **LOD spectrum** — flying from inside a ship corridor (1 m
  voxel detail) out to orbital altitude (planet rendered as a
  far-LOD billboard / sphere proxy) without a render-path break.
- **Composition correctness** — overlapping grids depth-merge
  correctly, including ship-on-planet shadows along occlusion
  seams.

## Demo evolution

The demo grows alongside the scene-graph substages — each
landed substage unlocks the next slice of the showcase. The
table also serves as the milestone gate: each row's "demo
delta" lands in the same commit / PR as the underlying
scene-graph work.

| Substage   | Status   | Demo capability                                                                                                         |
|------------|----------|-------------------------------------------------------------------------------------------------------------------------|
| **S3.x**   | landed   | 2 single-chunk axis-aligned grids: 128² hilly ground patch + 128³ ship hull. WASD + mouse-look free-fly camera.         |
| **S4.0**   | landed   | Ground extends to **2×1×1 chunks** (256×128×256) via the per-grid combined-world stitch (Approach C). Cross-chunk seam validated. |
| **S4.1**   | landed   | Ground extends to **32×32×1 chunks** (4096×4096×256). Terrain builder switched to batched `set_spans` per chunk (~150× fewer edit calls). ~7 s startup. |
| **S4.2**   | landed   | Ship grows to **4×6×1 chunks** centred on the ship grid origin (saucer ~220×350×12 voxels). Vspan-batched per chunk; multi-chunk axis-aligned validation alongside the planet-scale ground. |
| **S4.3**   | next     | Vertical-stack validation test — a 1×1×8 chunk grid (256-tall column world) per `PORTING-SCENE.md` § S4 acceptance criterion. Closes the S4 substage. |
| **S5**     | after S4 | Ship picks up an arbitrary `DQuat` orientation (default 45°/45°/45° pitch/yaw/roll). Camera math handles rotation.      |
| **S6**     | after S5 | LOD switching: ground renders as billboard at far distance, coarse-mip mid-range, full voxel close. Two ships at LOD-mid. |
| **S7**     | after S6 | Ground generates on demand from the camera; flying past the loaded radius streams new chunks in / evicts old.          |
| **S+**     | wishlist | Multiple planets with biome variation; ship physics; in-ship walking; planet-to-planet travel.                          |

The current S3.x scaffold isn't the final showcase — it's the
**vertical slice** that wires the scene-graph API end-to-end
through a real winit window so each substage's progress can be
seen and felt without standing up a new binary every time.

## Build + run

```sh
cargo run --release -p roxlap-scene-demo
```

`--release` matters: the per-pixel scan loops are too slow in
debug for an interactive frame rate.

## Scenes

The demo is a thin host driving one **scene** at a time, each a
focused showcase of one engine feature cluster. Press `Tab` to
open the scene menu and click a scene to switch; switching resets
all sprite / clip / character layers and snaps the camera to the
scene's start pose.

| Scene          | Showcases                                                                                  |
|----------------|--------------------------------------------------------------------------------------------|
| **World**      | Streaming hills + a rotating ship, flown with collision; chunk streaming, multi-grid composition, LOD billboards. `R` ship spin · `B` LOD billboards · `T` streaming telemetry. |
| **Sprites**    | A green/red `coco` field, a shoot-to-carve dense blob, and a streaming sprite ring. Left-click shoots the blob · `G` carves the red model's next layer. |
| **Animation**  | A KFA `animsprite`-driven swinging arm + a flame-clip character (RKC v3 attachment runtime). Both animate on their own. |
| **Lighting**   | Runtime dynamic lighting (**GPU-only**): a sweeping coloured sun casting hard shadows + three orbiting coloured point lights (two shadow-casting) over a pillared floor. `P` pause sun · `K` sun shadows · `L` point lights. |
| **Picking**    | Top-down `view_ray` / `pick` (screen→world): a ground-plane cursor + left-click drops a marker at the picked surface voxel. |
| **Primitives** | Depth-tested debug-line gizmos (`draw_lines`) + a 2D reference quad (`draw_images`); left-click runs the `pick_image` eyedropper. |
| [**Thermae**](../roxlap-fluids/README.md) | `1` heat · `2` coast · `3` freeze · `4` steam pump (`I` spray, `L` load) · `B` brake or lock · [`5` water](../roxlap-fluids/README.md#water-and-steam) (`G` sluice, `V` valve, `U` pump, `C` cool, `F` flue, `F5` save, `F9` load) · `H` fire · `P` pause · `R` reset. |
| [**Cascades**](../roxlap-fluids/README.md#cascades) | Breach the dam with `X`, brace the store with `G` and follow floating crates with `F`. |
| [**Estuary**](../roxlap-fluids/README.md#estuary) | Dig or build with the mouse, breach the lock with `X`, travel with `C`, pause with `P`, save or load with `F5` / `F9`, reset with `R`. |
| [**Ballast**](../roxlap-fluids/README.md#ballast) | Lower or raise the piston with `X`, drop the crate with `B`, switch views with `C`, pause with `P`, reset with `R`. |
| [**Junction**](../roxlap-fluids/README.md#junction) | Toggle the left and right branches with `1` and `2`, the bypass with `3` and the inlet with `X`. Switch the return pumps with `U`, view with `C`, pause with `P`, reset with `R`. |
| [**Forge**](../roxlap-fluids/README.md#forge) | Toggle the door with `E`, chimney damper with `F`, hearth with `H` and wind with `G`. Quench the iron with `V`, breach the roof with `B` or the wall with `X`. Cycle views with `C`, pause with `P`, reset with `R`. |
| [**Hourglass**](../roxlap-fluids/README.md#hourglass) | Flip with `X`, close the shutter with `0`, select aperture with `1`–`3`, toggle glass with `G`, cycle views with `C`, pause with `P`, reset with `R`. |
| **Empty**      | A blank world (sky only) — the minimal `DemoScene`.                                         |

Each scene's specific controls show in the on-screen HUD (`F1`).

## Controls

Global (host-owned) controls, available in every scene:

| Input                 | Action                                                                            |
|-----------------------|-----------------------------------------------------------------------------------|
| `Tab`                 | Open / close the scene menu                                                       |
| `F1`                  | Toggle the HUD (backend, FPS, camera, active scene + its controls)               |
| Click in window       | Grab cursor (mouse-look active); a grabbed click is forwarded to the scene        |
| `Esc`                 | Close the menu, else release the cursor, else close the window                    |
| `W` / `A` / `S` / `D` | Forward / strafe-left / back / strafe-right (camera frame)                        |
| `Space` / `LShift`    | Up / down (world frame, voxlap convention `−z` / `+z`)                            |
| `LCtrl`               | Hold for 4× speed                                                                 |
| Mouse                 | Look around (yaw + pitch)                                                         |
| `+` / `-`             | Increase / decrease scan distance by 64 voxels (64..1024). Larger values showcase multi-mip's distant-LOD pixel band; smaller values cap mip-0 work for low-end CPUs. |

The camera collides with solid voxels (per-axis sliding, ±0.3
voxel skin) so you can't fly through the ground or the ship's
hull. World-bounded scenes still let the camera escape past the
chunk edges since out-of-grid positions count as air.

Lighting is voxlap's **lightmode 1** directional sun bake — surface
normals are shaded `(tp.y * 0.5 + tp.z) * 64 + 103.5` clamped to
`[0, 255]`. Baked into each chunk's slab alpha bytes once at
scene-build time; no per-frame light cost.

## Where the code lives

- `src/host.rs` — the thin host: winit `ApplicationHandler`, the
  [`SceneRenderer`] (CPU or GPU backend), the shared fly-camera +
  mouse-look, the egui HUD + scene menu, FPS, and the active
  `Box<dyn DemoScene>` + scene registry.
- `src/scene_api.rs` — the `DemoScene` trait every scene
  implements, the `SceneCtx` handed to it each frame, the
  `CameraRig`, and the shared `opticast_settings` / `frame_params`
  helpers.
- `src/scenes/` — one module per scene (`world`, `sprites`,
  `animation`, `picking`, `primitives`, `empty`); each owns its
  world content + per-scene update / input / render / overlays.
- `src/main.rs` — content helpers reused across scenes
  (`build_sprites`, `CarveTarget`, `Spinner`, `build_kfa`,
  `flame_character`, the debug-line / image / pick primitives) +
  `fn main` (hands off to [`host::Host`]).
- `src/scene.rs` — `build_demo()` (the World scene's streaming
  terrain + ship) and the streaming bake tracker.
- `src/terrain.rs` / `src/ship.rs` — terrain heightmap → chunk
  voxels and the ship hull geometry.

[`Scene`]: ../roxlap-scene/src/lib.rs
[`roxlap_scene::render::render_scene_composed`]: ../roxlap-scene/src/render.rs
