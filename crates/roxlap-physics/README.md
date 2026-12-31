# roxlap-physics

Optional native rigid bodies for `roxlap-scene`, using Rapier 3D f64. The host
provides a list of world-space spheres every tick. Their union determines which
terrain chunks to build and which bodies can move. A dedicated thread loads
archive pages and merges solid voxel runs into boxes. By default a chunk
with geometry has one static compound collider. For frequent local cuts,
use [paged terrain](#chipping-static-terrain). Empty results are cached too.

## Walk through the Sun Foundry

See the [Foundry API guide](../roxlap-scene-demo/README.md#foundry-as-an-engine-example)
for terrain updates across threads, editing brushes and dynamic resolution.

[![A growing crate and a bridge plank split into separate bodies](../../docs/gallery/foundry.gif)](../../docs/gallery/foundry.png)

```sh
cargo run --release -p roxlap-scene-demo --example foundry
```

Press **F2** for the [Solar Aqueduct](#cascading-failure-at-the-solar-aqueduct),
**F3** for the [Court of the Sun](#secondary-impacts-in-the-court-of-the-sun),
**F4** for [Helios](#helios-on-the-coast), **F6** for the
[Sun Dam](../roxlap-fluids/README.md#sun-dam) or **F7** for
[Kallipolis](../roxlap-fluids/README.md#kallipolis).
Press the same key again to return to the Foundry. Switching opens the
destination's own save, or its original scene if you have never saved there.
**F5** saves your work. **F9** reloads it. **R** restarts the current scene
and leaves its file alone. [Save locations and controls](#saving-destruction).

Click to look around. Aim at the bell on the left and press **Q**.
The clapper swings inside the hollow shell. Each impact produces a
synthesized strike with a strength-dependent volume.
Turn right at spawn to find the blue glass and sandstone panels. Aim
near the centre. A light iron ball shatters the glass and bounces off
the stone. Try a heavy shot at the stone, then grab one of the pieces.
Turn left at spawn to find the quarry arch. **Right-click** the orange
pillar to chip away sandstone. Aim at the hanging iron ball and press
**Q** once. It swings back into the granite pillar. Try a heavy shot at the
granite or the wooden supports under the bridge cables.

Press **B** at the starting point to fire eight charges together. Watch the
bridge drop, then press **R**, turn left and repeat to see the loaded quarry
arch and bell frame come down. Both pendulums stay attached to their
respective beams. The bridge loses its suspension and end hinges. You can
grab and carve the fallen pieces.

Grab the top crate by a corner, lift it and let it drop.
Walk across the twelve planks and aim near the brass handle to open the gate.
In the courtyard beyond, press **F** to release the weight from
the last link. The beam throws the crate on its opposite end. Every movement
comes from the same collision world, including the 72 kg walker.

| Input | Action |
|---|---|
| WASD, mouse or arrows, Space | Walk, look, jump |
| Hold left mouse | Grab a point up to 5 m away and drag it with a spring. Release to drop |
| Right mouse, Shift + right mouse | Fire a light or heavy ball outside edit mode. Each shot replaces the last ball |
| Mouse wheel | Scroll up to pull closer, down to extend the spring target |
| E, Q | Push or pull once at the point under the reticle |
| V | Switch between handling props and cutting terrain or editing props |
| Left / right mouse in edit mode | Carve / build one layer. Building applies to props only. Hold to repeat |
| Wheel in edit mode | Select a 1×1, 3×3 or 5×5 brush. The aqueduct, dam, temple and city also offer 7×7 |
| B | Blast the Foundry supports or notch the centre pier of the aqueduct or dam |
| F | Release the weight in the rear courtyard |
| F5, F9 | Save the current scene, load its last save |
| F10 | Start or stop recording gameplay with game audio to MP4 |
| R | Reset the scene in memory. Press F5 afterwards to replace its save |
| − / +, 0 | Choose and hold a render resolution, resume automatic adjustment |
| L | Toggle sun shadows |
| H, Tab, Esc | Toggle HUD, toggle pointer capture, quit |

Foundry enables spatial playback by default. Linux builds need ALSA
development headers (`libasound2-dev` on Debian or Ubuntu, included in
`nix develop`). The original `--features audio` command still works.
Use `--no-default-features` to build without playback or append `-- --mute`
to skip opening the device. Offline tours, captures and benchmarks also
skip the device.

Look for `Foundry audio ready` on stderr. If the default output is
unavailable, Foundry keeps running and retries in the background with
a delay that grows from 100 ms to 4 s. Strike the bell again after the
device connects. Impacts during an outage are discarded.

The [interactive host](../roxlap-scene-demo/examples/foundry/) keeps the window
and renderer dependencies out of the physics crate. It renders moving parts as
posed KV6 instances. One collision grid holds the masonry. The title shows
measured FPS, internal resolution and **Auto** or **Fixed** mode. GPU rendering
starts at 360 pixels high on discrete GPUs and 180 on low-power GPUs.
After two slow half-second samples, Auto reduces the scene resolution to
fit the measured frame time. A sample is slow if the average exceeds 21 ms,
or if it exceeds 18 ms and at least three frames take 40 ms or more.
Auto raises detail one step at a time after at least 2.5 seconds of spare
capacity. The automatic steps are 180, 216, 270 and 360 pixels high.
The HUD stays at window resolution and shadows stay on.

Use `-- --fixed-resolution` to hold the starting preset, `-- --native` for
window resolution, or `-- --no-shadows` to skip direct sun shadows.
`-- --cpu` forces software rendering, initially fixed at 180p with shadows off.
Manual **−** and **+** also allow 450p, 540p and native resolution.
Press **0** to resume Auto.

For a stationary camera and an unchanged scene, Foundry can reuse the
last GPU colour and depth while updating the HUD and simulation. The title
shows how many presentations reused the scene in the last sample. Only the
interactive loop limits these idle refreshes to 120 Hz. Auto
samples only newly rendered views. Motion, edits, changing shadows or
resolution, and moving debris require a fresh frame.

### Saving destruction

Press **F5** after making a cut or during a collapse. Wait for **Saved** in
the HUD. Close the window and run Foundry again with no scene flag to resume
the most recently saved location. **F9** discards current changes and reloads
the slot for the scene you are in. Closing the window or switching scenes
does not save unsaved changes. Closing just after **F5** waits for the write.

Each location has one file. Use `--foundry` for `workshop.rxsave`, `--cascade`
for `aqueduct.rxsave`, `--breach` for `breach.rxsave`, `--temple` for `temple.rxsave`,
`--city` for `city.rxsave` or `--flood` for `kallipolis.rxsave`.
The `--flood-street`, `--dam-face` and `--flood-lake` starts share the port file.
Version 5 stores the direction and last two positions of each evacuee.
Version 4 runners resume at their last westward step. Version 3 starts
residents on their original routes. Existing saves preserve the old
aqueduct geometry and damage. Use `--fresh` to see the new masonry.
The `--colonnade`, `--gate` and `--collapse` starting views share the temple file.
Automatic resume
keeps the saved temple preset. A scene flag selects the respawn preset
while the camera resumes at the saved position. Add `--fresh`
to skip automatic loading at launch. **F9** still works. Benchmarks, captures
and tours always start from the original scene.

The directory is `$XDG_DATA_HOME/roxlap/foundry` on Linux (by default
`~/.local/share/roxlap/foundry`), `%LOCALAPPDATA%/roxlap/foundry` on Windows
and `~/Library/Application Support/roxlap/foundry` on macOS. To isolate
a test run, choose a directory and use it again on the next launch.

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --temple --fresh --save-dir=./court-test
cargo run --release -p roxlap-scene-demo --example foundry -- --save-dir=./court-test
```

A save includes the player's position and view, terrain cuts, damage to
masonry, pending temple cuts, edited props, surviving mechanisms, moving
fragments and settled piles. The simulation rebuilds support paths and
colliders on load. Shots, mouse springs, dust, transient contact forces
and unfinished fracture jobs are discarded. The next impacts may differ
from a continuous run. Leave rubble enabled for saves with a pile layer.

Foundry reads earlier saves. The next **F5** writes version 7 for Helios
and version 3 for the other scenes. A version 7 city save includes the
pressure field, partially accumulated loads and queued forces. An eruption
already in progress in an older save finishes with its original charges.
Keep a backup if you plan to use an older binary.
Terrain is stored in independent chunks. A second save in the same scene
skips capturing unchanged chunks. After a reload, the first save compares
the captured bytes against records in the slot. Identical records for
props, rubble and damage can also be reused.

The simulation captures the changed terrain, damage and dynamic objects
after a completed tick. Capturing a large pile or many moving props can
still take time. A worker encodes voxel pages, verifies reused data,
appends changed records and syncs the new index before switching one of
two commit pointers. An interrupted append leaves the previous index
readable. Old data is compacted into a new file once the payload area
exceeds twice the live data plus 1 MiB. The first save, upgrades and
compactions use a temporary file next to the destination.

A failed **F9** keeps the current scene. At launch a failed load starts a
clean scene and leaves the original file in place. Check stderr for the
path and error before saving over it.

#### Checkpoints in a host

See [Foundry's save order](../roxlap-scene-demo/examples/foundry/play/save.rs)
and [body and link mapping](../roxlap-scene-demo/examples/foundry/props/save.rs).

1. Keep a [checkpoint::Journal](src/checkpoint/journal.rs) per save queue.
   Call `begin(path)` at a tick boundary. Write a host version, scene
   identity and `out.write_scene(&scene, |id| id == ground)?`. Omitting
   the rubble grid avoids duplicating the pile records. Direct VXL edits
   must bump chunk versions. For structures use `Destruction::save_damage`
   or `Masonry::save_damage` for individual models in a stable order.
2. Finish releasing cut stones. Save the [rubble layer](src/chips/rubble/streaming/save.rs)
   and the [editable bodies](src/debris/save.rs) with `PhysicsWorld::save_voxels`.
   Pass the same ordered body IDs to [`save_joints`](src/joint/save.rs).
   Encode gameplay roles as indices into the returned joint list.
3. Save the cold `DebrisStream` with stable tags. Submit the writer with
   `journal.submit(out, callback)?`. The callback receives the write
   result and record counts on the worker thread. Drop the writer to
   abort before submission. Each record has a CRC and a 256 MiB limit.
   For a synchronous linear file use `Writer::create` and `Writer::commit`.
4. Read the records in order, using `Reader::read_scene` for the terrain.
   Restore materials and register the same domains in order. Rebuild masonry from
   the saved terrain before calling `load_damage`. Enable streaming on the
   empty layer before loading to keep far deposits on disk. Use fresh body
   IDs in file order for `load_joints`. Publish the candidate only after
   `Reader::finish` succeeds. Discard it on any error.

### Parallel destruction

Foundry prepares independent structural calculations, terrain cuts and large
body fractures on a shared pool. It chooses one to four workers, leaving two
logical CPUs available for simulation and drawing when possible. To tune
the pool and the shared limit on published edits, run

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --collapse --fresh --destruction-workers=4 --destruction-commits=2
```

Press **X**. Use `--bench-demolition` for the same collapse without the
window. The report includes peak simultaneous jobs, the largest queue and
number of outstanding cuts seen at a tick boundary, and peak commits per
tick. Compare with `--destruction-workers=1 --destruction-commits=1`.
Changing preparation order can change later collisions. For a fixed amount
of work, the following measurement solves eight copies of the same colonnade
on one and four workers, verifying the bearing and loose cell counts.

```sh
cargo test --release -p roxlap-scene-demo --example foundry benchmark_parallel_colonnades -- --ignored --nocapture
```

In a host, configure the [pool](src/worker.rs) before submitting work.

```rust,ignore
world.set_destruction_workers(4)?;
world.set_destruction_commit_limit(2);
let load = world.destruction_stats();
```

The library defaults to one worker and unlimited commits for compatibility.
The lazy pool accepts 1–32 threads. Ordinary work, including running jobs,
has a capacity of twice the worker count. One extra queued slot is reserved
for `prepare_async(...).prioritized()`. Player and ordinary queues alternate
when both are occupied. Overflow stays with its handle. Continue polling
every handle, including on quiet ticks. Keep the number of handles bounded
to control snapshot memory.

The simulation thread publishes complete cuts. `AsyncDemolition` and
`AsyncFracture` share the limit, renewed on each successful `step` or
`step_with_impacts`. Ready results wait in their channels when the allowance
runs out. Geometry and handle validity are checked again before installation.
A limit of zero in the library pauses publication. Masonry analysis consumes
no edit slots. Synchronous impact attempts still use `FractureBudget`.
Count limits cannot bound the duration of a single very large edit.

### Running physics on a separate thread

Interactive Foundry runs Rapier, terrain edits, fracture and structural loads
on a dedicated thread with fixed 1/60 s steps. Mouse look, audio and
rendering stay on the window thread. The window interpolates the eye and
body poses together over the observed time per simulation step, bounded
between one tick and 100 ms. It never extrapolates beyond a completed pose.

Foundry uses [`SimulationThread::spawn_coalescing`](src/simulation.rs) so
a slow collapse can take fewer world steps per second while the player
keeps walking and jumping at wall-clock speed. Each successful tick runs
the full solver once, including jump input, pushes, bridge loading and
other two-way contacts. Call [`PhysicsWorld::drive_walker`](src/walker.rs)
before each step. A grounded capsule at rest grips stair edges. Movement
or a jump releases that grip. Before applying damage, the host passes missed
periods to [`PhysicsWorld::catch_up_walker`](src/walker.rs). A local Rapier
simulation advances the upright capsule at the same fixed step with the
same gravity, horizontal acceleration and continuous collision detection.
It shares nearby shapes and holds them at their last solved poses.
A moving plank or falling stone can react again on the next world step.
New movement input takes effect at a world step. Mouse look remains local.

The host caps the total at 250 ms of movement per update and drops extra
periods if terrain in the swept region is still loading. Blocked attempts
never spend the same movement twice. For a reproducible check during an
active collapse, the following test supplies ten world ticks for one second
of running and jumping on the entrance landing.

```sh
cargo test --release -p roxlap-scene-demo --example foundry run_across_the_landing -- --nocapture
```

To use the standard fixed-step loop in a native host, implement
[`Simulation`](src/simulation.rs) and pass its owned state to
`SimulationThread::spawn`. Use `submit` for the latest movement axes and
ordered actions. Each `step` receives only new input, including when it
retries a blocked terrain step. Return `Ok(false)` without charging a tick
and retain unconsumed controls. Poll `try_take` from the rendering loop.
A single slot holds the next completed snapshot. When full, the worker
continues stepping and defers the next snapshot, so accumulate edits until
`snapshot` is called. Dropping the handle stops and joins the worker.

[Foundry’s adapter](../roxlap-scene-demo/examples/foundry/live.rs) keeps
a compact render copy of its fixed terrain grids. It publishes only changed
chunks with their dirty bounds, alongside changed sprite pages and current
poses. This costs additional host memory for resident terrain. A streaming
host also needs to convey chunk installation and eviction.

From a graphical session, append `-- --bench` for 300 fixed ticks with the
bell in motion, then a window benchmark with five warm-up frames, an extra
1.3 seconds of warm-up in Auto mode and 24 timed frames. Physics timings
include movement, queries and terrain selection.
Frame timing includes the HUD, presentation and a final GPU wait. For a
full-resolution still use `-- --capture` (`foundry.png`). The optional
`-- --tour NEW_DIRECTORY` records a reproducible 30 fps sequence of PNGs.
It advances the same controls by two completed physics ticks per frame.
The tour also writes `bell.f32le`, the dry mono strikes at 48 kHz, aligned
to the physics ticks even on a machine without an audio device.
Readback and PNG encoding make this slower than live play.

## Editing moving objects

Press **V** and aim at a crate. The outline shows the selected face and
brush size. Build a jade handle, carve through the wood, then switch back
with **V** and drag the new handle. The other crates keep their original
geometry. **R** restores the scene. The brush acts on solid props, including
the bell and its clapper. Aim at the landscape to carve it with the left
button. The drawn ropes have no voxels of their own.

### Cutting the bridge supports

Stand on the bank near one of the four wooden posts. Aim below its cable
and above its iron foot. Press **V**, scroll up to the 5×5 brush and hold
the left button. Move across the post to cut the remaining fibres. Each
end hinge needs both posts and both bearing seats. Severing a post
releases its rope and that end hinge. The other rope catches the deck.
Cut the second post on the same bank to drop the deck farther.

### Cutting the bell frame

Cut across both wooden uprights below the gold bands. The complete frame
comes down with the bell still tied to the iron hanger. Cut through the
hanger to separate it from the beam, or carve away the pin itself to drop
the bell. The clapper stays attached to the shell.

Foundry checks the six face neighbours of the removed cells. A detached
island of up to 12,288 solid voxels becomes an editable body. Larger
components stay in the terrain to bound the search per component. This is
a budget for this example. The underlying scene edits still cross chunk
boundaries. Terrain cuts invalidate rendering and physics through the
grid's normal edit API. The example tracks the mounting cells of the
bridge, bell, gate, hammer and balance in its single landscape grid.

Try cutting all the way across a plank in the middle of the bridge.
The last connecting voxel matters. Once the wood separates, each piece
moves independently and can be grabbed or cut again. Each wide bridge
hinge needs both of its fasteners on the same piece. A longitudinal cut
can leave one hinge on either side. A crosscut between the two iron
straps releases the hinges. Cables stay on whichever piece retains the pin.

Each prop has a `VoxelVolume` that stores only occupied cells, including
the interior. Start with `VoxelVolume::default()` or import all chunks of
a small prop with `VoxelVolume::from_grid(&grid)`. The coordinates are
signed and local to the prop. Growing through zero or past a chunk edge
leaves the pivot, existing cells and joint coordinates in place.

Bake the initial shape with `volume.bake(pivot, scale)`. Aim with
`shape.pick`, then call `volume.set_voxel(hit.cell, None)` to carve or
`volume.set_voxel(hit.cell + hit.normal, Some(color))` to build. Foundry
keeps at least one voxel. Reset or exit discards edits. The gate, hollow bell and
breakable panels start with detailed colliders. Other props switch from simple colliders
on the first edit.

Untouched crates share a compact model. After the first edit, the CPU and
GPU renderers draw occupied 32³ regions as separate KV6 instances under
the same body transform. Subsequent strokes update only touched regions.
A split rebuilds the affected pieces. Empty regions release their instances.
The renderer reuses available model slots within the batch and releases
the rest. See [editing a moving model](../roxlap-scene-demo/README.md#editing-a-moving-model)
for the worker and render calls.

### Detaching terrain with a brush

Use [`TerrainBrush`](src/chips/plan/brush.rs) for small synchronous edits.
The brush uses the source grid's coordinates for colours and material IDs,
including buried cells. A cut returns only the solid cells it removed.
You can hand the cut to a structural solver or check the surviving neighbours.

```rust
use roxlap_physics::TerrainBrush;

let brush = TerrainBrush::new(id, &materials);
let removed = brush.cut(grid, hit, radius);
let supported = |p: glam::IVec3| p.z >= foundation_z;
for piece in brush.detach_neighbors(grid, &removed, 12_288, supported) {
    let (origin, volume) = piece.to_volume(pivot);
    // Place the body's local pivot at origin using grid.transform.
}
```

For a single known point after an external edit, use
`brush.detach(grid, seed, limit, supported)`. A tree can use a different
support depth for each root ball. The predicate sees only solid cells.
The inclusive limit applies separately to each face-connected island.
Zero disables detachment. A search that hits a support or exceeds the
limit leaves the whole component in place. All released islands from one
call share a single grid edit.

This path reads grid occupancy directly, including the last layer of each
chunk. Archive reads can block and collision follows the usual terrain
refresh. Use [`TerrainDemolition`](src/chips/plan/demolition.rs) for staged
reads, a shared visit budget and immediate collision updates.

### Updating the physics world

Call `PhysicsWorld::rebuild_volume(body, &volume, pivot, scale, kg_per_cell)`
once per stroke. Use the original mass divided by the original occupied
cell count for constant density. Keep the volume between strokes so its
collision cache survives.

Apply the returned pieces to the same edited volume once, before the next
edit. The retained body keeps its local coordinates. Only separated volumes
are copied. Include their former cells when refreshing the source model.

```rust
let pieces = world.rebuild_volume(body, &volume, pivot, scale, kg_per_cell)?;
let split = volume.apply_split(pieces).expect("successful rebuild has a body");
tiles.changed(edited.iter().copied().chain(split.detached_cells()));
shape = split.retained.shape;
for (piece, cells) in split.fragments {
    // Register the new cells and piece.shape under the live piece.body.
}
```

For a synchronous impact use `volume.apply_split(cut.pieces)` and
`cut.removed` in place of `edited`. With `fracture_async` the worker
already prepares each piece separately.

When a tile disappears, its GPU voxel slot becomes available immediately.
Foundry lets individual buffers reclaim holes when they run out of room.
Growing the three voxel buffers moves existing models on the GPU and
uploads just the new models. This keeps settling debris from triggering
repeated full uploads on the render thread.

Physics uses 16³ pages independently of the 32³ render tiles. Each page
keeps one compound collider per face-connected solid. A cut or addition
invalidates only the pages whose occupancy changed. A colour change keeps
all geometry. Changing the pivot or scale invalidates every page.

After each stroke the engine joins matching cells across page faces and
updates mass and inertia. Edge and corner touches keep pieces separate.
Unchanged colliders on the same body keep their handles and contacts.
The connectivity pass still visits the occupied pages and their boundary
runs. Splitting a body also copies the cells of each new piece. Large
static structures are best kept in the streamed terrain.

To measure the physics cost of repeatedly carving and replacing one cell
on solid cubes, run the timing probe in release mode. It excludes the
first bake, the simulation step and rendering.

```sh
cargo test --release -p roxlap-physics --test growth -- --ignored --nocapture
```

* The first `VoxelPiece` is the largest by cell count and keeps `body`.
  Ties follow the first occupied cell in (y, x, z) order.
* Each part has its own body, colliders, mass and inertia. The pivot stays
  in the original coordinates and each centre of mass inherits the
  velocity it had on the spinning object.
* A joint stays with the piece nearest its local anchor. It breaks when
  the closest remaining solid is over a quarter cell away.
  Query `joint_attachments` with the original joint ID to update a visual
  cable or to detect a broken attachment.

For a fixed single VXL chunk, `PhysicsWorld::rebuild_voxels` and
`piece.to_chunk(source)` retain the original chunk and bedrock semantics.
`PhysicsWorld::set_voxel_shape` remains available for an intentionally
rigid compound with fixed attachments. Scene queries update
on the next completed physics step.

## Breaking a prop on impact

A solid cell has a physical material ID (a `u8`) independent of its colour
and render material. New cells and imported grids start at 0. Assign
`volume.fill_material(id)` to tag the whole solid, including buried cells,
or use `volume.set_material(cell, id)` to mix materials. Repainting and
`piece.to_volume` preserve IDs. A lookup returning `None` protects that
material. Foundry leaves new jade brush strokes unbreakable.

Keep an `Impacts::default()` buffer and use `world.step_with_impacts(&scene,
&anchors, &mut impacts)` in place of `step`. After each successful step,
call `fracture_volume` once per breakable body with its current shape,
original density and `impacts.as_slice()`. The ordinary `step` path skips
contact sampling. A streaming stall clears the buffer.

```rust
use glam::IVec3;
use roxlap_physics::{Crack, FractureMaterial, patterns};

// A straight slot through the struck face, widening on harder impacts.
fn slot(crack: &Crack, d: IVec3) -> bool {
    d.x == 0 || (crack.hit.impulse >= 2. * crack.threshold && d.x.abs() == 1)
}

fn rule(id: u8) -> Option<FractureMaterial<'static>> {
    let (threshold, pattern): (f64, &'static dyn Fn(&Crack, IVec3) -> bool) = match id {
        1 => (2., &patterns::glass),
        2 => (18., &patterns::stone),
        3 => (6., &slot),
        _ => return None,
    };
    Some(FractureMaterial { threshold, radius: 32, pattern })
}
```

The contact normal points out of the body. Mask coordinates start at
the struck cell, with X and Y in the face and +Z going into the solid.
The callback can also capture a stencil or use the local hit point and
impulse. A true result removes a matching cell within the radius on each
axis. A protected vein can keep the sides connected. Empty cuts and cuts
that would erase the whole body are ignored.

Thresholds use normal impulse **per contact point** in N·s. The strongest
point meeting its own threshold wins for each body in a tick. The default
minimum approach speed of 0.5 m/s filters resting loads. Use `Impacts::new`
to tune it. A moving pair yields an event on each body. For terrain
hits the prop receives an `Impact` and the grid receives a separate
`TerrainImpact`. Each side can have its own fracture rule.

`world.fracture_volume(id, &mut volume, &shape, kg_per_cell,
impacts.as_slice(), rule)?` returns `None` or the contact, removed cells
and live pieces. Apply the same volume and sprite update as after a manual
cut. The [Foundry example](../roxlap-scene-demo/examples/foundry/props/targets.rs)
lets pieces break again and skips automatic cuts below 96 cells. The
[contact tests](tests/impact.rs) also show how to capture a custom mask.

### Limiting chain reactions

[`FractureQueue`](src/damage/queue.rs) spreads bursts of impacts across
successful physics ticks. Keep one queue per world. Call `next_batch`
even on quiet ticks so pending contacts can run. Supply a lookup from
live body IDs to their current volume and baked shape. Return `None` for
unloaded or ineligible bodies.

```rust
// targets maps BodyId to a prop with grid, shape and kg_per_cell.
// Keep queue and budget across ticks. Select before changing any bodies.
let batch = queue.next_batch(
    impacts.as_slice(),
    |id| targets.get(&id).map(|p| (&p.grid, &p.shape)),
    rule,
    budget,
);
for hit in batch {
    let prop = targets.get_mut(&hit.body).unwrap();
    let cut = world.fracture_volume(
        hit.body, &mut prop.grid, &prop.shape, prop.kg_per_cell, &[hit], rule,
    )?;
    // Install each surviving piece in the host, as for a manual cut.
}
```

Only contacts that meet the struck material's threshold enter the queue.
Each body keeps its place and its strongest qualifying hit. The latest
contact wins ties. Contact coordinates are body-local, so a moving fragment
can finish its turn. The queue checks the original shape and material before
dispatch. Rebuilding the shape or unloading the body cancels its pending hit.
The queue stores a weak reference to the shape and does not pin debris.

Foundry uses the default `FractureBudget` of two body attempts and 4,096
occupied source cells per tick. The first oversized body gets its own
dispatch and goes to the background worker. These limits apply to
collision-driven fracture attempts.
They do not cap the number of pieces a pattern produces, manual edits or the
eight scripted charges. Lower limits can change later contacts and the final
number of fragments. To compare the queue at different limits, run

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --bench-demolition --fractures-per-tick=1 --fracture-cells=1024
```

Both flags accept positive integers and work in the interactive demo too.
The benchmark reports total attempts, peak attempts per tick, maximum queue
length and remaining work. See the [queue tests](tests/cascade.rs) for
coalescing, cancellation and budget boundaries.

### Splitting a large moving body in the background

Foundry sends a body larger than `--fracture-cells` to
[`PhysicsWorld::fracture_async`](src/damage/preparation.rs). The default
4,096-cell limit puts the 4,928-cell sandstone target on the worker.
Shoot it with the heavy shot. The glass pane fits the synchronous budget.

The worker evaluates the mask, splits the solid into connected components
and bakes the colliders. The callback receives each separate volume and
its matching shape, largest first. [Foundry](../roxlap-scene-demo/examples/foundry/props/targets.rs)
also prepares the KV6 tiles and GPU mip levels there. For a physics-only
host, keep the grid and shape as the callback result.

```rust
use std::task::Poll;

// Submit once, using a single qualified, body-local contact.
let mut job = world.fracture_async(
    hit, &prop.grid, &prop.shape, prop.kg_per_cell, rule,
    |grid, shape| Ok((grid, shape)),
)?;

// On each successful tick, find the current prop by job.body().
match job.poll(&mut world, &prop.grid, &prop.shape)? {
    Poll::Pending => { /* keep the job and continue the simulation */ }
    Poll::Ready(None) => { /* stale or empty cut, discard the job */ }
    Poll::Ready(Some(cut)) => {
        for (id, (grid, shape)) in cut.pieces {
            // Replace the source and register the other bodies before stepping.
            install(id, grid, shape);
        }
    }
}
```

- The intact body moves and collides until publication. Rapier gets the
  latest pose, velocity field and joint endpoints in one simulation tick.
  The largest piece keeps the source ID. Installation, joint reassignment
  and renderer uploads still run on the host. Foundry collects the new
  tiles from all fragments before drawing. It reuses spare slots first
  and registers the rest in one
  [`SceneRenderer::add_prepared_sprite_models`](../roxlap-render/src/prepared_sprite.rs)
  call. Handles follow input order. Each GPU buffer can grow once per
  batch, and edits refresh only the affected tiles.
- A volume snapshot shares storage until the first write. Editing a shared
  volume can copy the source. A changed volume, rebaked shape, replaced
  collider, unloaded body or newer job on the same body invalidates the
  result. Drop the handle when its prop disappears. A failed callback
  leaves the live geometry alone.
- The [destruction pool](#parallel-destruction) is shared with terrain cuts.
  Foundry keeps up to one large moving-body job per worker, excludes all
  busy sources from new hits and uses `next_batch_with_limit` to let small
  bodies pass when full. It installs at most one large split per tick,
  leaving room for terrain cuts under the default budget. Pending counts
  include all active jobs.

The [async tests](tests/async_fracture.rs) cover cancellation, motion and
live joint transfer. To compare peak time on the simulation thread with
elapsed time on the same 98,304-cell block, run the opt-in release probe.
It injects a hit directly, without solving contacts, rendering or audio.

```sh
cargo test --release -p roxlap-scene-demo --example foundry benchmark_large_fracture -- --ignored --nocapture
```

## Cascading failure at the Solar Aqueduct

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --cascade
```

Press **B** once. It takes two layers out of the six-layer centre pier.
Each gauge shows the highest local stress relative to material strength
in the shaft. Above 100% it turns red and a bar tracks sustained overload.
Watch the first chip come off the compressed edge. As the remaining
contact shrinks, the opposite edge can pull away. The next pier takes
an eccentric load and may fail even if its own shaft is intact. Granite
spans can slide off the sandstone capitals. Detached masonry starts at
rest and acquires motion from gravity and contact.

After a pier breaks, the loose stones can still catch a span. Narrow
sandstone contact patches continue to crumble under sustained compression.
A broad enough piece can support the weight again. The HUD counts piers
still connected to the foundations. Loose blocks can keep moving after
the counter reaches zero.

Sandstone strength varies by block and by grain. The same patch keeps
its properties through edits and repairs. **R** rebuilds the interactive
scene with a fresh seed. To repeat a layout in the same build, copy the
`--masonry-seed=N` printed on startup or reset, for example
`--cascade --masonry-seed=1`. Captures, tours and benchmarks default to
seed 0. The seed fixes the stone, while worker timing and rigid-body
contacts can still change how debris settles.

Try **V** and two left clicks at the starting
reticle with the default 7×7 brush. A small nick can leave a pier
standing. For a different collapse, aim at the shaft of an end pier
and fire a heavy shot with **Shift + right-click** outside edit mode.
Watch the load travel down the row one pier at a time.
**H** hides the gauges along with the rest of the HUD.
Append `--bench-demolition` to print the waves and step times without
a renderer, or `--tour NEW_DIRECTORY` to capture a silent sequence of
PNGs at 30 frames per simulated second.

To measure the whole frame during a collapse, run from a graphical session.

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --cascade --bench --masonry-seed=1
```

The hidden window warms up, triggers the same cut as **B**, and prints ten
one-second samples of FPS, p95 frame time, peak fragment and particle counts,
internal resolution and completed physics ticks per second. Add `--intact`
to skip the cut and measure the same view at rest. Compare `--fixed-resolution`
and Auto on the same backend before trying `--no-shadows` or `--cpu`.
Use `--min-shard-cells=0` for a comparison with all secondary
pieces kept solid. Audio stays off during benchmarks.

### Particle effects for secondary stone fragments

When an impact or sustained compression splits detached masonry, Foundry
turns small, free sandstone and granite chips into short-lived particles.
At full detail the cutoff is 32 voxels in the workshop and aqueduct.
In the Court of the Sun it starts at 192. A long fragment can be a
column or a beam even at low volume. Stones with at least 32 occupied
cells and an extent over 12 cells on any axis keep their geometry and
collider. Foundry measures the occupied bounds after each fracture.

The [Foundry host](../roxlap-scene-demo/examples/foundry/props/budget.rs)
also adjusts these limits to the cost of completed simulation steps. If
at least six of eight ticks exceed the 60 Hz budget (16.7 ms), pressure
rises one level. It falls one level after three consecutive windows with
at least six ticks each below 70% of the budget. Rendering, waits between
ticks, failed streaming polls and saving do not count. The solver timestep
and player controls stay the same.

| Pressure | Free chip cap | Workshop / aqueduct cutoff | Temple cutoff at 16–80 / 81+ bodies | Temple splinter cutoff at 16+ bodies | Retire landed stones | Pause repeated splits at |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 0 | 64 | 32 | 256 / 384 | 96 | above 80 bodies, under 96 voxels | 96 bodies |
| 1 | 48 | 64 | 320 / 384 | 128 | above 64 bodies, under 128 voxels | 80 bodies |
| 2 | 32 | 128 | 384 / 448 | 192 | above 48 bodies, under 160 voxels | 64 bodies |
| 3 | 16 | 256 | 512 / 512 | 256 | above 36 bodies, under 192 voxels | 48 bodies |

Cutoffs are in voxels. The free chip cap counts all resident fragments
and only limits new ordinary chips. The temple can retire one small, free
stone per tick, starting with the smallest in slow contact with the paving
or lower rock bed. Stones in flight, on a gallery or awaiting a split stay
in the simulation until they land or fracture.

At the last threshold the temple pauses repeated impact and pressure
fractures of loose masonry. Already queued cuts, direct shots, impacts on
the terrain and structural failure continue. The solver still handles all
collisions. This limits the number of new contact pairs in a crowded pile.

Use `--fixed-debris` to hold pressure at level 0. Scripted tours always use
those count-based rules. `--min-shard-cells=N` enables repeated splits at
all loads, fixes the shard cutoff and disables conversion on landing.
A chip of exactly N voxels stays solid. `--max-debris=N` independently fixes the free chip cap.
Pressure starts at zero when opening a scene or loading a save. Changing
detail affects future debris decisions and can change secondary impacts.
It never recreates spent particles.

The largest piece normally keeps its handle. In the temple, once more than
32 detached bodies are present, another impact that meets the fracture
threshold can turn a free stone remnant smaller than half the cutoff into
particles. This avoids repeated fracture and contact work on the same
small block. During initial structural release in
the temple, unmounted islands smaller than 96 voxels turn directly into
particles. Under pressure, the higher splinter cutoff in the table applies
only to smaller, unmounted stone islands. The largest island of at least
96 voxels in each cut and all ties remain solid. An explicit shard cutoff
caps the splinter threshold at the smaller of N and 96. Use
`--min-shard-cells=0` to keep even the smallest islands. Mounted pieces
and grabbed pieces keep their colliders. Both the synchronous and background
paths check attachments at publication. To use
the same policy in another host, call `world.remove_if_unattached(id)` on
each disposable child after the split. Only drop its geometry when the call
returns its last body state. The [example](../roxlap-scene-demo/examples/foundry/props/shards.rs)
samples up to four voxel centres in that pose. The grains inherit the
fragment's velocity and colours, bounce off terrain and fade over 1.1–1.7 s.
They share a pool of 384 particles with impact dust. Overflow is discarded.
Particles cannot be grabbed, carry weight or enter the debris archive.

## Helios on the coast

![Terracotta roofs and cypresses framing the downhill walk to the forum](../../docs/gallery/city.png)

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --city --fresh
```

Step into a house to see the stone mosaic, painted daybed and a table
set with fruit and a jug. Both doorways stay clear. The furniture belongs
to the same destructible grid as the house. Use **R** or `--fresh` to see
new interiors if an older save still has grass indoors.

Walk down to the mosaic around the fountain. The market portico is on
the left. Turn right for the smaller sanctuary or cross the
square to the seafront temple. Use the same editing tools, projectiles
and grabs as in the workshop. **B** cuts one course out of the building
under the reticle. **F4** returns to the workshop. **R** restores the
intact town in memory.

Loose stones can be dragged. Once a stone joins the terrain, you can
shoot it or dig under it. See [the merge settings](#choosing-what-can-merge)
to keep more stones movable or change how closely they must align.

Follow the cypress-lined road between the smaller sanctuary and the
waterfront houses to reach the Colosseum. To start facing the main gate,
run

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --colosseum --fresh
```

![The approach to the Colosseum from the forum](../../docs/gallery/city-colosseum.png)

Walk through the arch onto the sand. The two pale stairways lead through
the seating to the upper rows. Look back through the low side of the
arcade to see the volcano. Aim at a pier and press **B** to bring down one
quarter of the ring. Both starting points use the same `city.rxsave`. Omit
`--fresh` to resume at the saved position.

![Two gladiators on the sand with the audience in the stands](../../docs/gallery/city-duel.png)

Helios has 32 [residents](../roxlap-scene-demo/examples/foundry/props/city/people.rs).
Four traders face four customers, four pedestrians follow street routes
and eighteen spectators watch two gladiators take turns lunging and
blocking. Listen for the crowd to respond just after each clash. When
either gladiator falls, the other stops lunging and lowers the sword.
The clash and applause cues stop as well. The animation clock drives
the poses and sounds at 60 ticks per second.
The renderer interpolates the joints and reuses the same set of sculpted
KV6 parts for each outfit.

Market chatter, steel, applause, cries, the vent, rushing ash and stone
impacts come from [procedural synthesis](../roxlap-scene-demo/examples/foundry/sound/city/synth.rs).
Six market voices take turns in short phrases with quiet intervals.
During the eruption, eight different calls progress from the uphill street
to the stands. The mixer keeps cries at least a second apart, even when
one shot catches several people. Breathy onsets, pitch changes and vowel
resonances suggest speech without words. A fall from a shot, flying
masonry, lost support or the ash front has a one-in-sixteen chance to trigger the
[Wilhelm scream](../roxlap-scene-demo/examples/foundry/sound/city/wilhelm.md)
(CC0). It shares the voice cooldown and plays at most once per scene load.
The interactive mix follows the player and accounts for walls. The rush of
ash crosses from the volcano side to the far side of the listener as the
front passes. A recorded tour uses its own camera for that timing. Pass
`--mute` to turn off playback. On Linux, Foundry requests a 2048-frame
device period to accommodate larger PipeWire blocks. It falls back to
the default period if the device rejects that request.

Outside edit mode, **right-click** to fire a ball, or hold **Shift** for a
heavy shot. Both can chip the hillside, leaving a shallow pit and loose
stone. A direct hit knocks a resident into a ragdoll and kicks the struck
part in the direction of travel. Walls block the shot. The ball slows
on contact and can only kick each resident once per shot. Fire again
to knock a fallen resident farther.

**Hold the left mouse button** over a fallen resident to lift them by
the selected limb. The mouse wheel changes the distance. Swing and
release to throw. Walking residents and active fighters cannot be grabbed.
Nearby props and walls block the grab ray. A sleeping skeleton wakes
when grabbed, without creating an extra Rapier body.

Flying masonry and volcanic rocks can knock down standing residents.
The check sweeps the skeleton through the moving piece's local voxel
grid, including rotation. It ignores holes, slow movement below 2 m/s
and impacts below 3 joules. Static piles and decorative dust are safe.

[Impact sounds](../roxlap-scene-demo/examples/foundry/props/city/contacts.rs)
use the materials of both surfaces before fracture changes the voxels.
Drop a block on the steps, then on a lawn. Hard stone grinds against
paving, sandstone sheds grains and soil muffles the landing. Breaking
through the paved surface exposes the softer ground. Two moving pieces
use their reduced mass.

Try shooting the timber post of a shop awning, the terracotta roof and
the green glass flask on a front windowsill. The ball excites the struck
surface and keeps its short metallic hit on masonry. Inside the houses,
the table, pitcher and plate retain their materials when they break away.
Timber snaps on paving and thuds on earth. Clay rocks on its rim and
glass rings briefly. Soft surfaces damp both. A mixed pair such as
glass on wood also excites the board.

Each material pair has four takes for a chip and four for a block.
The crossover is 24 kg. Closing speed and normal impulse determine the
impact energy. Contacts below 2 m/s stay silent. The energy threshold is
18 J for rock on rock or soil, and 1 J for wood, pottery and glass.
The strongest eligible contact per physics step competes for one voice
per 320 ms. When several steps arrive together, the louder contact at
the listener wins. A structural failure plays its own layered rumble.
A building must settle for three seconds before it can start another.

The audio worker prepares the [procedural contact bank](../roxlap-audio/src/impact.rs)
when it opens the device. Enable `roxlap-audio/physics` to use
`Thresholds::cues` with `Impacts`. Map game material IDs to `Surface`
before editing the struck voxel. For a rotating body use
`volume.contact_material(pivot + local / scale)`. The callback receives the
local contact relative to the pivot in world units. See the [audio chapter](../../docs/book/src/audio.md#collisions-and-breaking-masonry)
and [listening example](../roxlap-audio/examples/material_impacts.rs).

Both live playback and recorded tours position the mono source in space.
To generate a sound in another project,
call `roxlap_audio::synth::contact::spatial(pair, size, seed)` for a 48 kHz
`SoundBuffer`, or `render` in the same module for stereo frames. Size 1.0
gives a block and 0.55 gives a chip. Reuse prepared buffers during play.

Across town, the road past the market leads to four farmhouses between
the wheat fields and the vineyard. Walk between the rows of vines or
follow the road out to the pines above the shore.

![The roofs of Helios from the fields](../../docs/gallery/city-country.png)

Turn around at the overlook and press **X**. The sky turns red, lava
lights up the cone and the vent fires ten spinning rocks. Turn back
towards the forum as they pass overhead. Each rock has a moving physics
anchor. The launch velocity aims for a roof. Rapier determines where the
rock actually lands. The first hard hit on a building punches out a
crater and wakes its structural solver.

![The vent throwing hot basalt above the lookout](../../docs/gallery/city-eruption.png)

The pyroclastic surge follows the rocks downhill. The vent and rock trails
use filled translucent KV6 sprites. Each puff in the advancing cloud uses
[three depth-tested slices](../roxlap-scene-demo/examples/foundry/view/ash/slices.rs)
sampled from the same shape. This keeps the cost down when ash fills
the screen. Behind that visual effect, a
[pressure front](../roxlap-scene-demo/examples/foundry/props/city/pressure.rs)
moves one world unit per physics tick. It carries 360 directions across
the town and 24 height samples per direction, four voxels apart above
the local terrace. A wall absorbs part of the pulse. An opening lets it
pass. Adjacent directions exchange pressure, so a narrow obstacle casts
a shorter shadow. Pressure falls with distance.

The solver groups impacts over twelve ticks by height and side of each
building and applies them to actual occupied cells. An off-centre hit
can twist the supports. Glass, timber, ceramic, sandstone and granite
differ in resistance and strength. A falling block catches the trailing
gust according to its size, speed and exposure. A second **X** during
the eruption leaves it running. Press **B** for a deliberate cut under
the building in the crosshair. Launch with `--scripted-collapse` to have
**X** sever a course under every plot for the original full-city stress test.

This is a sampled game simulation. It follows the island height map and
reads the editable source grid. It omits reflections, gas dynamics, heat
damage and occlusion by moving fragments. The ash sprites follow the
eruption clock. They can pass through a sheltered area.

Exposed cypresses and umbrella pines topple with the flow. A short-lived
sprite carries the foliage. The cleared ground persists in saves.
People flinch at the alarm. When enough pressure reaches someone's chest,
their pose and momentum carry into a 15-point
[ragdoll](../roxlap-scene-demo/examples/foundry/props/city/people/ragdoll.rs).
Removing the ground beneath them can trigger a fall earlier. Limbs
collide with the editable voxel grid even outside the active Rapier
regions. People pass through the player, other people and moving rubble.
Version 6 saves include the crowd clock and both sets of joint positions
needed to resume a fall. Earlier saves start with a fresh crowd.

![The surge rolls through the streets towards the forum](../../docs/gallery/city-surge.png)

![The pediment breaks over the forum as the wave reaches the last temple](../../docs/gallery/city-collapse.png)

The [town plan](../roxlap-scene-demo/examples/foundry/props/city/plan.rs)
defines 23 independent load domains on one editable grid. They include
fifteen houses, two temples, the portico, the fountain and four sectors
of the [Colosseum](../roxlap-scene-demo/examples/foundry/props/city/arena.rs).

The HUD counts loaded structural models, so a low count can mean that
the player is far away. The model radius is the smaller of 112 voxels
and the physics radius. Hits and the surge wake distant structures.
A local physics anchor keeps falling pieces active for three seconds
after the latest release. The city prefetches debris and rubble 208
voxels beyond active physics and retains them for 256. Ruins remain
visible from the overlook after their physics anchor expires. Foundations
and streets remain walkable. Sheltered structures and trees can survive.

![The coast and the volcano seen from offshore](../../docs/gallery/city-sea.png)

Scripted edits to the island use [`PhysicsWorld::carve_cells`](src/chips.rs)
to refresh only the collision pages they touch. This requires paged
terrain and the matching pre-edit revision. A stale tile takes the usual
asynchronous rebuild path. The caller supplies colours for newly exposed
faces and owns the material map.

The [sea](../roxlap-scene-demo/examples/foundry/props/city/sea.rs) crosses
the cliffs and the volcanic cone at world Z 206. Fine tiles along the
shore blend into larger swells offshore, then fade into the panorama.
Six sailing boats sit at the waterline. The painted waves, foam and boats
are scenery and add no colliders or save data.

To catch isolated stalls while rubble settles, add `--bench-seconds=55`
to a window benchmark. Each sample includes the slowest draw and the
number of draws lasting at least 40 ms, alongside throughput and p95.

To time rendering during the wave, append
`--bench --bench-x --bench-pan --fixed-resolution` to the launch command.
Run both headless audits from fresh terrain for 2,400 ticks each.

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --city --fresh --bench-wave --settle
cargo run --release -p roxlap-scene-demo --example foundry -- --city --fresh --bench-demolition --settle
```

The wave audit reports how many structures took pressure, how many original
voxels remain above the audit levels and how many solves are pending. It
fails if the wave misses all structures, leaves no damage or fails to settle.
The demolition audit still uses scripted charges and requires zero original
voxels above the cuts. Both exclude the separate layer of settled rubble.

Use `--tour helios-frames` with a new directory for a 30-second tour of the
eruption and its aftermath. Use `--colosseum --tour arena-frames` for
a second route from the farms through the arena, ending above the bay
as the surge reaches the stands.

### Record live gameplay

Press **F10** in any interactive Foundry scene, including Helios. Wait for
**REC**, play, then press **F10** again. The game stays interactive while
**Finishing MP4** is visible. Wait for **Saved** before starting another
take. Closing the window normally also finishes the current take.

Use FFmpeg with `libx264` and AAC on `PATH` (`nix develop` includes it).
Clips go to `~/Videos/Roxlap/` by default (`~/Movies/Roxlap/` on macOS).
The terminal prints the full path. To choose another directory, run

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --city --fresh --record-dir=./clips
```

The MP4 contains the scene without the HUD and the stereo game mix
after spatial processing and reverb. Microphone and desktop audio stay
out of the recording. With `--mute` or a build without playback, **REC**
shows **No audio** and the clip is video only. If the device is still
starting, wait for `Foundry audio ready` and press **F10** again.

Video is H.264 at 30 fps. The first window size sets the output dimensions
rounded down to even pixels. Resizing keeps the aspect ratio with black
bars as needed. When the game or encoder falls behind, the previous
picture holds to keep real time. The encoder streams video to disk and
temporarily stores the mix as stereo floats (about 23 MB/min at 48 kHz).
The final pass copies the video and encodes the mix to 48 kHz AAC.
To add recording to another game, see the [`roxlap-capture` guide](../roxlap-scene-demo/README.md#recording-gameplay).

### Record the festival

This route starts among the walkers and cuts to the stalls, duel and
islands before the eruption. Pick a new directory for the recording.

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --festival --fresh --tour festival-frames
ffmpeg -framerate 30 -i festival-frames/%04d.png -f f32le -ar 48000 -ac 2 -i festival-frames/city.f32le \
  -c:v libx264 -crf 17 -pix_fmt yuv420p -c:a aac -b:a 192k -movflags +faststart festival.mp4
```

All three Helios tours write 900 frames and a stereo mix at 48 kHz.
The offline mix uses the camera position at each frame and works
without an audio device, including in builds without playback.

### Scaling beyond this district

The demo builds the whole island, including the fields and headlands,
at startup. The structural models, collision pages and debris stream
independently. These are the next checks for a larger city.

1. Repeat the simultaneous roof collapse with the camera at the forum
   and arena. The headless benchmark reports steps over 16.67 ms (including
   terrain waits), peak awake fragments, resident fragments and the peak
   structural cell charge including reservations. Compare against the
   window benchmark separately. A fast renderer can hide a slow physics step.
2. Load terrain from indexed pages. Cross a district boundary during a
   collapse and check that the far buildings finish settling.
3. Save during the crossing, restart and repeat the same audit. Compare
   the source grid and the separate rubble layer with the uninterrupted run.

A shared bridge, roof or party wall needs a single load domain spanning
its supports. Independent registrations exchange loads through impacts.

### Streaming structures across chunk boundaries

Run the [headless district example](examples/district.rs).

```sh
cargo run --release -p roxlap-physics --example district
```

The example cuts a pier across a chunk boundary and immediately moves
the player to a different building. The first collapse finishes in two
batches. The example checks that all 159 loose voxels became rigid bodies.

- Create one `Destruction` per scene. Call `register_structure` with a
  grid ID, inclusive local bounds and a `StructureConfig`. Include the
  fixed layer at `foundation_z` (+Z down). Put parts sharing supports
  in **the same registration**. Independent structures can use disjoint
  bounds on the same grid. Use `materials` to override strength and mass
  by material ID and `crack` to select cells on a failed contact.
- After each successful physics tick, pass the active anchors and
  `Impacts::terrain_loads()` to `Destruction::step`. Use `apply_force`
  for a one-step directional load. Use `wake` for an explicit off-screen
  solve or after changing material IDs without changing terrain.
- Opt into `Destruction::with_simultaneous_failures()` for a short pulse
  across several piers. The solve walks from the supports upward and skips
  sections that lost all their supports in that pass. Independent failed
  joints share the same atomic cut and cell budget. A cancelled cut retains
  its explicit forces until publication. Save `pending_forces(id)` separately
  alongside `save_damage` and replay them once after `load_damage`.
- Workers follow solid edges onto neighbouring pages until they have
  the supports for the selected area. A continuous fixed floor alone
  does not pull in the whole map. An intervening edit invalidates the
  old result. A collapse continues if its last anchor moves away.
  Stable areas outside the retention distance release their models.
- Consume each release once. Keep the body handles, editable volumes
  and collision shapes for rendering and later edits. The host owns the
  bodies and can pass them to its debris system. Use
  `Destruction::new_with_pivot` if editable sprites expect a particular
  voxel origin. Call `with_fragment_groups` to label loose cells before
  the worker builds the shapes. Adjacent cells with different labels
  split along that seam. Dust is a list of
  crushed terrain voxels. `model(id)` can be empty during a rebuild.
  Check `pending` before declaring a collapse finished.

`DestructionBudget` defaults to 2 million structural cells including
pending reservations, 4,096 edited cells per cut, two publications per
tick and 16 world units of retention. The 3 ms host budget stops admission
between operations. A running operation can exceed it. The cell limit
covers structural input and excludes solver scratch buffers, terrain,
rendering and rigid bodies. A connected working set must fit as a whole.
Inspect `blocked`, `deferred`, `resident_cells` and `elapsed`. Raise the
cell limit with `set_capacity` to retry a blocked solve. The temple keeps
its own zones, staged demolition sequence and debris presentation.

### Deriving load paths from voxels

The [aqueduct host](../roxlap-scene-demo/examples/foundry/props/cascade.rs)
uses `Masonry`. Supply solid cells, their materials and a predicate for
fixed cells. Grid coordinates use +Z down. The example below places a
beam on two piers. The solver discovers both contacts from the shape.

```rust
use glam::IVec3;
use roxlap_physics::{Masonry, MasonryMaterial};

let stone = MasonryMaterial {
    mass_kg: 0.02,
    compression_n: 46.0,
    tension_n: 36.0,
};
let mut cells = Vec::new();
for x in -5..=5 {
    cells.push((IVec3::new(x, 0, 0), stone));
}
for x in [-4, 4] {
    for z in 1..=8 {
        cells.push((IVec3::new(x, 0, z), stone));
    }
}
let mut structure = Masonry::solve(cells, |p| p.z == 8)?;
structure.step(0.47)?;
assert!(structure.loose().is_empty());
# Ok::<(), std::io::Error>(())
```

A horizontal course consists of cells connected by side faces at the
same height. Each course needs a downward path to a fixed course.
The solver balances weight and bending moments over the actual contact
footprint, including holes. It evaluates compression and tension at the
edges of each face using the weaker of the two materials. The strength
parameters are forces per voxel face. Scale them with area and the mass
with volume when changing voxel size.

- Use a bounded snapshot of an entire local structure. Omitted neighbours
  count as air. Include foundations and load-bearing neighbours across
  chunk boundaries. For an intentional floating structure, the predicate
  can also fix an arbitrary cell and thereby anchor its horizontal course.
- For background evaluation call `Masonry::prepare` and poll the handle
  with the same world. Cancel stale calculations and cuts when the input
  changes. Call `new_model.resume(&old_model)` to retain accumulated
  damage at surviving overloaded contacts.
- Call `step` once per completed tick. At double the rated stress the
  argument is the time to failure in seconds. Use `Bearing::damage()` to
  trigger a cut, `crack()` for a suggested patch or `contacts()` for your
  own pattern. Re-evaluate after edits. Convert `loose()` cells to bodies
  using the same staged demolition and debris pipeline as other terrain.
- The example samples the selected box on the host after edits. The
  worker analyses it and prepares fragments. Each batch starts at most
  two spatially separated cracks. The HUD uses the known pier locations
  only to place and group gauges.

### Shear, torsion and arch thrust

`Masonry::set_forces` replaces the external loads with pairs of local
cell coordinates and force vectors in newtons. Positive Z pushes down.
A horizontal force bends each lower section through its lever arm.
Opposing forces at different points can leave zero resultant shear and
a nonzero torque. Inspect `Bearing::shear_n`, `torque_n_voxels` and
`shear_at(cell)` for the local reaction. The solver distributes torque
over the actual polar second moment of the contact, including the area
of each unit face. It combines normal and shear utilization in quadrature.
The estimated shear strength is the geometric mean of compression and
tension ratings.

Use `Masonry::solve_with_arch` or `StructureConfig::arch` for a vault.
Place the crown in the last continuous course above two distinct banks.
The uniform-load estimate is `H = W × span / (8 × rise)` per bank, with
W limited to the share of the wall above the opening. The thrusts point
outward and cancel. They disappear when the crown or a bank is lost.
The gate in Foundry uses a 40-voxel span and a 20-voxel rise.

These are quasi-static approximations on rigid horizontal courses.
Elastic sag, hanging members, uplift and full three-dimensional stress
waves are outside the model. Detached pieces use rigid-body dynamics.

## Secondary impacts in the Court of the Sun

![The three crossings and suspended weight seen from the courtyard steps](../../docs/gallery/temple.png)

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --temple
cargo run --release -p roxlap-scene-demo --example foundry -- --colonnade
cargo run --release -p roxlap-scene-demo --example foundry -- --gate
cargo run --release -p roxlap-scene-demo --example foundry -- --collapse
```

Climb the stairs outside either colonnade to reach the three crossings.
All four views open the same court. `--colonnade` starts facing the right
wing and shows its ground-floor gauges. `--gate` starts on the paving facing
the far arch and shows the load on each side of the opening. Use
`--collapse --fresh` to start on the entrance steps with both wings in view
and the court intact. Without `--fresh`, an existing save takes precedence.
The HUD counts three crossings and 20 ground-floor columns, then shows
the live load in newtons and the number of secondary hits. A gauge shows the most stressed joint as a
percentage of its strength. Above 100% the bar fills until the stone fails.
Reset with **R** between experiments.

- **X** starts a full collapse from any temple view. The first charge cuts
  one column in each wing, both upper stair flights, four top brackets
  and one side of the far gate. After 72 physics ticks a fracture runs
  from the sanctuary towards the entrance. It crushes the eight layers of
  paving in narrow strips, leaving scattered flagstones to fall onto the
  lower rock bed. Losing support releases the masonry through the same
  solver used for manual cuts. A lateral impulse at the foot of tall pieces
  tips them as they come free. **B**, **C**, **G** and brush cuts on their
  own have no travelling charge or added impulse.
  The HUD tracks committed paving cuts. At 100% the remaining masonry
  can still be falling. **F5** and **F9** preserve the front and its delay.
  Version 1 saves keep their existing damage and gain the lower rock bed.
  Pressing **X** again leaves the wave running. Use **R** for a fresh court.
- **C** cuts through one ground-floor column in the right wing. Watch the
  adjacent capitals take the weight of the spans above the gap. If a
  neighbour fails, its load moves again. The opposite wing has its own
  supports. Falling blocks can still damage it through physical contact.

- **B** cuts the tips of the four upper brackets. The disconnected deck
  falls under gravity. Its impact can chip the next floor. Debris resting
  there keeps loading the surviving supports. The lower floors have no
  scripted cuts or timers.
- **F** releases a 180 kg weight just above the top floor. The small gap
  keeps the landing below the impact threshold. The live load rises by
  about 1,766 N. It already includes about 706 N from the player when
  standing on the approach or a gallery.
- **G** undercuts one side of the far gate, leaving two rows of stone at
  the back. Watch the stress rise in this narrow strip and then on the
  opposite side of the arch. Only the initial notch is scripted.
- **V** enters edit mode. Use the wheel to size the brush and hold **LMB**
  to cut. Try chipping a few steps on the approach, then cut across the
  full width and depth of an upper stair flight. The lower flights, the
  wall behind the return flight and the landings can still carry weight.
- Fire at the courtyard paving or any of the four braziers with **RMB**.
  **Shift + RMB** fires a heavier shot. A deep chip in the narrow clay
  stem can leave the rim carrying more weight than it can bear. Try
  undermining the paving beneath another brazier. The bowl falls and
  the flame goes out. Hanging gardens, banners
  and the sun relief also disappear when their anchors break.

From the entrance steps, part of the far gate lies outside the player's
default physics radius. **X** and **G** add a second physics anchor at the centre of the court
until reset. Both anchors use `--physics-radius` and share the same terrain
and debris stream. The player can walk away while the gate is falling.

The [frame](../roxlap-scene-demo/examples/foundry/props/cascade/temple/frame.rs)
uses six regions. The two colonnades, portals and crossings share one
model. Each switchback stair has its own model, as do the broad entrance
steps and the gate. Both sides of the gate and the full thickness of the
vault transmit load together. The horizontal courses account for vertical
loads and bending at the remaining contacts, without modelling horizontal
arch thrust. The four freestanding braziers share the sixth model.

The paving is eight voxels deep. Shots, falling stone and the brush can
chip it all the way through. The solver samples only the paving directly
under each structure. Each unbroken vertical strip through all eight layers
provides one fixed contact. A cut under a foot reduces its bearing area.
A hole in the open court leaves the structural models unchanged. The paving
itself acts as ground and does not span gaps as a suspended slab.

After a cut the temple resamples vertical runs in changed chunks. The
worker rebuilds only the regions whose solid intervals changed. Each
region has its own release queue. While one region is being solved, the
others keep taking loads and accumulating damage. A landing impulse waits
for the first valid tick in each region. Ready regions take turns releasing
stone. The host admits at most two new regional masks per tick, keeping
one cut per region and reserving all affected chunks until completion.
An overlapping player cut displaces the background attempt. The host
rechecks remote supports and chunk versions after each commit and advances
a region's release queue only on success. A stale batch can retry on fresh
geometry. By default up to two asynchronous edits can commit per tick.

The colonnades release unsupported stone one bay at a time, starting
at the bottom of each bay. This keeps the roof close behind its columns.
The stairs and gate have no prescribed floor or column seams. Once stone
loses support, the worker splits large releases along inclined, uneven
planes until each batch holds at most
8,192 stone voxels. Face connectivity within each batch determines the
individual bodies.

The [temple host](../roxlap-scene-demo/examples/foundry/props/cascade/temple.rs)
allows a debris body to chip marked terrain if it still has at least 96
cells, a closing speed of at least 1.5 m/s and at least 10 J of estimated
normal work. Material impulse thresholds and the per-cut cell budget
still apply. Dust and smaller chips cannot start a cascade. Use
`--temple --bench-demolition` to inspect the sequence without a window.
Use `--temple --tour court-frames` with a new directory to record a
30 fps image sequence following the fall down the courtyard steps.
Replace `--temple` with `--colonnade` for the column cut or `--gate` for
the gate undercut. Both accept `--bench` to measure ten seconds of
rendered frames.

Use `--collapse --fresh --bench` for 20 seconds of **X** in a hidden
window. Each sample counts remaining construction cells in the rendered
grid. `--collapse --fresh --bench-demolition` runs 1,200 physics ticks
without rendering. It reports supports, secondary impacts, live fragments,
tracked resting stones and deposits. It fails if any of the original
construction or paving remains. The scan excludes the lower rock bed,
loose bodies and the separate rubble grid.

To exercise the collapse, a checkpoint round trip and player movement on
the resulting rubble, run

```sh
cargo test --release -p roxlap-scene-demo --example foundry court_collapses_to_walkable_persistent_debris -- --ignored --nocapture
```

Record the same scenario with `--collapse --fresh --tour collapse-frames`. The
camera follows the player as the steps give way over 600 frames, including
one second before the cut.

To measure **B** from the colonnade viewpoint, use the 20-second bracket
collapse benchmark. This gives delayed failures time to reach the lower floor.

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --colonnade --bench --bench-blast --fresh
```

Replace `--bench-blast` with `--bench-x` to trigger **X** for 20 seconds
from the same colonnade camera. Without either flag this view tests **C**.

The window benchmarks use the interactive simulation thread. The tick
counter excludes the player's extra steps. Compare ticks/s with FPS and
frame p95 to distinguish a slow simulation from a slow renderer. Headless
runs, fragment publication measurements and recorded tours advance
synchronously by step count.
Worker timing can change the order of later impacts and the number of
fragments. The masonry seed applies only to the aqueduct.
To compare GPU throughput at the same internal resolution without a collapse,
use `--colonnade --fresh --bench --intact --bench-size=1920x1016 --bench-pan`.
The camera sweeps continuously. Each sample should report `0 reused`.
Omit `--bench-pan` to measure stationary presentation, including reused frames.
The size override pins the ray grid even if the desktop limits the window.
Omit it to compare Auto with `--fixed-resolution` at the starting preset.

To compare moving loads without timing the renderer or random debris contacts,
run the same two 600-step paths in the intact temple.

```sh
cargo test --release -p roxlap-scene-demo --example foundry benchmark_moving_loads_on_the_colonnade -- --ignored --nocapture
```

### Settled rubble

After **X**, wait for the fallen masonry to stop moving. The `merged`
counter in the title counts stones that now share the courtyard's static
collision pages. In Foundry a merged stone becomes terrain. **LMB** and
**Q/E** still work on loose bodies. Once a piece merges, dragging and
pushing leave it in place, even after streaming or loading a save.
This prevents a diagonal beam from losing its shape through repeated
rounding each time the player moves it. Shoot the pile or carve the
paving underneath to dislodge pieces. A cut that splits a stone gives
each surviving island its own body. Removing a lower stone wakes those
that rested on it over subsequent ticks.

Merging retires the independent physics body, render instance and editable
volume. The shared grid keeps the voxels, including buried colours and
material IDs. The layer tracks which cells belong to each stone and where
it rests so that a later cut can release it.

The courtyard and Helios pack loose fragments of up to 8,192 cells,
including timber and mixtures of materials. Each completed physics tick
checks up to 32 props in rotation, projects up to three fragments within
one 8,192-cell budget and installs at most one. A failed fit waits at least
two seconds of simulation. When the terrain fit fails, unchanged poses,
baked shapes and terrain revisions let the layer skip further projections.
Rebuilding a shape with the same voxel count still invalidates the fit.

A candidate can fit the ground but intrude into a neighbouring body after
rounding. It then keeps its pose and can rest on tracked supports. Once
the two-second cooldown expires, moving or removing the obstacle allows a
retry even if both grids are unchanged. After ten seconds Foundry rechecks
a stationary obstacle too, since its shape may have been edited in place.
Dense piles can retain more individual bodies than sparse piles.

After the eruption, Helios gives distant debris a chance to finish falling.
Two seconds after the wave passes, it starts up to six visits to groups
of four or more suspended fragments. One extra simulation region with a
radius of 112 units stays active for three seconds per stop.
The route ends even if streaming has reloaded fragments with fresh handles.
The player retains the usual physics radius throughout.

A deposit needs a solid cell directly beneath it on approved ground or an
earlier deposit. A stone on a suspended gallery stays dynamic so its weight
still reaches the gallery. The pile has a separate editable grid aligned to
the ground. It cannot repair a broken column or become a new support in the
temple's masonry graph.

The simulation thread combines changed terrain and rubble chunks in
the render snapshot. The GPU traces one surface for camera and shadow
rays. Physics, picking and checkpoints keep the two grids separate, so
removing a stone can expose the ground or an opening below it.

The demo reserves a 4 × 4 × 1 GPU chunk pool for this layer, including
when empty, to avoid repacking the scene as deposits spread. This allocation
is local to the courtyard. Other games can choose their own residency hints.

To give the pile 40 seconds of simulated time, run

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --collapse --bench-demolition --settle
cargo run --release -p roxlap-scene-demo --example foundry -- --city --fresh --bench-wave --settle --mute
```

The city prints final counts of active and resident fragments, resident
deposits and their voxel count, plus cached fragments and stones.
Append `--no-rubble` to disable deposits. Compare the number of merged
stones, resident fragments and surviving supports. Worker timing can
change the sequence of impacts between runs.

#### Choosing what can merge

By default Foundry accepts any orientation. For a scene that only
reclaims small, sleeping pieces close to the grid axes, try

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --city --fresh --rubble-max-angle=3 --rubble-max-cells=1024 --rubble-shift=0 --rubble-sleep
```

| Foundry flag | What changes |
| --- | --- |
| `--rubble-max-angle=N` | Accept up to N degrees from the nearest grid orientation (0–45). Snap each accepted piece as a whole. Zero requires aligned axes. |
| `--rubble-max-cells=N` | Limit the number of solid cells per fragment (1–8,192, default 8,192). |
| `--rubble-shift=N` | Allow up to N cells of extra vertical correction after rounding (0–2, default 2). |
| `--rubble-sleep` | Wait for sleep. By default stable contacts can qualify earlier. `--exact-debris` also requires sleep. |
| `--liftable-rubble` | Let **LMB** and **Q/E** lift intact deposits. Requires rigid alignment for new deposits, with a default tolerance of 5° unless an angle is supplied. |
| `--no-rubble` | Disable merging. |

Rejected pieces keep their bodies and use ordinary debris streaming.
The settings apply on each launch. Loading a save keeps the deposited
geometry and applies the current lifting rule to all stones.

#### Contact detail and sleep

At 24 fragments or under time pressure, the temple and city use four
constraint iterations per fixed tick. The default is eight. At most six
stones per tick change contact detail. Beyond 52 world units, free stones
use [`simplify_debris_with_limit`](src/geometry/proxy.rs) with at most six
interior boxes each. The largest box stays. The other boxes favour broad
patches far from existing contacts, so the two ends of a long fragment
can support it. The uncapped `simplify_debris` still targets 75% coverage.

Both paths preserve mass, inertia and the full editable render model.
Small protrusions can pass through each other. Approaching within 32 units,
grabbing, pushing or editing a stone restores exact contacts with
`set_voxel_shape`.

In a crowded pile, slow stones on the ground or on other resting stones
can leave the active solver while keeping their poses and colliders.
[`rest_debris`](src/debris/rest.rs) checks real upward contact forces
after a successful step. Its predicate selects terrain by grid and page
origin. Only use it on stable ground where the game does not need live
reactions. Support changes propagate through the stack before the next
step. A fast approaching body wakes stones along its swept bounds. A slow
nudge can leave a resting stone fixed. Direct impulses and grabs wake it.
These transient states are rebuilt from the saved volumes and poses.

Use `--exact-debris` to keep full contacts, eight iterations and ordinary
solver sleep. `--no-rubble` independently disables deposits. For a comparison
with all loose shards retained, also pass `--min-shard-cells=0`.

#### Integrating a pile

Choose [`RubblePolicy::terrain()`](src/chips/rubble.rs) to retire debris
without manual lifting. For tighter placement, use explicit limits.

```rust
use roxlap_physics::{RubbleLayer, RubblePolicy};

let rules = RubblePolicy {
    max_cells: 1024,
    max_angle_degrees: Some(3.0),
    max_vertical_shift: 0,
    require_sleep: true,
    ..RubblePolicy::terrain()
};
let mut layer = RubbleLayer::with_policy(&mut scene, ground, rules)?;
```

With `max_angle_degrees: Some(n)`, both deposit methods compare rotations
in the ground grid's local coordinates against all 24 orientations of a
cube. Within tolerance they rotate the piece around its bounds centre
and round its translation once. This preserves the shape of long beams.
With `None` each method samples oblique pieces at their current angle.

For compatibility `RubbleLayer::new` uses `RubblePolicy::default()`, which
allows lifting at any angle. Pair `allow_lift: true` with an angular limit
to avoid repeated resampling. Use `layer.set_policy(rules)?` to change the
rules at runtime and clear the layer’s cached rejections. Only the
lifting rule affects existing deposits. Reapply your rules before loading
a checkpoint. To filter by age, material or gameplay tag, select which
fragments you offer to the layer.

1. Create the layer before the render mirror. Use a resident foundation,
   a single scene and the same `TerrainChipping::materials` throughout.
   The grid returned by `layer.grid()` accepts ordinary terrain cuts. Let the layer
   handle all additions. Set `chips.limits.loose = 0` for the layer so the
   ordinary island search does not detach a whole pile.
2. After edits and impacts, call `layer.release(&mut world, &mut scene,
   &mut chips.materials)` each tick. Spawn the returned pieces with the
   layer transform and your material densities. It processes one disturbed
   stone per call, including stones that were completely destroyed.
3. When release returns `None`, run one [bounded pass](src/chips/rubble/packing.rs)
   over your props. Return `None` from the closure for anything that must stay live.

   ```rust
   // Configure once. The default scans 32 slots and attempts up to
   // three projections totalling at most 8,192 cells per call.
   layer.budget.cells = 4096;
   layer.budget.retry_ticks = 60;

   // After each solved tick with no pending release.
   if let Some(i) = layer.pack_next(
       &mut world, &mut scene, &mut chips.materials, &mut props,
       |p| p.disposable.then(|| p.debris()), is_foundation,
   )? {
       let retired = props.swap_remove(i);
       remove_visual(retired);
   }
   ```

   The layer resumes with the replacement at slot `i`. It skips pieces larger
   than the entire budget. Set `retry_ticks` to zero to disable caching, or
   call `layer.reset_packing()` if your foundation rule changes. Enable
   `layer.budget.rest_blocked` to park supported pieces behind an obstruction
   when live load transfer is unnecessary.

   To schedule individual pieces yourself, pass a disposable `Debris` to
   `layer.try_settle` or `layer.try_pack`. The predicate selects fixed foundation cells in
   grid-local coordinates, with +Z pointing down. On `Ok(true)` the body
   is gone. Retire the corresponding prop and render instance. On
   `Ok(false)` keep the body and its usual streaming policy. For a retry
   queue, `try_pack_detailed` returns `RubbleOutcome::Merged`, `Rejected`
   or `Occupied(body_id)`. The last case identifies a blocking neighbour.
4. If `layer.policy().allow_lift`, raycast against the scene and pass
   the hit voxel to `layer.lift` only if the grid matches. Otherwise
   `lift` returns `Ok(None)`. The
   [Foundry integration](../roxlap-scene-demo/examples/foundry/props/rubble.rs)
   shows how to respawn it before applying a spring or impulse.

All placement methods reject held, jointed, suspended and fracturing bodies,
scale mismatches, passable colours, unavailable chunks and sampling boxes
above 65,536 cells. An accepted deposit must be face-connected and cannot
overwrite existing terrain. Colours and material IDs survive later cuts,
including buried cells. Deposits and their support contacts stay resident
until you enable streaming.

Both methods check the **final** cells after any rotation and vertical
correction, before removing the source. They test nearby shapes against
individual cell interiors, including sleeping and suspended bodies.
Flush contacts and solver tolerance are allowed. A simplified neighbour
uses its shared full-resolution boxes for this check, so restoring contact
detail cannot put a previously omitted tip inside the new deposit.

- `try_settle` requires a sleeping dynamic body or tracked static rest.
  It samples the centres of destination cells at the chosen pose and
  rejects volume changes above 5%.
- `try_pack` also accepts stream-parked sleepers and slow fragments with
  sustained solver rest and an upward contact on terrain or tracked rest.
  Set `require_sleep` to skip the early contact path. Use
  `layer.ready_to_pack(&world, id)` to prefilter bodies after a solved
  tick. The deposit still checks size, angle and fit. Packing places each
  source voxel once by growing a connected surface. With unrestricted
  angles, a rotated edge can move by up to two cells during projection.
  The whole piece can then move vertically by up to `max_vertical_shift`
  cells to clear a slight penetration or close a gap. A poor fit leaves
  the original body intact. Reserve this mode for loose debris where
  that motion is acceptable.

Collision baking merges adjacent boxes with identical shared faces.
For irregular pages it tries both horizontal orders and keeps the smaller
cover, preserving openings and the original order on ties. The same
routine applies to moving voxel parts and static pages. With
`PhysicsWorld::with_paged_terrain`, a deposit patches affected 16³ pages
in installed chunks. Adding cells to an existing page preserves the
collider handle used to track resting supports. Cutting the page
invalidates those supports. New chunks use the usual asynchronous load path.

#### Streaming settled rubble

Foundry enables streaming when it creates the temple pile. To see it
within the compact courtyard, run

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --temple --physics-radius=32
```

Chip a nearby stone column, wait for the **merged** count to rise,
then walk to the far side of the court. **Cached stones** counts deposits
outside the scene, including transfers. Return and dig under a stone
to dislodge it. At the default radius of 230 most of the court can stay
resident. **X** and **G** keep an extra anchor in the court until reset.

1. Call [`layer.enable_streaming(config)`](src/chips/rubble/streaming.rs)
   once with a `DebrisConfig`. Use `enable_streaming_in(config, dir)` for a
   disk-backed directory if the system temp directory lives in RAM.
   Each layer has its own worker and transfer limit, independent of the
   [free fragment stream](#streaming-debris).
2. Restore free fragments and apply input first, then call
   `layer.pump(&world, &mut scene, &mut chips.materials, &anchors)`
   before each physics step. Use the same anchors for both. Retry while
   `status.blocking > 0` without stepping or repeating impulses. The
   predicted travel of active bodies also counts, including fast shots.
   To prepare a teleport, include both ends and wait for `status.is_ready()`.
3. Continue calling `release` after edits and impacts. It checks restored
   stones against the current foundation, including cuts made while away.
   Pending edits keep the pile resident until processed.

Foundry prefetches 32 scene units beyond each radius and unloads beyond
64. These margins are in world units even for scaled or rotated grids.
The worker rebuilds packed voxel columns, buried colours, material IDs
and original supports. A stone crossing a chunk boundary links both
chunks into one transfer. Such links can join several chunks, so the
four concurrent transfers per stream can vary in size. Each poll
starts at most one new write per layer. Archived chunks stay reserved
against overlapping deposits. `DebrisStatus` counts groups of chunks.
`layer.len()` and `layer.archived()` count resident and cached stones.

Keep the foundation resident. In a separate render scene, mirror removals
as well as insertions (see [Foundry](../roxlap-scene-demo/examples/foundry/live.rs)).
A failed write keeps the group in memory and pauses further writes.
Failed reads leave the record available for retry. The cache lasts only
for this session. Dropping the layer deletes its temporary files.
A [checkpoint](#saving-destruction) contains an independent copy of the
deposits, including their original supports and buried materials.

To stress the cache without a window, visit 32 piles four times. Each
visit checks that only the local 240 of 7,680 stones are in the scene
and that the worker retires the previous temporary file.

```sh
cargo test --release -p roxlap-physics --lib travel_across_settled_rubble -- --ignored
```

### Applying live loads

Enable `Impacts::default().with_terrain_loads()` once. After each successful
`step_with_impacts`, pass the current slow contacts to each affected grid.

```rust
use roxlap_physics::{Impacts, Masonry};
use roxlap_scene::GridId;

fn load_floor(model: &mut Masonry, grid: GridId, impacts: &Impacts)
    -> std::io::Result<()>
{
    let loads = impacts.terrain_loads().iter()
        .filter(|l| l.grid == grid)
        .map(|l| (l.cell, l.force_n));
    model.set_loads(loads)?;
    model.step(0.47)
}
```

The solver replaces the previous loads, including on an empty tick.
It follows the previous and current load paths down to the foundations.
Only those courses are solved again. A shared pier still receives reactions
from unchanged beams in the original summation order. Independent joints
retain their pressure fields and contact rankings. Forces add at the centres
of their grid cells and contribute to bending moments.
`live_load_n()` sums the vertical component of external forces, excluding self-weight,
foundations, loose pieces and cells outside the snapshot. For a new
snapshot apply the current loads before calling `resume`.

A slow contact contributes the downward component of its normal impulse
divided by the fixed timestep. Only upward-facing supports in grid space
count. The bottom contact of a sleeping stack already carries the weight
of the bodies above it. Adding their masses again would double the load.
Faster landings go to `Impacts::terrain()` for impact damage. In the temple,
debris of at least 96 voxels striking a top face at 1.5 m/s or more also
transmits its normal impulse to the structure. Foundry sums the impulses
per cell before fragmenting the falling body. It applies them over one
fixed step once the masonry analysis is ready. If the surface chipped
away, the reaction may move down within one deck thickness. A missing
deck cannot transmit an impact across the gap to the floor below.
Side impacts from heavy debris and projectiles transfer horizontal
impulse and can twist a span. The crack in an upper beam follows the
local shear at the failing edge. A stalled physics tick advances neither
overload time nor damage.

### Crushing loose stone under sustained compression

After a successful physics step and before editing any bodies, call
`world.voxel_pressures(id, &grid, &shape)` for each body you want to monitor.
The iterator includes contacts with terrain and other bodies even when
their approach speed is zero. It leaves the impact stream unchanged.
Each reading includes the body-local cell and outward face, normal force
in newtons and a rectangular estimate of the contact area in voxel faces.
A point contact uses at least one face. Slanted contacts and gaps inside
a contact patch can make the area estimate less accurate.

The [Foundry example](../roxlap-scene-demo/examples/foundry/props/cascade/crushing.rs)
combines reactions on the same cell face across collider seams and tracks
the most heavily loaded sandstone patch per fragment. A persistent overload
keeps the body awake with `world.keep_awake(id)` until it unloads or breaks.
A single impact cannot fill the damage meter. Cracked sandstone uses the
minimum block strength of 46 N per face. Granite still fractures on impact.

Pressure cuts take one free tick at a time, after impact work. The example
limits this synchronous rebuild to bodies within `--fracture-cells`
(default 4096). Larger bodies retain impact fracture. The pressure check
runs on loose bodies and does not feed their weight into the static
`Masonry` calculation.

### Authoring a load graph

Use `LoadGraph` when a structure should follow designer-defined paths
independently of voxel adjacency. The two solvers can coexist in a scene.
Choose one source of loads for each structure to avoid counting its weight
twice.

Register members in `LoadGraph` from the foundation upwards. For example,
call `add_member(&[])` twice for two grounded piers and then
`add_member(&[left, right])` for their span, using the returned indices.
On each successful physics tick, pass `step` one `Option<MemberLoad>`
per index. Supply each member's own mass in kilograms and its current
capacity in newtons. Use `None` for a missing member.

Each member splits its weight and the load from above equally among
bearings that still have a path to ground. A member without such a path
becomes `Unsupported`. At twice the rated force, sustained overload takes
the interval passed to `LoadGraph::new` to break a member. Returning to a
safe load clears that progress. Use `MemberState::failed()` to request
a cut. Keep an overloaded member in the graph until the cut commits so
neighbours only take its weight when it actually breaks.

The authored graph takes linear time in members and bearings with no
per-tick allocation or world scan. It models vertical load sharing.
The host supplies capacities and decides which geometry to release.

## Volumetric textures on cuts

Press **V** in Foundry and cut into a plank between its straps. Slice
across a trunk, a stone wall and the volcanic island in Helios. A fresh
face samples the same field as the piece that came out of it. Drag the
piece away and cut again. The grain moves with the piece.

Use a procedural field for continuous strata, or repeat an authored block
of colours. X varies fastest in a tile, then Y, then Z. Negative positions
wrap in every direction. A tile with a zero extent, overflowing volume or
the wrong colour count returns `None`.

```rust
use glam::{IVec3, UVec3};
use roxlap_physics::{TerrainMaterials, VoxelVolume};
use roxlap_scene::{Grid, GridId, Texture3D, VoxColor};

fn sandstone(map: &mut TerrainMaterials, id: GridId, prop: &Grid) -> VoxelVolume {
    let stone = 2;
    let light = VoxColor::rgb(223, 181, 126);
    let dark = VoxColor::rgb(183, 142, 98);
    let layers = Texture3D::tiled(UVec3::new(1, 1, 4), [light, light, dark, light])
        .expect("one colour per cell");
    map.set_default(id, stone);
    map.set_interior(stone, layers.clone());

    // A single block of the same physical material with diagonal bedding.
    let veins = Texture3D::from_fn(move |p| {
        if (p.x + 2 * p.z).rem_euclid(9) == 0 { dark } else { light }
    });
    map.paint_textured(id, IVec3::splat(-12), IVec3::splat(12), stone, veins);
    VoxelVolume::from_grid_with_interior(prop, &layers)
}
```

- `set_interior` accepts a `VoxColor` or a `Texture3D`. Material textures use
  signed grid coordinates across every chunk. For `paint_textured`, zero is
  the minimum corner of the entire box. The last painted box wins, including
  a plain `paint` that restores the material texture.
- Terrain keeps its sparse VXL storage. Impacts and demolition workers sample
  buried cells as needed. Authored surface colours and deposited rubble take
  priority. For a custom brush use
  `grid.carve_cells_with_colfunc(&cut, |p| map.interior_at(id, p, face))`.
- Importing a prop bakes the field into its existing solid cells. Their
  colours survive recentering, splitting and saving. Existing saved cells
  retain their colours. Recreate terrain assignments when loading the scene.
  Keep samplers deterministic and safe to call concurrently. A clone shares
  the tile or callback with the original.

See [the Foundry materials](../roxlap-scene-demo/examples/foundry/props/interiors.rs)
for wood rings, mineral veins and staggered stone courses.

## Chipping static terrain

`Impacts::terrain()` identifies the struck grid, chunk, grid-local cell and
outward face, plus the world contact point, normal impulse and approach
speed. Keep one `TerrainChipping` per scene. Mark a whole grid with
`materials.set_default(grid_id, id)` or paint inclusive boxes as below.
The most recently painted box wins. Regions include buried material and
remain in place after edits. The host owns these IDs and must reconstruct
or save them separately from VXL and archive geometry.

```rust
use glam::IVec3;
use roxlap_physics::{ChipMaterial, Config, Impacts, PhysicsWorld, TerrainChipping, patterns};
use roxlap_scene::VoxColor;

let mut world = PhysicsWorld::with_paged_terrain(Config::default())?;
let mut impacts = Impacts::default();
let mut chips = TerrainChipping::default();
chips.materials.paint(grid_id, IVec3::new(-8, 0, 10), IVec3::new(8, 15, 24), 2);
chips.materials.set_interior(2, VoxColor(0x80ef_af74));

// Each fixed tick, including ticks without fresh contacts.
if world.step_with_impacts(&scene, &anchors, &mut impacts)?.advanced {
    if let Some(cut) = chips.apply(&mut world, &mut scene, impacts.terrain(), |id| {
        (id == 2).then_some(ChipMaterial {
            threshold: 6.0,
            radius: 5,
            joules_per_cell: 0.2,
            pattern: &patterns::spall,
        })
    })? {
        // The scene has already changed. The host owns dust and rigid bodies.
        for piece in &cut.pieces {
            let (origin, volume) = piece.to_volume(IVec3::ZERO);
            // Place the pivot at grid-local origin using the grid transform.
        }
    }
}
```

The mask starts at the contact cell. Its X and Y axes span the face and
+Z goes into the solid. `Keep` stops the cut, `Crush` yields particles and
`Detach(label)` groups cells into pieces. Only face-connected cells with
the same material can transmit damage. Air, a different material and
protected cells stop the cut. Equal labels on disconnected pieces stay
separate. `patterns::spall` tapers the flake and clears the rim so that
corners can leave the socket. Original surface colours take priority over
the interior colour. Unpainted interiors inherit the impact colour.

- The threshold is in N·s per contact point. The mask can consume at most
  `floor(0.5 × impulse × speed / joules_per_cell)` cells. This is a work
  estimate for gameplay. `ChipLimits` caps direct damage at 1024 cells by
  default. The optional connectivity search can extract a further 8192
  cells per unsupported island, with 16,384 solid visits shared across
  searches. If all surviving neighbours remain connected, the search
  stops immediately and the rest of the structure stays in the grid.
  Larger or unproven components stay put. Set `loose = 0` to
  skip this step. A material that resists cutting can still lose its support.
- Call `apply` once per advanced step. The queue holds up to 16 contacts
  by default, strongest first within each batch. At most one cut commits
  per call. A cold archive page triggers a background read. Pass empty
  slices while draining pending work. Edits to observed chunks, moving
  the grid or replacing the scene invalidate stale work. A failed read
  returns an error before any part of the cut is applied.
- `PhysicsWorld::with_paged_terrain` splits static collision into 16³ pages.
  It patches the affected installed pages before the next step. This
  costs extra collider handles. `PhysicsWorld::new` uses the usual
  asynchronous rebuild. Both modes invalidate rendering once per edited
  chunk. Query the updated colliders after the next completed step.

[Foundry's stonework](../roxlap-scene-demo/examples/foundry/props/stonework.rs)
uses thresholds of 6 N·s for sandstone, 17 for granite and 8 for timber.
The two stones produce different flakes and timber splits along the grain.
Free chips below 32 cells become particles. The example stops launching
ordinary chips at 64 resident fragments at full detail. See the
[adaptive limits](#particle-effects-for-secondary-stone-fragments) or
fix this soft budget with `--max-debris=N`. A value of zero still carves the terrain and emits
particles. The walker cannot chip terrain. Only the Court of the Sun
enables secondary impacts from heavy debris.
Unsupported structures and surviving mounts bypass the particle fallback.
The demo raises the island and search limits to 12,288 and 24,576 so the
whole arch can fall while carrying the ram. See the [contact, seam and
archive tests](tests/terrain_chips.rs).

## Scripted demolition

Use [`TerrainDemolition`](src/chips/plan/demolition.rs) to cut several places
in one grid together. A single mask can cross empty space and chunk seams.
Unlike contact damage, an explicit action does not need a source body,
impulse or material threshold. Use `chips.materials.at(grid, cell)` when
preparing the mask to protect selected materials.

```rust
use roxlap_physics::{ChipLimits, FractureAction::Crush, TerrainDemolition};

// Once, on the trigger. The example uses one-cell legs.
let mut job = TerrainDemolition::new(
    &scene, grid, [(left_leg, Crush), (right_leg, Crush)], ChipLimits::default(),
)?.with_support(|p| p.z >= 160); // Only if this layer is a fixed foundation.

// Once per tick until Some. Retain the same job between polls.
if let Some(cut) = job.poll(&mut world, &mut scene, &chips.materials, 2048)? {
    for piece in cut.pieces {
        let (origin, volume) = piece.to_volume(glam::IVec3::ZERO);
        // Spawn the volume at the transformed origin. Check piece.loose for supports.
    }
    // Emit particles from cut.dust and retire the completed job.
}
```

- Coordinates are signed, grid-local cells. The last action at a coordinate
  wins, including `Keep`. `Crush` creates dust and `Detach(label)` groups
  face-connected cells of the same label. The mask is explicit, so use
  distinct labels to separate adjacent materials. Air and passable cells
  are skipped. The result preserves colours and physical material IDs.
- The support search sees all cuts together. It only drops a component
  when a cut has actually severed a connection. Known foundations can
  terminate a search early. `ChipLimits::cells` bounds the input including
  duplicates. An oversized batch is rejected as a whole. `loose` limits
  the size of one island and `search` bounds the total number of solid
  cells discovered. Unproven islands stay in the grid.
- The last argument of `poll` limits **support search expansions per call**.
  Mask preparation, partitioning and the final commit are separate costs.
  A cold archive page starts a worker read. While pending, the original
  terrain and colliders stay intact. The final poll edits each chunk once
  and patches each affected resident collision page once in paged mode.
  The host owns the returned fragments, joints, effects and rendering.
- Keep the same world, solidity policy and material map while polling.
  A moved or replaced grid or an edit in an observed chunk invalidates
  the job. Check `is_current` to decide whether to restart. Drop an
  unfinished job to cancel it. A completed job cannot be replayed.

### Preparing fragments in the background

Call [`prepare_async`](src/chips/plan/demolition/preparation.rs) on the job
before polling to prepare the shapes and application data for one cut on
a worker. The original `poll` remains available for small cuts.

```rust
let mut pending = job.prepare_async(|cut, transform| {
    let mut shapes = Vec::with_capacity(cut.pieces.len());
    for piece in &cut.pieces {
        let (origin, cells) = piece.to_volume(glam::IVec3::ZERO);
        let shape = cells.bake(glam::DVec3::ZERO, transform.voxel_world_size)?;
        shapes.push((origin, cells, shape));
    }
    Ok(shapes)
});

// Poll on the simulation thread. Continue stepping while this returns None.
if let Some((cut, shapes)) = pending.poll(&mut world, &mut scene, &chips.materials, 2048)? {
    // The grid and collision pages now match this cut. Install the bodies
    // and transfer their joints here, before the next physics step.
}
```

For direct cuts with `loose = 0`, a mask of at least 512 cells in up to
eight resident, non-archived chunks can also be classified and partitioned
on the worker. The job snapshots only the touched chunks and their material
regions. Rubble layers, archive reads and support searches keep the staged
planning path. Both paths validate chunk versions before publication.

The callback runs once for the batch. It sees the planned pieces before
the edit, so `rebuilt_pages` is still zero there. It must return owned,
thread-safe data and should have no external effects. A world starts its
[worker pool](#parallel-destruction) on demand. Independent callbacks may
finish out of order. Excess jobs retain their data until polled again. Bound the number
of handles your game keeps pending. Dropping a handle skips queued work or
discards a running callback's result. It cannot interrupt the callback.
A failed preparation or stale read leaves the terrain untouched.

[Foundry's charge pattern](../roxlap-scene-demo/examples/foundry/props/demolition.rs)
clears space above and below each splinter so it cannot wedge under a beam.
It visits at most 2,048 support cells per fixed tick. The worker bakes
collision shapes, KV6 tiles and, on GPU, their material data and mip chains.
The main thread rechecks the free-chip budget, installs the baked pages
directly with [`PhysicsWorld::spawn_voxels`](src/lib.rs), transfers joints,
emits dust and uploads models. Mounted parts and detached supports always
fall. An intervening terrain edit restarts the batch. A reset drops it.
Run the same collapse without a display, sound device or renderer using

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --bench-demolition
```

After 180 warm-up ticks the benchmark times 600 ticks (1,200 with
`--collapse`) including the trigger, terrain edits, rigid bodies, secondary
impacts, streaming and any retries. Until fragments appear or the first
support fails, it paces ticks at 60 Hz so the worker gets real time to run. The trigger-to-collapse delay includes pacing. Step times
exclude pacing. It prints the first tick with fragments or lost supports,
mean and peak resident fragment counts, ticks at each debris pressure level
and step time percentiles. Compare `--collapse --fresh --bench-demolition`
with the same command plus `--fixed-debris` to isolate the timing policy.
The masonry seed applies to the aqueduct. Worker scheduling and the
resulting cascade can vary between runs. Try `--max-debris=0` or `--physics-radius=115` to
compare other policies. These measurements exclude
particle emission, visual model preparation and GPU uploads.
See [the transaction tests](tests/demolition.rs) for cancellation, seams,
stale masks and search limits.

To measure the cost of publishing the collapse to a renderer, run

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --bench-fragments
```

This needs a display. It uses a hidden window, warms up the renderer,
then triggers the same collapse. Add `--cpu` to exercise the CPU backend.
Compare runs with the same backend and fragment count. `step` measures
the first simulation tick with debris, `first_sync` measures the host
time to register and pose models and queue uploads, and
`next_24_peak_sync` is the largest sync time over the next 24 ticks.
Rendering and device waits are outside the timers. These numbers do
not measure GPU execution or total frame time.

## Streaming debris

In Foundry, break the orange pillar with a light shot. Wait for the flake
to settle, cross the bridge and walk to the far end of the rear
courtyard by the hammer, then walk back.
The window title counts live, static and cached fragments. The hole stays
open and the flake returns to its own pose. You can grab, carve and split
it again. The same cache handles shards from broken panels and offcuts
from the edit brush.

Foundry simulates a radius of 230 scene units (about 14.4 m) around the
player by default. Set `--physics-radius=N` to a positive number of scene
units to tune it without rebuilding. For example, to try the old radius
with a smaller debris budget, run

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --physics-radius=115 --max-debris=32
```

[Foundry's host loop](../roxlap-scene-demo/examples/foundry/props/streaming.rs)
uses one `DebrisStream<Kind>` per world. Only offer disposable handles for
voxel bodies. The host can keep a permanent ID or asset key in the tag.
Leave important mechanisms out of the stream. Any attached joint, including
a drag spring or a world pin, also prevents eviction.

| Distance to the nearest anchor with Foundry defaults | Behaviour |
|---|---|
| Inside the 230-unit physics radius | Ordinary dynamic bodies can move, sleep, collide and wake. |
| Outside the radius, up to 294 units from the centre | A sleeping fragment becomes a fixed collider with its original transform and handle. Moving bodies follow normal suspension rules. |
| Beyond 294 units from every centre | A free fragment can leave the solver, renderer and editable volume pool. The worker stores all occupied cells in a temporary file. |
| Coming back within 262 units | The worker reads the volume and bakes its shape. Only missing pieces within the physics radius can stall a tick. |

Distances use the closest point of the rotated body's world bounding box.
Foundry uses 16 units per metre. Prefetch starts 32 units beyond
`Anchor.radius` and eviction starts 64 units beyond it. The gap between
them prevents repeated transfers during small movements. Returning to the
physics region, applying an impulse, editing the shape or adding a joint
makes a fixed body dynamic again. Motion resumes from the saved velocities.
Time outside the region does not advance the piece. On return the solver
checks the current terrain.

### Host integration

1. Construct `DebrisStream::new(DebrisConfig { prefetch, retain, max_in_flight })`.
   Foundry uses 32, 64 and 4 respectively. Use `in_directory(config, path)`
   for an existing cache directory on a specific disk. The system temporary
   directory can be memory-backed.
2. Before each attempted tick, call `stream.pump(&mut world, &anchors, restore)`.
   It queries a spatial index, drains completed jobs and requests the nearest
   pieces first. The callback receives `RestoredDebris` with a **new** body
   handle, the previous handle, host tag, volume, baked collision shape,
   density, pivot and scale. Update references and rebuild render tiles.
   Keep the returned volume for further edits.
3. Offer each live fragment with `stream.park(&mut world, Debris { body,
   volume: &mut grid, shape: &shape, kg_per_cell, tag })`. On `Unloaded`,
   the old handle is invalid and the volume has moved to the worker. Drop
   the old shape and remove all visual instances and private models.
   Other states keep the original resources. The job limit covers reads
   and writes together. Full queues leave further candidates resident.
4. Retry while `status.blocking > 0` without consuming gameplay input or
   simulation time. Otherwise call the regular physics step with the same
   anchors. For a teleport, pump both current and destination anchors until
   debris and terrain are ready. Removing a speculative anchor cancels the
   installation of its outstanding reads.

The admission budget applies to new free chips. Existing pieces, manual
splits, unsupported structures and mounted fragments can exceed it. The
stream keeps an index, pose and small host metadata for each cold body.
The worker owns temporary files for this session and removes them on
restore or shutdown. Resetting the demo discards them. Use a
[checkpoint](#saving-destruction) to keep archived fragments, materials
and mechanisms across runs.

On a failed write the worker retains the volume in RAM. The stream
reports `memory_fallbacks` and pauses further stores until those pieces
return. Read errors leave the original entry available for retry. See
the [round-trip and fault tests](tests/debris.rs).

## Floating cargo

Use `step_with_buoyancy` in place of one fixed `step` for a world with
floating boxes. The caller supplies the liquid at each query point.
Return `None` on dry land. A `WaterColumn` uses +Z down, the same world
units as the rigid bodies and velocity in world units per second.
Density defaults to 1,000 kg/m³ and drag to 6 per second.

```rust
use glam::DVec3;
use roxlap_physics::{Anchor, Body, Config, PhysicsWorld, WaterColumn};
use roxlap_scene::Scene;

fn current() -> std::io::Result<()> {
    let mut world = PhysicsWorld::new(Config::default())?;
    let scene = Scene::new();
    let cargo = world.spawn(Body::cuboid(DVec3::ZERO, DVec3::splat(0.5), 500.))?;
    let anchors = [Anchor { center: DVec3::ZERO, radius: 32. }];
    let tick = world.step_with_buoyancy(&scene, &anchors, &[cargo], |_| {
        Some(WaterColumn::new(0., 4., DVec3::X))
    })?;
    assert!(tick.advanced);
    assert!(world.body(cargo).unwrap().velocity.x > 0.);
    Ok(())
}
```

Retry a blocked step with the same water state. Samples and forces are
applied only when the step advances. Each active box has 27 rotating
samples. Their immersion determines lift, relative drag and torque.
For both boxes and voxel fragments, probes crossing the waterline also
damp vertical motion relative to the water. The rate depends on how
quickly lift changes with immersion. Set `WaterColumn::drag` to zero
to disable both kinds of damping.

The solver converts volume to cubic metres using `Config::units_per_meter`.
This method accepts single cuboids. The water field is read-only.
[Cascades](../roxlap-scene-demo/src/scenes/thermae/cascades/cargo.rs)
uses two physics steps per water tick and the same terrain for collisions
and rendering.

### Floating voxel fragments

For editable bodies use `step_with_voxel_buoyancy` in place of
`step_with_impacts`. Pass the current shape of each piece after splitting
or editing. The density controls how much of the solid must be submerged
to balance its weight, even if the game uses a lighter collision mass.

```rust
use glam::DVec3;
use roxlap_physics::{Anchor, BodyId, BuoyantVoxels, Impacts, PhysicsWorld, Step, VoxelShape, WaterColumn};
use roxlap_scene::Scene;

fn float_wood(world: &mut PhysicsWorld, scene: &Scene, anchors: &[Anchor],
              impacts: &mut Impacts, body: BodyId, shape: &VoxelShape)
    -> std::io::Result<Step>
{
    let wood = BuoyantVoxels { body, shape, density: 420. };
    world.step_with_voxel_buoyancy(scene, anchors, impacts, [wood], |p| {
        (p.x < 10.).then(|| WaterColumn::new(0., 4., DVec3::X))
    })
}
```

Each merged box contributes up to 27 probes weighted by occupied volume.
The shape retains holes even with a coarse collision proxy. At each probe
the solver applies buoyancy and drag relative to local body velocity.
Set `WaterColumn::density` to zero for a free jet that supplies drag alone.
The impact snapshot captures the incoming velocity. Water forces act
alongside gravity throughout the solver substeps and are cleared after
each successful step. A sleeping body wakes when lift exceeds its weight
or horizontal water force exceeds 5% of its weight. The caller owns water
displacement.

For a discrete water impact, call `strike_with_parcel(body, point, velocity, mass)`
once when a free jet strikes a solid. Supply the world-space contact point,
the incident normal velocity in world units/s and the water mass in kg.
The solver uses the velocity at the contact, including rotation, and the
effective mass along the impact direction. An off-centre strike transfers
both linear and angular momentum. A separating body receives no push.
[Sun Dam](../roxlap-fluids/README.md#sun-dam) shows the unit conversions
and the order of water and rigid-body updates.

## Joints and picking

`PhysicsWorld::connect` takes two `Attachment` values and a `Joint`.
`World(p)` pins a point in world space. `Local(body, offset)` uses the
body's coordinates, with lengths in scene units. Start a `Ball` or a
`Hinge` with coincident anchors. A hinge expects aligned local axes
and ordered signed limits in radians. A `Rope` only limits separation.
The line between its endpoints has no collision shape. Use jointed bodies
for a chain that can strike other objects. Direct neighbours ignore mutual
contacts while connected. The bell uses `set_joint_contacts` to enable
collisions at the clapper's ball joint. After each successful step,
`contact_impulse` gives the normal impulse for this pair. A threshold and
a short cooldown suppress rattling during sustained contact. `disconnect`
cuts a link. Removing a body also removes its links.

When a terrain island becomes a body, choose what happens to each mount.
Foundry uses `OnCut::Release` for the bridge and `OnCut::FollowFragment`
for the bell rope. Call `transfer_pin(joint, fragment)` if the island
contains the mounting voxel. This converts the world end of the joint
to a local frame without moving the anchor or rotating its axes. The
handle stays valid, so future edits can transfer that end again. Call
`disconnect` if the mount breaks or the brush removed its voxel.

For a spring grip, call `world.pin_at(body, hit.point, spring)?` with a
`Joint::PointSpring`. The spring starts at the picked point with zero
extension. Each physics tick, pass the desired target to `move_pin`.
Use `world.joint_points(grip)` to draw the line from the target to the
grabbed corner, even after the joint transfers to a fragment. The three
drives limit force per axis and leave the body free to rotate. The Foundry keeps the original distance
along the view ray until you scroll. It disconnects the spring when you
let go, lose pointer capture or move more than 6 m from the grip.

`set_damping` sets independent linear and angular rates in inverse seconds.
The bell and bridge use these rates to settle after an impulse. The planks
start on a shallow curve with coincident hinge anchors and clearance at
both stone banks.

`ray` queries the last completed step. Pass the walker's ID to exclude it.
A terrain hit has no body and occludes objects behind it. Use
`apply_impulse_at` with the hit point for torque. The rotation-locked
`UprightCapsule` starts at identity orientation. Its total height is twice
the sum of `half_segment` and `radius`. The walker checks the downward ray
and load-bearing contacts under the round foot. This lets it start up
voxel steps even when the centre ray misses the next tread. It grips the
slope when idle and releases that grip on movement or a jump. Vertical
walls still block it.

## Headless examples

| Crates on a floor cut across two chunks | Newton's cradle, one ball released |
|---|---|
| ![Five crates fall when their support is removed](../../docs/gallery/physics-lab.gif) | ![Five pendulums with Hertz contact](../../docs/gallery/newtons-cradle.gif) |

The two visual examples render directly to GIF through Roxlap's CPU renderer. From the
workspace root, run any of the following commands. The output path is optional.

```sh
cargo run --release -p roxlap-physics --example physics_lab -- target/lab.gif
cargo run --release -p roxlap-physics --example newtons_cradle -- target/one.gif 1
cargo run --release -p roxlap-physics --example newtons_cradle -- target/two.gif 2
```

`physics_lab` runs a stack under gravity and cuts out its support after two
seconds. `newtons_cradle` is a separate, deliberately local experiment. It
integrates five pendulum angles with velocity Verlet at 10 µs intervals and
uses a compression-only Hertz force proportional to overlap to the power 3/2.
Only the example pays for this contact model. The general solver runs at 60 Hz.

## Brick pile benchmark

```sh
cargo run --release -p roxlap-physics --example brick_pile
```

The headless example drops 256 bricks onto the seam between two chunks. It
runs ten simulated seconds and checks that every centre stays above the floor,
remains in the active region and settles to sleep. Timings cover `step`,
including terrain selection, after the initial colliders are ready. They
exclude rendering and the assertions.

On an Intel Core i7-12700H running Linux x86-64, all bricks stayed asleep
from 2.12 seconds in each of three release runs. The median of the three
per-run p95 step times was 2.48 ms over the first two seconds and 25 µs over
the final second. These figures describe this scene on an otherwise idle
machine. Dense irregular terrain and background jobs can change the cost.

## Host contract

Use one `PhysicsWorld` per interacting scene. Positions, half extents, radii,
velocities and impulses use scene units. Positive Z points down. Mass is in kg.
`units_per_meter` scales gravity and solver tolerances. A grid's
`voxel_world_size` controls the conversion from cells to world units.

```rust
use glam::DVec3;
use roxlap_physics::{Anchor, Body, Config, PhysicsWorld, DT};
use roxlap_scene::Scene;

fn setup() -> std::io::Result<()> {
    let scene = Scene::new(); // or an existing scene with populated grids
    let mut physics = PhysicsWorld::new(Config::default())?;
    let player = DVec3::new(8.0, 8.0, 5.0);
    let box_id = physics.spawn(Body::cuboid(player, DVec3::splat(0.5), 4.0))?;
    let anchors = [
        Anchor { center: player, radius: 32.0 },
        Anchor { center: DVec3::new(750.0, 0.0, 0.0), radius: 12.0 },
    ];
    // Persist the accumulator and world across frames in a real host.
    let mut budget = DT;
    while budget >= DT {
        let tick = physics.step(&scene, &anchors)?;
        if !tick.advanced {
            break; // allow the worker to finish and retry on the next frame
        }
        budget -= DT;
    }
    let pose = physics.body(box_id).unwrap();
    assert!(pose.position.is_finite());
    Ok(())
}
```

- Call `step` from a fixed-step accumulator. Bound catch-up, and consume
  exactly `DT` only on `advanced == true`. Each tick checks the predicted
  swept region of active shapes as well as the anchor spheres. If a necessary
  collider is cold, the entire tick waits. A nonblocking background request
  elsewhere can stay pending while the simulation advances.
- To prepare a teleport, call `pump` once per frame with both the current
  anchors and the destination until `is_ready()`. Keep the same list on
  intervening steps. Drop the additional anchor on cancellation or expiry.
  Physics readiness and GPU detail readiness are independent.
- When an anchor sphere intersects a body's world-space bounding box, its
  whole joint-connected group stays active. Each body requests terrain around
  its centre of mass to cover the next tick, even after a distant cut. World
  pins never connect separate mechanisms. A group outside all spheres is
  suspended with poses and velocities preserved. Suspension keeps bodies in
  memory. Use [debris streaming](#streaming-debris) for disposable voxel
  fragments and `remove` for permanent disposal. Leave room inside the anchors
  for interactions between objects that touch without a joint.
- Only `query_grids` contribute terrain. Mark visual twins `presentation_only`
  to avoid self-collision. Bind their transforms to solved body poses and
  account for the model pivot, as in [physics_lab](examples/physics_lab.rs).
- Use the scene's edit API. Direct slab edits must call `bump_chunk_version`.
  External version or scale changes rebuild the chunk. A rigid grid transform updates
  the static collider pose. Moving platforms with surface velocity are future
  work. Keep the same `Solidity` as the game, including any passable colour
  tag. The filter must be safe to run on the worker thread.
- Loaded VXL snapshots are cloned at dispatch. Indexed disk handles are cheap
  to clone and fault in exact data on the worker. `max_in_flight` caps jobs
  including queued results, **not** the number of resident shapes. Leaving
  the requested set releases colliders. The host owns the shared disk read
  cache and its `Grid::retain_archive` policy. In a headless streaming loop
  call it periodically, retaining pages needed by other consumers.
- This first version handles resident and indexed terrain. A missing chunk
  has the scene's ordinary implicit-air meaning. For procedural grids the
  host must finish generation around all active anchors before stepping.
  Keep collider inputs versioned when reusing coordinates. The adapter does
  not run the scene character controller or persist distant bodies. Grid
  replacement outside normal edit APIs requires a fresh world.

See [the measurements and design notes](../../docs/porting/PORTING-PHYSICS.md).
