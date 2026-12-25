# roxlap-physics

Optional native rigid bodies for `roxlap-scene`, using Rapier 3D f64. The host
provides a list of world-space spheres every tick. Their union determines which
terrain chunks to build and which bodies can move. A dedicated thread loads
archive pages and merges solid voxel runs into boxes. A chunk with geometry
has one static compound collider. Empty results are cached too.

## Walk through the Sun Foundry

[![A growing crate and a bridge plank split into separate bodies](../../docs/gallery/foundry.gif)](../../docs/gallery/foundry.png)

```sh
cargo run --release -p roxlap-scene-demo --example foundry
```

Click to look around. Aim at the bell on the left and press **Q**.
The clapper swings inside the hollow shell. Each impact produces a
synthesized strike with a strength-dependent volume.
Turn right at spawn to find the blue glass and sandstone panels. Aim
near the centre. A light iron ball shatters the glass and bounces off
the stone. Try a heavy shot at the stone, then grab one of the pieces.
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
| Wheel in edit mode | Select a 1×1, 3×3 or 5×5 brush |
| F, R | Release the weight in the rear courtyard, reset all mechanisms |
| − / +, L | Change render resolution, toggle sun shadows |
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
measured FPS and the internal resolution. The default height is 270 pixels
on low-power GPUs, 540 on other GPUs and 216 on CPU. Add `-- --cpu` to
force software rendering, `-- --native` for window resolution, or
`-- --no-shadows` to skip direct sun shadows. CPU starts with shadows off.

From a graphical session, append `-- --bench` for 300 fixed ticks with the
bell in motion, then a short window benchmark with five warm-up and 24 timed
frames. Physics timings include movement, queries and terrain selection.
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
island of up to 8192 solid voxels becomes an editable body. Larger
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
A split rebuilds the affected pieces. Empty regions give up their instances
and their model slots are reused until reset.

### Updating the physics world

Call `PhysicsWorld::rebuild_volume(body, &volume, pivot, scale, kg_per_cell)`
once per stroke. Use the original mass divided by the original occupied
cell count for constant density. Keep the volume between strokes so its
collision cache survives.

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
* When there is one piece, keep the source volume. Otherwise call
  `piece.to_volume(&volume)` for every part before replacing the original.
  Each part has its own body, colliders, mass and inertia. The pivot stays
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
to tune it. A moving pair yields an event on each body. Terrain can hit a
prop but the terrain itself is unchanged.

`world.fracture_volume(id, &mut volume, &shape, kg_per_cell,
impacts.as_slice(), rule)?` returns `None` or the contact, removed cells
and live pieces. Apply the same volume and sprite update as after a manual
cut. The [Foundry example](../roxlap-scene-demo/examples/foundry/props/targets.rs)
lets pieces break again and skips automatic cuts below 96 cells. The
[contact tests](tests/impact.rs) also show how to capture a custom mask.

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

For a spring grip, convert the hit point to the body's local frame with
`rotation.conjugate() * (hit.point - position)`. Connect `World(hit.point)`
to `Local(body, offset)` with `Joint::PointSpring`. Each physics tick, pass
the desired position to `move_pin`. The three drives limit force per axis
and leave the body free to rotate. The Foundry keeps the original distance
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
the sum of `half_segment` and `radius`. The example uses a downward ray for
jumping. This is a simple dynamic walker without stair climbing or ledge
assistance.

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
  memory. Use `remove` for permanent disposal. Leave room inside the anchors
  for interactions between objects that touch without a joint.
- Only `query_grids` contribute terrain. Mark visual twins `presentation_only`
  to avoid self-collision. Bind their transforms to solved body poses and
  account for the model pivot, as in [physics_lab](examples/physics_lab.rs).
- Use the scene's edit API. Direct slab edits must call `bump_chunk_version`.
  Version or scale changes rebuild the chunk. A rigid grid transform updates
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
