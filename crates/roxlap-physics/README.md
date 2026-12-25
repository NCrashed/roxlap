# roxlap-physics

Optional native rigid bodies for `roxlap-scene`, using Rapier 3D f64. The host
provides a list of world-space spheres every tick. Their union determines which
terrain chunks to build and which bodies can move. A dedicated thread loads
archive pages and merges solid voxel runs into boxes. A chunk with geometry
has one static compound collider. Empty results are cached too.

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
- A body is active when its centre lies in at least one sphere. Outside all
  spheres it is suspended with its pose and velocity preserved. Suspension
  keeps the body in memory. Use `remove` for permanent disposal. Make
  anchors large enough to contain interacting groups.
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
  not run the character controller, persist distant bodies or model joints
  yet. Grid replacement outside normal edit APIs requires a fresh world.

See [the measurements and design notes](../../docs/porting/PORTING-PHYSICS.md).
