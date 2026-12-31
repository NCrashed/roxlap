# Kallipolis · a flood through an editable city

## Goal

Test whether a dam break, flowing water and cascading structural failure
can share a playable Foundry scene. Keep Helios and Sun Dam as separate
experiments. Use the existing physics worker, editable terrain, structural
solver, debris budgets and water materials.

## Delivery order

1. **Flow.** Start with a conservative depth and horizontal momentum grid
   on the valley floor. Limit the step by wave speed. Check dry ground,
   reflection, diversion, drainage to sea and finite water accounting.
2. **City.** Build a Greek port with an overlook, a masonry dam across
   the gorge, two elevated aqueducts, water towers, streets and temples.
   Register independent structures with the existing destruction solver.
3. **Coupling.** Measure holes in the actual masonry. Both hand excavation
   and the X charge must pass through the same hydraulic boundary. Use
   pressure head and the open area to withdraw from a finite lake. Track
   water in the raised works separately and spill on loss of containment.
   Apply loads at wetted bearings, open paths after collapse and carry
   loose pieces with the local current. No scheduled city demolition.
4. **Presentation.** Publish a complete surface to the renderer. Show
   outflow, white water, falling water and the receding lake. Preserve
   reset, a separate save slot and a reproducible tour.
5. **Evidence.** Compare an intact dam, a partial excavation, a through
   hole, an isolated tower failure and the full breach. Check that the
   flood reaches the coast, damages multiple plots and conserves water.
   Measure presentation and simulation separately on the same machine
   at 640×360 with shadows. Target 60 FPS and 60 physics steps/s. Record
   slow intervals and any compromises.

## Scope

Use a depth-averaged outdoor flood and lumped elevated stores. A full
three-dimensional atmospheric grid per street, indoor plumbing, erosion
of soil below the valley bed and dynamic crowd avoidance are out of scope.

## First playable build

Start with `cargo run --release -p roxlap-scene-demo --example foundry -- --flood --fresh`.
Use **F7** in Foundry, or replace `--flood` with `--dam-face` for the
excavation start. The [walkthrough](../../crates/roxlap-fluids/README.md#kallipolis)
covers individual tanks, the charge, controls, saves and recording.

The port has 12 houses, a fountain, a temple, four aqueduct spans, two
towers and three adjoining dam sections. It shares masonry, terrain
materials and structural work with Helios. A 64×48 floodplain covers
the streets at 8 voxels per side. One hydraulic update follows every
two physics ticks. The lake initially holds 11,243,520 cubic voxels
(2,745 m³ at 16 voxels per metre). The channels and tanks have separate
inventories. Cumulative discharge to the sea stays in the water balance.

The first version could fall behind at 38 physics ticks/s. Scanning
encoded solid intervals across the dam, limiting structural work per
tick and retaining larger connected pieces reduced the cost. The port
allows up to two boxes for distant debris contacts during heavy activity.
The original voxel shapes still determine lift and drag. Cargo carries
its own small physics anchors so boxes far from the player move too.

### Observed behaviour

One release test measured 20 loaded sites, 10 of the 12 houses shedding
masonry and 76.92 m³ discharged to sea by 14 seconds after the charge.
The test checks the total inventory on every tick and allows different
failure orders. In a separate run, 12 strokes of the ordinary brush
at the dam face produced a 1.4 m³/s jet. Both a blind tunnel and an
opening above the waterline stayed dry.

### Live measurements

The following runs used an RTX 3070 Laptop with NVK and Vulkan, shadows
on, the initial overlook and **X**. The first second includes the
transition from a static camera. Rates are arithmetic means of the
one-second samples. The minimum refers to a whole sample. The longest
frame is a separate measurement. These figures come from the live
window benchmark, independent of the offline 30 FPS camera tour.

| Resolution | Seconds | Mean FPS | Lowest FPS | Mean physics ticks/s | Lowest ticks/s | Longest frame | Frames ≥40 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 640×360 | 36 | 156.5 | 142.6 | 59.98 | 58.5 | 43.3 ms | 1 |
| 960×540 | 30 | 79.3 | 66.0 | 59.95 | 58.0 | 69.2 ms | 22 |
| 1280×720 | 22 | 58.1 | 51.1 | 57.65 | 43.4 | 95.8 ms | 36 |

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --flood --fresh --bench --bench-x --bench-size=640x360 --bench-seconds=36
cargo test --release -p roxlap-scene-demo --example foundry -- flood:: kallipolis --test-threads=1
```

The standard 640×360 run reached 366 fragments and sustained the target
on average. At 720p both the long frames and the simulation slowdown
need work. Run the benchmark again after changes to contact geometry,
shadow rendering, or the number of active structures. Worker completion
order affects the exact set and timing of failures.

### At street level

`--flood-street --fresh` starts on the market street. Twenty residents use
the same poses, costumes, joint solver, projectile sweeps, moving supports
and mouse grips as Helios. Their authored routes and local warnings work
with a single broken aqueduct or a breach of the main dam. A resident starts
running when the water approaches. A deep or fast current can knock them
over. Submerged joints receive drag and lift before the contact solve.
The crowd does not feed momentum or displaced volume back to the water.

`--dam-face --fresh` and **X** let the wave pass over the player. The
renderer samples the camera against the sloping water volumes in the
published frame. This keeps a player under a full aqueduct dry. While
immersed, the camera sees the underside of the surface, caustics on the
street and fog that grows denser with depth. Use `--flood-street --tour ./street-tour` for a 14-second tour
that visits both sides of the waterline.

### Swimming, escape routes and the temple

The dry aqueducts use two tiers with the highest point of each opening
at the centre. Each registered span carries its own end piers. Waking all
four intact spans for ten seconds leaves them standing. The breach test
checks that the water can still bring down a span.

The street solver samples the height of the temple steps separately from
the load-bearing walls. The pressure calculation probes shafts above
their plinths so both sides of the doorway pass water. Terrain edits
refresh the floor map. Water depth, buoyancy and surface height use the
same local floor.

Residents share a reverse breadth-first search from the quay and the inner
hall. It runs on a four-voxel grid when the port opens or loads. Actors
check their next foothold during flight. Falling debris and lost footing
can still turn a runner into a ragdoll. The route map stays fixed while
buildings collapse.

Start at `--flood-lake --fresh` to float above the dam. **Ctrl** dives,
**Space** rises and **WASD** steers against the current. The controller
applies a damped vertical impulse to the same upright capsule in the
lake, flowing openings and deep streets. At less than 20 voxels of water
the ordinary walking controls take over.

### Limits

The headwall survey detects straight openings through its thickness.
The street model represents standing supports at one height and opens
flow paths as they fail. An elevated channel drains at its first broken
centreline section from upstream. Stored water follows the authored
basins. Free pieces feel the current without feeding their displacement
back into the street calculation. Arbitrary tunnels, erosion of the valley bed and
floating reservoirs remain open.
