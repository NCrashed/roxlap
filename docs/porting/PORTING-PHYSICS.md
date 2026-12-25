# Physics for a streamed voxel world

Research note, 2026-12-25. Roxlap 0.33.0 at `ad1170e`, I Stand Here at
`b03ec9d`. The two programs in [physics/](physics/) are isolated experiments.
The probes are independent of the runtime.

**Implementation update.** [`roxlap-physics`](../../crates/roxlap-physics/README.md)
now provides the optional Rapier adapter, asynchronous terrain collision around
multiple anchors, and examples for stacking, bulk sleep and Hertz contact.
The measurements below describe the original probes. The crate README records
a separate 256-brick run through the adapter.

## Recommendation

Start with **one CPU rigid-body world per interacting scene**, using
[Rapier 3D f64](https://github.com/dimforge/rapier/blob/master/CHANGELOG.md)
behind an optional Roxlap adapter. Keep VXL as the source of terrain truth.
Give a moving prop one body and a small set of shapes. Bake collision tiles from
nearby solid runs off the simulation thread. Start with merged boxes for flat
architecture and compare [Parry voxel shapes](https://rapier.rs/docs/user_guides/rust/colliders/)
on irregular, editable patches. Reserve full dynamics for objects the player
can affect. Most of the temple should cost **zero solver work**.

The high-risk work is keeping contact geometry consistent during edits,
streaming and player movement. A 256-brick pile settled in a few seconds
in isolation. A naive one-shot conversion of an existing maze took seconds
of CPU time *before the first physics tick*. A five-ball impact also exposed
a separate limit of the general contact solver.

| Interaction | Available now in the candidate backend | Roxlap or game work |
|---|---|---|
| Door | Revolute joint, angle limits, motor, contact filters | Place hinge in local space, decide how a latch, obstruction and re-opening work |
| Crates and bricks | Rigid bodies, rotation, friction, contact manifolds, sleeping, selective CCD | Spawn validation, materials, cost limits, support removal and save/restore |
| Tether | Single maximum-distance [rope joint](https://github.com/dimforge/rapier/blob/master/src/dynamics/joint/rope_joint.rs) | Draw slack separately when the cable itself cannot touch anything |
| Hanging bridge | [Soft ropes](https://rapier.rs/docs/user_guides/rust/soft_bodies/) and [two-way particle attachments](https://github.com/dimforge/rapier/blob/master/src/dynamics/soft_body/soft_body_motion.rs) to rigid planks | Build the rest curve, couple rider weight, handle anchors and cuts, render the cables |
| Loose rope over rocks | Capsule links and spherical joints passed the floor test | Choose link length, filter neighbours, test snagging and self-contact. The soft wire fell through voxel floors |
| Newton's cradle | Hinges and ordinary impacts | Choose a local contact law or an ideal puzzle rule if clean transfer matters |

## Evidence from the probes

Linux x86-64, Intel Core i7-12700H, release builds, Rust 1.103 nightly,
`rapier3d-f64 0.36.1` and `parry3d-f64 0.31.1`, default features, no
Rapier parallel feature. SI units with +Z down. Timings are local,
single-process observations with no CPU pinning. They exclude the game,
rendering, audio, disk streaming and the character controller. Repeated
timings below are medians of three runs of the same initial conditions.
They do not estimate a Steam minimum CPU or a frame rate.

### Contacts and sleep

[The dynamics probe](physics/dynamics.rs) uses a fixed 60 Hz tick,
four solver iterations, gravity 9.81 m/s², friction 0.7 and zero bounce.
The floor has the same 4 × 4 m footprint in each run. Bricks measure
24 × 12 × 8 cm. They start separated, slightly tilted with lateral
velocities, inside four walls. The wide drop starts in an 8 × 8 × 4 arrangement,
the dense drop in 4 × 4 × 16. The stack is free-standing, with ten
50 cm cubes and a 1 mm gap between neighbours. Ranges give the two
batch medians (three runs per batch). Absolute CPU timings varied between
batches, while final poses and sleep ticks repeated.

| Test | Floor | p95 per step, first 2 s | All asleep from | p95 per step, last 1 s |
|---|---|---:|---:|---:|
| 10 cubes | 5 cm voxels | 0.014–0.020 ms | 0.73 s | 0.17–0.24 µs |
| 256 wide | Single box | 0.87–1.27 ms | 1.97 s | 0.23–0.33 µs |
| 256 wide | 10 cm voxels | 1.10–1.57 ms | 2.02 s | 0.24–0.34 µs |
| 256 wide | 5 cm voxels | 1.53–2.01 ms | 1.87 s | 0.23–0.33 µs |
| 256 dense | Single box | 1.25–1.89 ms | 1.75 s | 0.24–0.36 µs |
| 256 dense | 10 cm voxels | 1.31–1.97 ms | 2.27 s | 0.22–0.34 µs |
| 256 dense | 5 cm voxels | 1.31–2.03 ms | 2.33 s | 0.23–0.33 µs |

Only `PhysicsWorld::step` is timed. The first interval includes any early
sleep. Sleep time is the first tick of uninterrupted sleep through 10 s.
No brick centre crossed the floor by more than 10 cm or escaped the
4 × 4 m footprint. Walls limit lateral travel. Open heaps, interpenetrating
spawns, repeated impacts and destruction need their own tests. The last
column is effectively an idle world call. Sleeping objects still occupy
memory and spatial indices.

Sleeping alone can hide a poor stack. On the 5 cm floor the top cube
drifted 24.2 mm sideways and ended 23.1 mm below its ideal resting centre.
Eight iterations reduced sideways drift to 8.6 mm but still left 22.5 mm
of height loss across the stack. The wide pile's early p95 rose from
2.01 to 2.66 ms in one batch and from 1.53 to 1.81 ms in the other.
Test tolerances, contact softness, smaller steps and local
iteration increases before adopting a global preset. Never create an
overlapping pile and rely on a very large separation impulse.

The `tiles` control deliberately fragments the same level floor inside
one fixed collider. For the wide drop in a separate three-run batch,
early p95 was **0.83 ms** for one slab, **0.91 ms** for a compound of 64
half-metre boxes, **1.38 ms** for a compound of 1,600 ten-centimetre boxes
and **1.10 ms** for 1,600 ten-centimetre voxels. All four settled. The
ten-cube stack drifted about 41 mm laterally on the 64-box surface against
23 mm on the slab. Even a perfectly flat surface can behave differently
after splitting. This control keeps the geometry simple and does not
exercise independent tiles being replaced at runtime.

### Actual world geometry

[The snapshot probe](physics/snapshots.rs) reads the game's compact
`.rxs` files before runtime composition, visits resident `query_grids`,
skips local z=255 and applies Trial's exposed water colour veto. Hidden
solid interiors remain solid. Overlapping grids count independently.
This is a geometry inventory, including dense underground material.
No game assets are needed for the synthetic tests.

For each nonempty chunk it builds both an explicit `Voxels` shape and a
`Compound` of cuboids. The latter merges identical vertical spans along X,
then identical X ranges along Y, checking the reconstructed voxel count.
Both use the same occupancy. Timings separate the shared scan, which
collects both input formats, from construction. Box times include sorting,
merging, shape allocation and the compound BVH. Voxel times start with an
already expanded array of occupied coordinates. Disk I/O, snapshot decode,
physics-world insertion, contact generation and shape destruction are excluded.

| Snapshot | Chunks | Solid cells | Merged boxes | Shared scan | Boxes build | Voxels build | Voxel shapes¹ |
|---|---:|---:|---:|---:|---:|---:|---:|
| bud-paint | 16 | 6,799,248 | 11,942 | 61 ms | 13 ms | 353 ms | 20.0 MiB |
| ruins | 17 | 1,782,279 | 13,939 | 10 ms | 8 ms | 105 ms | 7.0 MiB |
| tide | 16 | 43,234,005 | 108,770 | 411 ms | 54 ms | 2,089 ms | 84.7 MiB |
| labyrinth | 72 | 53,779,137 | 103,070 | 363 ms | 103 ms | 2,748 ms | 135.6 MiB |

¹ Sum of Parry `total_memory_size()` estimates if every shape were retained.
The probe releases each shape. This excludes input, allocator overhead,
world bookkeeping and source VXL. Compound memory was not measured.

For `labyrinth` the p95 construction time **per nonempty chunk** was 3.16 ms
for merged boxes and 109.15 ms for voxels, before the common scan. The
busiest chunk by box count had 8,612 children. A separate fully filled
128 × 128 × 256 synthetic chunk used a 96 MiB coordinate list and took
256 ms just to build a roughly 5.86 MiB voxel shape. That synthetic upper
bound includes the last plane. Expanding every solid cell is especially
wasteful in deep rock. The production box path should consume runs directly
and split only where collision policy changes.

**Construction speed does not decide the contact representation.** Large
compounds can generate many contact candidates and catch on internal edges.
Measure sliding and resting on the same rough floor with both backends.
Try 16³ and 32³ collision tiles inside a storage chunk, plus an authored
slab for a large flat floor. Measure tile count, child count, memory,
p95 build/install time and p95 step time together. Do not instantiate
103,070 separate rigid bodies. Avoid duplicate floors where tiles meet.

### Hinges, ropes and bridge

- A 20 kg, 1 m wide door started at 5 rad/s on a vertical edge hinge.
  With limits of 0–90° it stopped at 90°, slept within 5 s and showed
  about 7 µm peak anchor error. This was an isolated free swing. Test a
  wedged crate with a torque-limited motor before using it as a gameplay door.
- A 1 m soft wire with 11 particles and a 3 cm radius fell from 40 cm.
  Its midpoint stopped 3 cm above a box, but fell about 19.6 m in 2 s
  through a single layer of either 5 cm or 10 cm voxels, at both 60 and
  240 Hz. Ten rigid capsule links joined at their tips, with adjacent
  pair collisions disabled, rested on all three floors at 60 Hz. Treat
  wire-versus-voxel contact as unverified beyond this failure case. The
  experiment does not establish a library-wide cause. Use capsules or
  filtered box proxies where contact with rock matters.
- The 3 m bridge has two tension-only cables with 11 particles each, both
  ends pinned. Each of nine 6 kg boards attaches to one particle on each
  side. The cables start on a curved rest path with 22 cm central sag.
  Cable collisions are disabled. Boards and cargo collide normally.
  With default cable material at 60 Hz, sag reached 63 cm before loading.
  Tuning stiffness matters more here than simply increasing iterations.
- With spring frequency 240 Hz, damping ratio 1, air damping 1.5, 120 Hz
  ticks and eight extra solver iterations, central sag was 22.8 cm after
  4 s. Dropping a 30 kg box from a 10 cm clearance produced 29.8 cm peak
  sag and 25.8 cm at 4 s under load. Four seconds after unloading it was
  23.2 cm. This high-cost setting only demonstrates feasibility.
  Two attachments leave a board free to pitch around the line between
  them. Test off-centre footsteps and add separated fore/aft support or
  limited torsion if the deck flips. Test heavier riders and moving anchors.

### Newton's cradle needs an explicit target

Five equal spheres of radius 5 cm start touching in a line. One or two
enter at 1.5 m/s, the rest are stationary. Friction is zero, restitution
one. Sample horizontal velocities after 50 ms. First isolate the impact
without gravity or suspension, then repeat at the bottom of 1 m pendulums
with matching angular velocities. The latter test includes gravity and
external anchor reactions, so horizontal kinetic energy alone is not a
conservation test for the suspended system.

| Case | Horizontal speeds from left to right, m/s | Fraction of initial axial kinetic energy |
|---|---|---:|
| One incoming, free, 60 Hz / 4 | −0.522, 0.114, 0.495, 0.780, 0.633 | 68.4% |
| One incoming, free, 60 Hz / 16 | −0.477, 0.125, 0.435, 0.800, 0.618 | 64.6% |
| One incoming, free, 600 Hz / 4 | −0.439, 0.101, 0.429, 0.613, 0.796 | 62.1% |
| One incoming, hinged, 60 Hz / 4 | −0.521, 0.110, 0.491, 0.775, 0.628 | — |
| Two incoming, free, 60 Hz / 4 | −0.219, 0.375, 0.701, 0.943, 1.201 | 66.9% |
| One incoming, local Hertz model | −0.107, −0.045, −0.022, 0.190, 1.483 | ≈100% |
| Two incoming, local Hertz model | −0.169, −0.063, 0.322, 1.201, 1.710 | ≈100% |

Free-chain linear momentum was conserved to the printed precision.
Reversing insertion order changed the first row's last speed to 0.600 m/s.
With **5 mm gaps and 600 Hz** the separate binary impacts gave the ideal
one-out and two-out results. Closing the gaps changes the problem. CCD can
help find a fast impact but cannot define the simultaneous impact law.

Momentum and energy alone do not determine all outgoing velocities for
three or more balls. See Smith et al., [Reflections on Simultaneous
Impact](https://www.cs.columbia.edu/cg/rosi/), and Hutzler et al.,
[Rocking Newton's cradle](https://faraday.physics.utoronto.ca/Practicals/Modules/FormalReport/AJP_Newtons_Cradle.pdf).
The reference in the probe uses a one-dimensional chain of 1 kg masses,
compression-only force `F = 10⁹ max(δ, 0)^(3/2)` in SI units and velocity
Verlet. Halving the step from 10 to 5 µs changed outgoing speeds by less
than 0.0004 m/s in these cases. No damping, gravity or calibrated steel
parameters are included. Small recoils are physically plausible.

For a **puzzle** with identical balls and a guaranteed count, define
ideal one-dimensional transfer explicitly at the bottom of the swing.
For a **physical exhibit**, resolve local compression waves only during
an impact, check convergence and let the pendulums swing normally between
impacts. In both cases assign each internal contact to a single solver.
Filter the corresponding general ball pairs. Never apply two impulses to
the same collision or run the entire temple at microsecond timesteps.

## Why this design

A voxel is a sample of geometry. A rigid object can contain millions of
samples and still have just one pose, one linear velocity and one angular
velocity. Splitting a board into independent masses makes rigidity itself
an expensive numerical problem. Use rigid shapes for boards, doors and
bricks. Use particles or articulated links only for flexible parts. Keep
voxel connectivity for cuts and separation. This division also leaves
gameplay identical under CPU and GPU rendering.

| Candidate | Strength for this project | Cost or uncertainty |
|---|---|---|
| [Rapier](https://github.com/dimforge/rapier) + Parry | Rust, f64, native voxel and compound shapes, joints and rope attachments in one step | Soft wire failure above, seam behaviour and contact quality still need tests |
| [Jolt](https://github.com/jrouwe/JoltPhysics) | Credible alternative for large active piles, multithreaded rigid simulation, constraints and soft bodies | C++ integration, build targets and precision configuration. Its author describes [per-tile static compounds](https://github.com/jrouwe/JoltPhysics/discussions/1067) for editable polyhedral terrain. Roxlap still needs a geometry adapter |
| [Avian](https://github.com/avianphysics/avian) | Rust, ECS scheduling, extensible constraints | Tied to Bevy's ECS and schedules. Roxlap currently owns its host loop and scene |
| Custom contact solver or all-particle XPBD | Maximum control over specialised contacts and deformation | Would own collision detection, manifold reduction, friction, warm starting, sleep, joints and their interactions. Revisit only after isolating a measured backend limitation |

Only Rapier was benchmarked here. This is a fit decision. A fair Jolt
comparison would use identical shapes, material policy, tick rate and
stability criteria. [Gustafsson's account of Teardown](https://80.lv/articles/teardown-developer-breaks-down-multiplayer-and-voxel-destruction-tech)
supports the feasibility of optimised voxel collision and destruction.
It does not specify enough to infer a proprietary solver or predict our
performance.

For piles, a persistent set of contact points should support a broad face
without constraining every exposed voxel. Reusing earlier impulses helps
an iterative solver support weight across many contacts. Excessive
penetration correction can itself launch objects. Catto's
[Solver2D](https://box2d.org/posts/2024/02/solver2d/) explains the mechanics
of accumulation and warm starting. Macklin et al.,
[Small Steps in Physics Simulation](https://mmacklin.com/smallsteps.pdf),
show why smaller steps can help XPBD. Neither source predicts a specific
3D Rapier tuning. Benchmark full ticks separately from internal solver
iterations and CCD subdivisions. For assemblies with loops, start with
[impulse joints](https://rapier.rs/docs/user_guides/rust/joint_constraints/).
Reduced-coordinate trees fit a serial mechanism better than two cables
cross-linked by a deck.

## What Roxlap already has

- [Scene and transforms](../../crates/roxlap-scene/src/lib.rs) provide
  f64 poses, rotated grids, individual voxel sizes and sparse VXL chunks.
  Build physics from `query_grids`. Presentation-only copies must never
  collide. Invisible gameplay grids may still block movement.
- [Collision queries](../../crates/roxlap-scene/src/collide.rs) answer
  occupancy. A world box becomes a conservative local AABB for rotated
  grids. There is no contact patch or impulse. Preserve `Solidity`,
  including hidden run interiors and the configurable last plane.
  [GridView::for_each_run](../../crates/roxlap-core/src/grid_view.rs)
  already reads half-open mip-0 runs, including air-terminal columns.
- [CharacterBody::walk](../../crates/roxlap-scene/src/character.rs)
  handles movement, stepping and water. In the game the gate is scripted
  (`src/trial/gate.rs`) and the ship already has special deck handling
  (`src/trial/voyage.rs`). Preserve those behaviours while introducing
  generic moving supports.
- [Island extraction and fracture](../../crates/roxlap-scene/src/islands.rs)
  already find disconnected material, produce KV6 models and partition
  pieces. Detection uses six-neighbour connectivity and a default
  4,096-voxel budget. Larger components can be treated as supported.
  A structural component and an island of bodies joined by live contacts
  are two different graphs.
- [DebrisSystem](../../crates/roxlap-render/src/debris.rs) falls vertically
  with cosmetic rotation and an unrotated AABB against the scene. Keep it
  for cheap fragments. Use [sprite instance transforms](../../crates/roxlap-render/src/lib.rs)
  for live body poses. No voxel rebake is required when a prop moves.

## What to implement locally

### Ownership and units

An optional `roxlap-physics` crate can depend on `roxlap-scene` and the
backend. The host owns the world and maps stable game IDs to temporary
body, shape and joint handles. Keep handles, events, queries and material
parameters independent of Rapier types in public APIs. Convert vectors at
that boundary. This probe resolved glam 0.34 for Roxlap and 0.33 via glamx
for Rapier. Keep headless stepping independent of the renderer.

Pick one world-unit-to-metre conversion for a scene. Trial's 26-unit
character and 140-unit/s² gravity suggest trying 14 world units per metre
(1.86 m and 10 m/s²). Confirm with the game before standardising it.
Preserve +Z down. Convert local cell centres with `(index + 0.5)`, grid
scale, rotation and origin, then convert world units to metres. Never
multiply a grid's scaled translation twice. A pose change moves a body.
A scale change invalidates shape and inertia.

Use one authoritative writer for each pose. Static terrain is fixed.
Scripted doors and boats submit the **next kinematic pose** every tick.
Free objects return solved poses to the host. A grid bound to a dynamic
or kinematic body must be excluded from fixed terrain construction.
A sprite and its scene representation must not produce duplicate contacts.

Start with an accumulator at 60 Hz. The game's `draw` currently supplies
a variable frame delta capped at 0.10 s. Limit catch-up and record
overruns. Never turn a backlog into one giant step. On each tick install
ready tiles, apply edits and input, update kinematics, advance the world,
collect events and publish poses. Interpolate only visual snapshots.
Test 120 Hz where warranted. Use [CCD](https://rapier.rs/docs/user_guides/rust/integration_parameters/)
selectively for fast, small objects.

### Streamed terrain and edits

1. Request exact mip-0 terrain around players, moving supports, joint
   anchors and the swept bounds of awake bodies, with a margin for
   measured loading latency and braking distance. Add hysteresis and
   explicit destination leases with expiration. [Detail preload](../../crates/roxlap-scene/src/preload.rs)
   is a useful trigger but GPU residency does not imply collision readiness.
2. Use [the archive](../../crates/roxlap-scene/src/archive.rs) on workers.
   A cold `ArchivedChunk::load` can read and inflate a page. Distinguish
   known empty, loading, ready and failed. Keep the last valid collider
   or stop motion at the ready boundary, and gate a teleport on collision
   readiness. Camera visibility must never remove a floor under a body.
3. Build from immutable snapshots. Tag jobs with grid identity, page
   generation, geometry revision, material policy and relevant neighbours.
   A chunk version of zero can mean absent or freshly installed. Colour
   and light changes may also bump versions. Do not consume the renderer's
   `take_chunk_dirty`. Add a collision change journal with independent
   readers, including edits that change passability, install and eviction.
4. Commit related cells and replacement shapes together between ticks.
   Reject stale jobs. For cuts under an active stack, either update a
   small collision patch immediately or publish the edit with its new
   shape. Wake intersecting sleeping bodies and affected contact islands.
   Replacing a whole temple on every carve would discard stable contacts.
5. For equal, lattice-aligned Parry tiles, test
   [`combine_voxel_states` and `propagate_voxel_change`](https://github.com/dimforge/parry/blob/master/src/shape/voxels/voxels_neighborhood.rs).
   These exchange neighbour information across boundaries. Rebuild exposed
   edges on unload. They do not fix seams between unrelated rotated grids
   or box compounds. Avoid overlapping solid halos. Test a sliding crate
   and a resting stack straddling a seam in both directions.
6. Retain active constraints and their supports together, including both
   ends of a bridge. A distant, fully sleeping group can be persisted with
   poses, joints, velocities and support revisions. Validate support before
   restoring sleep. Budget pinned pages, shape bytes, worker scratch space,
   per-tick installs and active contacts separately.

### Dynamic props, controller and destruction

- Prefer a box for each brick, door leaf or plank. Use spheres for balls,
  capsules for short links and a small compound or convex decomposition
  for irregular pieces. A single convex hull fills holes. A heightfield
  misses ceilings and caves. Avoid forcing rendered detail into collision
  geometry. Keep collision materials separate from lighting and texture.
- Use shape-derived mass properties for simple uniform props. For uneven
  fragments sum `density × cell_size³` per cell, compute centre of mass and
  shift each cube's inertia using the parallel-axis theorem. The KV6 pivot
  is the bounding-box centre. Preserve its offset from the mass centre.
  During fracture remove the old solid before enabling the pieces, inherit
  `v + ω × r` at each new centre plus parent angular velocity, and limit
  active fragments by size and gameplay importance. Dust stays cosmetic.
- Preserve the existing controller first. Add dynamic-body sweeps to its
  motion and support queries and merge hits by earliest time along each
  move. Exclude its own proxy. Carry feet by the support's local point
  transform, with point velocity `v + ω × r` on release. Apply bounded
  push impulses and distribute rider weight over actual supports once per
  tick. A kinematic rider alone can act like infinite mass. Avoid double
  gravity, double deck motion or counting both an explicit load and a
  solved player contact. A dropped test box does not prove walking works.
- Start with low restitution for masonry, plausible density ratios and
  validated spawn clearance. Measure contact count and awake islands.
  Allow [sleep](https://rapier.rs/docs/user_guides/rust/rigid_body_sleeping/)
  without rewriting poses or reapplying constant tiny impulses each frame.
  One connected moving pile can cost more than many isolated props. Set
  limits on new fragments before degrading the accuracy of existing contacts.

## Suggested first milestone

Build a headless fixture and a small optional lab using one real temple
floor spanning two collision tiles. Drop ten boxes and a dense 256-brick
heap. Slide a crate over the seam, let it sleep, cut the supporting floor,
evict and reload the neighbour, then approach from a cold teleport.
Compare merged boxes and voxel shapes under the same motion and edits.
Record p50/p95/p99 step, install and worker times separately, peak memory,
awake bodies, contacts, drift, penetration, wake latency and lost supports.
Repeat at several render rates with a fixed physics clock. A useful first
target to test is ≤3 ms p95 for the active 256-brick step on the reference
machine and less than 1 cm lateral drift for the top cube. These are
proposed engineering targets.

Only after that, add a hinged door jammed by a crate, a loaded bridge with
an off-centre walking character, and the loose cable over a corner.
Validate support, momentum on jump, breakage and unload behaviour. Keep
the cradle as an independent impact test. Profile on a weaker laptop with
rendering and streaming active before setting budgets for players.

## Reproduction

From the Roxlap root with its pinned nightly (or inside `nix develop`).
These Cargo scripts build outside the workspace. The second command
assumes a sibling game checkout. The first probe needs no assets.

```sh
for scene in pile dense tiles bridge impact terrain; do
    cargo -Zscript run --release --manifest-path docs/porting/physics/dynamics.rs -- "$scene"
done
cargo -Zscript run --release --manifest-path docs/porting/physics/snapshots.rs -- \
    ../istandhere/assets/bud-paint.rxs ../istandhere/assets/ruins.rxs \
    ../istandhere/assets/tide.rxs ../istandhere/assets/labyrinth.rxs
```

Repeat three times for timing medians. `Slab` is the box control.
The number in `Voxels(n)` and `Tiled(n)` is the number of cells per metre.
The two pile p95 values are microseconds for the first 120 and last 60
ticks. `since` is the first continuously sleeping tick. Bridge values are
central Z before loading, maximum under load, after 4 s loaded and after
4 s unloaded. `p_x` and `K_x` are ratios to the initial axial momentum
and kinetic energy. The snapshot program applies the game's water tag
unconditionally. Change the material filter for unrelated worlds.
