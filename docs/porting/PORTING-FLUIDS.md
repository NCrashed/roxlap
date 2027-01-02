# Liquids and gases in streamed voxel worlds

Design study, 2026-12-30. Baseline [Roxlap 0.34.0](../../CHANGELOG.md)
at `973225f`. The [standalone experiment](fluids/main.rs) runs on the CPU.
The [flow kernel](../../crates/roxlap-fluids/src/flow.rs) powers the
[Thermae water bench](../../crates/roxlap-fluids/README.md#water-and-steam),
the [Cascades dam](../../crates/roxlap-fluids/README.md#cascades),
the [Estuary canal](../../crates/roxlap-fluids/README.md#estuary),
the [Ballast tank](../../crates/roxlap-fluids/README.md#ballast),
the [Junction waterworks](../../crates/roxlap-fluids/README.md#junction),
the [Forge smithy](../../crates/roxlap-fluids/README.md#forge)
and the [Sun Dam](../../crates/roxlap-fluids/README.md#sun-dam).
The **Engine proposal** below describes the wider streaming,
thermal and scheduling design. The current kernel owns its own pages and
does not change scene save fields.

**Recommendation.** Use conservative six-neighbour transfers for falling
water, spreading puddles, steam and smoke. Add an optional pressure pass
that transmits a bounded flow along a verified, liquid-filled path.
Use local rules alone when the game wants strictly local propagation.
Leave the ocean and authored swimming zones as [WaterVolume](PORTING-WATER.md).
Simulate the breach, stream, cistern or boiler that the player can change.

## What runs today

Press **5** in Thermae, close **V**, then open **G**. The raised cistern
floods seven steps. The left pool rises while the right stays dry.
Reopen **V** to fill the second pool from below. **U** pumps from the
right pool to the cistern. **H** evaporates water and emits smoke into
a separate chimney. **C** collects vapour on the ceiling. **F** operates
the smoke damper. The [bench tests](../../crates/roxlap-scene-demo/src/scenes/thermae/bath/tests.rs)
check the pump, exhaust and condensate. The [steam room](../../crates/roxlap-fluids/README.md#steam-room)
starts with the sluice shut and both thermal contacts enabled.

- **Storage.** `FluidWorld` uses signed 16³ pages. An open-cell mask costs
  512 bytes. The first fill allocates 48 KiB for the three fields and
  the first closed gate allocates 4 KiB of face flags. Unused capacity
  represents air. All three species together fit in 65,536 quanta.
  Filling a cell with water can displace gas across the same open face.
- **Transport.** One synchronous tick visits disjoint pairs at 30 Hz.
  Horizontal water differences of one quantum stay put. Vapour and smoke
  drift towards available space with an upward bias. A page sleeps after
  two quiet ticks. An edit or transfer wakes it. A sleeping neighbour
  still participates in seam exchange with active pages.
- **Pressure.** `add_pipe` registers an ordered horizontal path with
  vertical risers. The kernel checks all faces on each active tick,
  fills deficits and uses the remaining budget to balance the heads.
  It can finish a partial layer and start the next in the same tick.
  In the [sparse regression](../../crates/roxlap-fluids/src/flow/tests.rs),
  the four widths below first reach the quarter-cell threshold after
  **17, 20, 38 and 136 ticks** respectively. The table retains the original
  dense probe results for comparison.
- **Junctions.** [Junction](../../crates/roxlap-fluids/README.md#junction)
  uses `add_pressure_network` to mark three risers in one rectangle.
  The solver discovers the tee and the bypass from live water and open
  faces. The wheels use actual pump deliveries. `tick_with_pressure`
  meters pressure crossings in either direction.
- **Scheduling.** [FlowWorker](../../crates/roxlap-fluids/src/flow/worker.rs)
  accepts one batch at a time. It yields between bounded units without
  changing sweep order and publishes only completed deltas. Estuary runs
  at up to 30 Hz, with 120 units per allowance and two ticks of clock debt
  at most. Each changed page projects to wet runs on the worker. The reader
  stitches the surface to its neighbours. Commands, including disk I/O,
  run at tick boundaries outside the solver budget.
- **Terrain and residency.** [Versioned masks](../../crates/roxlap-fluids/src/flow/terrain.rs)
  follow resident chunks without faulting archived terrain. Excavation
  opens flow paths. A solid brush cannot bury water, vapour or smoke.
  The Estuary camera selects at most 22 fluid pages over resident terrain.
  Unloaded edges seal until their neighbours return. Cold pages and their
  inventories stay part of the world. [F5 and F9](../../crates/roxlap-fluids/src/flow/checkpoint.rs)
  save and restore the whole domain with a terrain attachment. Incremental
  checkpoint deltas and discovery of unmarked 3D caves remain open.
- **Heat.** The [thermal ledger](../../crates/roxlap-fluids/src/flow/thermal.rs)
  adds 16 KiB on the first nonzero sensible heat in a page. Water, smoke
  and steam advect energy through open faces, pipes and displacement.
  Each open pair also conducts one eighth of the equilibrium exchange,
  rounded towards zero. Vapour holds 540 extra units per quantum.
  Thermally driven boiling uses energy above 100 °C. Condensation requires
  a fluid temperature at or below 90 °C and a sink with capacity left.
  The bench conserves 189 cell equivalents of water. Its initial heat
  equals fluid energy plus both plates and the cumulative flue export.
  The Newcomen pump still runs its own thermodynamic cycle.

### Drawing adjacent volumes

[Thermae](../../crates/roxlap-scene-demo/src/scenes/thermae/works.rs)
uses a filled one-voxel sprite scaled to fit each wet span or gas cell.
Assign a `Material::volumetric` material and call
`renderer.set_sprite_instance_volume_units(id, VolumeUnits::World)`.
This makes the material opacity apply over one world unit. With equal
colour and density, splitting a box along the ray preserves the total
absorption. The default `VolumeUnits::Model` measures distance in local
voxels, preserving the appearance of existing scaled models.

For a uniform medium, use full-bright lighting and disable hard shadows on
the parcels. This keeps lighting on internal faces from revealing the grid.
The bench sums water within each uninterrupted wet span before adding one
surface. A dry gap leaves separate drops. Steam and smoke keep their own
concentration in each cell, including along the depth of the tank. The
[display history](../../crates/roxlap-scene-demo/src/scenes/thermae/works/history.rs)
averages each span at its base and each gas layer across two consecutive
simulation ticks, before the opacity curve. Grouping spans first keeps
falling drops separate from puddles. Pause retains the pair. Reset clears
it. Loading pairs the restored tick with a one-step preview on a private
copy so a paused tank also looks stable. Neither saves nor meters use
the filtered values.

### Breaching a dam

[Cascades](../../crates/roxlap-scene-demo/src/scenes/thermae/cascades)
couples a 29 × 32 × 21 catchment and an 11 × 8 warehouse extension
to the terrain. Each dam cell covers
a six-voxel cube. A cut removes masonry from the top, then opens fluid
cells until a terrain probe finds the next solid block. Repeating the
same cut leaves the water alone. Rebuilding the wall resets the entire
basin. Ballast tests moving solids independently of these terrain edits.

The basin starts with 2,088 full cells of water uphill and 232 below.
Each horizontal column has one floor and one free surface. The scene
uses `tick_with_flow` to update column totals incrementally. The pump
accounts separately for the amount accepted uphill. The tests compare
these totals with a full grid scan during a breach and recirculation.

For each downstream face the scene sums signed water transfers over
height and smooths the result over several ticks. The two wheels and
spray respond to that current. Surface patches share an edge along a
terrace. At a drop, moving water draws a falling sheet down to the next
pool. The surface approximation merges vertically separated drops in a
column, so the bathhouse still uses separate wet spans for its cutaway.

### Floating bodies and hydrostatic failure

The warehouse starts dry. The two jambs stay sealed. The six fluid
faces across the opening are sealed at every height until the door fails.
For each half-metre strip, `water_load` integrates the pressure difference
between waterlines on the two sides. The unbraced door breaks above
45 kN. The braces are an ideal lock. Neither failure nor release depends
on the time since a dam breach.

On failure the demo removes the door voxels, opens the valves and spawns
six cuboids. The impulse for each board comes from the work done over
0.125 m of latch travel. It acts at the centre of pressure. Boards above
the waterline drop under gravity. This is a hydrostatic latch model and
omits transient wave impact and wood fatigue.

The [cargo adapter](../../crates/roxlap-scene-demo/src/scenes/thermae/cascades/cargo.rs)
converts face flux to a horizontal velocity by averaging opposing faces
and dividing by water depth. A half-cell depth floor and a 7 m/s speed
limit bound thin films. Rapier samples each selected box at 27 rotating
points, accounting for the velocity of the body at each point. Two
successful 60 Hz steps complete each 30 Hz water tick. A pending terrain
collider delays the next tick without accumulating forces. The door
changes the flow grid once. Loose cargo in Cascades samples the water
without changing the grid.

### Displacement in a sealed tank

[Ballast](../../crates/roxlap-fluids/README.md#ballast) couples an upright
24 × 10 × 16 domain to one kinematic piston and one vertically guided
Rapier box. Cells measure 25 cm per side. The two bodies displace water
independently. The float samples the 24 columns immediately outside its
5 × 5 footprint. Summing liquid quanta gives a useful waterline in this
single-basin geometry. A strict pressure head stops at the first partial
layer, even if an unfinished redistribution leaves more liquid above it.
The pressure solver retains its contiguous-column rule.

The [placement transaction](../../crates/roxlap-fluids/src/flow/displacement.rs)
checks the previous footprint, then groups connected wet donor cells
across open faces. Each group launches one breadth-first search in a fixed
neighbour order. This avoids flooding the same basin once per piston cell.
The search can traverse the incoming slab and reach newly released cells.
Retained solids, closed faces and non-resident space stay sealed. Destinations
share staged capacity across groups. Only a complete plan changes the masks,
publishes dirty pages and wakes the affected fluid. A rejected proposal
leaves the entire old footprint and inventory intact. The search budget
counts dequeued cells across groups, in addition to the footprint scans.

The [regression](../../crates/roxlap-scene-demo/src/scenes/thermae/ballast/tests.rs)
checks the inventory after every tick of a full stroke, reversal and drop.
It also fills all headroom to check refusal and drains the tank for a retry.
A cold collider can interrupt a physics pair without repeating the stroke.
The box snaps to whole cells with hysteresis while its visible position and
buoyancy remain continuous. This test covers volume and buoyancy feedback.
Arbitrary rotations, swept footprints and momentum feedback remain open.

### Measure the combined solver

```sh
cargo run --release -p roxlap-fluids --example flow_bench
```

The [benchmark](../../crates/roxlap-fluids/examples/flow_bench.rs) mixes
all three species across eight pages. It measures 200 ticks in batches of
ten after ten warm-up ticks, excluding setup, cloning and inventory checks.
On the i7-12700H pinned to logical CPU 2, the median of three release
runs was **1.731 / 1.838 / 1.927 ms** at p50 / p95 / p99 for 95,232
faces. Under concurrent load p95 exceeded the 2 ms target. The much
smaller headless bath measured **0.128 ms p95** over a 1,800-tick
sequence of flooding, pressure equalisation, pumping, heating and
condensation. These timings exclude graphics and do not predict frame rate.

## What the experiment established

### Can water rise in the other arm?

Two open 24-cell arms start with 17 and 1 cells of water above a full bottom
row. The width includes both corners. One cell per cross-section, no inlet
or drain. Run 1,800 ticks at a nominal 30 Hz. Measure each arm by summing
`min(mass, FULL) / FULL` above the bottom row. This counts partially filled
layers during compression. Report the first tick from which the absolute
gap stays at most 0.25 cell through the end of the run.

| Bottom width | Gravity only, gap at 60 s | Local compression, gap at 60 s | Filled path, gap at 1 s | Filled path, time to threshold |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 16 | 13.768 | 0.000 | 17 ticks / 0.57 s |
| 32 | 16 | 14.830 | 0.006 | 21 ticks / 0.70 s |
| 128 | 16 | 15.203 | 0.790 | 40 ticks / 1.33 s |
| 512 | 16 | 15.203 | 6.863 | 140 ticks / 4.67 s |

- **Gravity** fills the lower cell first. Horizontal neighbours split their
  combined mass evenly. A one-quantum difference stays put. A level full
  pipe has no sideways gradient and this rule cannot lift water.
- **Local compression** allows a full cell to carry an extra 1/512 of its
  capacity per cell of head. Pressure diffuses across pairs. Some water
  goes into compression before any reaches the outlet. At this stiffness
  and sweep count it is too slow for a puzzle. A smaller gap alone does
  not prove transport. The tests also check that the receiving arm rises.
- **Filled path** uses gravity plus a flux between two exposed ends.
  Every edge in the saturated run carries the same amount, so the interior
  changes cancel. The path in [tube.rs](fluids/tube.rs) is known in advance.
  This measures gameplay response for tunable conductance, not the cost of
  discovering networks in an arbitrary cave.

A separate empty-pipe test pours 17 cells into an eight-cell U. Both arms
settle at 4.5 above the filled base. Waiting for exact saturation can stall
on integer rounding. Spending the entire turn on the first tiny deficit
also stalls as lateral spreading reopens it. Advance the front while budget
remains, debiting every deficit before proceeding. A dry gap cannot transmit
flow past itself. Tests cover a closed face, reversed head, a short pipe,
conservation and bounded flow.

### What does a local step cost?

Single thread pinned to logical CPU 2, i7-12700H, Linux x86-64, rustc
1.103.0-nightly `7e1da703d`, `-O`. Dense boxes with all interior faces
enabled. One sweep visits each face once. Each run warms for 20 ticks and
times 200 with a fresh deterministic mixed field every ten ticks. Median of
three runs for each percentile, milliseconds per sweep. Water and gas
are independent workloads.

| Side | Cells | Faces | Gravity p50 / p95 | Local compression p50 / p95 | Steam + smoke p50 / p95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 4,096 | 11,520 | 0.027 / 0.029 | 0.029 / 0.038 | 0.085 / 0.094 |
| 32 | 32,768 | 95,232 | 0.223 / 0.280 | 0.263 / 0.450 | 0.674 / 0.744 |
| 48 | 110,592 | 324,864 | 0.673 / 0.842 | 0.871 / 1.483 | 2.038 / 2.573 |
| 64 | 262,144 | 774,144 | 1.535 / 1.748 | 2.207 / 4.104 | 5.430 / 6.037 |

The host was busy. The worst run's p95 at 32³ was 2.682 ms for gravity
and 3.738 ms for gas. At 64³ gas reached 11.806 ms. Face lists are prebuilt.
These figures exclude scheduling, phase changes, pressure, terrain updates,
streaming, snapshots, graphics and physics. They cannot establish game FPS.

### Can a boiler feed a condenser without inventing water?

[model.rs](fluids/model.rs) transports two independently capped tracers.
For a vertical pair with upper concentration `a` and lower `b`, upward
transport is `(3b - a) / 8`, truncated toward zero and limited by available
space. Horizontal transport uses `(b - a) / 8`. A hot plate spends latent
heat to evaporate water. A cold plate receives that heat when it collects
condensate. Smoke cannot condense into water.

The eight-cell horizontal duct starts with 65,536 liquid quanta. After
300 ticks the hot plate holds 63,488, the duct holds 524 as steam and the
cold plate has collected 1,524. A separate vertical test checks lift,
smoke conservation and the water and heat ledgers every tick. The plates
have fixed heat capacity. Only latent heat travels with steam here.
The coefficients and thresholds are game units, with no calibration to
thermodynamic data.

### Reproduce from the repository root

```sh
mkdir -p target/fluids-study
rustc --edition 2024 --test docs/porting/fluids/main.rs -o target/fluids-study/tests
target/fluids-study/tests
rustc --edition 2024 -O docs/porting/fluids/main.rs -o target/fluids-study/probe
target/fluids-study/probe
```

On Linux the measured runs used `taskset -c 2 target/fluids-study/probe`
after one warm-up run. The experiment has no external dependencies.

## Engine proposal

See the [thermal machines plan](PORTING-THERMAL-MACHINES.md) for sealed
chambers, shaft work, the Thermae experiment and refrigeration.
See the [granular materials plan](PORTING-GRANULAR.md) for dry heaps,
pore water, erosion and [Tanit](PORTING-GRANULAR.md#tanit).

### Ownership and coordinates

One simulation owner per domain. Start with one aligned, upright grid
per domain, one fluid cell per voxel, +Z down. Convert scale at the
adapter. Keep the CPU kernel independent of the scene, Rapier and GPU.
Use signed page coordinates with Euclidean division. Independent grids
exchange mass only through explicit ports. Arbitrarily tilted dynamic
tanks and momentum exchange with rigid bodies are later work.

- **Terrain** supplies solid occupancy and optional face conductance for
  liquids, gas and heat separately. A grille can vent steam and hold water.
  Derive occupancy from solid runs, including colourless VXL interiors.
  A thin wall or closed valve blocks the shared face in both directions.
- **Fluid pages** own water mass, vapour mass, smoke amount and sensible
  heat. Start with 16³ pages aligned inside Roxlap's 128×128×256 terrain
  chunks. Store separate arrays only for present fields. Four 32-bit
  fields take 64 KiB per fully allocated page, plus masks, metadata and
  caches. Densely covering one terrain chunk would cost 64 MiB in fields
  alone. Default air, ambient heat and dry rock need no field allocation.
  Sleeping wet pages retain compact state. Use wide temporaries and checked
  totals at boundaries. One cell holds 65,536 liquid quanta.
- **Gameplay** reads the latest complete tick. Expose fill, contiguous
  submerged depth in world units, flow, temperature and concentrations.
  A ceiling or dry gap ends the depth scan. Cache wet column spans.
  Distinguish dry, out-of-domain and pending data. Keep
  [Scene::water_depth_at](../../crates/roxlap-scene/src/water.rs) intact.
  Require explicit domain precedence where static water overlaps simulation.
  A sea connection uses an authored reservoir with a head and a maximum
  rate. Record exchanged mass in the source/sink ledger.
- **Presentation** consumes changed tiles and removal records. Quantize
  fill and optical depth only for display. Prototype exposed surfaces and
  translucent density bands via [VoxelTiles](../../crates/roxlap-render/src/tiles.rs)
  and TiledSprites. Measure rebuild and alpha overdraw before choosing a
  dedicated density atlas. Preserve depth order across water, steam,
  terrain and sprites. Never rewrite VXL or rebake collision for fluid motion.

### Material rules

Start with water as the only liquid. Give material definitions a stable ID,
density, flow limits, heat capacity, conductivity, phase partners and optical
properties. Use a uniform page ID until different liquids share a page.
Dispatch by material pair at a contact. An authored rule can exchange heat,
emit vapour or request a solid deposit. Commit the products and consume
the inputs together, subject to space and energy. A rejected terrain edit
leaves the reactants intact.

For a later oil layer, allow a full denser parcel above a full lighter
one to swap once in the gravity pass, carrying its heat with it. Leave
unrepresentable mixed fractions separate until there is an explicit
mixture model. Restrict a pressure link to one liquid. An oil/water stack
needs a sum of density-weighted heads before it can drive such a link.

### One fixed tick

1. Apply commands in sequence at a tick boundary. Patch occupancy and
   face masks, invalidate affected links and wake both sides of edits.
   Reject or defer a placement if displaced water or gas has no destination.
   For mandatory terrain changes, retain the displaced quantities and energy
   in a persistent pending queue until they can escape. Never silently delete.
2. Visit liquid faces in six disjoint batches, Z first, then X/Y. Alternate
   horizontal order and starting parity each tick. Colour a face by the
   global coordinate of its lower-index endpoint on that axis, including
   across page seams. The owner processes it once. Within a batch no two
   faces write the same cell. A barrier separates batches. The local pass can move
   liquid two cells on an axis. Use a rate cap for more viscous liquids.
3. Optionally transmit pressure through verified passages as below.
   In both passes reserve gas space before accepting liquid. Limit inflow
   if trapped vapour or smoke cannot move to an open neighbour. Use the
   actual remaining void fraction for partial cells. Implicit ambient air
   can vent freely in the initial open-air model.
4. Transport vapour, smoke and their sensible heat through available
   gas faces. Conduct heat across permitted contacts. Exchange water and
   vapour only at a wet surface or cold collector with capacity. Queue new
   droplets for the next gravity pass. Every exchange is a paired debit
   and credit capped by donor mass, receiver space, rate and heat budget.
5. Update wake sets and presentation deltas. Publish the completed tick
   and its counters. Persist tick parity and pending work for replay.

A changed cell wakes itself and its six neighbours, including neighbours
across a page boundary. Mark active subregions in 4³ blocks and generate
face batches from masks. Avoid the experiment's dense face lists in the
runtime. Sleep after a full two-tick parity cycle with no transfer, pending
reaction or residual large enough to advance. Retain tiny amounts.
A scheduled heater, leak, gate, arriving page or pressure change wakes its
dependants. A static pressurised tank has no reason to scan its interior.

### Pressure without a whole-world solve

Use `H = -(z + 1 - fill)` for a free surface in grid coordinates. Larger
`H` means higher water. The initial model assumes equal external pressure
at both ends. The probe's per-tick transfer in cell volumes is bounded by

```text
min(available at donor, space at receiver, abs(ΔH)/2,
    0.5, 8 × abs(ΔH) / path_length_in_faces)
```

The resistance term rounds up to the nearest quantum. The half-gap bound
rounds down. The constants are game tuning parameters. Half the gap prevents
overshoot for the two unit columns in the probe. For wider basins debit
actual surface columns and recompute their heads as they empty or fill.
Avoid treating every branch as an independent copy of the same supply.

The [network solver](../../crates/roxlap-fluids/src/flow/network.rs)
implements the bounded horizontal case. Either mark 2–16 risers or
discover them with `rebuild_passages`. Each network fits in a rectangle
of at most 1,024 cells. Active networks compare the floor's open faces,
saturation and presence of free space with the previous scan. Changes or unfinished
priming trigger a breadth-first search from each tap. Each pair uses one
shortest flooded path. A loop supplies a detour when a gate closes. The
solver does not distribute one pair's demand across all parallel paths.

Each local crossing and each priming transfer consumes capacity on its
faces. The remaining offers share donor, intake and face budgets, ordered by
head difference with rotating ties. A port can supply or receive during
the balancing pass. It cannot spend its receipts in the same pass. The
[regressions](../../crates/roxlap-fluids/src/flow/network_tests.rs) exercise
a tee, a cut bypass, isolated channels, sleeping pages, gas locks, replay,
layer boundaries and single-unit worker slices.

A local release run of the [Junction circuit](../../crates/roxlap-scene-demo/src/scenes/thermae/junction/circuit.rs)
measured the pump transfers, solver, meters and three level averages.
Each case used six runs of 420 ticks with a 21 × 12 survey, 50 channel
cells and three 3 × 3 reservoirs. The p95 cost was **0.090 ms** with both
branches open, **0.090 ms** switching one valve every tick, **0.089 ms**
during the scripted tour and **0.009 ms** at rest after 800 unpowered
ticks. These are single-machine measurements without drawing, worker
handoff, streaming or a collapse.

The following steps describe the broader target for unmarked terrain.

1. Start with **simple passages**. Discover maximal unbranched runs of
   open faces between two ports. A port touches a free surface or a
   contiguous wet column leading to one. Allow an authored route as a hint,
   validated against the same masks. Track length, bottleneck, wet spans
   and page revisions. Reject dry crests, unrelated puddles, diagonals,
   closed faces and unknown pages. A newly cut channel primes through the
   first reachable deficit. Do not start a siphon across an air pocket.
2. **Cache geometry separately from saturation.** Build page-local runs
   and boundary contacts on terrain or valve changes. Update saturation
   from fluid deltas. Only dirty spans need revalidation. A valve close,
   drained interior cell or eviction invalidates the affected links before
   any transfer. Rebuild under a separate work budget. Fall back to the
   local rule while a path is unverified. No per-cell flood search per tick.
3. **Then generalise to branches and caves.** Use page-local connected
   wet regions, boundary ports and shared edge capacities. Process a
   bounded set of candidate paths in stable, rotating order. Reserve donor
   and receiver space and the bottleneck on every shared edge. Deduct
   prior local flux from the same allowance. Recheck revisions at commit.
   Update all endpoints together. Carry unserved demand to the next tick.
   Require a T-junction fairness test, a loop and two disjoint pipes in
   one page before enabling this generally. The U probe does not validate
   a multi-port solver, jets, water hammer or pressure forces on structures.

### Steam, smoke and a future atmosphere

Keep **water** and **energy** ledgers. In an isolated domain, including
sleeping pages, archives and pending displacement, these sums must be exact.

```text
water  = liquid + vapour + collected droplets
energy = sensible heat of all carriers and solids + latent_heat × vapour
```

Count each quantity once. Droplets already deposited are liquid. Moving
mass carries its sensible heat and vapour carries latent heat. For external
sources, vents, drains or heaters record their signed contributions.
Use a dead band and a per-contact rate so a nearly balanced surface
does not flash between phases. Start with calibrated gameplay thresholds.
A later temperature-dependent vapour saturation curve allows mist and
condensation on cold ceilings. Deposit a droplet into free space beside
the wall, never inside rock.

The [Forge demo](../../crates/roxlap-fluids/README.md#forge) opts into
[a local draft solve](../../crates/roxlap-fluids/src/flow/draft.rs) over
1,078 candidate cells. Each tick samples resident solids, gates and
liquid occupancy. Vertical links receive a buoyant head from local
temperature above 20 °C, scaled down in dilute gas. Exterior ports
supply pressure boundary conditions. Ten alternating relaxation passes
reuse the previous pressure field. A constant pressure correction per
connected region balances its net exterior air flow even on the first
tick after a door closes. Internal pressures remain approximate.

Each donor meters outgoing smoke and vapour against its initial fill.
The existing transfer and withdrawal operations carry sensible and
latent heat. A weaker symmetric mixing step preserves a concentrated
rising plume. The ordinary flow sweep retains its fixed upward bias.
The [kernel tests](../../crates/roxlap-fluids/src/flow/draft_tests.rs)
cover cooling, closed and flooded ports, flow reversal, a branching
wind path and conservation across pages. The [smithy tests](../../crates/roxlap-scene-demo/src/scenes/thermae/forge/tests.rs)
account for supplied heat, metal, roof tiles and exports during a
quench. Condensation skips the chimney opening and missing roof tiles.
Beyond a vent the demo draws a short history of measured exports.
Outdoor recirculation, smoke deposition and turbulence remain open.

#### Rendering a smoky room

The [Forge renderer](../../crates/roxlap-scene-demo/src/scenes/thermae/forge/gas.rs)
packs its interpolated smoke and vapour into one 19 × 7 × 14 RGBA8
texture (7,448 bytes). It mixes the two colours by optical depth. A
filtered field keeps a room full of gas out of the sprite transparency
queue, where each extra batch of layers requires another tile traversal.
The solver, the outdoor trail and the quench bath keep their own update
rates and geometry.

For a local volume, check `renderer.supports(Feature::DensityField)`.
Call `renderer.set_density_field(Some(field))` before rendering and
`renderer.set_density_field(None)` on scene exit. The
[`DensityField`](../../crates/roxlap-gpu/src/density.rs) starts at its
minimum corner in world space. Store premultiplied RGBA in X-major order
(X changes fastest) with opacity measured across one cell. Clear dry air
to transparent black. The GPU reuses the texture while dimensions stay
fixed. CPU Forge keeps the per-cell volume sprites.

The [marcher](../../crates/roxlap-gpu/shaders/density.wgsl) filters cell
centres in 3D and integrates between successive transparent sprite events.
It clips at opaque sprites and terrain, including when the camera starts
inside the field. The renderer accepts one axis-aligned field at a time
and takes up to 192 samples per intersected interval. Keep the volume
local to avoid losing small features on a long ray.

For a future **sealed atmosphere**, preserve physical cell scale, free
volume, face permeability, species mass and energy in the interfaces.
Give sealed domains an explicit gas inventory, including background air.
Convert species to moles and derive pressure from `pV = nRT` at positive
absolute temperature. Add external gas head `p / (ρg)` in metres before
converting to cell units. Rooms may aggregate stable mixtures and exchange
through doors, vents and breaches. Opening or splitting a room must partition
mass and energy by accessible volume. Trapped gas can then resist flooding.
Keep this opt-in. The initial smoke tracer is an aerosol, and a concentration
cap in the open-air demo cannot model oxygen, vacuum or decompression.

### Scene, streaming and frame time

- Feed the fluid owner immutable occupancy patches from the terrain
  writer. Fan out edits before consuming [dirty extents](../../crates/roxlap-scene/src/grid/changes.rs).
  Use a full refresh on missing history. Check grid identity, residency
  generation and chunk version together. An absent chunk can have version
  zero. [TerrainMirror](../../crates/roxlap-scene/src/mirror.rs) already
  has a single publisher. Share the edit feed instead of subscribing twice.
- Distinguish known empty space from unloaded terrain. An
  [archived chunk](../../crates/roxlap-scene/src/archive.rs) may fault on
  a voxel query. Prefetch around players, scripted anchors and moving
  fronts off the frame thread. Seal unknown faces on both sides. Reopen
  and wake both sides after matching terrain and fluid revisions arrive.
  Evict at tick boundaries, retaining mass and pending commands. Save a
  versioned sidecar keyed by stable world/grid and page identity, with
  the terrain checkpoint ID. Persist changed pages and deletion markers,
  rebuild derived links on load and reject incompatible checkpoints.
- Start at **30 Hz** on a worker. In a 60 Hz
  [SimulationThread](../../crates/roxlap-physics/src/simulation.rs) host,
  request one fluid tick every other step. Keep input, camera, Rapier
  and rendering independent of fluid backlog. Exchange immutable snapshots.
  Coalesce unconsumed display deltas by tile, including removals. Never
  discard a simulation command or apply half a transfer.
- Initial envelope for measurement is 95k water faces and 95k gas faces
  per tick plus a separately metered link build. Time-slice work at
  disjoint batch boundaries, resume a saved cursor and publish complete
  ticks only. Rotate the first page to avoid starvation. Under overload
  defer distant fronts and reduce visual density updates first. Freeze
  both sides of any deferred boundary. Track tick age so graceful slowdown
  is visible. A replay uses the same work counts and command order.
- **Targets to verify** on the same laptop with shadows at 640×360.
  Aim for p95 under 2 ms of fluid worker time per nominal tick and under
  0.5 ms of added presentation CPU time per frame. Compare p50/p95/p99
  frame times, GPU uploads, memory, backlog, active faces and pressure
  rebuilds with fluids off, idle, flooding and a terrain collapse. At
  100 FPS a frame has 10 ms for everything. Verify with a moving camera
  and warm and cold pages. Report any missed target before raising caps.

### Estuary measurements

The [release test](../../crates/roxlap-scene-demo/src/scenes/thermae/estuary/tests.rs)
opens the lock and runs 240 worker requests, skipping the first ten for
timings. It then parks the upstream pages and checks that every wet run
of a downstream page returns unchanged while paused.

```sh
cargo test --release -p roxlap-scene-demo --bin roxlap-scene-demo streamed_breach -- --nocapture
ROXLAP_GPU=1 ROXLAP_SCENE=Estuary ROXLAP_ESTUARY=burst ROXLAP_RENDER_RES=640x360 ROXLAP_ESTUARY_PROFILE=1 cargo run --release -p roxlap-scene-demo
```

On the development laptop on 2026-12-30, three isolated runs gave
1.72–1.99 ms p95 from submit through blocking drain, including per-page
projection. A concurrent run reached 2.54 ms. The drain grants each slice
immediately. A real frame loop can take several frames to retire a tick.
In a separate fixed-camera Vulkan run at `9709ba2` on the RTX 3070 Laptop with shadows,
225 updates after warmup took 0.312/0.445/0.508 ms p50/p95/p99 on the
render thread for water sprites alone. These numbers exclude GPU execution,
cold travel and save latency.

### Sun Dam measurements

The [Foundry experiment](../../crates/roxlap-scene-demo/examples/foundry/breach.rs)
uses twelve court pages and two partial pages above the cistern.
The original four-page footprint ended just before the side walls and
the paving. Edits there used to be invisible to the solver. Keeping the original cell origin and extending
into negative X and Y lets existing saves use the wider area. The new
court bounds are `[-6, 26) × [-5, 34) × [0, 16)`. A spare layer at
`z = -1` covers the cistern interior only. The projection joins this layer
to the pool across the page boundary when they touch. Removing the last
terrain voxel transfers the contents of the cut into an open coarse cell.
The worker projects wet columns. The window reuses the last complete surface
until a new one arrives. No extra fluid command is bound to the blast key.

```sh
cargo test --release -p roxlap-scene-demo --example foundry breach_water_step_budget -- --ignored --nocapture
cargo build --release -p roxlap-scene-demo --example foundry
for mode in --dry --intact ''; do
  target/release/examples/foundry --breach --fresh --bench --bench-size=640x360 --bench-pan --bench-seconds=9 $mode
done
```

The [current field](../../crates/roxlap-scene-demo/examples/foundry/breach/current.rs)
averages signed horizontal transfers on opposing faces of each wet run.
A half-cell minimum denominator and a one-cell-per-tick speed limit bound
the velocity of thin films. Airborne jets contribute drag over a layer
with the same water volume. Their velocity follows the latest flight
segment. They exert no hydrostatic lift. A column with a roof and water
on both levels keeps separate spans. The current can change while the
rendered surface stays still. Checkpoints include the last flux so a
reload between physics steps can preserve that distinction. Legacy saves
start with zero local current until the next complete water tick.

Fresh scenes have a 56 kg crate in the reservoir and three on the dry
paving. Each measures 14 voxels on a side at 16 voxels per metre. The
intact crate encloses air and draws about 1.17 voxels in still water.
The demo approximates a broken crate by switching to solid timber
(420 kg/m³) for detached pieces and for an original body that has lost
volume. Stone uses 2,350 kg/m³ independently of its collision mass.
The foreground camera in `--tour` follows the lower court during the release.

At each accepted water tick, the worker samples voxel centres in the
rotated boxes of the current solids. One 64-bit mask per touched fluid
cell captures their union. Four staggered thresholds with hysteresis
let a one-voxel draft cover one cell out of four on a flat 2×2 patch.
The displacement search is bounded by the volume of the enclosing grid.
A rejected addition leaves the water in place and releases cells already
vacated. Tunnel surveys lift the temporary mask before reading terrain.

For buoyancy, sample the wetted perimeter of a masked span in four
directions at the same elevation. A single wet side can support a hull.
With two or more wet sides the renderer also extends the water surface
over the masked span. It joins touching layers and preserves vertical air
gaps. This surface has no simulated mass. Jets transfer an inelastic impulse to one body per
contact. The worker sends each impact once. Saving drains the worker
and applies pending pushes before recording body velocities. The fluid
checkpoint already stores temporary occupancy, so loading can recover
the last mask without persisting transient body handles.

This is sampled volume displacement with a discrete jet impact model.
The grid has no continuous momentum state to absorb an opposite drag
impulse. Fast bodies can cross cells between ticks, and several fragments
sharing a cell receive at most one hit per parcel.

In a nine-second release run with `--bench-pan`, shadows, 640×360 and
an RTX 3070 Laptop GPU on NVK, one-second samples ranged from 327 to
398 fps and 59.3 to 60.7 physics steps/s. The run reached 73 fragments.
The longest frame took 17.7 ms. The earlier one-way run reached 92
fragments, so these capture different collapses and cannot establish
the cost of displacement in isolation.

The lower court surveys covered passages whenever a cut can change a
roof, a connecting cell or a shaft. Local exchanges alone stop when both
sides of a low opening are full. In the side-room test a three-cell-deep
court and a dry room connected by a one-cell-high hole reached depth
2.974 on both sides after 120 steps. The test also checks total water.
Run `cargo test --release -p roxlap-scene-demo --example foundry submerged_cut`.

The 300-step release test with moving solids measured 2.022/3.144/3.381 ms
p50/p95/p99, with a 3.514 ms peak. This times the terrain check, body
snapshot, worker round trip, projection and returned impulses outside
the physics step. The earlier test with the wider area and no moving
footprints measured 0.594/1.430/1.590 ms. Both kept all 81,788,928 water
quanta. The rendering numbers below refer to the earlier four-page basin.

With pressure jets enabled, the four-page test on 2026-12-30
measured 0.626/0.962/1.177 ms p50/p95/p99 for the terrain check, worker
round trip and projection. At every step, the grid and the jets together
held 81,788,928 water quanta. In a separate level-outlet test with the
same drop to the floor, raising the water column from one full layer to
five increased discharge from 8,484 to 25,453 quanta per tick and range
from three to nine cells. Run it with
`cargo test --release -p roxlap-fluids jet_discharge_and_range -- --nocapture`.

The earlier grid-only baseline measured 0.335/0.730/0.885 ms
p50/p95/p99 including the terrain check, worker round trip and projection.
It verified 81,788,928 water quanta after every step. A separate optimized
run timed 244 water sprite updates on the presentation thread, including
the first one. They took 0.079/0.127/0.168 ms p50/p95/p99 excluding GPU work.

With Vulkan on the RTX 3070 Laptop, a moving camera and shadows at 640×360,
one nine-second run per condition gave these results. FPS is the mean of
the nine one-second samples. The asynchronous fracture order can vary.

| Condition | Mean FPS | Lowest one-second FPS | Longest frame |
| --- | ---: | ---: | ---: |
| Same dam collapsing without water (`--dry`) | 464 | 441 | 18.3 ms |
| Intact dam with water (`--intact`) | 418 | 399 | 13.2 ms |
| Pier failure and flooding, grid-only baseline | 366 | 346 | 12.5 ms |
| Pier failure and flooding with pressure jets | 354 | 297 | 21.9 ms |

These runs cover a small resident basin. They leave cold-page travel,
save latency, GPU upload volume and peak memory during a flood unmeasured.

### Thin films at the advancing edge

The shared [water surface](../../crates/roxlap-scene-demo/src/pond.rs)
takes its colour from depth alone. Only the glints use a spatial phase.
For films thinner than 0.08 world units, the renderer integrates opacity
over the distance the ray travels in water. This avoids a dark line when
an oblique ray passes through two adjacent cells. Compare a flat pool at
a grazing angle to isolate this effect from changes in the simulated level.

The checkerboard sweep reverses order every tick. On the canal bed a
growing film at (30, 17, 157) reaches 128, then 91, then 148, then 105
quanta. Culling spans below 128 quanta before smoothing makes a wet
column disappear and reappear. Estuary now projects all positive water
runs and averages successive depths at the same floor before testing
coverage. This is a presentation filter. A dry cell clears immediately.
A command without a tick leaves untouched pages alone. Eviction and load
invalidate the affected history. A sleeping page settles once on the next
tick even when the worker sends no further changes for it.

In a fixed-camera check with one tick per frame, 270 matched frames and
21,758 common advancing pixels, the count of full cyan-to-soil reversals
fell from 8,065 to zero. This counts a drop in blue minus red from above
100 to below −35 in one frame. Three pixels still crossed the intermediate
colour threshold of 40 backwards once. Two real-time reruns at 640×360
with the filter took 0.57 and 0.58 ms p95 per water update, slightly above
the 0.5 ms presentation target. The filter leaves simulation mass unchanged.

### API sketch and delivery order

| Boundary | Proposed operations | Contract |
| --- | --- | --- |
| World owner | `install_page`, `patch_faces`, `evict_page` | Generation-checked, one writer |
| Gameplay | `pour`, `emit`, `heat`, `set_gate`, `set_reservoir` | Tick-stamped commands, return accepted and pending amounts |
| Scheduler | `advance(work_budget)`, `take_delta` | Resume in-flight work, sequence complete ticks |
| Reader | `sample`, `submerged_depth`, `stats` | Read-only snapshots with a tick number |
| Persistence | `checkpoint`, `restore` | Terrain revision, conserved fields, frontier and command sequence |

1. **Headless kernel.** The worker and synchronous kernel share a sweep.
   Tests compare pressure, water, gas and replies across work budgets,
   repeat commands at the same tick and restore both live and cold pages.
2. **Playable water.** Thermae circulates water and vapour. Cascades
   couples the flood to cargo and a breakable door. Estuary edits real
   terrain and streams fluid pages during travel. Ballast tests two-way
   displacement in a sealed tank with a floating crate. Rejected moves
   report volume and work. Successful edits wake the affected pages.
3. **Steam room.** The finite firebox and cooling fins exchange heat with
   the liquid and gas. F5 and F9 preserve the thermal circuit. A replay
   test saves during condensation and compares the next 340 ticks and
   final checkpoint bytes with uninterrupted operation. Forge adds
   temperature-driven smoke lift, wind, quenching and breakable vents.
   The [continuous boiler](PORTING-THERMAL-MACHINES.md#continuous-boiler)
   solves pressure and temperature together for a saturated water inventory.
   The open flow grid still uses fixed boiling and condensation thresholds.
4. **Networks and scale.** Junction now demonstrates branched channels,
   shared capacity and rerouting through a loop. The original two-port
   mode runs independently. [Sun Dam](#sun-dam-measurements) couples a
   Foundry collapse to pressure jets from a finite reservoir. The host
   supplies the horizontal jet paths. The lower court discovers straight,
   winding and branching submerged passages. Dynamic masonry and wooden
   cargo sample the current and buoyancy, displace water and intercept
   jets. Continuous momentum exchange and room atmospheres remain open.

### After the granular milestones

- [ ] [Two liquids in one cell](PORTING-GRANULAR.md#after-sand--mixtures-of-two-liquids).
  Demonstrate blood dispersing in water, including transport, dilution
  at rest, colour and independent mass balances.

- [ ] [Reversible solids and melts](PORTING-PHASES.md). Reuse component
  accounting for mechanical jamming, ice, lava crusts and casting.

### Sun Dam follow-up

- [x] **Pressure around bends.** Press **U** to cut a well and a supply
  channel with two turns beneath the intact dam. Only the terrain changes.
  The [survey](../../crates/roxlap-fluids/src/flow/passage.rs) follows
  single-file horizontal tunnels from shaft to shaft. The narrower
  `rebuild_pipes` API gives straight routes priority. The two-port solver
  handles priming, head loss along the route and the state of each valve.
  [Tests](../../crates/roxlap-fluids/src/flow/passage/tests.rs) compare
  each tick with an authored pipe, including three bends across four
  pages. A closed face, an unloaded page or a dry crest prevents flow
  through the passage. Saving as the well fills and restoring the same
  terrain reproduces the overflow and the final fluid checkpoint.
- [x] **Wider tunnels and automatic junctions.** Press **J** to cut
  twin wells. Three deep intakes feed one narrow stem. The second branch
  has a bend two cells wide. The survey follows covered cells, combining
  arms at common shaft bases. A saved mask limits pressure to these cells
  and excludes shortcuts across adjacent shafts. Tests cover a blocked
  lane across page seams, fair sharing, overlapping bounding rectangles
  and exact replay through overflow. The demo retains all 81,788,928
  water quanta. One deep intake alone often spent its entire face budget
  on gravity. The parallel intakes keep the stem supplied without raising
  the half-cell limit. Oversized or conflicting networks keep local flow.
  The solver selects one flooded route per pair, so widening a section
  gives a detour without multiplying that pair's flow rate.
- [x] **Openings smaller than a 4×4×4 cell.** A sparse
  [water grid](../../crates/roxlap-fluids/README.md#small-openings)
  follows face-connected voids inside edited cells. Each fine voxel stores
  1/64 of a cell and meters 1/16 of a face. The wet centre determines
  whether a side opening fires a jet or conducts into a flooded column.
  Press **V** and scroll down three steps in Sun Dam. Drill through the
  base of a panel, then widen the cut. Tests cover offset holes, dry crests,
  disconnected pockets, signed chunk seams, thin membranes, submerged
  outlets and save/load between excavation and the next water tick.
  The coarse grid still handles gases and moving bodies. The original
  masonry stays sealed until edited. Rebuilding the masks decodes each
  terrain column once. The bulk pass matches direct voxel queries in
  all 20,200 cells including the rim.
- [x] **Surface over submerged fragments.** Interpolate the wet perimeter
  for rendering without changing volume, pressure or buoyancy. Test dry
  shores, separated pools, a moving obstacle and a submerged stone.

### Background

[Petri Purho's GDC talk](https://www.youtube.com/watch?v=prXuyMCgbTc)
gives the gameplay motivation for combining falling material with solids.
[Tom Forsyth's cellular automata notes](https://tomforsyth1000.github.io/papers/cellular_automata_for_physical_modelling.html)
discuss pair exchange and sparse ambient state.
[Macuyiko's communicating-vessels example](https://blog.macuyiko.com/post/2017/an-exploration-of-cellular-automata-and-graph-based-game-systems-part-2.html)
motivates the connected-path comparison.
[The tgstation atmosphere overview](https://github.com/tgstation/tgstation/blob/master/code/modules/atmospherics/Atmospherics.md)
is useful background on mixtures and groups of active cells for the later
room model. The probe's coefficients and timings are specific to this study.
