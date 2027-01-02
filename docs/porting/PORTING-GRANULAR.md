# Granular materials in Roxlap

Design and delivery plan, 2027-01-01. Proposed work from `0771e88`.
Companion to the
[fluids study](PORTING-FLUIDS.md) and [Kallipolis](PORTING-KALLIPOLIS.md).

For the latest playable stage, start with [Tanit](#tanit), the town beneath the moving dune.

## Stage 1 is playable

The [Hourglass](../../crates/roxlap-fluids/README.md#hourglass) runs the
[dry solver](../../crates/roxlap-fluids/src/granular.rs) at 60 ticks/s.
A single local domain precomputes the neighbours of every open cell.
A bottom-up sweep advances falling material one layer. Supported slopes
start to slide above a gradient of 0.67 and relax towards 0.55. A cliff
can shed up to half a layer below its crest when the adjacent drop is
clear. With surface-only spill the receiving pile grew into a packed
24-layer pillar under the jet. The regression checks this at tick 300.

| Open faces at the waist | Ticks with movement | Seconds | Final measured slope | Quanta left above |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4,261 | 71.02 | 32.1° | 0 |
| 5 | 1,043 | 17.38 | 32.4° | 0 |
| 9 | 694 | 11.57 | 32.3° | 0 |

These are upright runs from the same 2,628 packed voxels. The slope
averages four radial gradients outside the jet. One hundred reversals
during discharge preserve the inventory. Repeat the dry run with
`cargo test --release -p roxlap-scene-demo --bin roxlap-scene-demo -- hourglass --nocapture`.

The local chamber sleeps as a unit. The visual turn holds its contents
in local space for 0.85 s and switches gravity once at the end.

## Stage 2. Granary

[Run the two-bin experiment](../../crates/roxlap-fluids/README.md#granary).
Two independent chambers use a 0.125 m pitch and 60 ticks/s. Each starts
with 19 × 13 × 15 packed cells. The wheat preset uses 760 kg/m³ and
start/stop gradients of 0.51 and 0.42. Sand uses 1,600 kg/m³ and the
original hourglass gradients. These are gameplay parameters.

The five-strip shutter, drill and released door edit the same voxel
occupancy. The tipping cart uses a guided deck with a retracting front rail.
The [boundary transaction](../../crates/roxlap-fluids/src/granular/boundary.rs)
reserves displaced grains through cells open in both the current and
proposed masks. A deck one cell thick must push its load ahead of it.
The cells behind the moving deck open only after all reservations succeed.
A trapped parcel or exhausted search budget
rejects the whole move. Only the affected neighbour stencils are rebuilt.
The servo retries a blocked strip on its next turn. Stable chambers
skip grain sweeps and surface uploads.

| Catch test | Bin loss | Cart before tip | Yard beyond front lip | Still on cart | Under deck |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wheat | 406.30 kg | 406.30 kg | 392.92 kg | 2.47 kg | 0 kg |
| Sand | 848.19 kg | 848.19 kg | 787.15 kg | 41.75 kg | 0 kg |

Start the opening after five ticks, request closure 24 ticks later and
wait 140 ticks before tipping. Check the inventory and the space beneath
the deck every tick for 180 ticks. Count only the yard below the bin and
strictly beyond the lip in the fourth column. Some of the load spreads
sideways, outside that measurement. A fixed guard under the hinge keeps
the pile from flowing straight back under the cart. A larger spill can
still reach the open sides.

The scale counts contiguous columns from the deck or rails. Airborne
material registers on landing. A high cut stays dry and a low cut
spreads a fan across the paving. The particle system uses increases
in supported mass. The audio mix adds measured outflow and a timber
contact at each new cut. Neither effect changes inventory.

The [load model](../../crates/roxlap-fluids/src/granular/load.rs) treats
remaining inventory as a level fill and uses an exponential Janssen
profile. The floor and wall friction reactions sum to the contents'
weight. The front stop receives the door's width fraction of normal
thrust and its perimeter fraction of wall friction through
`Destruction::apply_force`. A pending solve retains its original load.
**B** removes backing voxels. Only a published fracture opens the door.
In the test both braced stores survive. After 800 ticks of drainage
the sand bin still holds about 1,599 kg with 0.52 kN of front thrust.
Its bare stop holds while the full wheat bin loses its door.

```sh
cargo test --release -p roxlap-fluids --lib -- granular
cargo test --release -p roxlap-scene-demo --bin roxlap-scene-demo -- granary --nocapture
```

The two local domains have sealed yard edges and a fixed fall speed.
The cart follows a commanded slope. The lock is the simulated structural
element and the door has a predefined outline. A drill changes grain
occupancy directly. It does not derive arbitrary fractures in the boards.
The wall load is a bulk estimate during flow. Patch pressure on both
sides of a wall, free rigid bodies, tracks, impact loads and thick
multi-layer openings remain in the coupling work below. The next test moves outdoors.

## Stage 3. Buried Courtyard

[Run the courtyard](../../crates/roxlap-fluids/README.md#buried-courtyard).
The dry patch measures 21 × 23 m. Each of its 84 × 92 columns holds up
to 32 layers at 0.25 m pitch. A full cell contains 40,960 integer quanta.
The finite ridge starts with about 246.53 m³ of packed sand. Edges and
the floor are sealed. The shovel participates in the same inventory.

[Drift](../../crates/roxlap-fluids/src/granular/drift.rs) keeps a packed
height, solid and occupancy masks and an optional 32-entry layer array.
A wall, roof, undercut or suspended load can force expansion. A column
can pack again only when a single height reproduces every layer. The
17 × 17 detail window follows the observer in steps of eight cells.
The fixed horizontal pitch gives each shared face one capacity check.
The host restores the solid mask before installing a saved sand field.
Neither the detail window nor visual dust is needed to replay a fall.

Gravity and an alternating set of disjoint slope pairs run at 30 Hz.
A 10 Hz gust visits exposed cells downwind first, carrying at most half
a cell per face. A deterministic position and tick sample reduces pickup
behind the roof parapet. Uniform gusts had moved thin layers in lockstep,
drawing straight bars across the roof. Footing and tools still use
the 168 × 184 grid at 0.125 m pitch. The renderer drains deferred chunk
addresses before repeating a pass, so a busy half of the yard cannot
starve the other half.

### Showing dry sand in motion

Buried Courtyard and Tanit share the [sand surface](../../crates/roxlap-scene-demo/src/sand.rs).
Attach it with `Surface::new(...).with_motion(scene)` before the first
`sync`. The original grid stays queryable and is excluded from drawing.
The second grid is presentation-only. It has four display voxels per
simulation cell along each axis, 6.25 cm in the courtyard and 12.5 cm
in Tanit. It casts the shadows. A settled bed stops rewriting columns.

- Collect [transfers](../../crates/roxlap-fluids/README.md#watching-sand-move)
  at the solver boundary. Advance `Surface::step` once per 30 Hz sand
  tick, including quiet ticks while the last grains land. Its final
  argument controls publication of the walkable grid.
- The [visible surface](../../crates/roxlap-scene-demo/src/sand/skin.rs)
  interpolates the exposed layer over a 3 × 3 neighbourhood. The filter
  skips cliffs and changes of support. Lower deposits stay separate
  beneath a roof. Small height changes approach the new level gradually,
  with at most 0.81 cell of temporal lag. Large changes snap. A threshold
  of 0.78 display voxel around the previous top suppresses chatter.
- [Airborne grains](../../crates/roxlap-scene-demo/src/sand/spray.rs)
  sample committed moves. The renderer advances each arc between ticks
  and retains its launch direction through wind reversals. It draws up
  to 240 groups from at most 2,048 retained trajectories. A group can
  include up to four grains and two low-opacity streaks. These are visual
  samples, with no mass or collision. Airborne material can look sparse.
- Use `edit` for the shovel. Changed columns respond immediately while
  other banks keep settling. Use `sync` for initialization and reload.
  The display history and particles are transient. Existing saves still
  contain only physical state.

[Batching writes per chunk](../../crates/roxlap-scene-demo/src/sand/skin/batch.rs)
lets erosion and deposition share one VXL row walk. Each affected chunk
publishes one dirty box including newly exposed faces. In a release
simulation of 50 seconds in Tanit (3,000 steps), this reduced elapsed
time from 29.07 to 20.23 s and p95 step time from 26.27 to 17.58 ms
compared with separate carve and fill passes on the same display grid.
This measures CPU time for the scenario without rendering.

The visual grid reserves GPU slots for the full patch before the first
upload, nine slots in the courtyard and ten in Tanit. The figures below
describe the earlier two-voxel renderer at four slots in the courtyard.
Sizing the sand slots from their initial
surface colours caused six full uploads of the 69-chunk scene in 48 s
of wind at 860 × 520 on the RTX 3070 Laptop. Each took 154–174 ms in
the render call. With the hint the initial resident grew from 106.9 to
107.7 MiB and the same run needed no rebuilds.

| Release regression | Observation |
| --- | --- |
| Open door, 480 ticks, moving window vs all columns expanded | Both exceed one packed cell indoors on tick 51. Every sampled profile matches at 40-tick intervals. The inventory agrees on every tick. |
| Peak live column storage during the same run | 385,728 B vs 741,888 B on x86-64, about 48% less. This excludes allocator overhead, visual grids and rendering. |
| 420 ticks with the door closed, then a breach and 90 more ticks | Zero indoors before the breach. Over 65 packed cells inside three seconds later. |
| Closed house after 1,100 windy ticks | Empty room, about 0.56 m³ above the hatch. After settling, the first tick fills the cut and the next deposits sand below the roof plane. |
| Undercut, leave the detail window, save during a fall, reload and return | Same full cell profile and shovel load 70 ticks later. A corrupt file is rejected. |

```sh
cargo test --release -p roxlap-fluids --lib -- granular::drift
cargo test --release -p roxlap-scene-demo --bin roxlap-scene-demo -- courtyard:: --nocapture
```

### Stabilizing shadows on the dune

The initial overview reduced the sand grid to a coarse mip. A small
moving deposit could change the shadow of a much larger block. Courtyard
now uses a GPU mip scan distance of at least 360 while active and restores
the previous setting on exit. An explicit zero keeps mip selection off.
In the original two-voxel renderer the height of a continuous pile came from the sum of its fills.
A deadband of 3/16 of a simulation cell either side of the rounding
threshold keeps tiny redistributions from toggling a whole shadow caster.
A column with a real void keeps its separate runs. This affects the
walkable grid today. The finer surface has its own threshold above.

In an 800 × 450 fixed-camera replay with shadows, compare successive
frames of the dune at x=148..658 and y=243..424. Start the wind, advance
43 ticks, then capture 180 frames at one tick per frame. Exclude the
first three frames. The share of pixels changing by more than 50 levels
in mean RGB fell from 6.85% to 1.46%. This includes genuine motion.

On an RTX 3070 Laptop with NVK/Vulkan the median logged FPS after the
initialization sample was 205 at 640 × 360, 105 at 960 × 540 and 64 at
1280 × 720. These were short live overview runs with wind, shadows and
periodic frame readbacks. The middle run started with an open door.
The lowest samples were 135, 76 and 45 FPS respectively.

Expansion currently changes storage only. Both variants run the same
transport rules. On this patch the fully expanded run can be faster.
The house has three authored cuts and the surrounding streets are scenery.
This stage exercises in-memory conversion and a whole-patch checkpoint.
Cold district streaming, dynamic structural failure and a geometry-derived
wind field remain ahead. The next experiment uses a separate wet bed.

## Stage 4.1–4.2. Oasis

[Run the experiment](../../crates/roxlap-fluids/README.md#oasis).
A 20 × 12 × 6 `FluidWorld` cistern supplies four metered ports above a
56 × 76 open bed. One cell spans 0.25 m. A fixed tick runs at 30 Hz.
The 3D tank and the single-surface columns never own the same water.
The optional pump returns ambient water through a filter. Hot imports
are rejected so a 20 °C bank cannot silently lose thermal energy.

The [column adapter](../../crates/roxlap-fluids/src/flow/column.rs) limits
flow by absolute head difference, mobile volume and receiving space.
A floor rise must fit under the ceiling. Ordinary 3D water and gas sweeps
retain their original storage and solid masks. Each
[bank](../../crates/roxlap-fluids/src/granular/wet.rs) reserves the bulk
volume of its bed, including air in the pores. Excavation releases excess
pore water. Partly saturated banks support a steeper slope, with cohesion
falling again at full saturation. The table controls lateral seepage.
The demo caps each transfer at half the donor's mobile depth so the first
downhill face cannot drain the entire cell. In the 92 snapshots ending
at tick 392, the number of dry sites surrounded by four wet neighbours
fell from 1,589 to zero with the same display filter.

Only accepted surface discharge can mobilize grains. They displace water
in the mobile layer, cross faces with it, then settle or strand locally.

The headless gate test starts with 60 closed ticks, opens the gate for
479 ticks and closes it for another 421. The deepest upper cut reached
3.50 cells (0.875 m). The lower basin from row 40 gained 86.02 packed
cells of bed material, about 1.34 m³. Peak suspended solid volume was
about 0.95 m³. The two integer balances matched on every tick. Separate
port tests use closed recirculation and a metered sediment outfall.

```sh
cargo test --release -p roxlap-fluids --test wet
cargo test --release -p roxlap-scene-demo --bin roxlap-scene-demo -- oasis --nocapture
```

In a live release run looking at the sluice through the automatic cycle,
the median was 52.4 FPS (41.4–56.3 after the startup sample). This was
640 × 360 on an RTX 3070 Laptop with NVK/Vulkan, shadows and periodic
frame readbacks. Another game was running on the laptop. Repeat on an
idle GPU before comparing this with the courtyard.

The bank assumes one surface and fixed 5/8 packing. The local head rule
has no persistent velocity field. Visible water uses a filtered skin over
the editable voxel bed. The shading filter never feeds back into the
ledger.

## Stage 4.3. Delta

[Play Delta](../../crates/roxlap-fluids/README.md#delta) to compare a
wave with the local Oasis rule. The same 56 × 76 patch now has 1,363
initially wet surface sites, up from 635. The ridge splits the surge
above a lagoon. A low sandbar shelters the filtered return intake.

[`BankFlow`](../../crates/roxlap-fluids/src/granular/wet/current.rs)
projects the bulk bed and mobile depth onto a temporary
[`Floodplain`](../../crates/roxlap-fluids/src/surge.rs). Floor elevations
increase upwards. At the voxel boundary, world Z equals the reference
floor minus the elevation in voxels. Water added since the last tick
starts at rest. Raising the bed moves the existing water with it.

Each signed face volume carries a fractional remainder until enough
crosses to move a whole quantum. Reversals cancel the outstanding
fraction. Receivers reserve space while donors withdraw water and its
proportion of suspended grains. Arrivals can leave on the next Courant
substep. The projected water is cleared after the solve. The banks and
the finite cistern are the only stores. A west outlet can report both
exported volumes separately. Delta keeps all four sides closed.

The hydrograph test waits 50 ticks, raises the gate for 330 ticks, then
allows another 450 ticks for settling. Both balances match on every
step. The peak suspended solid volume was 2.47 m³. After five seconds
with the sluice closed it fell to 0.62 m³. By tick 720 of the release
and settling sequence it was zero. The lower basin from row 37 gained
199.4 packed cells of bed material, about 3.12 m³ including pore space.
The test then reshapes the shore and returns filtered water to the tank.

| Release run | Result |
| --- | --- |
| Delta, 780 simulation ticks without rendering | 0.80 ms mean, 1.08 ms worst |
| 192 × 128 banks, 240 ticks of a breaking wave without rendering | 5.09 ms median, 10.45 ms p95, 11.71 ms worst |
| Delta overview at 860 × 520 on RTX 3070 Laptop, NVK/Vulkan, with periodic frame readback | 101.3 FPS median, 96.8–111.9 over 39 samples after startup |

```sh
cargo test --release -p roxlap-fluids --lib surge
cargo test --release -p roxlap-fluids --test bank_flow -- --include-ignored --nocapture
cargo test --release -p roxlap-scene-demo --bin roxlap-scene-demo -- oasis --nocapture
```

These are local measurements. The wider probe measures the bank step
alone. It excludes rendering, slope relaxation, lateral seepage and the
cistern. One free surface per site and open headroom are assumed.
A capacity limit protects the two inventories but cannot model pressure
under a lid. Stage 4.4 adds transient pore pressure and bearing strength
under a moving load.

## Stage 4.4. Quicksand

[Play Quicksand](../../crates/roxlap-fluids/README.md#quicksand) to
compare two 450 kg crates and a 1,450 kg stone on a metre of sand. The
court samples a wet lens on 40 × 30 banks at 25 cm pitch. A 60 Hz
step combines local foot shear and a switchable spring. The pressure
meter reads the excess pore pressure under the walker as a fraction
of the original effective stress.

Each [column](../../crates/roxlap-fluids/src/granular/quicksand.rs)
relaxes toward a pressure set by saturation, looseness, disturbance and
drainage. Shear leaves a compaction history that reduces later pressure
peaks. The packing fraction in the mass balance stays fixed. Replace
the state when replacing the material. The spring is a prescribed
hydraulic forcing with no injection of free water.

Bearing strength resists penetration. Buoyancy grows with displaced
volume and drag is stronger during extraction. The contact stops at
rock or full immersion. Once pressure drains, the bed can support
the load at its new depth. Lifting requires an upward force. The
walker can brace, spread the load and step back onto dry ground.
The hoist pulls only the left crate. The board changes the effective
area at a single sample. Tilting, lateral grain displacement and
multi-point rigid-body support are outside this experiment.

| Fixed-step trial | Observed penetration |
| --- | --- |
| Spring open for 6 s, crate on 0.64 m² | 25 cm |
| Same mass and displaced volume, board on 3.2 m² | 0 cm |
| Stone on 0.64 m² | 100 cm, stopped by rock |
| Walk in for 100 ticks, struggle for 3 s without the spring | 66 cm |
| Wait for 6 s, then brace and back out | 0 cm on the bank |

In the release build at 860 × 520 on an RTX 3070 Laptop (NVK/Vulkan),
the guided trial in the overview camera ran at a median 149.5 FPS
(144.3–158.5 across 31 samples after startup, with a frame captured
once a second). This measures the entire scene on one machine.

```sh
cargo test --release -p roxlap-fluids --test quicksand
cargo test --release -p roxlap-scene-demo --bin roxlap-scene-demo -- quicksand
```

## Oobleck

[Play the impact trial](../../crates/roxlap-fluids/README.md#oobleck).
This companion to stage 4.4 explores the opposite response to rapid
loading. In an experiment with cornstarch and water, [Waitukaitis and
Jaeger (2012)](https://doi.org/10.1038/nature11187) observed a jammed
region growing ahead of an impactor. Here each column responds to an
imposed local speed. There is no simulation of a propagating stress front.

The 40 × 20 bath contains 50 m³ of one mixture. The free surface advances
at 60 Hz. A dimensionless local lock rises from zero to one between
0.9 and 1.8 m/s and relaxes exponentially with a 0.65 s time constant.
The strongest lock on a face limits flow in both directions. The
equalization rate scales with the cube of the mobile fraction. Each
transfer conserves integer volume and respects the donor and receiver
limits. The optional model leaves ordinary water and wet banks unchanged.

The same lock supplies up to 90 kPa of bearing strength. The demo
uses a bulk density of 1,250 kg/m³. After 0.6 s, two equal loads
contact the level surface at 0.36 and 5.89 m/s. At 1.5 s from release
the slower one has sunk about 49 cm while the dropped one is still at
the surface. Both eventually reach the bed. The displaced volume of each
plunger raises the effective floor in nine columns. The walker samples
support and disturbs the bath without displacing volume.

These values are gameplay choices. The vertical contact is overdamped
after impact. The horizontal model levels a single free surface and
does not retain momentum, resolve individual grains or represent the
mixture as a 3D rigid body. The demonstration uses prescribed contact
speeds and footprints. It does not derive shear from a 3D velocity field.

### From a packed ball back to a puddle

The dry tray uses a separate 1.5625 m³ dose gathered from the grid.
A press starts the ball at full lock. The vertical solver finds the
instant of contact within a tick and integrates the remaining time
after each bounce. A hard impact renews the same lock used by the
columns. The return speed is the incoming speed times the lock times
the restitution coefficient (0.62 here). A return below the material's
onset speed ends the bouncing. Flight always retains the dose.

Once supported, the cohesive fraction falls smoothly as lock decays
from 57.5% to 7.5%. The outlet feeds a 32-cell disk. Shallow flow on
the exposed mosaic uses a leveling rate of 5 per second. The grid
then determines where the puddle spreads. The sum of the core and
all columns stays constant, including when a drop is restarted.

| Initial gap | Rebound heights | At rest | All volume in columns |
| --- | --- | --- | --- |
| 3.2 m | 1.23, 0.47, 0.18, 0.07 m | 3.07 s | 4.50 s |
| 4 cm | None | 0.10 s | 1.68 s |

These values are from the demo at 60 ticks per second. The model
resolves vertical impacts on a stationary plane. It assumes cohesion
in flight and does not simulate tearing, oblique collisions or an
arbitrary solid shape. The visible compression preserves the volume
of an ellipsoid and has no effect on the trajectory.

```sh
cargo test --release -p roxlap-fluids --test oobleck --test suspension_ball
cargo test --release -p roxlap-scene-demo --bin roxlap-scene-demo -- quicksand
```

## Tanit

Stages 5 and 6 have a playable dry route in [Foundry](../../crates/roxlap-fluids/README.md#tanit).
Run it from the overlook, then try the street and the crest. Start **X**,
let sand accumulate, open the gate with **G**, or turn the wind with **C**.
The town keeps its own checkpoint and a shovel that can hold half a cubic
metre of sand. Closing the game does not create a checkpoint.

### From the dune to the street

- The initial ridge contains 1,129,729,038 quanta, about 27,581 full
  cells or 3,448 m³ at the demo packing. A 152 × 56 patch of half-metre
  columns has 32 layers and a sealed bed. A column with a continuous
  pile usually needs only a height. The same patch represents hollow
  rooms, spans, roofs and avalanches with explicit layers where needed.
- The [gust](../../crates/roxlap-fluids/src/granular/drift/wind.rs) travels
  up to six cells and can clear three layers above takeoff. Only a
  supported, exposed top layer can launch. Obstructions shorten flights
  and shelter the lee. A thin deposit on rough paving moves more slowly.
  Gravity and slope relaxation continue at 30 Hz when the wind stops.
  A season lasts 450 pulses at 10 Hz. The physics clock stays at 60 Hz.
- A [survey of the masonry](../../crates/roxlap-scene-demo/examples/foundry/props/city/dune/sand.rs)
  samples 27 positions per candidate cell and retains a solid witness.
  After a cut, revisit cells that lost their witness. Opening the gate
  removes the timber inside the actual arch. The next survey lets sand
  enter. No predetermined arrival times or scripted building failures.
- Each second the [load sampler](../../crates/roxlap-scene-demo/examples/foundry/props/city/dune/loads.rs)
  visits each of 23 plots once, at most one per tick. Uninterrupted
  material above a solid face supplies weight. Differences between
  opposing banks supply lateral loads with a coefficient of 0.36. Four
  separate resultants per building preserve some leverage. The district
  solver handles fracture, falling pieces and local physics activation.
  A forced wake of all 23 intact sites releases no fragments in 600 ticks.
- Twenty residents share the port's walkers, evacuation and ragdolls.
  Escape routes avoid deep drifts and update each second. Only continuous
  ground fill counts towards burial. A roof above an alley can be loaded
  while people underneath still have a clear route. Dust and sound follow
  the eroding surface. Dust is a short-lived visual effect with no mass.
- The [walkable raster](../../crates/roxlap-scene-demo/src/sand.rs) keeps
  separate bands at quarter-metre resolution and publishes changing
  spans at 10 Hz. The save holds the solver state, wind phase, gate,
  shovel, residents and damage. [The visual surface](#showing-dry-sand-in-motion)
  follows the physical bed at 30 Hz. Regenerate both grids on load.

### Measurements on 2027-01-02

First hold the masonry fixed to isolate transport. Each probe averages
five adjacent columns along the road, in metres above the bed. The last
column counts full cell equivalents east of the outer wall, rounded down.
The total mass stayed exactly constant at every sample.

| Simulated seconds | Inside gate | Market | Sanctuary approach | Upwind reserve |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 0.80 | 0.06 | 0.00 | 25,896 |
| 18 | 1.41 | 0.20 | 1.76 | 19,920 |
| 24 | 4.55 | 0.54 | 1.82 | 15,918 |
| 30 | 4.76 | 3.67 | 3.09 | 11,866 |
| 45 | 4.98 | 4.55 | 4.78 | 2,768 |

The solver reported 411–438 KiB of column and layer storage across
the samples. This excludes the masonry, witnesses, render grids, bodies,
snapshots and allocator overhead. With destruction enabled the market
centre was 1.2 m deep at the 24-second checkpoint and 4.4 m at the end.
The reload test compares every occupied cell and all resident poses
before continuing, then rechecks the full inventory.

```sh
cargo test --release -p roxlap-fluids --test dune
cargo test --release -p roxlap-scene-demo --example foundry -- dune --nocapture
cargo test --release -p roxlap-scene-demo --example foundry -- tanit_peak --ignored --nocapture
cargo run --release -p roxlap-scene-demo --example foundry -- --dune --fresh --bench-demolition
cargo run --release -p roxlap-scene-demo --example foundry -- --dune --fresh --bench --bench-size=640x360 --bench-seconds=76
```

The following timings predate the four-voxel surface. The simulation-only
run steps 50 seconds after warm-up. These durations
include retries while the district finishes work. No step reached 40 ms.

| Start | Time for 3,000 steps | p95 step | p99 step | Longest step |
| --- | ---: | ---: | ---: | ---: |
| Overlook | 6.13 s | 7.10 ms | 8.68 ms | 12.48 ms |
| Street | 6.73 s | 7.47 ms | 8.87 ms | 11.30 ms |
| Crest | 6.96 s | 8.52 ms | 11.33 ms | 30.43 ms |

The window benchmark used Intel Iris Xe (ADL GT2), Vulkan, 640 × 360,
shadows and the overlook. The first 45 one-second samples averaged
116.0 FPS with a minimum of 104.4 FPS. The following 31 samples averaged
147.4 FPS. Physics averaged 60.0 ticks/s. The worst one-second p95 was
11.37 ms. The longest frame was 12.88 ms, with zero frames ≥40 ms.
These numbers describe a fixed camera, separate from the accelerated tour.

The street and crest runs used the same device, size and shadows with
`--bench-seconds=46`. Each minimum and percentile is from a one-second
sample. The street run dipped to 49.6 simulation ticks/s in the busiest
second. The window stayed responsive while the world slowed briefly.

| Start | Mean FPS | Lowest FPS | Worst p99 | Longest frame | Frames ≥40 ms | Mean ticks/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Street | 99.4 | 68.7 | 34.83 ms | 34.83 ms | 0 | 58.7 |
| Crest | 124.2 | 89.0 | 16.84 ms | 16.84 ms | 0 | 60.0 |

Originally a dense patch at second 34 outgrew the first sand chunk's
colour slot. Repacking the whole scene took 225 ms even with rubble
disabled. Reserving 131,072 packed colour words per sand slot through
`Grid::gpu_color_words_per_chunk` adds up to 1 MiB over the default floor
for this four-slot pool. The same second peaked at 11.33 ms on the rerun.
Other grids retain their default allocation.

### Current limits

This is a finite dry basin. The structural district streams independently
of the sand patch, which remains resident. Fine holes may not clear a
whole cell. The bed stays sealed even where the paving is cut. Moving
rubble neither displaces the sand nor shelters the lee. The wall survey
handles removal of original terrain, with no tracking of new construction.
The pressure approximation drives gameplay. Separate Oasis and Delta
experiments cover sluices and wet transport. A connected wet town, paging
the sand to disk and measurements on the discrete GPU remain follow-ups.

## Original scene brief

Stand on the roof of a granary in a fictional North African oasis town
in antiquity. Beyond the palms a long dune already rises above the gate.
**X** starts a season of prevailing wind in fast motion. Sand skims the
crest, spills down the steep face in small avalanches and drifts against
the outer wall. Dust reaches the market ahead of the sand.

From street level, watch the gate funnel sand between ochre houses.
A shutter holds until its hinges give. A first-floor room stays empty
under a buried roof. Break its wall and a fan of sand pours in. Open the
cistern sluice and the stream cuts a channel, leaving a wet bar where
it slows. A shaded courtyard fills last. When the wind dies, walk over
the former market, find the tops of columns and dig back to the mosaic.

The player can change the outcome. Repeat with the gate shut, dig a trench,
breach a side wall or reverse the wind. Compare the same doorway and marked
paving stones in every run. Wind and its time scale are authored. Sand
arrival, burial and structural failure follow the simulation.

## Delivery order

Each row ends in a playable experiment or a measured test. Start with
one small CPU domain. Keep a reproducible headless version of each scene
as later stages add physics, rendering and streaming.

| Stage | Build | Evidence required to move on |
| --- | --- | --- |
| 1. Hourglass | Dry pile, cutaway hopper, adjustable neck and a reversible glass | Heap comes to rest, closed neck passes nothing, wider neck drains faster, 100 flips preserve every unit of sand. |
| 2. Granary | Wheat and sand bins, sliding gate, breakable wall, scale pan and a cart | A cut above the fill stays dry. A low cut makes a fan. Closing the gate stops new discharge. Weigh the catch and compare with bin loss. |
| 3. Buried courtyard | A short outdoor drift against a house with a roof, door, arch and stairs | Compare against an all-3D run. Keep the sealed room empty, then breach it. Cross the simulation boundary, save and reload mid-pour. |
| 4. Oasis | Cistern, permeable bed, wet bank, runoff, settling pool and a quicksand patch | Track both inventories. Wet sand holds a steeper bank, a jet cuts it, sediment settles and a disturbed patch can trap a crate. |
| 5. Moving dune | Finite ridge, wind shelter, avalanches, dust, streamable districts | Crest travels downwind on a flat test range. A wall creates a drift. Stop, reverse and resume the wind while ordinary physics keeps its pace. |
| 6. The oasis town | Destructible neighbourhoods, residents, sound, saves, tour and benchmark | Show progressive burial and a changed outcome after intervention. Verify the budget at street level, from above and inside the dust. |

The courtyard tests a single face of wind transport per gust. Stage 4
adds water exchange before longer routes and district streaming.

### After sand — mixtures of two liquids

Once the moving dune and oasis town are complete, return to the
[liquid material model](PORTING-FLUIDS.md#material-rules). Start with a
drop of blood in water. Track each liquid separately against one shared
capacity. Carry concentration with the actual face flux, allow gradual
mixing at rest and render dilution continuously. Check both inventories
after stirring, draining, crossing a chunk boundary and saving/loading.
Keep this distinct from sand settling out of suspension.

### After mixtures — reversible solids

[The phase plan](PORTING-PHASES.md) extends the starch drop to general
contacts and shares mass transfers with freezing, lava and metal casting.
The [dry town](#tanit) is now playable.

## One inventory, two spatial representations

The CPU module `roxlap_fluids::granular` sits next to
[`flow`](../../crates/roxlap-fluids/src/flow.rs) and
[`surge`](../../crates/roxlap-fluids/src/surge.rs).
It can use the existing signed coordinates, +Z down, page conventions
and checkpoint patterns. Sand needs friction, a stable free slope,
support and voids. Keep it separate from the three species sharing
`flow::Fill`. Existing water-only worlds should allocate no grain fields.

- **Local 3D.** Use sparse 16³ pages. Begin at one voxel per cell in the
  glass, at gates and near intricate geometry. Store partial fills so a
  thin stream can pass through a one-voxel neck. A cell represents many
  grains. Rapier simulates doors, pans and debris. Only visual grains
  need individual trajectories.
- **Open terrain.** Start with four-voxel-wide columns holding a bed
  elevation, dry volume by material, packing and a moving surface layer.
  This covers most of the dune at a cost proportional to its footprint.
  Try multiple vertical intervals only if measurements justify the extra
  complexity. [Beneš and Forsbach](https://www.cs.purdue.edu/homes/bbenes/papers/Benes01SCCG.pdf)
  give a useful precedent for layered terrain.
- **Where to refine.** Precompute solid intervals and through-openings
  from terrain. Promote before sand enters a tile with a ceiling, narrow
  passage, moving solid, local water exchange, excavation or unsupported
  bed. Pin a halo wide enough for the next transfer. The moving front
  and active buildings are anchors even far from the player. Camera LOD
  controls presentation only.
- **Handoff.** At a tick boundary split a column into supported fine
  cells, bottom up, with deterministic integer remainders. Transfer
  ownership once. At a shared face reduce fine requests against the
  same coarse volume and receiving space. Every crossing has one owner.
  Collapse a quiet tile only if its occupancy, layers and pore water
  survive the conversion. Retain complex sleeping tiles as compressed
  runs. Use hysteresis to avoid repeated conversions at an edge.
- **Overload.** If the receiving page cannot load or promote, leave the
  rejected amount upstream, keep the wet or moving boundary awake and
  retry fairly. Slow accelerated transport before dropping a transfer.
  Do not seal a doorway permanently to satisfy a memory cap.

### Quantities and public surface

Count **solid grain volume** per stable material ID in integer quanta.
Start with 65,536 quanta per cubic world voxel, independent of resolution.
Use wide totals and checked arithmetic. Convert mass using particle
density and world scale. A packing fraction `φ` gives bulk volume
`Vsolid / φ` and pore capacity `Vbulk − Vsolid`. A change in packing
can lower the visible surface without removing a single grain.
Use a uniform material fast path and sparse per-material counts where
sand meets grain. Mixing and sorting can be refined after conservation.

For each material, check this identity after every committed tick,
including a tick that unloads a page.

```text
initial + imports = fine + columns + in flight + suspended in water
                  + evicted + carried by tools + exports
```

All categories are disjoint. Sleeping material remains in its owner's
total. Tool placement from a carried pile must debit that pile. Persist
any transfer already debited. Free water and pore water have their own
balance. Keep fractional conversion residuals when exchanging with a
floating-point water solver. Cosmetic dust never contributes to a pile.

| Proposed interface | Responsibility |
| --- | --- |
| Material definitions | Particle density, effective diameter, loose and dense packing, start and stop angles, wall friction, cohesion by saturation, permeability, erosion threshold and dust yield. |
| Domain commands | Pour a finite amount, scoop, patch occupancy, move a gate, set gravity or wind, wake a region. Return accepted and rejected amounts. |
| Queries | Read support height, fill, velocity, moisture, bearing capacity and material at a point. Distinguish unloaded space from empty space. |
| Tick output | Emit accepted face transfers, support and impact loads, erosion, deposition, dust sources, changed tiles, removals and inventory counters. |
| Host adapters | Translate scene edits, fluid transfers, Rapier contacts and drawing. Keep renderer, NPC logic and scene scripts outside the kernel. |

## 1. The hourglass sets the rules

Start with two transparent, mirrored funnels in a local grid. Flip the
assembly by 180 degrees at a tick boundary and reverse local gravity.
The contents stay in the glass. Continuous arbitrary rotation can wait.
Show the neck in close-up with a catch counter, elapsed time, mass error,
active cells and the measured slope of the pile.

1. Read one fixed-step snapshot. Accelerate unsupported material down
   open paths, bounding each substep by the distance to the next face.
   Sweep a fast fall through every crossed cell. Catch it on a ledge.
2. On supported material compare the free-surface drop with horizontal
   distance times the tangent of the start angle. Once sliding, use a
   lower stop angle. Limit each avalanche by available material and the
   stable slope. Test diagonals with their true length and a traversable
   path. Touching corners alone cannot pass sand.
3. Reserve source amount and destination room for competing requests.
   Resolve ties reproducibly using world position, step and seed. Commit
   both sides together. A loop over neighbours must not send the same
   parcel through several cells by accident.
4. Sleep a settled region. Removing support, a changing neighbour,
   a tool, a body or an active wind flux wakes the affected region.
   Check that a quiet pile does zero transfer work after it settles.

Test a centred pour along both axes and diagonals, mirrored funnels,
negative page coordinates, a shutter across a page seam and a narrow
opening beside a closed one. Compare one worker and several with the
same input trace. A stable cone should not turn into a four-sided pyramid.

Use the [orifice measurements of Mankoc et al.](https://www.unav.edu/documents/15083165/15065268/the-flow-rate-of-granular-materials-through-an-orifice.pdf)
to check trends. For a sufficiently full bin and a wide circular outlet,
compare mass flow with `C ρbulk √g (D − k d)^(5/2)`. Vary outlet diameter
`D` independently of effective grain diameter `d` and grid spacing.
Treat the relation as a calibration test. Applying it on every internal
face would make flow depend on mesh size. Measure the narrow, intermittent
regime separately. True grain-scale arching is outside the first solver.

## 2. A granary that can fail

The [playable experiment](#stage-2-granary) covers the bin and scale tests.
The following goals also cover the broader rigid-body coupling work.

Make the same aperture work when opened by a lever, drilled through a
board or torn out by a falling beam. Read connected openings from the
actual voxel mask. Recheck both sides after an edit. A coarse face with
two offset blind holes must remain closed. Keep the dust and grain
sounds tied to measured discharge and impacts from this stage on.

- Rasterize swept object occupancy near the pile. Reserve space for
  displaced grains before accepting a moving boundary. Use the atomic
  rejection pattern in [`FluidWorld::move_solid`](../../crates/roxlap-fluids/src/flow/displacement.rs).
  Limit a commanded gate's travel when jammed. For a dynamic body predict
  the contact, apply bounded resistance, then reconcile the actual pose
  before publishing. Retain unresolved displacement explicitly and test
  confined cases. Never delete the overlap or kick the body out in one tick.
- Integrate normal support, sliding friction and drag over immersed
  patches. Apply forces at the patch centres so a tipped cart can rotate.
  Return the reaction to the grains or their support. Cap friction by
  available relative motion. A box at rest must stay asleep without
  gaining energy when the contact surface is rebuilt.
  Check a buried box, a dragged plank, a falling stone and a body waking
  when the supporting pile drains. Walkers should leave shallow tracks.
- Accumulate roof weight and lateral wall loads over supported patches.
  Limit tall-bin stress using wall friction and transfer the remaining
  vertical load to the walls. Compare floor plus wall reactions with
  the contents' weight at rest. Account for loads on both sides.
  Queue the resulting newtons through
  [`Destruction::apply_force`](../../crates/roxlap-physics/src/district.rs)
  once per structural solve. Keep sustained and impact contributions
  separate. Verify that an intact design survives a full bin and that
  removing a brace can break it without a scripted fracture.

## 3. The courtyard is the scale test

Construct the same house twice, first with fine pages everywhere, then
with columns in the yard. Put markers on the roof, street and interior
floor. With identical supply, compare mass, entrance time, final profile
and cost. Require exact total inventory and zero sand in a sealed room.
Use one coarse cell of front-position error and 10% arrival-time error
as initial comparison targets for the open case. Move the boundary and
repeat. If a target fails, increase the fine halo or retain another layer
before increasing the map size.

Excavate beneath a resting drift and remove the roof while it is loaded.
The material must fall through the new hole and wake buried bodies.
Save during promotion, during a fall and after settlement. Checkpoints
capture only committed states, including material definitions or stable
versions, packing, surface motion, tick, wind phase, residuals, active
queues and page ownership. Test load after an eviction and a return trip
across a streaming boundary. Cache render tiles independently of saves.

## 4. Water, wet banks and quicksand

Start with aligned local cells and a single owner for each quantity.
An aligned cell may contain solid grains, water between them and free
water above. Route seepage by saturation, permeability and head. Limit
it by connected pore space. Moving or compacting a saturated bed must
make room for expelled water first. A sealed wet box is a rejection test.

1. **Wet a bank.** Transfer water into pores and back through a bounded
   adapter to `FluidWorld`. Map voxel volumes to fluid-cell quanta.
   Account for grains and pore water in shared capacity before the water
   tick. Use the fractional column adapter for a single surface and keep
   water-only regression tests. Extending fractional floors to stacked
   3D cells remains separate work. Damp sand gains cohesion, and near full
   saturation that contribution falls. Compare three banks with the same
   dry mass. [Su et al.](https://kuiwuchn.github.io/rtsw.html) provide
   examples of saturation, erosion and two-way momentum exchange.
2. **Cut a channel.** Above a bed-shear threshold, move an affordable
   amount of solid into a sediment field. Advect it with accepted water
   transfers, settle it as the flow slows and redeposit stranded material
   when a cell dries. Update the bed, exposed apertures and buoyancy
   together. A still pool must not erode. Run a closed recirculation
   test and a second run with a metered sediment outfall.
3. **Connect larger water surfaces.** [Implemented in Delta](#stage-43-delta).
   Feed bed elevations into `Floodplain::advance_over_with_flux` where a
   single free surface is valid.
   Convert +Z down to elevation positive upwards at this boundary.
   Preserve water volume as the bed rises. Add a conservative withdrawal
   and signed face-flux interface before coupling infiltration or sediment
   to this solver. A pool has one water owner. A 3D inlet exchanges with
   it through a metered boundary. Keep the first oasis local if needed.
4. **Liquefy a patch.** [Implemented in Quicksand](#stage-44-quicksand).
   Give loose, saturated, poorly drained sand a
   transient excess pore pressure driven by shear or upward seepage.
   Reduce bearing strength as effective normal stress falls. Drain the
   excess over time and retain compaction. Bound immersion by displaced
   volume, support and drag. A quick pull meets resistance. A broad plank
   distributes the load. Compare walking, struggling, waiting, a crate
   and a stone. Ordinary wet paving and dense wet sand stay passable.

This is a gameplay approximation. [Khaldoun et al.](https://pubmed.ncbi.nlm.nih.gov/16193035/)
describe loss of stability followed by collapse in their quicksand sample.
A player should have a supported equilibrium and a route to escape.
Keep grain-bed contact distinct from the open-water swimming controller.

## 5. Move a finite dune

Use a dry ridge with a long windward ramp and a steep lee face. Adapt
the transport, shelter and slope relaxation ideas in
[Werner's dune model](https://sseh.uchicago.edu/doc/Werner_1995.pdf)
to an editable world with measured boundaries.

1. Sample exposed surfaces against a coarse upwind horizon. Buildings,
   intact walls, palms and the dune itself shelter downwind surfaces.
   Recompute affected strips after cuts, collapse or a wind turn.
2. Above a material and moisture threshold, lift a bounded amount of
   mobile sand. Move it downwind in short hops. Trace the path against
   terrain and buildings. A high path can cross a wall, a low one must
   hit it. Deposit in shelter or at contact. Keep airborne mass in the
   inventory until it lands or crosses an explicit outflow.
3. Let oversteepened deposits slide under the same start and stop rules
   as the hopper. A sheltered drift can grow up a wall and then overtop
   it. Keep wind from picking up buried or waterlogged material.
4. Accelerate the amount of wind transport per game second in bounded
   substeps. Leave gravity, bodies, walkers, water and audio on their
   ordinary clocks. Limit lift by available sand and deposition room.
   Throttle the wind multiplier when a landing zone or avalanche queue
   falls behind. Display achieved transport and backlog in diagnostics.

**Size the dune before dressing the town.** At 16 voxels per metre, a
triangular ridge 640 voxels along the wind, 384 across and 144 high
contains about 4,320 m³ of bulk sand. A clear 256×192 plaza buried to
48 voxels needs 576 m³. These are geometry estimates at equal packing.
Measure how much of a trial ridge remains upwind or escapes along the
sides. Deduct those losses before setting the final skyline and duration.
Give the town a finite upwind reserve and count outflow. Verify that
the upwind side loses sand as the market fills.

Try a two-minute crossing as the first cinematic target. For a 512-voxel
route that means about 4.3 voxels of front advance per second on open
ground. Calibrate on a bare strip, then keep the same forcing in town.
Measure arrival at the gate, market and sanctuary from actual depth.
An obstruction can delay or prevent arrival at any of them.

### Dust, surfaces and sound

- Draw opaque exposed sand and grain surfaces from changed tiles using
  [VoxelTiles](../../crates/roxlap-render/src/tiles.rs) as the first
  prototype. Keep colour variation anchored in material or world space.
  Preserve a visible thin stream with subcell coverage. Share edges
  between tiles and smooth only connected surfaces. Check a falling
  curtain against a doorway, the underside of an arch and the pile
  seen through glass. Match visible depth to the walkable surface.
- Generate dust from dry discharge, slides, impacts and wind erosion.
  Suppress it with moisture. Advect a low-resolution optical field with
  shelter, settling and decay. Use sparse short-lived grains for nearby
  glints. The [Forge density path](PORTING-FLUIDS.md#rendering-a-smoky-room)
  accepts one local volume. Composite nearby sources into that field,
  use cheaper distant haze and bound the CPU fallback. Test a camera
  inside the cloud, behind a wall and through a glass neck. Turning dust
  off must leave the entire physical replay unchanged.
- Drive a quiet granular trickle, grain striking timber, a sliding hiss,
  gusts and a low avalanche rumble from aggregate local rates. Smooth
  onsets and cut off settled sources. Pool voices by region and use
  the existing material impact sounds for masonry. Include the mix in
  the Foundry recorder.

## 6. The oasis town and the performance gate

Use a separate Foundry scene and save slot. Start with a gate, granary,
cistern and one inhabited courtyard. Expand to a palm garden, market
arcades, flat roofs, a colonnaded sanctuary and a hilltop lookout.
Layer pale plaster, red earth, painted wood, woven awnings and areas
of dark irrigated soil so the advancing sand stays easy to read.

Reuse existing residents and ragdolls. Rebuild affected route tiles when
sand blocks a passage or opens a ramp. Let people head uphill before
the front arrives. Use local loss of footing, debris and fast slides to
trigger falls. Treat burial as a change in support and visibility. Keep
the scene explorable after the storm. Include a reset, save/load, views
from the crest, market and courtyard, and a repeatable recording.

### Budgets to test

These targets apply to the full town. The single courtyard covers only
the first dry transport and storage measurements.

- Keep physics at 60 Hz. Try 30 Hz for local grain updates with bounded
  fall substeps and 5–10 Hz for distant wind decisions. Publish complete
  snapshots to rendering. Only the simulation worker mutates a domain.
  Start single-threaded. Parallelize independent page proposals after
  checking a deterministic commit against the serial run.
- A dense 512×384×192 region at 16 bytes per cell would need 576 MiB for
  one state. Its open 4×4 columns at 64 bytes each would use 768 KiB.
  192 active 16³ pages at 16 bytes per cell add 12 MiB before snapshots,
  masks, mixed cells and caches. Start with a **64 MiB incremental CPU
  budget** for the grain subsystem. Instrument actual allocations, peak
  resident memory, visible geometry, upload bytes and GPU memory
  separately. Cap queues and retries. Stream cold runs to disk. Count
  pinned fine pages in a whole street of houses before committing to
  that density. If the front cannot advance within budget, measure
  multi-layer columns for simple roofs and floors first.
- First target the same RTX 3070 Laptop, Vulkan, shadows and 640×360 as
  [Kallipolis](PORTING-KALLIPOLIS.md#live-measurements). Aim for at least
  60 FPS in each one-second interval and 60 physics ticks/s on average.
  Report p95 and p99 frame times, frames ≥40 ms, worst tick, pending
  transfers, active pages and actual dune advance. A high FPS with a
  stalled dune fails the test. Repeat at 960×540 and 1280×720 to separate
  rendering cost from simulation cost.
- Run a calm baseline, accelerated wind alone, a full town with
  destruction, the same run with dust disabled and a return visit
  after settlement. Benchmark the entire passage and at least 30 seconds
  of quiet afterwards. Repeat a save and reload at peak transport.
  Record rates separately from the offline tour.

### First implementation handoff

Begin with failing tests for a sealed floor, a draining aperture, a
sleeping heap and exact conservation across a page seam. Then make the
hourglass interactive and record discharge at three aperture sizes. Use
that evidence to choose the tick rate, quantization and settling rules.
Defer per-grain contact mechanics, arbitrary rotating vessels, full
atmospheric flow and predictive soil engineering. Reconsider a more
expensive solver only for a measured case the local rules cannot handle.
