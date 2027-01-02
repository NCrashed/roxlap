# roxlap-fluids

Experimental workspace crate for dry grains, fluids and heat. It includes a
[granular solver](src/granular.rs), a
[sparse flow solver](src/flow.rs), a sealed [Stirling machine](src/lib.rs),
a [Newcomen beam pump](src/newcomen.rs) and [water saturation data](src/water.rs).
It has no graphics, physics or platform dependencies.

## Hourglass

Run the [reversible hourglass](../roxlap-scene-demo/src/scenes/thermae/hourglass)
or select **Hourglass** from the scene demo's Tab menu.

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Hourglass cargo run --release -p roxlap-scene-demo
```

![Sand pouring through a brass hourglass in the courtyard](../../docs/gallery/hourglass.png)

Press **0** and watch the grains already below the shutter finish falling.
**1**, **2** and **3** open one, five or nine cells. The medium opening
is the default. Press **X** during a pour to turn the vessel over.
**C** cycles the full view and two close-ups. **G** hides or restores
the glass, **P** pauses and **R** restores the original fill and camera.

The timer counts moving ticks since the last turn. *Caught* includes
grains in flight below the neck. *Slope* samples the settled surface along
four radii when the pile is wide enough. *Active* counts occupied cells
visited by the last sweep and drops to zero at rest. Δ shows the deviation
from the initial inventory in solid volume quanta.

The [design and measurements](../../docs/porting/PORTING-GRANULAR.md)
cover both dry experiments and the next steps toward terrain-scale dunes.

## Granary

Open the [granary](../roxlap-scene-demo/src/scenes/thermae/granary)
from the scene demo's Tab menu or launch it directly.

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Granary cargo run --release -p roxlap-scene-demo
```

![Two grain stores with a drilled outlet and a broken door](../../docs/gallery/granary.png)

| Key | Action |
| --- | --- |
| **1** / **2** | Select wheat on the left or sand on the right. |
| **E** | Slide the bottom shutter open or closed. The gate moves one strip every three ticks. |
| **T** | Raise or lower the back of the cart. The front rail opens as the deck rises. |
| **C** / **G** | Cycle overview, front and cart cameras, or hide both fronts for a cutaway. |
| **Left click** | Grab the mouse, then drill through the front at the crosshair. Aim above the fill first. |
| **X** | Cut a low hole in the selected front from any view. |
| **B** | Remove the timber brace. A heavily loaded stop can fracture and release the lower door. |
| **P** / **R** | Pause or reset both stores and the camera. |

For a small measured catch, press **E** twice about half a second apart.
Wait until the last grains land. *Out* measures the loss from the bin,
*Cart* counts the material supported by the deck and rails, and
*Spill+air* is everything else outside the bin. The dial covers 0–4,000 kg.
The numerical readout continues above that. The force in kN is the
estimated thrust on the whole front. Try **B** on a full bin, reset,
leave **E** open until the flow subsides, then repeat **B**.

The [dry chamber](src/granular.rs) stores one bulk material per bed.
Use `Bed::set_material` to choose the slope response. Use
`Bed::move_solid` to open and occupy cells together. Pass the differences
between consecutive solid masks, one swept layer at a time. Displacement
uses only cells that stay open throughout the move. Vacated cells become
available after the move succeeds. A jam leaves both the old boundary
and all quanta unchanged. A face shutter remains
available through `Bed::gate`. `Bulk::kg` converts quanta to packed mass
and `Bulk::loads` estimates static reactions in a rectangular bin.
The [stage notes](../../docs/porting/PORTING-GRANULAR.md#stage-2-granary)
describe the assumptions and the remaining coupling work.

## Buried Courtyard

Start in calm weather with a closed house and a finite dune.

```sh
ROXLAP_GPU=1 ROXLAP_SCENE="Buried Courtyard" cargo run --release -p roxlap-scene-demo
```

![A dune beside the courtyard house](../../docs/gallery/courtyard.png)

Press **X** and let sand bank up against the front for 15–20 seconds.
Press **C** twice to go inside. The room gauge should still read zero.
Press **B** to breach the wall or **E** to open the door. For a second
experiment, reset, start the wind and leave the house sealed until sand
crosses the roof, about 40 seconds. Watch from inside and press **H**.
An early breach diverts some of the flow before it can reach the roof.

| Input | Effect |
| --- | --- |
| **X**, **Z** | Start wind towards the house or stop it, reverse direction |
| **E**, **B**, **H** | Toggle door, breach facade, cut roof. Sand in the doorway prevents closure. |
| **Left**, **right** mouse | Click to capture the pointer, then dig sand or pour from the shovel at the crosshair. |
| **G**, **Space**, **C** | Toggle walking and flight, jump while walking, cycle five views in flight |
| **F5**, **F9** | Save and restore the yard, gust schedule and shovel, including grains in flight |
| **P**, **R** | Pause sand, reset the live scene |

Set `ROXLAP_COURTYARD=wind` to start with wind or `ROXLAP_COURTYARD=open`
to start with wind and an open door. Override the checkpoint path with
`ROXLAP_COURTYARD_SAVE`. The default is `roxlap/courtyard.rxs` under the
user data directory. Reset leaves the file alone.

Use [`granular::Drift`](src/granular/drift.rs) for a dry, sealed patch
with 32 layers above the floor. Set solids with `wall`, insert and remove
quanta with `pour` and `take`, then call `tick` with a cardinal unit wind
or `[0, 0]`. For local windbreaks, `tick_with_shelter` tests each candidate
source. Return true to suppress pickup. Gravity and slides still run.
Use `refine` to pin detailed columns near a player. Roofs, voids and falls
retain their layers wherever they occur. `snapshot` saves the sand and
solver phase. Recreate the same walls on an empty patch before `restore`.
The [stage measurements](../../docs/porting/PORTING-GRANULAR.md#stage-3-buried-courtyard)
compare this with keeping every column expanded.

### Watching sand move

For a visual effect, collect crossings during a step. Each `Transfer`
contains the actual source, destination, accepted amount in quanta and
cause (`Wind`, `Slide` or `Fall`). `tick_traced` uses the same shelter
predicate as `tick_with_shelter`. For a long hop use `gust_traced` with
the exposure predicate from `gust`. Feed the events from both calls to
the same observer when a pulse and gravity share a tick.

```rust
use roxlap_fluids::granular::{Drift, FULL, Transport};

let mut bed = Drift::new([0, 0], [1, 1]);
bed.pour([0, 0, -2], FULL);
let mut moves = Vec::new();
let step = bed.tick_traced([0, 0], |_| false, |m| moves.push(m));
assert_eq!(moves[0].kind, Transport::Fall);
assert_eq!(moves[0].to, [0, 0, -1]);
assert_eq!(u64::from(moves[0].amount), step.fallen);
```

A single grain may cross several faces. Count stored mass with
`inventory()`. The observer sees completed transfers in order and the
solver retains no history. [Both demos](../../docs/porting/PORTING-GRANULAR.md#showing-dry-sand-in-motion)
sample those events for wind streaks and falling grains.

## Tanit

In Foundry, **F8** opens an ancient caravan town between a western bluff
and a crescent dune. The town starts in calm weather. Press **X** and
follow the sand from the crest to the arcades and temple. Check the
market depth in the title. Climb back onto the new surface after the
storm and use the shovel to uncover the paving.

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --dune --fresh
```

![Tanit and the sand pass](../../docs/gallery/tanit.png)

Replace `--dune` with `--dune-street`, `--dune-court` or `--dune-crest`
to start on the main road, in the courtyard or above the ridge.
Omit `--fresh` to resume the last **F5** checkpoint in `tanit.rxsave`.

| Input | Effect |
| --- | --- |
| **X** | Start a 45-second wind or stop it early. Sand continues settling. |
| **C** | Reverse the direction, including during a storm. |
| **G** | Open the gate once. Compare a bank against the closed gate with the flow after it opens. |
| **B** | Undermine the structure under the crosshair. |
| **V**, then left or right mouse on terrain | Scoop sand or cut stone, pour from the shovel. The shovel holds four full sand cells. |
| **F5**, **F9**, **R** | Save, load or start again. Reset leaves the saved town alone. |
| **F10** | Toggle a live MP4 recording with the stereo mix. |

The [wind step](src/granular/drift/wind.rs) moves a finite stock over
several cells. A high face blocks the path and shelters its lee. A
lower roof can receive sand while the room below stays empty. The
exposure predicate returns `true` where grains **may** lift. A pulse
visits the downwind side first so it never lifts the same material twice.

```rust
use roxlap_fluids::granular::{Drift, FULL, Gust};

let mut bed = Drift::new([0, 0], [24, 6]);
bed.pour([18, 2, -1], FULL);
let gust = Gust { direction: [-1, 0], tick: 0, reach: 6, lift: 3, budget: FULL / 2 };
assert_eq!(bed.gust(gust, |_| true), u64::from(FULL / 2));
for _ in 0..3 {
    bed.tick([0, 0]);
}
assert_eq!(bed.inventory(), u64::from(FULL));
```

Tanit uses half-metre cells and a fixed, sealed bed. The walls respond
to digging and structural failure. Small holes can still be below the
sampling resolution. Flying debris has no wind shadow. The cistern is
dry. [Oasis](#oasis) demonstrates runoff and sediment transport.

For a reproducible flyover, use a new directory. The first two seconds
run at normal speed and the remaining views cover three simulated
seconds per second of video. The tour opens the gate after the wind starts.

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --dune --tour ./tanit-tour
ffmpeg -framerate 30 -i tanit-tour/%04d.png -f f32le -ar 48000 -ac 2 -i tanit-tour/city.f32le \
  -c:v libx264 -pix_fmt yuv420p -crf 17 -c:a aac -b:a 192k -movflags +faststart -shortest tanit.mp4
```

See the [town measurements](../../docs/porting/PORTING-GRANULAR.md#tanit) for the
live benchmark, load model and save test.

## Oasis

Open the cistern above a dry hillside. Watch the wet front darken the
bank. Where the current cuts into sand the stream turns ochre. Close
the sluice after about 16 seconds and wait another 15 seconds for the
suspended grains to settle near the lake.

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Oasis cargo run --release -p roxlap-scene-demo
```

![The sluice and the stream above a settling pool](../../docs/gallery/oasis.png)

| Input | Effect |
| --- | --- |
| **X** | Open or shut the sluice. Manual control ends the automatic cycle. |
| **F** | Toggle a return pump. Its intake leaves sediment in the lake and sends filtered water back to the tank. |
| **Left**, **right** mouse | Click to capture the pointer, then excavate or pour from the shovel at the crosshair. Try a cross-channel before opening the gate. |
| **C** | Cycle overview, upper channel, lake and overhead views. Fly with WASD. |
| **V** | Switch between the local readings and total water and solid grain volumes in m³. |
| **P**, **R** | Pause or resume the simulation, reset the site with the gate shut. |

Set `ROXLAP_OASIS=open` to start flowing or `ROXLAP_OASIS=cycle` for one
automatic opening at 1.5 s and closure at 17.5 s of simulation time.
The 22.5 m³ reservoir is finite. A lower waterline in the tank, wet
pores, mobile sediment and sand in the shovel are all accounted for.

For a local simulation create one [`granular::Bank`](src/granular/wet.rs)
per patch. Elevation increases upwards, with `flow::FULL` units per
cell. One packed layer contains `granular::FULL` solid units. Call
`deposit` to add grains and `pour` or `feed` to supply water. Visit each
open face once per step. Send seepage from the higher water table, runoff
from the higher free surface and slides from the higher bed, then call
`finish` on each bank. `withdraw` meters both parts of a mixed outfall.
`drain_to` returns filtered water to an aligned `FluidWorld` port.
See the [example](../roxlap-scene-demo/src/scenes/thermae/oasis/wadi.rs)
and [conservation tests](tests/wet.rs) for the full loop.

## Delta

Watch the wave split into two channels, cross the lagoon and wash over
the low ends of a crescent sandbar. The pale streaks follow the current.
Ochre water carries suspended sand. Watch it clear after the gate shuts.

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Delta ROXLAP_DELTA=cycle cargo run --release -p roxlap-scene-demo
```

![Two distributaries washing sand into a lagoon](../../docs/gallery/delta.png)

The [Oasis controls](#oasis) also work here. Omit `ROXLAP_DELTA` for
a closed gate, or use `open` to start with the gate raised. In `cycle`
the sluice opens at 1.5 s and closes at 17.5 s. For an experiment, use
**C** to look down the inlet, dig a notch at the fork with the left
button and tip the sand into one branch with the right. Press **X** and
watch the relative sizes of the two plumes. **F** pumps clear water back
from behind the island. **V** shows the two inventories.

Keep one [`BankFlow`](src/granular/wet/current.rs) per rectangular
patch. It retains horizontal velocity and signed fractional transfers
across ticks. Here the cell width is 25 cm and the soil runs at 30 Hz.

```rust
use roxlap_fluids::{flow, granular::{Bank, BankFlow, Soil}, surge::West};

let mut banks = vec![Bank::new(0, 12 * flow::FULL).unwrap(); 64 * 32];
let mut current = BankFlow::new([64, 32], 9.81 / 0.25);
banks[32].pour(3 * flow::FULL);
for _ in 0..30 {
    let lost = current.advance(&mut banks, 1.0 / 30.0, Soil::default(), West::Closed);
    assert_eq!((lost.water, lost.sediment), (0, 0));
}
```

Apply ports, seepage and slope changes first. `advance` handles surface
flow, erosion, infiltration and settling once per tick. Skip the local
`runoff_to` and `finish` calls on these same sites. Read horizontal
velocity in cells per second with `current.velocity(index)`. The banks
own all the water and sand. Use `West::Open` for an outlet and add
`lost.water` and `lost.sediment` to the corresponding balances. Both
use `flow::FULL` units per cubic cell. Keep free space over the surface.
See the [discharge tests](tests/bank_flow.rs) and
[measurements](../../docs/porting/PORTING-GRANULAR.md#stage-43-delta).

## Quicksand

The dark sand in the spring court holds your weight until you disturb it.
Try the same crossing twice, first walking steadily, then stopping in the
middle and struggling.

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Quicksand cargo run --release -p roxlap-scene-demo
```

![Two loaded crates, a sinking walker and the top of a stone monument](../../docs/gallery/quicksand.png)

* From the starting view, hold **W** for about two seconds. Hold **Space**
  for three seconds and watch the pressure at your feet and depth in cm.
  Release the keys. As pressure drains, the bed firms up around your legs.
  Hold **Left Shift** to spread your weight and ease out, then use **S**
  to return to the dry edge. **WASD** follows the camera.
* **X** toggles the spring under the court. Compare the crate under the
  hoist, the same load on a broad board and the stone. Close the spring
  and hold **E** to haul out the first crate. Release it with the spring
  running and it sinks again.
* Click to capture the mouse and orbit. **C** cycles through the overview,
  walker, hoist and overhead views. **P** pauses and **R** resets the experiment.
* Set `ROXLAP_QUICKSAND=open` to start with the spring on or `cycle` for
  one guided trial with a walk, struggle, recovery and lift. Moving or
  operating the spring or winch takes over from the script.

Keep one [`granular::Quicksand`](src/granular/quicksand.rs) per susceptible
`Bank`. After water exchange, call `advance` once with the combined shear
and upward seepage intensities, both in the range 0–1. Read `support`
with the cell pitch in metres. Track a depth for each
[`Footing`](tests/quicksand.rs) in your code. Pass that depth, the local
support, the lift in newtons and the time step in seconds to `settle`.
A larger contact area spreads the load without increasing buoyancy.

The [court](../roxlap-scene-demo/src/scenes/thermae/quicksand/pit.rs)
samples one column per load. The spring supplies pressure to already
wet sand. This vertical contact model leaves the bank's water and
sand inventories unchanged. It does not move grains around a body or
simulate swimming in open water.

## Oobleck

In the same court as [Quicksand](#quicksand), try crossing a bath of
dense starch suspension. Gold shows where rapid loading has temporarily
jammed the mixture. The gauge reads the fraction of peak support under
your feet. The other readings are penetration depths in centimetres.

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Oobleck cargo run --release -p roxlap-scene-demo
```

![Running on a temporarily solid patch in the starch bath](../../docs/gallery/oobleck.png)

* **WASD** walks. Hold **Left Shift** while moving to run. From the
  starting view, run straight ahead for about a second and stop. Hold
  **Space** to stamp in place. Stamping can arrest the descent. It
  cannot lift feet that have already sunk. Move to the tiled edge to climb out.
* **X** restarts the pair of 740 kg plungers. The blue one is lowered
  slowly. The red one falls freely. They reach the mixture at the same
  time. Watch the red plunger stop briefly, then sink as its support fades.
* **V** restarts with the whole batch in the middle half of the channel.
  It spreads toward both dry banks. **R** restores a level surface.
* **B** switches to the dry tray and drops a packed ball from 3.2 m.
  **N** drops the same dose from 4 cm. Either key collects the puddle
  and any remaining core for another drop. The walker watches from the
  deck. Use **R** to return to the walkable bath.
* Click to orbit with the mouse. **C** cycles the camera and **P** pauses.
  Add `ROXLAP_OOBLECK=cycle` for a guided sequence, or use `spread` to
  start with the release. Move or operate the equipment to take over.

The [simulation](../roxlap-scene-demo/src/scenes/thermae/quicksand/oobleck/bath.rs)
uses [`granular::Suspension`](src/granular/suspension.rs). Give each
column of the same mixture a `WaterColumn` and a shared set of `Dilatant`
parameters. On each tick, call `advance` with the highest local contact
or shear speed in m/s, including zero on idle sites. Visit each open
face once with `exchange`. Sample `support` and pass the result to
`Footing::settle_in` with the mixture density in kg/m³. A plunger can
raise the effective floor to displace volume. Keep the physical bottom
separate and check the return value of `set_floor` for insufficient room.

See the [contact experiments](tests/oobleck.rs) and
[model limits](../../docs/porting/PORTING-GRANULAR.md#oobleck).

### A bouncing ball of starch

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Oobleck ROXLAP_OOBLECK=ball cargo run --release -p roxlap-scene-demo
```

![A packed ball falls, compresses on the tile, softens and spreads](../../docs/gallery/oobleck-drop.png)

Watch **Gap** for the distance between the bottom of the ball and
the tile. **Lock** tracks temporary strength. **Liquid** measures
how much of the batch has returned to the grid. At the top of each
bounce the vertical velocity crosses zero and the ball stays intact.

Use [`SuspensionBall::gather`](src/granular/ball.rs) to collect a batch
from compatible columns. Call `advance` every tick, then distribute
`mobile()` across the footprint with `pour_into`. The ball retains any
excess when a destination fills up. Continue exchanging liquid between
neighbours after the ball empties. The [drop tests](tests/suspension_ball.rs)
exercise both the motion and the volume accounting.

## Thermae

Run the [interactive workbench](../roxlap-scene-demo/src/scenes/thermae)
from the workspace root, or pick **Thermae** from the scene demo's Tab menu.

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Thermae cargo run --release -p roxlap-scene-demo
```

![Cutaway engine between the burner and chilled sample in the seaside baths](../../docs/gallery/thermae.png)

The left plate starts hot with the shaft at rest. Watch the flywheel
accelerate. Press **B** to add a braking load, then **B** again to release
it. Press **3** to switch off the burner and drive the shaft backwards.
The hot plate now rejects heat to the room. Watch the water on the right
reach 0 °C and freeze from the top. With the brake released this takes
roughly half a minute. Press **1** to warm it again.

| Input | Effect |
| --- | --- |
| 1 | Connect the hot plate to a 450 K source and disengage the motor |
| 2 | Disconnect the burner and motor, retaining inertia and room heat exchange |
| 3 | Engage the reverse motor and insulate the water sample |
| 4 | Fit a Newcomen steam pump to the plinth |
| 5 | Fit the [water and steam experiment](#water-and-steam) |
| 6 | Run the beam pump from a [continuous boiler](#continuous-boiler) |
| U, V, X in 6 | Toggle make-up water, open or close the main, break or repair the pipe |
| H, I | Toggle the pump's furnace or injection valve |
| L | Cycle the pump load through 45, 65, 95 and 30 kPa |
| B | Toggle the shaft load on the Stirling machine or lock the steam beam |
| P | Pause or resume the machine while keeping the camera free |
| R | Restore the starting temperatures, motion, controls and camera |
| Click, mouse, WASD, Space, Shift | Look around and fly, ascend or descend |
| F1, Tab, Esc | Toggle instruments, choose a scene, release the pointer or exit |

The dial shows instantaneous absolute pressure. **Gas power** is the
signed cycle-averaged work rate from the gas to the shaft. Negative means
the shaft is doing work on the gas. It excludes motor and brake losses.
The sample is one gram of water. Its temperature stays at the melting
point while the latent energy changes by 334 J for a full phase transition.

## Reading the meters

The Stirling **Cycle** readout divides gas work by hot-side heat. At the
initial 450 K and 300 K it is 33.33%. After 60 seconds with the brake off
it settles at 30.79% and 7.83 W of gas power. Shaft friction consumes
power, so the readout describes the cycle before mechanical losses.

The cooler **COP** divides the sample's net energy loss by positive work
from the motor since engaging cooling. The readout waits for both to be
positive. Starting in cooling mode from rest with the default hot plate,
the first fully frozen tick is at 29.65 s. The sample loses 446.35 J for
397.55 J of motor work, giving **COP 1.12**. The gas removes 553.77 J
including heat leaking in from the room. Starting with the wheel already
turning changes the measurement.

## Atmospheric pump

![The steam cylinder drives the beam and pumps water into the basin](../../docs/gallery/thermae-steam.png)

Press **4** or start directly with the steam bench.

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Thermae ROXLAP_THERMAE=steam cargo run --release -p roxlap-scene-demo
```

The left gauge glass empties as the feed boils. Steam admission lifts
the left piston. Cold spray condenses the steam and atmospheric pressure
pushes the piston down. The right rod lifts water into the basin. The
centre dial shows cylinder pressure including trapped air.

- Close **I** before injection. The beam waits at the top. Open it again
  and watch the pressure drop from 102.7 to 18.1 kPa.
- Press **L** twice from the default load. At 95 kPa the pump stalls.
  Press **L** again to lower the load to 30 kPa and resume pumping.
- **H** cuts the heat supply. A charge already boiled can finish its stroke.
  **B** locks the beam. **R** resets the current machine. Switching
  machines starts a fresh experiment.

**Last heat**, **last work** and **last eff.** retain the last complete
stroke during a stall. At 45 kPa the first stroke delivers 45 J from
3,853 J of boiler heat (1.17%). Once warm, each three-second cycle delivers
45 J from 2,804 J (1.61%, 15 W average). This efficiency starts at the
boiler and excludes losses from burning fuel.

## Continuous boiler

![The relief valve vents above the copper drum while the beam lifts water](../../docs/gallery/thermae-boiler.png)

Press **6** or start the second steam experiment directly.

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Thermae ROXLAP_THERMAE=boiler cargo run --release -p roxlap-scene-demo
```

The same beam pump now draws from an 18 g drum. Watch **Pressure** rise as
the fire warms the water. At 105 °C the main starts filling the steam
chest. The first stroke finishes about nine seconds after a cold start.
The glass shows liquid water. The dial still reads cylinder pressure.
The **Feed** and **Vent** meters average flow over half a second.

- Press **X** with the main open. Steam escapes at the break. The pump
  can finish a stroke already in progress. Close **V** to isolate the
  leak. As the drum heats up, the safety valve on top vents in pulses.
  Press **X** to repair the pipe and **V** to resume delivery.
- Press **R**, then **U** to shut off make-up water. After about 27 seconds
  **LOW H2O** cuts the fire and steam supply. Press **U** again. The
  burner restarts once the drum holds 5 g, then pressure builds again.
- Press **4** to compare the original batch boiler. **H**, **I**, **L**
  and **B** control heat, injection, load and beam lock on both benches.

For a separate consumer, call [`SteamSupply::tick`](src/supply.rs) at
120 Hz with a burner command and the maximum steam mass requested in kg
for this step. Keep ticking with zero demand when idle. For the pump, call
`Newcomen::continuous()` and advance only the pump. Read
`pump.supply().unwrap().last()` after each tick to account for the heat,
feed, line condensate and atmospheric discharge.

Over 120 seconds from cold at 45 kPa the pump delivers 31 strokes and
1,395 J of work for 198,000 J of burner heat (0.70%). Continuous firing
also pays for warm-up and steam vented between strokes. See the
[energy balance](../../docs/porting/PORTING-THERMAL-MACHINES.md#continuous-boiler)
for the measurement and model limits.

## Water and steam

![The cistern discharges down seven steps beside a working flue](../../docs/gallery/thermae-water.png)

Press **5** for a full cistern with the sluice closed. To see the water
circulating immediately, start the pump, fire and cooling together.

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Thermae ROXLAP_THERMAE=flood cargo run --release -p roxlap-scene-demo
```

Use `ROXLAP_THERMAE=water` for the closed start. **R** restores that
state and replenishes the firebox. **P** pauses the experiment. **1**
returns to the Stirling machine. In the top readout, **+** means open
or powered.

1. Press **V** to close the underwater valve, then **G** to release the
   cistern. Watch the left pool rise while the right stays dry. Close **G**
   after a few seconds. Open **V** and water rises through the other end
   of the channel under the firebox. **Faces** falls to zero at rest.
2. **U** pumps water from the right pool back to the cistern. Open **G**
   to circulate it. The intake stops delivering when the pool runs dry.
3. With water in the cistern, **H** heats its bottom and lights the flue.
   **C** condenses steam on the fins above the steps. Close **F** to trap
   smoke, then turn off **H** and reopen **F** to let the smoke escape.

**Cistern**, **Left** and **Right** show water in the central gauge
columns in cell heights. **Vapour** counts cell equivalents of steam.
**H2O total** includes liquid and vapour throughout the experiment,
including the pipe and falling drops. It stays at 189. Smoke has its own
source and exhaust. **Faces** counts open pairs visited on the last tick.

Look through the side of the cistern or fly into the chimney. Water,
steam and smoke absorb light along the visible path through the fluid.
Only the top of each connected vertical stretch of water has a bright
surface. To watch it recede as the water boils, press **R**, then **H**.

### Steam room

To watch the cistern boil with the sluice closed, run the preset below.
You can also press **5**, **H**, **C** in Thermae.

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Thermae ROXLAP_THERMAE=steamroom cargo run --release -p roxlap-scene-demo
```

**Firebox** starts at 220 °C. Watch **Base** reach boiling point while
the firebox cools. **Fins** warm up as they collect condensate. **Rain**
counts cumulative cell equivalents returned to the stairs. The fins
stop accepting latent heat at 90 °C. **SPENT** means the firebox has
reached its 100 °C cutoff. **R** resets the experiment.

**F5** writes the water bench, its controls, heat stores and counters.
**F9** resumes the same tick, even during condensation. Override the
default `roxlap/thermae.rxf` in the user data directory with
`ROXLAP_THERMAE_SAVE`. A failed load leaves the current run in place.

The renderer groups water into continuous spans separately for each
simulation tick. It then averages the last two sets of spans and gas
densities before calculating opacity. This keeps alternating sweeps
from flashing through the tank. The meters and saves use the exact state.

### Heat in the flow grid

Use `roxlap_fluids::flow::HeatStore::at(capacity, celsius)` for a finite
solid. Capacity is measured in fluid quanta. Water, steam and smoke each
store one unit per quantum per degree above 20 °C, up to 532 °C. Steam
also holds `LATENT` (540 units per quantum). These are gameplay units.

- `FluidWorld::contact` exchanges heat with a store up to the supplied
  energy limit or equilibrium. `temperature_c` returns the local reading.
- `boil` spends excess heat above 100 °C. `condense_into` deposits
  condensate in place when the fluid is at most 90 °C and the store
  can absorb the latent heat. Both methods return converted quanta.
- `transfer` moves mass and energy together. `withdraw` also reports
  energy exported through a drain or vent. For a closed ledger add
  `total_energy()`, the stores' energies and metered exports. Account
  separately for external inputs such as `add` or `evaporate`.
- Checkpoints include heat on resident and parked pages. Store solid
  energies in the application attachment and use `HeatStore::from_energy`
  to reload them. The current reader accepts v1 pages at ambient temperature,
  v2 thermal saves, [v3 pressure networks](#junction), [v4 free fall and
  v5 surveyed galleries](#sun-dam).
  Use `write_checkpoint` and `read_checkpoint` to embed one complete record
  in an application save. Give the reader an exact slice or a bounded
  stream for that record. It rejects trailing bytes.

## Forge

Run the [smithy](../roxlap-scene-demo/src/scenes/thermae/forge) or choose
**Forge** from the scene demo's Tab menu.

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Forge cargo run --release -p roxlap-scene-demo
```

![A cutaway workshop overlooking the sea](../../docs/gallery/forge.png)

1. Close the door with **E**. The supply of fresh air drops, and the last
   puffs above the stack drift away. Reopen it and try **G** for wind.
2. Press **C** for a closer view and **V** to carry the hot iron from
   the coals into the bath. Follow its temperature on the upper gauge.
   The iron loses heat to the water. Vapour rises, condenses on cold
   tiles and falls back as liquid. Each trip tops up the bath. Switch
   the hearth off with **H** and repeat to test the remaining heat.
3. Shut the damper with **F**. Smoke spreads beneath the roof. Press
   **C** again for the roof view. Break the roof with **B** or the side
   wall with **X**. Either breach stays open until reset. Try them in
   different orders to see which openings draw air in.
4. **P** freezes the simulation while you fly. **R** restores the
   building and the preheated hearth. **F1** hides the instruments.

The temperature is that of the iron in °C. Draft is the net outward air
flow through the chimney and breaches in cell volumes per tick. The door
supplies the opposite flow. Smoke and steam show the amounts still in
the grid, in full cells. Rain counts cumulative condensation. A parcel
can condense more than once. The front is a viewing cut. Only the door,
flue and two breakable sections connect to outdoor air. The tongs and
the flying chips are animated. Gas transport, boiling and condensation
come from the fluid grid. Set `ROXLAP_FORGE=take` for the scripted tour
at one simulation step per frame.

### Adding ventilation

Use [`Draft`](src/flow/draft.rs) for a bounded room with implicit outdoor
air. Supply the entire set of candidate air cells once, including places
that may open later. Call `draft.tick` once per fixed step in place of
`world.tick`. It also advances water, heat exchange and pressure paths.

```rust
use roxlap_fluids::flow::{Draft, FluidWorld, HeatStore, Species, FULL};

let shaft = (0..8).map(|h| [0, 0, -h]);
let mut world = FluidWorld::default();
let mut draft = Draft::new(shaft.clone());
for p in shaft {
    world.set_open(p, true);
}
let inlet = [0, 0, 0];
let outlet = [0, 0, -7];
draft.vent(inlet, Some(0.0));
draft.vent(outlet, Some(0.0));
let mut stove = HeatStore::at(12 * FULL, 350).unwrap();
world.add(inlet, Species::Smoke, FULL / 4);
world.contact(inlet, &mut stove, FULL * 64);
let escaped = draft.tick(&mut world);
assert_eq!(world.inventory().smoke + escaped.smoke, u64::from(FULL / 4));
```

`Some(0.0)` means still outdoor air. Positive values push inward and
negative values pull outward. `None` seals a port. Use `set_gate` for
a damper between adjacent cells. `airflow` reports signed air movement
at a port, positive outward. `exhaust` returns the smoke, steam and
energy that left there in the last step. The tick result sums all ports.
Count that export once in the mass and energy ledgers. Rebuild the
domain if its set of candidate cells changes. The pressure estimate
belongs to the live `Draft` and is outside the fluid checkpoint and worker.

## Cascades

Select **Cascades** from the Tab menu or launch the valley directly.

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Cascades cargo run --release -p roxlap-scene-demo
```

![The flood carries cargo down the valley and forces the warehouse doors open](../../docs/gallery/cascades.gif)

Two narrow spillways feed the terraces at first. Breach the left bay and
watch the current pick up at the left wheel. As the lake empties, the
falls subside. Switch on the pump to recirculate water. **LAKE** counts
water behind the dam and **TOTAL** counts the whole catchment, both in
full cells. The pump leaves the bottom layer in the lower pool.

Press **R**, then **X**. When the first crates reach the lower pool, press
**F**. The wooden doors hold up to 45 kN. Watch the lower panels give way
first and the stored cargo rise off the floor. Try the same flood after
pressing **G** to brace the doors. The display shows the load against
the unbraced rating while shut and the water depth near the centre of
the room once open. Release the braces with **G** at high water.

| Input | Effect |
| --- | --- |
| 1, 2, 3 | Break the left, middle or right bay |
| X | Break the middle bay, then the left and right at 0.4 s intervals |
| Left click | Capture the pointer, then click a bay to cut a vertical slot down to the crosshair |
| U | Toggle the return pump |
| F | Jump to the warehouse or return to the overview |
| G | Toggle braces on the unbroken warehouse doors |
| B | Drop the same three upper crates again, keeping the body count bounded |
| C | Cycle through the overview, side, waterwheel, overhead and warehouse cameras |
| P, R | Pause or restore the original wall, water and camera |
| Mouse, WASD, Space, Shift | Look around and fly, ascend or descend |
| F1, Tab, Esc | Toggle instruments, choose a scene, release the pointer or exit |

The [valley](../roxlap-scene-demo/src/scenes/thermae/cascades) has a finite
water supply. A cut exposes cells to the local flow solver. Only the three
dam panels are editable. The wheels show the measured current without
extracting energy. Spray, foam and flying stones are visual effects.
Crates and the six released door panels are [rigid bodies](../roxlap-physics/README.md#floating-cargo).
The intact door blocks flow. Cascades uses one-way buoyancy for loose
cargo. See [Ballast](#ballast) for two-way displacement.

Set `ROXLAP_CASCADES=burst` for an automatic breach after 1.5 simulated
seconds. For an offline 30 fps sequence use `ROXLAP_CASCADES=take` with
`ROXLAP_CAPTURE=frames ROXLAP_CAPTURE_MS=0 ROXLAP_CAPTURE_FRAMES=240`.
Use `ROXLAP_CASCADES=store` for the same recording from the warehouse.
Both modes target one water tick per frame. **R** restores the dam for
manual control.

### Pressure on a door

Use `flow::water_load(width, height, head_a, head_b)` with metres throughout.
Measure both heads above the bottom of the panel. `force` is the net
horizontal thrust in newtons from A towards B. `moment` is its moment in
newton-metres about the bottom edge. For a partially submerged panel the
load is triangular. Water above the top adds uniform pressure across
the full panel. Pass one strip at a time for uneven waterlines.

```rust
use roxlap_fluids::flow::water_load;

let load = water_load(2., 3., 2., 0.);
assert_eq!(load.force, 39_240.);
assert!((load.moment / load.force - 2. / 3.).abs() < 1e-9);
```

## Estuary

[Estuary](../roxlap-scene-demo/src/scenes/thermae/estuary) is an editable lock
on the boundary between two terrain chunks. Its reservoir is finite. Each
water cell occupies one terrain voxel. Terrain stays resident in this small
example while the moving fluid window spans at most 22 pages of 16³ cells.

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Estuary cargo run --release -p roxlap-scene-demo
```

1. Aim at the copper gate. Click once to grab the pointer. Left-click to
   dig and right-click to build. You can dig in the bed and banks as well
   as the gate. Building inside liquid or gas rejects the entire brush.
2. **X** cuts the centre of the gate and returns to the lock camera.
   **C** cycles downstream, to the far bridge and back. Fly freely with
   the usual movement keys. The HUD shows the live and parked page counts.
   Flow pauses at an unloaded edge and resumes when both sides return.
3. **P** pauses transport. Edits and streaming still work. Try **F5** at
   the far bridge, **R** to rebuild the lock, then **F9** to recover the
   cut and the water. A reset leaves the file alone. After restarting the
   demo, press **F9** to resume at the current camera.

Set `ROXLAP_ESTUARY_SAVE` to choose a file. The default on Linux is
`$XDG_DATA_HOME/roxlap/estuary.rxf` or `~/.local/share/roxlap/estuary.rxf`.
The demo prints its path on entry. `ROXLAP_ESTUARY=burst` starts with
the gate open. With `ROXLAP_ESTUARY_PROFILE=1`, each `profile` line reports
the completed tick, changed page count, worker slices and microseconds
spent updating the water sprites on the render thread.

### Streaming a grid

Enable the `scene` feature of `roxlap-fluids` for the
[Grid adapter](src/flow/terrain.rs). Use one `FluidWorld::for_grid(id)`
per upright domain and a persistent game ID. Before advancing, call
`follow_grid(&grid, generation, &wanted)` on the owner. The keys are
**page coordinates**. Map each signed voxel coordinate with
`div_euclid(SIDE)`. Missing and unopened archive chunks seal the boundary.
Edits refresh masks by chunk version. Advance the generation when
replacing or remounting terrain whose version counter can restart.

If a different thread owns terrain, send immutable `TerrainPage::capture`
masks instead. Its predicate receives global cell coordinates and returns
true for open space. Use `install` and `retain_pages` at a tick boundary.
A rejected page keeps its old contents. A multi-page update may have
applied earlier pages. Stop transport and reconcile the edit before
retrying. The [example](../roxlap-scene-demo/src/scenes/thermae/estuary/region.rs)
checks the entire brush before writing terrain.

[FlowWorker](src/flow/worker.rs) accepts one command batch at a time through
`submit`. Retain a refused batch. Its callback applies commands and chooses
whether to advance by one tick. Poll once per frame to grant another work
slice or receive a complete ordered delta. Apply every delta in order with
`FlowFrame::apply_to` or process `reset` and the page replacements directly.
Use `spawn_projected` to publish a smaller view per page, as Estuary does
with [wet column runs](../roxlap-scene-demo/src/scenes/thermae/estuary/water.rs).
Use `spawn_projected_with_flow` when the consumer also needs current.
Its meter accumulates local face transfers into the reply for that tick.
As with `tick_with_flow`, this excludes pipes, gas and external edits.
Keep the reply even when no page changed. A steady current can move
water without moving the surface.

The budget counts solver passes, borders, bookkeeping visits, authored
pipes, network scans (128 cells per batch), tap searches, route reservations,
transfers and projections. Each unit can take variable time. `wait` drains the work for tests or shutdown.

`park` and `unpark` take page coordinates. Each cold page occupies a
compressed temporary file and a small in-memory index entry. Choose a
scratch directory with `set_cache_dir`. By default this uses the system
temporary directory, which can be a RAM disk. `inventory` counts resident
pages, `total_inventory` includes the cold set. `evict` and `restore`
remain available for caller-managed storage. The former takes **a cell
in the page**.

[Checkpoints](src/flow/checkpoint.rs) replace the file atomically and
include cold pages, valves, pipes, all three species, sleep state and tick.
The writer selects the oldest format that can represent the world. The
default is v2. Authored pressure networks use v3, free fall uses v4 and
automatically discovered networks require v5. This last format saves
the exact channel footprint, risers and free-fall setting. The reader
rebuilds paths from the loaded cells. Older readers reject newer formats.
`checkpoint(path, checkpoint_id, terrain_bytes)` can attach a small terrain
snapshot or edit log. The header including pipes is limited to 16 MiB
before compression. For larger terrain, pass an empty attachment and use
the ID of a separately committed terrain snapshot. Load with
`FluidWorld::load(path, grid_id, checkpoint_id)`. Validate the returned
attachment and refresh residency before swapping owners. Restoring cold
pages needs scratch space next to the file. The application owns pending
commands, camera state and external heat sources.

## Junction

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Junction cargo run --release -p roxlap-scene-demo
```

![The right branch feeds both side tanks through the open bypass](../../docs/gallery/junction.png)

The three tanks and the channels below them contain 194 cells of water.
The two wheels turn as the pumps return water from the side tanks to the
middle one. The upper readout and surface use the same mean depth.
They count every wet layer in the nine columns above each channel,
including water separated from the bottom by a temporary air gap.

1. Press **1** to close the left branch. The left pump keeps draining its tank.
2. Press **3** to open the bypass. The left tank now receives water through
   the right branch. Watch the bands along the front channel move to the left.
3. Press **2** to close the right branch, then **1** to reopen the left.
   The bypass now carries water to the right.
4. Press **U** to stop both pumps. With all three tanks connected, each
   water level approaches 5⅓ cells above the channel.

**X** isolates the middle tank from both branches while the pumps can
still return water. **C** toggles the overhead view, **P** pauses and **R**
resets. For a repeatable recording, set `ROXLAP_JUNCTION=take` to advance
one tick per frame and operate the valves automatically for a 30 fps capture.

**Flow/s** shows signed pressure flow in cell volumes per second for the
last tick. Positive flow goes out to each tank at I and II, left to right
at III and out of the middle tank at X. The animated bands smooth those
measurements over several ticks. The [circuit](../roxlap-scene-demo/src/scenes/thermae/junction/circuit.rs)
uses the same gates and finite transfers as the solver.

## Kallipolis

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --flood --fresh
cargo run --release -p roxlap-scene-demo --example foundry -- --flood-street --fresh
cargo run --release -p roxlap-scene-demo --example foundry -- --dam-face --fresh
cargo run --release -p roxlap-scene-demo --example foundry -- --flood-lake --fresh
```

![The dam has just broken above the Greek port](../../docs/gallery/kallipolis.png)

**F7** opens the city in Foundry. From the overlook, press **X** and
follow the crates down the avenue. The dam loses a section of masonry.
The actual openings, the lake level and the downstream depth determine
the flow. The readout shows the remaining lake, discharge through the
dam and the number of structures that have received a water load.
Each building can resist, crack or fall under those loads and subsequent
impacts. **B** undermines the structure under the crosshair.

Start with `--flood-street` to visit the market. Twenty residents talk,
walk and patrol. Each looks for rising water nearby. Depth and current
speed determine when they lose their footing. Falling masonry, crates
and a ball fired with **right-click** can also knock them down. Hold the
left mouse button over a fallen person to pull them by a limb.

When the flood approaches, people head for the quay or take the steps
between the temple columns. Shallow water collects at the foot of the
stairs. A higher wave can run through the entrance and across the hall.

Start in the reservoir with `--flood-lake --fresh` to practise swimming.
Steer with **WASD**, hold **Ctrl** to dive or **Space** to rise faster.
Release both keys to float with your eyes above water. Press **X**,
dive below the upper lip of the breach and follow the current into town.
For the view from the other side, start with `--dam-face --fresh` and
press **X**. The player starts swimming in water at least 20 voxels deep
and returns to walking and jumping in the shallows.

![A resident and floating cargo seen below the wave at the fountain](../../docs/gallery/kallipolis-underwater.png)

On a fresh start, **C** and **G** undermine individual water towers.
Try cutting through the bottom of an elevated channel with **V** and
the left mouse button. Once the cut crosses the centre of the trough,
the remaining upstream supply spills into the street. **R** resets the
scene. **F5** and **F9** save and load `kallipolis.rxsave`, including
water, momentum, damage, pending forces and the residents’ poses.

For a smaller jet, start at `--dam-face --fresh`. Press **V**, hold
the left mouse button on the sandstone in front of you and watch the
discharge meter. Scroll the wheel to widen your brush. You need a
straight path through every layer below the lake surface. A blind pocket
or a cut above the waterline stays dry.

### How the flood works

[`Floodplain`](src/surge.rs) tracks depth and two components of horizontal
momentum on a flat or stepped bed. Each internal face has one signed flux. Adaptive
substeps limit the distance a wave can travel in a single update. Solid
walls reflect the flow and the west edge drains to the sea by default. Use consistent
length and time units throughout.

```rust
use roxlap_fluids::surge::Floodplain;

let mut valley = Floodplain::new([64, 48], 0.5, 9.81);
assert!(valley.wall([42, 23], true));
assert!(valley.pour([63, 23], 1.0, [-4.0, 0.0]));
let out = valley.advance(1.0 / 30.0);
let (depth, velocity) = valley.sample([62, 23]);
assert!((valley.volume() + out - 1.0).abs() < 1e-9);
```

For steps, supply one elevation per cell to `advance_over` in row-major
order. Elevation increases upwards, so the floor of a raised hall sits
above the street. `sample` always returns depth relative to the local
floor. At a step, only the water above the sill crosses the face. The
vertical face supports the remaining pressure. A level pool stays at rest
even across changes of depth. The caller supplies the bed after loading.

For tracers, `advance_over_with_flux` visits nonzero face transfers in
Courant substep order. A positive volume flows from the smaller row-major
index to the larger one. A west outfall has no lower index and a negative
volume. Make incoming material available to donors on the next substep.
`West::Closed` reflects the flow at the west edge. `withdraw` removes
a bounded volume with its share of momentum.

The [city survey](../roxlap-scene-demo/examples/foundry/props/city/flood/river.rs)
reads individual holes in the headwall. At street level, one column
covers 8×8 horizontal voxels. The lake, both aqueducts and both tanks
hold separate finite volumes. The water step runs at 30 Hz alongside
60 Hz physics. The strongest wet contact on each half of a structure
loads the ordinary masonry solver. Lost supports open new paths. Floating
cargo and fallen pieces feel local drag and buoyancy. Loose pieces do
not displace this coarse street grid. For submerged passages, bent pipes
and two-way displacement, see [Sun Dam](#sun-dam).

For a live stress test append `--bench --bench-x --bench-size=640x360
--bench-seconds=30` to the first command. Check both FPS and ticks/s.
For an offline flyover append `--tour ./flood-tour`. This writes 420 PNGs
at 30 frames per second and a 48 kHz stereo mix in `city.f32le`.
Use `--flood-street --tour ./street-tour` for the street and underwater shots.

## Sun Dam

```sh
cargo run --release -p roxlap-scene-demo --example foundry -- --breach --fresh
```

![Sun Dam spilling through broken piers into the courtyard](../../docs/gallery/breach.png)

- **U** cuts a well in the courtyard and a buried channel with two
  right-angle turns. Try it before breaking the dam. Look down at the
  centre of the paving. After the channel fills, the water rises from
  the shaft and spills over the rim. **R** restores the original terrain.
- **J** opens both wells, either from the start or after **U**. Water from
  three intakes shares a narrow supply channel. At the fork it can follow
  the original route or a two-cell-wide bend to the second well. Watch
  the two levels rise before the water spills onto the paving.
- **B** undermines the central pier. The notch alone leaves the courtyard
  dry. Water escapes when a through-hole opens in the damaged masonry.
- Watch the crate in the reservoir descend and the three in the courtyard
  lift and drift. Cut a crate in half to compare the draft of solid timber
  with that of an intact crate. Start fresh or reset to see the crates
  when resuming a save made before they were added.
- Hold the left mouse button to drag a crate into a jet. Block a narrow
  passage with a fragment, then lift it out to let water back in.
- **R** resets the scene. To make a smaller breach, walk up to a diamond
  between two piers, press **V**, then hold the left mouse button on it.
  Scroll down three steps from the default 7×7 brush to cut one voxel
  at a time. Four straight passes pierce the panel. Keep your aim steady
  and widen the same hole to see the increase in discharge.
  Try a low hole while the reservoir is full. A deeper outlet produces
  a faster jet, which loses range as the water level falls.
- Once the courtyard fills, use **V** and the left mouse button to dig
  into the paving. For a second pool, hollow out part of a side stair,
  leave the wall intact, then cut a low passage from the flooded court.
  Water rises on the far side even above the top of a submerged passage.
- **F5** saves the structure and the water together in `breach.rxsave`.
  **F9** resumes the flood, including current and water in flight. Omit `--fresh`
  to resume on launch.
  **F6** switches between the dam and the workshop.
- Add `--tour /tmp/sun-dam` with a new directory to capture 360 frames
  at 30 fps. The overhead view shows the finite supply before the cut.

The [basin](../roxlap-scene-demo/examples/foundry/breach.rs) holds
1,248 full cell volumes. The HUD shows the fraction currently downstream
of the piers, including jets that have crossed that line. Each cell
covers 4×4×4 terrain voxels. After excavation the host reads the solid
runs in each terrain column once. It sends changed openings to the water
worker at up to 30 Hz. Unedited decorative seams retain their original seal.
The host polls a single outstanding request. Scripts wait for each result.

`FluidWorld::set_free_fall(true)` lets a supported column spill over an
edge. Water with room to fall below it skips lateral outflow for the
rest of that tick. Smoke, steam and heat still cross open faces. The
extra pass is off by default. Checkpoints preserve the setting.

### Small openings

Use [`CutCells`](src/flow/cuts.rs) alongside a `FluidWorld` for water in
partly excavated stone. Keep each mixed cell closed on the coarse grid.
A set bit represents one empty terrain voxel, with X varying fastest.
The origin of fluid cell `[x,y,z]` in this coordinate system is
`[4*x,4*y,4*z]`. Apply the terrain translation separately.

```rust
use roxlap_fluids::flow::{CutCells, FluidWorld, FULL, Species};

let mut w = FluidWorld::default();
w.set_open([-1, 0, 0], true);
w.set_open([1, 0, 0], true);
w.add([-1, 0, 0], Species::Water, FULL);
let bore = CutCells::mask(|[_, y, z]| y == 1 && z == 2);
let mut cuts = CutCells::new([([0; 3], bore)]);
let mut jets = Vec::new();
for _ in 0..5 {
    cuts.step(&mut w, 39.24, &mut jets, 64);
    for jet in &mut jets {
        jet.advance(&mut w);
    }
    jets.retain(|jet| jet.water() > 0);
    w.tick();
}
assert_eq!(cuts.water(), 4 * u64::from(FULL / 64));
assert_eq!(jets.len(), 1);
```

One fine voxel holds 1/64 of a cell. Water follows shared faces, including
turns and seams between adjacent masks. Each successful path reserves its
voxels for the tick. A dry side outlet launches water from the exposed
face. Submerged outlets exchange water between columns. Pass zero gravity
to keep all transfers on the grid. The search budget scales with the
number of refined voxels. The fine grid handles liquid and sensible heat.
Gas transport and moving-solid displacement use coarse cells.

Save the refined cell addresses, including dry openings, and collect
`cuts.wet()` alongside jets and the world checkpoint. Rebuild the masks
from the saved terrain. For further excavation, first open any completely
cleared cells in the world. Build a fresh `CutCells` and call
`next.restore(&mut w, &wet)?` to move water and heat into their new homes.
Include `cuts.water()` and `cuts.energy()` in conservation checks.

### Full-size jets and galleries

For a pressurised outlet, call [`FluidWorld::launch_jet`](src/flow/jet.rs)
once per fixed tick with a straight horizontal path of adjacent cells,
from the wet inlet through the wall to the first free cell outside it.
Gravity is in cells/s². Sun Dam uses 39.24 for its 25 cm cells. The exit
speed is `sqrt(2gh)`, where `h` is the water height above the centre of
the wet opening. The discharge coefficient is 0.62. Each component of
travel is capped at one cell per tick.

[Sun Dam](../roxlap-scene-demo/examples/foundry/breach/pressure.rs)
owns the inlet gates. It opens each face before checking the path and
closes it for the ordinary grid sweep when a jet takes the flow. A
half-submerged or deeper outlet returns to grid flow. Advance each
`WaterJet` once per tick, keeping it until `water()` reaches zero.
Include its water and `energy()` in the world totals while it is outside
the grid. Save the active list in the checkpoint attachment. Old Sun Dam
saves have an empty attachment and resume without airborne water.

The 32×39×16 domain includes the terrace, the side stairs and 24 terrain
voxels below the paving. One extra layer under the cistern rim gives
displaced water room to rise. The outer faces are sealed. The original water
coordinates are unchanged. Loading a 25×29×10 save picks up cuts outside
the old bounds and preserves the remaining supply.

Sun Dam calls [`FluidWorld::rebuild_passages`](src/flow/passage.rs) on load
and after cuts that can affect the lower galleries. Supply all candidate
cells on each survey, including after residency changes. The survey
replaces two-port pipes and previously discovered networks. It preserves
networks registered with [`add_pressure_network`](#junction).

On each horizontal layer, face-connected covered cells form a gallery.
An adjacent cell with headroom counts as a shaft, even outside the survey.
Arms can share a shaft. The search stops at open water, diagonals and
missing pages. A simple route uses a two-port pipe. For bends with several
lanes, loops and forks, pressure follows the surveyed footprint. Each pair
of shafts uses one shortest flooded route. A second lane can take over
when a gate or moving solid blocks the first. Shared faces divide their
remaining capacity across routes. Gates and transient solids are checked
each tick without a terrain survey.

`PassageStats` reports installed `pipes` and `networks`, plus `skipped`
components that overlap a reserved XY column or exceed the network limits
of 16 shafts and a 1,024-cell bounding rectangle. Ordinary local flow
continues in those cells. For the simpler survey with straight routes
taking priority at intersections, call `rebuild_pipes` instead.

The [current field](../roxlap-scene-demo/examples/foundry/breach/current.rs)
uses local face transfers from the same worker tick as the surface.
[Dynamic voxel solids](../roxlap-physics/README.md#floating-voxel-fragments)
receive lift, drag and torque. A jet applies drag along its flight path.
Stone sinks and can come to rest on the bottom.

Once per water tick, the [worker](../roxlap-scene-demo/examples/foundry/breach/obstacles.rs)
combines the occupied voxels of the rotating hulls and fragments into a
single footprint. It moves the footprint with [`FluidWorld::move_solid`](src/flow/displacement.rs).
A submerged piece displaces water into connected space, blocks flow and
leaves room for the water to return when removed. Lift inside the footprint
uses the waterline around its edges. For these queries, adjacent wet
cells contribute their combined depth even when the lower cell is a
little short of full. A whole dry cell or a floor separates pools.
The visible surface extends across an occupied cell when at least two
sides have water at that height. Exposed parts of a hull remain visible.
This estimate adds no water to the grid.

Use `WaterJet::advance_with_impact` to detect the first strike against a
moving solid. If a body has moved over a parcel since the previous tick,
call `WaterJet::land` **before** occupying its cell. Keep a landing cell open
while the parcel still has water. Both methods return an optional
`JetImpact`. Sun Dam converts its position, velocity and water quanta into
world units, world units per second and kilograms for
[`PhysicsWorld::strike_with_parcel`](../roxlap-physics/README.md#floating-voxel-fragments).
Retrying a partly deposited parcel delivers no further impulse.

The footprint is rounded to fluid cells at 30 Hz. A thin or fast object
can slip through between samples. If a sealed compartment cannot take
the displaced water, the worker releases vacated cells and retries the
new footprint next tick. The player, particles and rubble already merged
into terrain are outside this coupling. See [measurements and reproduction](../../docs/porting/PORTING-FLUIDS.md#sun-dam-measurements).

## Ballast

```sh
ROXLAP_GPU=1 ROXLAP_SCENE=Ballast cargo run --release -p roxlap-scene-demo
```

![The same 26.25 cubic metres of water with the piston raised and lowered](../../docs/gallery/ballast.png)

Press **X** to lower the copper piston. Watch the water climb the middle
scale and lift the crate across the tank. **C** switches to a side view.
Press **X** again to raise the piston, then **B** to lift and drop the
same crate. **P** pauses the experiment and **R** resets it. For a scripted
30 fps capture, set `ROXLAP_BALLAST=take`, `ROXLAP_CAPTURE=frames`,
`ROXLAP_CAPTURE_MS=0` and `ROXLAP_CAPTURE_FRAMES=390`.

The [cutaway tank](../roxlap-scene-demo/src/scenes/thermae/ballast)
contains 26.25 m³ of water. Its front wall is invisible. The red stripe
marks the level before inserting the crate. Each small division on the
middle gauge is 12.5 cm. The two HUD heights are measured above the floor.
The crate follows a vertical guide. Rapier samples water around its rim
twice per fluid tick. Both the crate and the piston exclude fluid from the
cells they occupy. The rest of the water has to fit in the remaining space.

### Moving a solid

Keep one disjoint set of occupied cells per object. Start with an empty
set and pass an empty destination to remove the object.

```rust
use roxlap_fluids::flow::{FluidWorld, Species, FULL};
use std::collections::BTreeSet;

let mut tank = FluidWorld::default();
let bottom = [0, 0, 1];
let top = [0, 0, 0];
tank.set_open(bottom, true);
tank.set_open(top, true);
tank.add(bottom, Species::Water, FULL);

let mut occupied = BTreeSet::new();
let proposed = BTreeSet::from([bottom]);
let moved = tank.move_solid(&occupied, &proposed, 32).unwrap();
occupied = proposed;
assert_eq!(moved.displaced.water, u64::from(FULL));
assert_eq!(tank.sample(top).unwrap().water, FULL);
tank.move_solid(&occupied, &BTreeSet::new(), 0).unwrap();
tank.tick();
assert_eq!(tank.sample(bottom).unwrap().water, FULL);
```

`move_solid` scans both footprints and searches through open faces within
a shared cell visit budget. Water, steam and smoke can enter cells released
by the move. A closed valve, wall or missing page blocks that path. The
operation preserves the underlying terrain and valves. On failure keep
the old pose and footprint. `RejectedMove` reports the reason, total fill
under the proposed new cells and work spent. Only `SearchLimit` calls for
retrying with a larger search budget.

Keep both footprints resident during the move. The page archive and
checkpoint include the occupied bits. Save the mapping from bodies to
footprints with the application state. Older readers reject pages with
the new occupancy flag. The API operates on whole cells. The caller handles
swept collisions, rotation and the conversion from rigid bodies to cells.
The volume transfer does not model a reaction impulse or compress the gas.

## Using the flow kernel

```rust
use roxlap_fluids::flow::{FluidWorld, Species, FULL};

let mut world = FluidWorld::default();
let top = [0, 0, -1];
let bottom = [0, 0, 0];
world.set_open(top, true);
world.set_open(bottom, true);
assert_eq!(world.add(top, Species::Water, FULL), FULL);
world.set_gate(top, bottom, false);
world.tick();
assert_eq!(world.depth(bottom), Some(0.0));
world.set_gate(top, bottom, true);
let mut delivered = 0;
world.tick_with_flow(|from, to, quanta| {
    if from == top && to == bottom {
        delivered += quanta;
    }
});
assert_eq!(delivered, FULL);
assert_eq!(world.depth(bottom), Some(1.0));
```

Run `tick` at 30 Hz. Positive Z points down. Only explicitly open cells
can hold fluid. Check the returned amount on each transfer and keep any
unaccepted supply. `sample` returns `None` at closed or unloaded cells.
`connected` checks a shared face in both directions. `add_pipe` accepts
an ordered horizontal path including both bottom corners of a U. Leave
out both pipes and networks for strictly local flow. See the
[working layout](../roxlap-scene-demo/src/scenes/thermae/bath.rs)
and [regression cases](src/flow/tests.rs).

For a dug channel, open the tunnel and shaft cells, then survey the floor.
This example leaves the shaft bases outside the input. The surrounding
closed cells on the resident page provide the roof.

```rust
use roxlap_fluids::flow::{FluidWorld, FULL, Species};
let mut w = FluidWorld::default();
let shafts = [[0, -2, 8], [-2, 0, 8], [2, 0, 8]];
let floor = [[0, -1, 8], [-1, 0, 8], [0, 0, 8], [1, 0, 8]];
for p in floor.into_iter().chain(shafts) {
    w.set_open(p, true);
    w.add(p, Species::Water, FULL);
}
for [x, y, _] in shafts {
    w.set_open([x, y, 7], true);
}
w.add([0, -2, 7], Species::Water, FULL);
assert_eq!(w.rebuild_passages(floor).networks, 1);
assert_eq!(w.tick().pressure, u64::from(FULL / 2));
assert_eq!(w.depth(shafts[1]), Some(1.25));
assert_eq!(w.depth(shafts[2]), Some(1.25));
```

For a manually marked junction, open the channel and risers as ordinary
fluid cells. Mark the bottom corner of each riser and the inclusive
search rectangle once.
The rectangle only limits pressure searches. Its walls and channels come
from the actual cell and face masks.

```rust
use roxlap_fluids::flow::{FluidWorld, FULL, Species};
let mut w = FluidWorld::default();
let taps = [[0, -2, 0], [-2, 0, 0], [2, 0, 0]];
for p in (-2..=2).map(|x| [x, 0, 0]).chain([[0, -1, 0], taps[0]]) {
    w.set_open(p, true);
    w.add(p, Species::Water, FULL);
}
for [x, y, _] in taps {
    w.set_open([x, y, -1], true);
}
w.add([0, -2, -1], Species::Water, FULL);
assert!(w.add_pressure_network([-2, -2, 0], [2, 0, 0], &taps));
let mut stem = 0;
let stats = w.tick_with_pressure(|a, b, q| {
    if a == taps[0] && b == [0, -1, 0] {
        stem += q;
    }
});
assert_eq!(stem, FULL / 2);
assert_eq!(stats.pressure, u64::from(stem));
```

`add_pressure_network` accepts 2–16 distinct taps on one horizontal layer
of up to 1,024 cells. Survey rectangles must be disjoint in XY and must
exclude existing pipes. Invalid registrations return `false`. A filled
path conducts between risers according to the difference in water height
and the path length. Closing a gate, cutting a new channel or parking a
page changes which routes can conduct on the next active tick. Water can
fill a dry branch from the near end. A trapped gas pocket can block it.

`tick_with_pressure` advances a whole tick. Its callback meters each directed
horizontal face on each network transfer, including priming. Sum the
crossings of a chosen face in each direction and subtract for net flow.
`FlowStats::pressure` counts each parcel once, including legacy pipes.
The callback excludes legacy pipes, pumps and local redistribution.
See the [network tests](src/flow/network_tests.rs) for more examples.

`tick_with_flow` advances the same step as `tick`. Its callback receives
each nonzero water transfer between neighbouring cells in sweep order,
including page boundaries. It excludes gas, pressure pipes and external
edits. Account for pumps and other sources separately when tracking levels.

## Scope

The Stirling machine computes pressure throughout a turn and integrates work over
the cycle analytically. The demo couples the resulting mean torque to a
flywheel, motor, viscous load and finite heat stores at 120 Hz. The
cutaway follows the crank phase. Rods and pistons are kinematic. The
model assumes ideal regeneration and omits in-cycle gas heat storage.

The [thermal machines plan](../../docs/porting/PORTING-THERMAL-MACHINES.md)
describes the pump's finite charges, energy balance and limits. It also
covers future pipe networks, independent moving parts and a compression
refrigerator. The [water study](../../docs/porting/PORTING-FLUIDS.md)
compares the pressure rules and describes the remaining work. The Newcomen
pump still has a prescribed hydraulic load and its own display basin.
The hydraulic bench uses a separate finite inventory. Steam shares cell
capacity with water and smoke at gameplay scale. The grid omits expansion
to real steam density and pressure-dependent boiling. The standard sweep
uses a fixed upward bias for gas. Forge opts into temperature-driven
ventilation. Ambient air is implicit, so a sealed room has no oxygen
budget or compressible air pressure. The sea remains scenery.

```sh
cargo test -p roxlap-fluids --features scene
cargo run --release -p roxlap-fluids --example flow_bench
cargo test -p roxlap-scene-demo --bin roxlap-scene-demo thermae
```
