# roxlap-fluids

Experimental workspace crate for thermal and fluid models. It includes a
sealed [Stirling machine](src/lib.rs), a [Newcomen beam pump](src/newcomen.rs)
and [saturation properties of water](src/water.rs). It has no graphics,
physics or platform dependencies.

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
contains a separate pressure and transport experiment. The pump uses
a prescribed hydraulic load. The spout
visualizes delivery. The sea and basin are scenery. The scene has no
free-flowing liquid or steam network yet.

```sh
cargo test -p roxlap-fluids
cargo test -p roxlap-scene-demo --bin roxlap-scene-demo thermae
```
