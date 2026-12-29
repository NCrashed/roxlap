# roxlap-fluids

Experimental workspace crate for thermal and fluid models. The first
component is an ideal, sealed [Stirling machine](src/lib.rs) with two
pistons. It has no graphics, physics or platform dependencies.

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
| B | Toggle the shaft load |
| P | Pause or resume the machine while keeping the camera free |
| R | Restore the starting temperatures, motion, controls and camera |
| Click, mouse, WASD, Space, Shift | Look around and fly, ascend or descend |
| F1, Tab, Esc | Toggle instruments, choose a scene, release the pointer or exit |

The dial shows instantaneous absolute pressure. **Gas power** is the
signed cycle-averaged work rate from the gas to the shaft. Negative means
the shaft is doing work on the gas. It excludes motor and brake losses.
The sample is one gram of water. Its temperature stays at the melting
point while the latent energy changes by 334 J for a full phase transition.

## Scope

The machine computes pressure throughout a turn and integrates work over
the cycle analytically. The demo couples the resulting mean torque to a
flywheel, motor, viscous load and finite heat stores at 120 Hz. The
cutaway follows the crank phase. Rods and pistons are kinematic. The
model assumes ideal regeneration and omits in-cycle gas heat storage.

The [thermal machines plan](../../docs/porting/PORTING-THERMAL-MACHINES.md)
covers the later boiler, valves, independent moving parts and compression
refrigerator. The [water study](../../docs/porting/PORTING-FLUIDS.md)
contains a separate pressure and transport experiment. The sea in Thermae
is scenery. The scene has no free-flowing liquid or steam network yet.

```sh
cargo test -p roxlap-fluids
cargo test -p roxlap-scene-demo --bin roxlap-scene-demo thermae
```
