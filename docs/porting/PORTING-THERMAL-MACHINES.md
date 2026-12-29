# Thermal machines in Roxlap

Design and delivery plan, 2026-12-30. Companion to the
[streamed fluids study](PORTING-FLUIDS.md). The first playable experiment
is [Thermae](../../crates/roxlap-fluids/README.md). Only the sealed Stirling
model and its test bench are implemented in this stage.

## What players should be able to build

Connect a firebox to a boiler, pipe steam to a valve chest, run a piston
and drive a pump or a refrigerator. A blocked condenser should reduce
output. A broken pipe should vent into the scene, deplete the circuit and
stop the engine. A refrigerator with its door open should heat the room
by the net work spent on it. Let component connections, temperatures,
loads and leaks determine these outcomes.

## Boundaries and units

- **Open world.** Use sparse pages and local rules for spills, flowing water,
  wet surfaces, steam plumes, smoke and deposits. Treat the sea as a
  reservoir. Keep ambient air implicit outside sealed domains.
- **Closed equipment.** Use one state per well-mixed chamber, pipe segment
  or heat store. Integrate species masses, internal energy and free volume.
  Derive temperature, pressure and phase fractions from material properties.
  Scale lengths to metres once at the adapter. Use seconds, kg, J, Pa
  absolute and K. Convert to Celsius only for presentation.
- **Interfaces.** A heat contact has conductance in W/K. A fluid port
  carries mass and enthalpy in the same transaction. A moving boundary
  exchanges shaft work. Assign each parcel to one owner. Cutting a voxel
  wall invalidates its seal before the next flow step. Reserve receiving
  space and debit mass and energy before emitting into a page. An unloaded
  neighbour defers the exchange. A visual plume is never an extra mass source.
- **Mechanics.** For piston area A, the net axial force is
  `(p_inside - p_outside) A`. Debit `∫p dV` at each moving gas boundary,
  using the actual displacement including stalls. Account for the opposite
  side too. Never pay out both piston work and abstract shaft work for the
  same stroke. Return friction as heat to a named sink. A future Rapier
  adapter needs a prismatic constraint and consistent units for the crank,
  end stops, rods and flywheel.
- **Conservation.** Count sensible and latent energy once, plus kinetic and
  potential energy. Log heat, shaft work and transported enthalpy crossing
  the domain. Test forward and reverse transfers, an insulated loop,
  a blocked piston, zero temperature difference and checkpoint replay.
  Keep passive heat flowing down the temperature gradient. Validate cycle
  efficiency and cooling COP against reversible limits.

## First vertical slice

Use a sealed alpha Stirling machine because the same two cylinders can
drive the shaft or pump heat back across the temperature gradient.
The [isothermal Schmidt model](https://people.ohio.edu/urieli/stirling/isothermal/isothermal.html)
assumes uniform instantaneous pressure and perfect regeneration. The hot
and cold volumes are `M + A cos θ` and `M + A sin θ`. Both range from
0.1 to 0.5 litres. The regenerator holds 0.1 litres. Set the charge nR to
70/300 J/K, equivalent to 0.7 litres at 100 kPa and 300 K.

Write `1/p = d + a cos θ + b sin θ` using the sum of each volume divided
by its temperature and nR. Use the logarithmic mean temperature for the
regenerator. Integrating `p dV` gives the entropy transferred per turn
`2π nR a b / (s (d + s))`, with `s = sqrt(d² - a² - b²)`.
Multiplying by the two temperatures gives the heat drawn and rejected.
The shaft receives the difference. Reverse the signed turns to run the
[refrigeration cycle](https://sites.ohio.edu/urieli/thermo/Intro/Chapt.1_6/Chapter3b.html).

| Reference condition | Ideal prediction per turn |
| --- | --- |
| 450 K and 300 K | 9.985 J shaft output |
| Equal temperatures | Zero net shaft work |
| Reverse at 300 K and 270 K | 2.046 J input, 18.417 J lifted, 20.463 J rejected |

The demo uses averaged torque, a finite flywheel and two external heat stores.
It can start from rest at any crank angle. It does not resolve torque ripple,
dead centres, gas inertia or regenerator losses. The wheel phase drives the
cutaway and the pressure dial. Plate heat flow is integrated from signed
motion. Ice fraction comes from the sample's energy, including its latent
heat plateau. This is the reference for later comparisons with the coupled
piston model.

## Next experiments

1. **Water and pressure.** Resume the [fluid roadmap](PORTING-FLUIDS.md#api-sketch-and-delivery-order).
   Build the cistern, sluice, U gauge, wheel and pump in the bathhouse.
   Test pouring, wall breaches, sleep, streaming and conservation first.
2. **Boiler and condensing engine.** Add conductivity, heat capacity, latent
   heat and a saturation curve. Use a bounded table from
   [IAPWS](https://iapws.org/technical-guidance/release/IF97-Rev) with
   explicit range checks. At 100 °C liquid water is about 1,600 times
   denser than saturated steam, so use enough precision in the gas ledger
   ([NIST saturation table](https://www.nist.gov/system/files/documents/srd/NISTIR5078-Tab1.pdf)).
   Start with the [Newcomen beam pump](https://physics.weber.edu/carroll/honors/newcomen.htm).
   Condensation lowers cylinder pressure and ambient air pushes the piston.
   Account for trapped air, injected cooling water and the return stroke.
3. **Modular power.** Add a separate condenser and feed pump, timed inlet
   and exhaust valves, a double-acting cylinder, a flywheel and a brake.
   Compare a reaction rotor and a turbine under load. Validate overpressure,
   steam leaks and the effect of interrupting cooling or feedwater.
4. **Vapour-compression refrigerator.** Couple the shaft to a compressor,
   condenser, isenthalpic throttle and evaporator. Choose a refrigerant with
   its own property table. Test a stalled compressor, restricted airflow,
   leaks, door opening and icing. Check the [four-component heat balance](https://sites.ohio.edu/urieli/thermo/Intro/Chapt.1_6/Chapter4c.html).
5. **Sealed rooms.** Extend the same ports to room mixtures, ventilation and
   decompression. Split and merge inventories on topology changes. Profile
   a vent into a cold streamed page and a breach during mass destruction.
