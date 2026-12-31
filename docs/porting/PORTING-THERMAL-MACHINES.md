# Thermal machines in Roxlap

Design and delivery plan, 2026-12-30. Companion to the
[streamed fluids study](PORTING-FLUIDS.md). The first playable experiment
is [Thermae](../../crates/roxlap-fluids/README.md). The playable benches cover a sealed
Stirling machine, a beam pump with batch or continuous steam and a separate
[hydraulic bench](../../crates/roxlap-fluids/README.md#water-and-steam).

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

## Atmospheric beam pump

[Newcomen](../../crates/roxlap-fluids/src/newcomen.rs) is a second, independent
experiment. It uses the [atmospheric engine principle](https://physics.weber.edu/carroll/honors/newcomen.htm).
All dimensions, loads and conductances are game parameters. Results describe
the simulated rig. No historical efficiency was fitted.

The [water table](../../crates/roxlap-fluids/src/water.rs) samples
[NISTIR 5078, table 1](https://www.nist.gov/system/files/documents/srd/NISTIR5078-Tab1.pdf)
at 5 K intervals from 20 to 110 °C. Interpolate vapour density, pressure
and both specific enthalpies linearly. Reject temperatures outside this
range. The table covers saturation only.

1. **Boiler.** Start with 20 °C feed. A 700 K firebox transfers heat through
   a 7.5 W/K contact until the finite charge has boiled at 105 °C. Use
   mean liquid heat capacity during preheat. The required heat is the feed
   mass times the difference between outgoing steam and feed enthalpies.
2. **Return.** Steam reheats the cylinder to 100 °C. A counterweight
   equivalent to 7.5 kPa helps lift the piston. Gas volume rises from 0.2
   to 1.2 litres. Integrate steam and trapped-air work over that change.
   Determine the charge before firing from
   `m_in h_boiler = ΔU + W_return + (m_in − Δm) h_liquid,hot`.
   The last term is hot condensate drained during admission. This assumes
   rapid wall heating and a metered batch with no line losses.
3. **Injection.** Close the inlet, inject 15 g of water at 20 °C over
   half a second and add its enthalpy. Solve for thermal equilibrium at
   fixed gas volume. Use `U = C T + m h_liquid + ρ_v V (h_v − h_liquid) − p_sat V`.
   Here C includes a 22 J/K wall and the heat capacity of trapped air.
   Liquid volume and liquid flow work are neglected. The total pressure
   is `p_sat + nR_air T / V` with `nR_air = 0.004 J/K`.
4. **Power.** Atmospheric pressure must overcome cylinder pressure,
   counterweight and pump head. The overdamped beam moves in proportion
   to the available pressure difference. At 120 Hz, integrate work over
   the actual displacement at the current temperature, then solve for the
   new equilibrium including compression heat. The pump receives
   `p_load × swept volume`. Excess work goes to the damper. At the bottom,
   discharge liquid and retain the wall heat, air and residual vapour.

The [tests](../../crates/roxlap-fluids/src/newcomen/tests.rs) compare feed
and spray against drain and retained mass. Boiler heat plus incoming
enthalpy must equal drain enthalpy, pump work, dissipation and the change
in stored energy. At the default 45 kPa load the first stroke takes 411
ticks. Each subsequent 360-tick cycle uses 1.0785 g of feed, 2,803.54 J
of heat and delivers 45 J of useful work. This gives 1.605% and 15 W.
The warm cycle rejects 38.54 J to the damper. The rest leaves with the
water. The model omits fuel losses, hydraulic transients, leakage, boiler
shell storage and beam inertia. A closed valve can hold a state indefinitely.

## Continuous boiler

[Thermae 6](../../crates/roxlap-fluids/README.md#continuous-boiler)
connects a [steam drum](../../crates/roxlap-fluids/src/supply.rs) to the
same beam and load as Thermae 4. The drum runs at 120 Hz throughout all
four phases. The inlet chest accumulates the original metered charge over
multiple ticks. The cylinder can finish an admitted stroke after isolation.

The initial charge is 18 g of water at 20 °C. With no trapped air the
initial absolute pressure is just 2.339 kPa. The model assumes wet steam
in a fixed 0.4 L headspace and neglects liquid displacement. Given total
water mass `m` and internal energy `U`, solve for temperature by bisection
on the same saturation table as the cylinder, including a 12 J/K shell.

```text
m_v = V × rho_v(T)
U   = C × (T − 293.15 K) + m × h_l(T) + m_v × (h_v(T) − h_l(T)) − p_sat(T) × V
```

- A 20 °C external header replaces at most 0.8 g/s up to 18 g. The
  1,650 W burner accepts heat up to the table limit of 110 °C. At 2 g
  total inventory the low-water trip closes the main and cuts heat.
  Both can operate again at 5 g. Feed pressure and pump work are external.
- Upstream of the main valve the relief lifts at 108 °C (134.4 kPa)
  and reseats at 105 °C (120.9 kPa). It can release 1.5 g/s. A break
  downstream diverts flow to atmosphere at up to 2 g/s down to 100 °C.
  Either outlet makes a visible plume. The discharged mass leaves this
  model and does not enter the room grid.
- The intact main takes up to 1.6 g/s above 105 °C. The line trap drains
  6% as hot water. The consumer receives the remaining mass as saturated
  vapour at 105 °C. The regulator and pipe reject the enthalpy difference.
  For each withdrawal limit the outgoing mass so the remaining energy
  stays above the saturation energy at the port's pressure floor.

The [balance test](../../crates/roxlap-fluids/src/newcomen/tests.rs)
checks the following identities every tick through a break, isolation
and recovery. All transfers in `SteamFlow` are per tick in kg or J.

```text
Δm = feed − delivered − drain − leak − relief
ΔU = heat + feed × h_l(20 °C) − delivered × h_v(105 °C)
     − drain × h_l(105 °C) − line_loss − vent
```

Start `Newcomen::continuous()` at 45 kPa with all controls at their
defaults. Sum `SteamFlow::heat_j` over 14,400 ticks and `Stroke::useful_j`
over completed strokes. The first finishes at 9.18 s. In 120 s the pump
delivers 31 strokes, 1,395 J of work and 11.63 W on average. The burner
supplies 198,000 J, giving 0.70% including warm-up and the unfinished
cycle. Of 73.00 g added by the header, 36.87 g escapes through the relief.
The trap drains 2.17 g and the line rejects 4.88 kJ. The per-charge
`Stroke::efficiency()` excludes these supply losses. Neither measurement
includes combustion losses.

## Next experiments

1. **Water and pressure.** [Sun Dam and Estuary](PORTING-FLUIDS.md#api-sketch-and-delivery-order)
   cover breaches and streaming during flow. Couple the pump or a wheel
   to measured head and shaft work.
2. **Steam economy.** Compare full firing on the continuous bench with a
   pressure-controlled burner. Measure heat, vented mass and completed
   strokes under the same load, including shutdown and restart.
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
