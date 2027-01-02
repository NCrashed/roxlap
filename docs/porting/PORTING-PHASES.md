# From a flowing material to a solid and back

Proposed stage, 2027-01-02. Keep the moving dune and oasis town first,
then the [two-liquid milestone](PORTING-GRANULAR.md#after-sand--mixtures-of-two-liquids).
Reuse that milestone's component inventory and shared capacity. This is
a design for a future implementation. The [Oobleck drop](PORTING-GRANULAR.md#from-a-packed-ball-back-to-a-puddle)
is the current reference experiment.

## Player experiments

| Experiment | Cause and effect | What would fail the experiment |
| --- | --- | --- |
| Starch | Squeeze a dose, throw it at an inclined wall and watch it rebound, split and drain through a grate. | A pause at the apex releases liquid. A jammed surface always spawns a body. |
| Ice | Freeze a bridge from both banks, cross it, break the middle and watch a floating piece melt from its wetted faces. | A thin film holds a cart. A blocked freezing front destroys water. Reloading duplicates a floe. |
| Lava | Cool a stream from its banks and exposed surface. Break the crust to release the hot channel underneath. | A cold skin solidifies the entire column or a decorative glow continues to heat the room. |
| Metal | Pour from a crucible into a cold mould, lift the casting, heat one end and recover the melt. | A core appears before the mould fills, an ingot sticks to every wall or the furnace gives free heat. |

## Keep three decisions independent

1. **Thermal state.** A material definition gives a stable ID and version,
   phase densities, heat capacities, conductivity, latent energy and a
   melting interval. Invert specific enthalpy to get temperature and
   solid fraction. For a sharp transition keep temperature at the melting
   point until the latent interval is traversed. For lava use a configurable
   solidus and liquidus with a monotone curve. Use the same curve in both
   directions. A prescribed heater or cooler is a metered external flux.
2. **Mechanical state.** Contact speed, shear, confinement and relaxation
   can change temporary strength independently of the thermal fraction.
   Start with [Dilatant](../../crates/roxlap-fluids/src/granular/suspension.rs)
   and the measured drop. Renew lock on actual contacts. Use local mobility,
   support and bond strength for both stationary and moving material.
   Mechanical locking alone neither spends latent heat nor freezes the fluid.
   Allow a material to opt into either law or both.
3. **Representation.** A supported patch can stay in a cell with a
   load-bearing fraction. Promote connected, cohesive, detached regions
   to voxel bodies only when they need independent motion. An anchored
   crust becomes editable static occupancy. A sleeping body may stay
   a body. Separate entry and exit thresholds, a minimum dwell time
   and a minimum island size suppress flicker. Sub-threshold remnants
   retain their mass, heat and capacity in the grid.

## Contracts and ownership

- The material table and cell ledgers belong to `roxlap-fluids`. Keep the
  thermal and mechanical laws pure. Proposed operations are `state` for
  thermodynamic inversion, `response` for mobility and support, and
  `reserve` / `commit` for transfers. The game specifies boundaries,
  material pairs, external work and heat. A coupling layer consumes
  contact patches and publishes changes to `roxlap-physics` and the
  scene. Keep Rapier and visual assets out of the fluid solver.
- [Current heat storage](../../crates/roxlap-fluids/src/flow/thermal.rs)
  uses unsigned sensible energy above 20 °C, a 512 degree rise limit,
  and implicit energy for steam. It cannot represent ice or a hot pour.
  Add an opt-in signed fixed-point enthalpy ledger with checked wide
  intermediates and explicit reference states. Define units per material
  and test conversion at the cold and hot extremes. Convert old water
  and steam once, including implicit latent energy exactly once. Keep
  unmodified worlds on the existing path. Reject unsupported conversions.
- Store integer mass by component and extensive enthalpy with each
  portion. Derive volume from mass, phase fraction and density. Retain
  integer residuals. Transport the accepted portion's heat with its
  mass. Use equal and opposite heat flux on each conducting face. Sum
  all cells, moving bodies, anchored material, pending transfers and
  sleeping pages once. Render meshes and colliders own no mass.
- First use equal phase densities. Then reserve expansion volume and
  displaced liquid through connected open faces before freezing. In a
  full sealed vessel retain the material and unresolved phase change
  in place. Do not lose cooling energy or force a collider into a body.
  Pressure damage is a later explicit rule. On contraction free capacity.
  The same admission check covers melt in a full column, partial cells,
  trapped gas, door motion and chunk boundaries.
- Preserve linear and angular momentum when detaching, splitting or
  merging bodies. Removing liquid removes its local rigid velocity,
  including rotation. Account for reaction against anchors, restitution,
  drag and dissipation separately. The first mechanical prototype may
  meter losses without converting them to heat. Do not claim a closed
  total-energy balance until that conversion exists.

## One committed tick

1. Read the last published masks, body transforms, contacts and fluxes.
   Apply metered sources and exchange heat. Advect mass and enthalpy
   together. Respect [the existing displacement contract](../../crates/roxlap-fluids/src/flow/displacement.rs).
2. Update the two laws on active cells and body surface patches. Mark
   dirty faces plus a halo. Recompute connectivity across actual bonded
   faces with stable tie-breaking. Use explicit adhesion rules for a cold
   mould, an anchor and a merely touching body. Promote stacked layers
   to local 3D storage before a crust traps a flowing interior.
3. Prepare one transfer per changed island. Reserve destination cells,
   body IDs, local material, heat, momentum, attachment changes and
   collider work. Keep the old owner live while jobs run. Validate page
   and body revisions before publishing. A stale or blocked proposal
   leaves the old state authoritative and wakes a bounded retry.
4. Commit new ownership, masks, body mass and inertia, colliders and
   support graph together at a physics boundary. Reuse voxel splitting,
   incremental collider rebuilding, [structural loads](PORTING-DESTRUCTION.md)
   and the existing sleeping debris policy. Emit one event for visual
   and sound effects. Neither effect feeds the physical inventory.
5. Persist only committed revisions, material versions, thermal and lock
   state, per-body local cells, residuals, IDs, solver clocks and deferred
   work. Rebuild disposable caches on load. Pin both sides of a transfer
   or postpone it. Resume with no replay of a committed withdrawal.

## Delivery gates

| Order | Playable result | Required evidence |
| --- | --- | --- |
| P0 | A closed test vessel and a ledger inspector | Exact component balances, signed enthalpy round trips, old checkpoint conversion, rejection of unknown versions and unchanged cost for an ordinary world. |
| P1 | Starch on a ramp with a grate | First migrate the vertical drop and match its peaks and drain times within one fixed tick. Then test oblique contact, rolling, split, reassembly and a blocked receiver. No spontaneous energy gain. |
| P2 | A freezing basin and a detachable ice bridge | Test partial freeze, thaw and refreeze with finite heat stores. Double the mass and check the latent budget. Compare free and sealed expansion, buoyancy, loss of support, a cut at a page seam and a melting moving body. |
| P3 | Lava channel with a breakable crust | Measure surface cooling, hot core flow under a roof, breach discharge, two-sided heat transfer and reheating. Add water contact only after accounting for steam capacity and energy. |
| P4 | Reusable crucible and casting mould | Track ore-free metal mass and heat through repeated casts, partial melting, a broken mould and recovery. No implicit alloy mixing. |
| P5 | Streamed mixed district | Save during a split, a blocked melt and a moving front. Evict, return, replay with different worker counts and compare ledgers and topology. Report active cells, allocations, retries, geometry uploads, worst tick and p95/p99 frame times. |

Start with one CPU reference domain and deterministic ordered commits.
Test 60 Hz body steps and budget thermal sweeps separately. Bound the
number of new colliders, connectivity work and queued transfers per
tick. A delayed transition remains visible in diagnostics. Compare with
the same scene with all phase laws disabled. Benchmark the complete
freeze and thaw cycle, including the quiet tail and a reload. Defer
fracture from thermal stress, reactive chemistry, alloys, phase diagrams
under pressure and unrestricted elastic deformation until these gates pass.
