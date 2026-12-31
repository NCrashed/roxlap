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
of soil below the valley bed and a population simulation are out of scope.
