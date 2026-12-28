//! Line of sight, the light gate and their caches.

use super::*;
use crate::fow::sight::{SightBand, normalize_facing, tile_key};

#[test]
fn cone_and_peripheral_classification() {
    let g = open_room();
    let mut fow = FogOfWar::new(cfg());
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);

    // Ahead, inside the cone.
    assert_eq!(fow.state(0, IVec2::new(20, 0)).0, CellState::Visible);
    // Behind, inside the peripheral radius.
    assert_eq!(fow.state(0, IVec2::new(-6, 0)).0, CellState::Visible);
    // Behind, beyond the peripheral radius.
    assert_eq!(fow.state(0, IVec2::new(-25, 0)).0, CellState::Unseen);
    // Ahead but beyond range.
    assert_eq!(fow.state(0, IVec2::new(60, 0)).0, CellState::Unseen);
    // Full intensity well inside the cone.
    assert_eq!(fow.state(0, IVec2::new(20, 0)).1, INTENSITY_MAX);
}

/// A 360° observer is one with no facing — the cone already reads a
/// zero-length vector as "peripheral only". That is what a strategy
/// unit is, so it wants no new config.
#[test]
fn a_facingless_observer_sees_all_round() {
    let g = open_room();
    let mut c = cfg();
    c.peripheral_range = 20.0;
    let mut fow = FogOfWar::new(c);
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::ZERO), SETTLE);

    for at in [
        IVec2::new(15, 0),
        IVec2::new(-15, 0),
        IVec2::new(0, 15),
        IVec2::new(0, -15),
    ] {
        assert_eq!(fow.state(0, at).0, CellState::Visible, "{at:?}");
    }
    assert_eq!(fow.state(0, IVec2::new(30, 0)).0, CellState::Unseen);
}

/// The point of `update_many`: what a party sees is the union of what
/// each of them sees, and neither of them takes the other's sight
/// away.
#[test]
fn several_observers_see_the_union() {
    let g = open_room();
    let mut c = cfg();
    c.peripheral_range = 15.0;
    let (near_a, near_b) = (IVec2::new(-30, 0), IVec2::new(30, 0));

    // Apart, neither can see the other's ground.
    let mut solo = FogOfWar::new(c.clone());
    solo.update(&g, &observer(near_a, Vec2::ZERO), SETTLE);
    assert_eq!(solo.state(0, near_b).0, CellState::Unseen);

    let mut party = FogOfWar::new(c);
    party.update_many(
        &g,
        &[observer(near_a, Vec2::ZERO), observer(near_b, Vec2::ZERO)],
        SETTLE,
    );
    assert_eq!(party.state(0, near_a).0, CellState::Visible);
    assert_eq!(party.state(0, near_b).0, CellState::Visible);
    // And the gap between them is still nobody's.
    assert_eq!(party.state(0, IVec2::new(0, 0)).0, CellState::Unseen);
}

/// The skip-the-shadowcast cache has to notice one observer of many
/// moving. Keyed per observer for exactly this reason.
#[test]
fn moving_one_of_several_observers_refreshes_the_fog() {
    let g = open_room();
    let mut c = cfg();
    c.peripheral_range = 15.0;
    let mut fow = FogOfWar::new(c);
    let anchor = observer(IVec2::new(-30, 0), Vec2::ZERO);

    fow.update_many(
        &g,
        &[anchor, observer(IVec2::new(0, 0), Vec2::ZERO)],
        SETTLE,
    );
    assert_eq!(fow.state(0, IVec2::new(30, 0)).0, CellState::Unseen);

    // The anchor is unchanged; only the second one walked.
    fow.update_many(
        &g,
        &[anchor, observer(IVec2::new(30, 0), Vec2::ZERO)],
        SETTLE,
    );
    assert_eq!(fow.state(0, IVec2::new(30, 0)).0, CellState::Visible);
    assert_eq!(fow.state(0, IVec2::new(-30, 0)).0, CellState::Visible);
}

#[test]
fn wall_blocks_line_of_sight() {
    let mut g = open_room();
    for y in -12..=12 {
        wall(&mut g, 15, y);
    }
    let mut fow = FogOfWar::new(cfg());
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);

    // The wall face itself is visible…
    assert_eq!(fow.state(0, IVec2::new(15, 0)).0, CellState::Visible);
    // …the room behind it is not.
    assert_eq!(fow.state(0, IVec2::new(25, 0)).0, CellState::Unseen);
    // Open cells before the wall are visible.
    assert_eq!(fow.state(0, IVec2::new(10, 0)).0, CellState::Visible);
}

#[test]
fn edit_invalidates_opacity_cache() {
    let mut g = open_room();
    let mut fow = FogOfWar::new(cfg());
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    assert_eq!(fow.state(0, IVec2::new(25, 0)).0, CellState::Visible);

    // Build the wall AFTER first sight; the edit bumps chunk
    // versions + the mutation counter, so the same observer pose
    // recomputes against fresh opacity.
    for y in -12..=12 {
        wall(&mut g, 15, y);
    }
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    assert_eq!(fow.state(0, IVec2::new(25, 0)).0, CellState::Memory);
    assert_eq!(fow.state(0, IVec2::new(15, 0)).0, CellState::Visible);
}

#[test]
fn light_gate_caps_dark_cells() {
    // Lit floor up to x = 9, dark floor beyond (built disjoint —
    // inserting over an existing solid voxel keeps its colour, so
    // an overwrite would silently stay lit).
    let mut g = Grid::new(GridTransform::identity());
    g.set_rect(
        IVec3::new(-64, -64, FLOOR_Z),
        IVec3::new(9, 63, FLOOR_Z),
        Some(VoxColor::rgb(120, 120, 120)),
    );
    g.set_rect(
        IVec3::new(10, -64, FLOOR_Z),
        IVec3::new(63, 63, FLOOR_Z),
        Some(VoxColor::rgb(120, 120, 120).with_brightness(20)),
    );
    // An emissive strip voxel on the dark side.
    let emissive = VoxColor::rgb(80, 255, 160);
    g.set_voxel(
        IVec3::new(30, 5, FLOOR_Z - 1),
        Some(emissive.with_brightness(20)),
    );

    let mut c = cfg();
    c.light_gate = Some(LightGate {
        lit_brightness: 100,
        softness: 0,
        emissive_colors: vec![emissive.rgb_part()],
    });
    let mut fow = FogOfWar::new(c);
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);

    // Lit floor (VoxColor::rgb default brightness 0x80 = 128).
    assert_eq!(fow.state(0, IVec2::new(5, 0)).0, CellState::Visible);
    // Dark floor in the cone stays unknown.
    assert_eq!(fow.state(0, IVec2::new(20, 0)).0, CellState::Unseen);
    // The emissive cell is visible in the dark.
    assert_eq!(fow.state(0, IVec2::new(30, 5)).0, CellState::Visible);
}

/// Bug 1 — the light gate must sample the FLOOR under the eye, not
/// a ceiling plate above it. A fully-lit floor room with a dark
/// ceiling stayed permanently Unseen.
#[test]
fn light_gate_reads_floor_not_ceiling() {
    let mut g = open_room(); // lit floor at z=100 (brightness 0x80)
    // Dark ceiling plate above the eye band (z=85 < eye_top=92)
    // over the far half of the room.
    g.set_rect(
        IVec3::new(10, -32, 85),
        IVec3::new(40, 32, 85),
        Some(VoxColor::rgb(120, 120, 120).with_brightness(15)),
    );
    // There, a lit platform stands on a dark floor: only its top counts.
    let (lo, hi) = (IVec3::new(10, -32, FLOOR_Z), IVec3::new(40, 32, FLOOR_Z));
    let color = VoxColor::rgb(120, 120, 120);
    g.set_rect(lo, hi, None);
    g.set_rect(lo, hi, Some(color.with_brightness(15)));
    g.set_rect(lo - IVec3::Z, hi - IVec3::Z, Some(color));
    let mut c = cfg();
    c.light_gate = Some(LightGate {
        lit_brightness: 100,
        softness: 0,
        emissive_colors: Vec::new(),
    });
    let mut fow = FogOfWar::new(c);
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    // Floor under the dark ceiling is lit → Visible (the ceiling is
    // not the surface the gate reads).
    assert_eq!(fow.state(0, IVec2::new(20, 0)).0, CellState::Visible);
}

/// Bug 2 — a full `Grid::bake` rewrites brightness bytes; it must
/// bump chunk versions so the FW opacity/light cache re-reads.
#[test]
fn full_bake_bumps_chunk_version() {
    let g = open_room();
    let (chunk_idx, _) = crate::voxel_split(IVec3::new(0, 0, FLOOR_Z));
    let v0 = g.chunk_version(chunk_idx);
    let mut g = g;
    g.bake(crate::BakeMode::Directional);
    assert!(
        g.chunk_version(chunk_idx) > v0,
        "full bake must bump the version (was {v0})"
    );
}

/// Bug 3 — a chunk materialised at version 0 (generation / stream-in
/// keeps `chunk_version == 0`) must still invalidate the opacity
/// tile: the key folds in chunk presence, so absent→present flips it
/// even with no version change.
#[test]
fn tile_key_changes_on_materialisation_at_version_zero() {
    let mut g = Grid::new(GridTransform::identity());
    let b = SightBand::new(band(), EYE_Z);
    let k_absent = tile_key(&g, b, 0, 0, IVec2::ZERO);
    // Materialise chunk (0,0,0) as empty air — mirrors a stream-in:
    // version stays 0, only presence changes.
    let _ = g.ensure_chunk(IVec3::new(0, 0, 0));
    assert_eq!(g.chunk_version(IVec3::new(0, 0, 0)), 0);
    let k_present = tile_key(&g, b, 0, 0, IVec2::ZERO);
    assert_ne!(
        k_absent, k_present,
        "presence must change the tile key at version 0"
    );
}

/// Bug 4 — an emissive voxel on the CEILING (above the eye band)
/// lights its cell without blocking LOS. It used to be treated as a
/// wall, carving an Unseen wedge behind each ceiling lamp.
#[test]
fn ceiling_emissive_lights_without_blocking() {
    let mut g = open_room();
    let emissive = VoxColor::rgb(80, 255, 160);
    // Lamp on the ceiling (z=85, above eye_top=92).
    g.set_voxel(IVec3::new(20, 0, 85), Some(emissive.with_brightness(30)));
    let mut c = cfg();
    c.light_gate = Some(LightGate {
        lit_brightness: 100,
        softness: 0,
        emissive_colors: vec![emissive.rgb_part()],
    });
    let mut fow = FogOfWar::new(c);
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    // The lamp cell is lit and does NOT block: a cell behind it
    // stays visible.
    assert_eq!(fow.state(0, IVec2::new(20, 0)).0, CellState::Visible);
    assert_eq!(fow.state(0, IVec2::new(25, 0)).0, CellState::Visible);
}

/// Bug 6 — a near-zero-angle facing must not alias the "no facing"
/// sentinel: switching from it to zero facing has to recompute LOS.
#[test]
fn near_zero_facing_distinct_from_none() {
    let g = open_room();
    let mut fow = FogOfWar::new(cfg());
    let cell = IVec2::new(30, 0); // in cone (range 40), past peripheral (12)
    // Facing ≈ -0.003 rad: its old bucket was -1, colliding with the
    // sentinel.
    fow.update(
        &g,
        &observer(IVec2::new(0, 0), Vec2::new(1.0, -0.003)),
        SETTLE,
    );
    assert_eq!(fow.state(0, cell).0, CellState::Visible);
    // Drop to no facing: must recompute (key differs) and the cone
    // cell falls out of sight.
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::ZERO), SETTLE);
    assert_eq!(fow.state(0, cell).0, CellState::Memory);
}

/// Perf 1 — a far-side edit outside the view radius must NOT force a
/// LOS recompute (the key is local now, not the grid-wide mutation
/// counter).
#[test]
fn far_edit_does_not_bump_mask_version() {
    let mut g = open_room();
    let mut fow = FogOfWar::new(cfg());
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    let v = fow.mask_version();
    // Edit far outside the radius-40 view (a whole chunk away).
    g.set_voxel(IVec3::new(600, 600, FLOOR_Z), Some(VoxColor::rgb(1, 2, 3)));
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), 0.0);
    assert_eq!(fow.mask_version(), v, "far edit should not recompute LOS");
}

#[test]
fn non_finite_facing_means_no_facing() {
    for f in [Vec2::new(f32::NAN, 0.0), Vec2::new(f32::INFINITY, 0.0)] {
        assert_eq!(normalize_facing(f), None, "{f}");
    }
}
