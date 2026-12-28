//! What happens to cells out of sight, and to heard ones.

use super::*;

/// Ground one observer walked past stays explored when the party
/// moves on — the memory half of what makes a map worth exploring.
#[test]
fn ground_a_party_leaves_becomes_memory_not_unseen() {
    let g = open_room();
    let mut fow = FogOfWar::new(cfg());
    let walked = IVec2::new(-30, 0);

    fow.update_many(&g, &[observer(walked, Vec2::ZERO)], SETTLE);
    assert_eq!(fow.state(0, walked).0, CellState::Visible);

    fow.update_many(&g, &[observer(IVec2::new(40, 0), Vec2::ZERO)], SETTLE);
    assert_eq!(
        fow.state(0, walked).0,
        CellState::Memory,
        "explored ground must not go back to unseen",
    );
}

/// Nobody looking is a legal state, not a reason to keep the last
/// frame's sight: a side with no units left sees only what it
/// remembers.
#[test]
fn no_observers_demotes_everything_to_memory() {
    let g = open_room();
    let mut fow = FogOfWar::new(cfg());
    let at = IVec2::new(10, 0);

    fow.update_many(&g, &[observer(IVec2::new(0, 0), Vec2::ZERO)], SETTLE);
    assert_eq!(fow.state(0, at).0, CellState::Visible);

    fow.update_many(&g, &[], SETTLE);
    assert_eq!(fow.state(0, at).0, CellState::Memory);
}

/// Review #2 — a fresh twin's first sync must repaint remembered
/// rooms: `for_each_known_cell` reports Memory cells (so their
/// geometry re-copies), while the steady-state `for_each_live_cell`
/// does not (a demoted cell keeps the copy it got while Visible).
#[test]
fn known_cells_include_memory_live_cells_dont() {
    use std::collections::HashSet;
    let g = open_room();
    let mut fow = FogOfWar::new(cfg());
    // See the +X cells, then turn away so (20, 0) demotes to Memory.
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    fow.update(&g, &observer(IVec2::new(0, 0), -Vec2::X), 0.01);
    assert_eq!(fow.state(0, IVec2::new(20, 0)).0, CellState::Memory);

    let mut live = HashSet::new();
    fow.for_each_live_cell(|_d, c, _s| {
        live.insert((c.x, c.y));
    });
    assert!(!live.contains(&(20, 0)), "memory cell is not LIVE");

    let mut known = HashSet::new();
    fow.for_each_known_cell(|_d, c, _s| {
        known.insert((c.x, c.y));
    });
    assert!(known.contains(&(20, 0)), "memory cell IS known");
}

#[test]
fn memory_decays_to_floor_and_reseeing_resets() {
    let g = open_room();
    let mut c = cfg();
    c.memory_decay = 8.0;
    let floor = c.memory_floor;
    let sustain = c.memory_intensity;
    let mut fow = FogOfWar::new(c);
    let cell = IVec2::new(20, 0);
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    assert_eq!(fow.state(0, cell), (CellState::Visible, INTENSITY_MAX));

    // Turn around: the cell leaves the cone and falls to Memory.
    fow.update(&g, &observer(IVec2::new(0, 0), -Vec2::X), 0.05);
    assert_eq!(fow.state(0, cell).0, CellState::Memory);
    let after_fall = fow.state(0, cell).1;
    assert!(after_fall < INTENSITY_MAX);

    // Long fade-out settles at the sustain level, then decay
    // grinds it down to the floor and stops.
    fow.update(&g, &observer(IVec2::new(0, 0), -Vec2::X), 1.0);
    let at_sustain = fow.state(0, cell).1;
    assert!(at_sustain <= sustain);
    fow.update(&g, &observer(IVec2::new(0, 0), -Vec2::X), 30.0);
    assert_eq!(fow.state(0, cell).1, floor);

    // Re-seeing restores full Visible.
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    assert_eq!(fow.state(0, cell), (CellState::Visible, INTENSITY_MAX));
}

#[test]
fn visible_snaps_full_then_memory_fades_gradually() {
    // Visual-pass round 7 (#3): a seen cell snaps to FULL intensity
    // in ONE tick (no fade-in) so the memory it later becomes is
    // spatially uniform — a briefly-glimpsed cell can't leave a faint
    // gradient. The gradual fade is now the MEMORY fall-out only.
    let g = open_room();
    let mut fow = FogOfWar::new(cfg());
    let cell = IVec2::new(20, 0);
    // One tiny tick: already fully Visible (was: a partial fade-in).
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), 0.001);
    assert_eq!(fow.state(0, cell), (CellState::Visible, INTENSITY_MAX));
    // Turn away: Memory, and its intensity falls GRADUALLY (fade-out),
    // not instantly, so the memory eases out over time.
    fow.update(&g, &observer(IVec2::new(0, 0), -Vec2::X), 0.05);
    let (state, mid) = fow.state(0, cell);
    assert_eq!(state, CellState::Memory);
    assert!(mid > 0 && mid < INTENSITY_MAX, "mid fade-out, got {mid}");
}

#[test]
fn memory_never_falls_below_a_floor_above_the_sustain_level() {
    let g = open_room();
    let mut c = cfg();
    (c.memory_intensity, c.memory_floor) = (10, 20);
    let mut fow = FogOfWar::new(c);
    fow.update(&g, &observer(IVec2::ZERO, Vec2::X), SETTLE);
    fow.update(&g, &observer(IVec2::ZERO, -Vec2::X), SETTLE);
    assert_eq!(fow.state(0, IVec2::new(20, 0)), (CellState::Memory, 20));
}

#[test]
fn deck_layers_are_independent() {
    let mut g = open_room();
    // A second, lower deck with its own floor.
    g.set_rect(
        IVec3::new(-64, -64, 130),
        IVec3::new(63, 63, 130),
        Some(VoxColor::rgb(90, 90, 140)),
    );
    let lower = DeckBand {
        z_top: 110,
        z_bottom: 130,
    };
    let mut c = cfg();
    c.decks = vec![band(), lower];
    let mut fow = FogOfWar::new(c);

    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    assert_eq!(fow.state(0, IVec2::new(20, 0)).0, CellState::Visible);
    assert_eq!(fow.state(1, IVec2::new(20, 0)).0, CellState::Unseen);

    // Descend to deck 1: deck 0 demotes to Memory, deck 1 lights up.
    // The eye rides down with the observer (124 ≈ 6 above the lower
    // floor 130), as it would on a real staircase.
    let mut obs = observer(IVec2::new(0, 0), Vec2::X);
    obs.deck = 1;
    obs.eye_z = 124;
    fow.update(&g, &obs, SETTLE);
    assert_eq!(fow.state(0, IVec2::new(20, 0)).0, CellState::Memory);
    assert_eq!(fow.state(1, IVec2::new(20, 0)).0, CellState::Visible);
}

#[test]
fn heard_blob_reveals_behind_wall_then_fades() {
    let mut g = open_room();
    for y in -12..=12 {
        wall(&mut g, 15, y);
    }
    let mut fow = FogOfWar::new(cfg());
    let src = IVec2::new(25, 0);
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), SETTLE);
    assert_eq!(fow.state(0, src).0, CellState::Unseen);

    // A noise behind the wall: revealed without LOS.
    fow.hear(0, src, 1.0);
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), 0.5);
    assert_eq!(fow.state(0, src).0, CellState::Heard);
    assert!(fow.state(0, IVec2::new(27, 2)).1 > 0);

    // Past the TTL the blob expires and the pocket becomes Memory.
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), 2.0);
    assert_eq!(fow.state(0, src).0, CellState::Memory);
}

#[test]
fn live_cells_cover_visible_and_heard() {
    let mut g = open_room();
    for y in -12..=12 {
        wall(&mut g, 15, y);
    }
    let mut fow = FogOfWar::new(cfg());
    fow.hear(0, IVec2::new(25, 0), 0.5);
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), 0.5);
    let mut visible = 0usize;
    let mut heard = 0usize;
    fow.for_each_live_cell(|deck, _, state| {
        assert_eq!(deck, 0);
        match state {
            CellState::Visible => visible += 1,
            CellState::Heard => heard += 1,
            _ => panic!("live cells are Visible or Heard"),
        }
    });
    assert!(visible > 0 && heard > 0);
}

/// Bug 5 — turning toward a heard source must leave the cell
/// Visible, not have `update_heard` immediately stomp it to Memory.
#[test]
fn facing_a_heard_source_stays_visible() {
    let g = open_room();
    let mut fow = FogOfWar::new(cfg());
    let src = IVec2::new(25, 0);
    // Heard while facing away (source behind, outside the cone).
    fow.hear(0, src, 1.0);
    fow.update(&g, &observer(IVec2::new(0, 0), -Vec2::X), 0.1);
    assert_eq!(fow.state(0, src).0, CellState::Heard);
    // Turn toward it (blob still alive): LOS claims it Visible and
    // the heard pass must not overwrite that.
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::X), 0.1);
    assert_eq!(fow.state(0, src).0, CellState::Visible);
}

/// FW.4 — `hear_world` stamps a heard blob for an in-footprint
/// source, and NOTHING for one outside the footprint (review #2).
#[test]
fn hear_world_maps_and_stamps() {
    use glam::DVec3;
    let g = open_room();
    let mut fow = seeing_fow();
    let t = GridTransform::identity();
    let fp = (IVec2::new(-128, -128), IVec2::new(128, 128));
    // A noise at grid-local voxel (20, 0, 99) — in band()'s deck.
    assert!(fow.hear_world(&t, fp, DVec3::new(20.5, 0.5, 99.5), 1.0));
    // Observer facing away → (20,0) not Visible; the heard blob wins.
    fow.update(&g, &observer(IVec2::new(0, 0), -Vec2::X), 0.1);
    assert_eq!(fow.state(0, IVec2::new(20, 0)).0, CellState::Heard);
    // A source OUTSIDE the footprint (a passing ship) stamps nothing.
    assert!(!fow.hear_world(&t, fp, DVec3::new(500.5, 500.5, 99.5), 1.0));
}

/// A huge or infinite loudness stamps a capped blob and returns; a
/// NaN one stamps nothing.
#[test]
fn huge_loudness_is_capped() {
    for loudness in [1e30, f32::INFINITY] {
        let mut fow = seeing_fow();
        assert!(fow.hear(0, IVec2::ZERO, loudness));
        fow.update(&open_room(), &observer(IVec2::new(0, 0), -Vec2::X), 0.1);
        assert_eq!(fow.state(0, IVec2::new(0, 200)).0, CellState::Heard);
        assert_eq!(fow.state(0, IVec2::new(0, 300)).0, CellState::Unseen);
    }
    assert!(!seeing_fow().hear(0, IVec2::ZERO, f32::NAN));
}
