//! Mask cells wider than one column.

use super::*;

/// **A span is a resolution, not a change of frame.** Every column
/// of a block answers what the block knows, the reaches stay the
/// columns they were declared in, and a caller that never sets a
/// span cannot tell the difference.
#[test]
fn a_coarse_mask_answers_per_block_in_the_columns_it_was_asked_in() {
    let g = open_room();
    let mut c = cfg();
    c.peripheral_range = 20.0;
    c.cell_span = 4;
    let mut fow = FogOfWar::new(c);
    assert_eq!(fow.cell_span(), 4);
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::ZERO), SETTLE);

    // Inside the peripheral reach, which is still twenty COLUMNS.
    assert_eq!(fow.state(0, IVec2::new(16, 0)).0, CellState::Visible);
    // …and out of it, which a mask in cells would have put at five.
    assert_eq!(fow.state(0, IVec2::new(40, 0)).0, CellState::Unseen);
    // Every column of a block agrees, because the block is the cell.
    for dx in 0..4 {
        for dy in 0..4 {
            assert_eq!(
                fow.state(0, IVec2::new(16 + dx, dy)).0,
                CellState::Visible,
                "column ({dx}, {dy}) of a visible block",
            );
        }
    }
}

/// …and a body that has not left its block does not pay for a
/// shadowcast, which is the whole reason to widen one. A column step
/// inside the block moves nothing; the step that crosses it does.
#[test]
fn a_coarse_mask_recomputes_when_a_block_is_crossed_and_not_before() {
    let g = open_room();
    let mut c = cfg();
    c.peripheral_range = 20.0;
    c.cell_span = 8;
    let mut fow = FogOfWar::new(c);
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::ZERO), SETTLE);
    let settled = fow.mask_version();

    // Four columns along: the same block, so nothing was recast and
    // nothing faded — the mask is byte-for-byte where it was.
    fow.update(&g, &observer(IVec2::new(4, 0), Vec2::ZERO), 0.0);
    assert_eq!(fow.mask_version(), settled, "a step inside the block");

    // …and over the seam, where the rim really does move.
    fow.update(&g, &observer(IVec2::new(8, 0), Vec2::ZERO), 0.0);
    assert_ne!(fow.mask_version(), settled, "a step across the seam");
}

/// The mask covers every column asked for, also when the rectangle
/// starts in the middle of a mask cell.
#[test]
fn gpu_mask_covers_an_unaligned_rectangle() {
    let mut c = cfg();
    c.cell_span = 16;
    let mask = FogOfWar::new(c).gpu_mask(IVec2::new(8, -8), 16, 33);
    assert_eq!(mask.origin_cell, [0, -1]);
    // Columns 8..24 and -8..25.
    assert_eq!((mask.width, mask.height), (2, 3));
}

/// The far corner may lie past the largest column number, and a rectangle
/// without columns gives a mask without cells.
#[test]
fn gpu_mask_handles_the_edge_of_the_world_and_empty_sides() {
    let mask = |span, x, y, w, h| {
        let mut c = cfg();
        c.cell_span = span;
        let mask = FogOfWar::new(c).gpu_mask(IVec2::new(x, y), w, h);
        let layers = mask.decks.len();
        assert_eq!(
            mask.cells.len(),
            layers * (mask.width * mask.height) as usize
        );
        (mask.origin_cell, mask.width, mask.height)
    };
    let last = i32::MAX >> 4;
    assert_eq!(mask(16, i32::MAX - 1, 0, 1, 1), ([last, 0], 1, 1));
    assert_eq!(mask(16, i32::MAX, i32::MAX, 1, 2), ([last, last], 1, 2));
    assert_eq!(
        mask(1, i32::MAX, i32::MIN, 1, 3),
        ([i32::MAX, i32::MIN], 1, 3)
    );
    for span in [1, 16] {
        assert_eq!(mask(span, 1, 0, 0, 16).1, 0);
        assert_eq!(mask(span, 1, 0, 0, 16).2, 16 / span);
        assert_eq!(mask(span, 0, -5, 16, 0).2, 0);
        assert_eq!(mask(span, i32::MAX, i32::MIN, 0, 0).1, 0);
    }
}

/// A tile far from the rectangle is left out without overflowing.
#[test]
fn gpu_mask_skips_tiles_far_from_the_rectangle() {
    let mut fow = FogOfWar::new(cfg());
    fow.update(&open_room(), &observer(IVec2::ZERO, Vec2::ZERO), SETTLE);
    for corner in [IVec2::MIN, IVec2::MAX] {
        let mask = fow.gpu_mask(corner, 4, 4);
        assert!(mask.cells.iter().all(|&c| c == 0));
    }
}

/// Retuning the span re-frames every stored cell, so the memory it
/// was written at no longer means what it says: the mask starts
/// again rather than keeping blocks of the old grain.
#[test]
fn a_span_change_forgets_what_was_written_at_the_old_one() {
    let g = open_room();
    let mut c = cfg();
    c.peripheral_range = 20.0;
    let mut fow = FogOfWar::new(c.clone());
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::ZERO), SETTLE);
    assert_eq!(fow.state(0, IVec2::new(10, 0)).0, CellState::Visible);

    c.cell_span = 4;
    fow.set_config(c);
    assert_eq!(fow.state(0, IVec2::new(10, 0)).0, CellState::Unseen);
    // …and the next pass fills it again at the new grain.
    fow.update(&g, &observer(IVec2::new(0, 0), Vec2::ZERO), SETTLE);
    assert_eq!(fow.state(0, IVec2::new(10, 0)).0, CellState::Visible);
}

/// The cone's rim is exclusive whatever the cell span is.
#[test]
fn cone_range_is_measured_in_mask_cells() {
    let g = open_room();
    for span in [1, 4] {
        let mut c = cfg();
        c.cell_span = span;
        c.range = 32.0;
        c.peripheral_range = 4.0;
        let mut fow = FogOfWar::new(c);
        fow.update(&g, &observer(IVec2::new(64, 64), Vec2::X), 0.0);
        let state = |x| fow.state(0, IVec2::new(x, 64)).0;
        assert_eq!(state(64 + 31), CellState::Visible, "span {span}");
        assert_eq!(state(64 + 32), CellState::Unseen, "span {span}");
    }
}

#[test]
fn a_span_is_rounded_to_a_power_of_two_within_a_chunk() {
    let span_of = |ask: u32| {
        let mut c = cfg();
        c.cell_span = ask;
        FogOfWar::new(c).cell_span()
    };
    assert_eq!(span_of(0), 1, "no span is a cell per column");
    assert_eq!(span_of(1), 1);
    assert_eq!(span_of(16), 16);
    assert_eq!(span_of(24), 16, "rounded down");
    assert_eq!(span_of(4096), CHUNK_SIZE_XY, "capped at the chunk");
}

/// A live cell is reported as a COLUMN, whatever the span — the twin
/// walks these into chunk indices, and a mask cell reported in its
/// own units would land the chunk `span` times too near the origin.
#[test]
fn live_cells_are_reported_in_columns() {
    let g = open_room();
    let mut c = cfg();
    c.peripheral_range = 20.0;
    c.cell_span = 16;
    let mut fow = FogOfWar::new(c);
    fow.update(&g, &observer(IVec2::new(64, 64), Vec2::ZERO), SETTLE);

    let mut seen = Vec::new();
    fow.for_each_live_cell(|_, at, _| seen.push(at));
    assert!(!seen.is_empty(), "something is visible at all");
    assert!(
        seen.iter().any(|at| at.x >= 48 && at.y >= 48),
        "the observer's own block is reported near it, not near the \
         origin: {seen:?}",
    );
    for at in &seen {
        assert_eq!(
            (at.x % 16, at.y % 16),
            (0, 0),
            "a block is reported by its low corner: {at:?}",
        );
    }
}
