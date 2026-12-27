use super::*;

/// A single bottom-reaching run doubles as the terminator. Neither
/// extending it nor merging into it may read a spare pair.
#[test]
fn inserting_into_the_last_run_needs_no_padding() {
    let mut bottom = [10, MAXZDIM];
    insslab(&mut bottom, 9, 10);
    assert_eq!(bottom, [9, MAXZDIM]);

    let mut spans = [10, 12, MAXZDIM, MAXZDIM];
    insslab(&mut spans, 11, MAXZDIM);
    assert_eq!(spans, [10, MAXZDIM, MAXZDIM, MAXZDIM]);
}

#[test]
fn alternating_voxels_leave_room_for_the_air_terminator() {
    let mut world = Vxl::empty(4);
    world.reserve_edit_capacity(16 * MAXCSIZ);
    let spans: Vec<_> = (0..=254)
        .step_by(2)
        .map(|z| Vspan {
            x: 1,
            y: 1,
            z0: z,
            z1: z,
        })
        .collect();
    set_spans(&mut world, &spans, Some(VoxColor::rgb(10, 20, 30)));
    let mut decoded = [0; 258];
    expandrle(world.column_data(5), &mut decoded);
    for (i, &value) in decoded[..256].iter().enumerate() {
        assert_eq!(value, i as i32);
    }
    assert_eq!(&decoded[256..], &[MAXZDIM, MAXZDIM]);

    // Reopen the maximally fragmented column through the rolling cache.
    set_cube(&mut world, 1, 1, 255, Some(VoxColor::rgb(1, 2, 3)));
    expandrle(world.column_data(5), &mut decoded);
    assert_eq!(&decoded[254..256], &[254, MAXZDIM]);
}

// A change of bit marks a run boundary. Include the terminator even when
// the last set bit is followed by air outside the eight-voxel window.
fn runs(mask: u16, base: i32) -> Vec<i32> {
    let boundaries = mask ^ (mask << 1);
    let mut runs: Vec<_> = (0..=8)
        .filter(|bit| boundaries & (1 << bit) != 0)
        .map(|bit| base + bit)
        .collect();
    if runs.last() != Some(&MAXZDIM) {
        runs.extend([MAXZDIM, MAXZDIM]);
    }
    runs
}

#[test]
fn span_edits_match_a_dense_column_at_both_ends_of_the_world() {
    for base in [0, MAXZDIM - 8] {
        let cases: Vec<_> = (0..=255).map(|mask| runs(mask, base)).collect();
        for (mask, initial) in cases.iter().enumerate() {
            for start in 0..8 {
                for end in start..=8 {
                    let range = (1 << end) - (1 << start);
                    let mut spans = [0; 12];
                    spans[..initial.len()].copy_from_slice(initial);
                    let mut carved = spans;
                    insslab(&mut spans, base + start, base + end);
                    delslab(&mut carved, base + start, base + end);
                    assert!(spans.starts_with(&cases[mask | range]));
                    assert!(carved.starts_with(&cases[mask & !range]));
                }
            }
        }
    }
}

#[test]
fn scattered_edits_preserve_pending_columns_across_row_gaps_and_wraps() {
    let mut world = Vxl::empty(8);
    world.reserve_edit_capacity(64 * MAXCSIZ);
    let points = [(0, 0), (7, 0), (7, 1), (0, 2), (6, 5), (1, 7)];
    let spans = points.map(|(x, y)| Vspan {
        x,
        y,
        z0: 42,
        z1: 42,
    });
    set_spans_with_colfunc(&mut world, &spans, SpanOp::Insert, |x, y, _| {
        VoxColor::rgb(x as u8, y as u8, 1)
    });
    for y in 0..8 {
        for x in 0..8 {
            let expected = points
                .contains(&(x, y))
                .then_some(VoxColor::rgb(x as u8, y as u8, 1));
            assert_eq!(world.voxel_color(x, y, 42), expected, "column ({x}, {y})");
        }
    }
}

#[test]
fn carving_exposes_all_four_neighbours_and_preserves_a_nearby_hole() {
    let rock = VoxColor::rgb(20, 40, 60);
    let mut world = Vxl::from_dense(8, |x, y, z| ((x, y, z) != (3, 1, 42)).then_some(rock));
    assert_eq!(world.voxel_color(3, 2, 42), Some(rock));

    set_cube(&mut world, 3, 3, 50, None);
    for (x, y) in [(2, 3), (4, 3), (3, 2), (3, 4)] {
        assert_eq!(world.voxel_color(x, y, 50), Some(rock), "side ({x}, {y})");
    }
    // Re-encoding y = 2 still has to look up the original hole at y = 1.
    assert_eq!(world.voxel_color(3, 2, 42), Some(rock));
}
