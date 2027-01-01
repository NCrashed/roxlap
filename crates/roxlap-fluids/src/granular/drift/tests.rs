use super::*;

#[test]
fn a_falling_layer_is_promoted_and_kept_until_it_can_pack() {
    let mut d = Drift::new([-2, -1], [1, 1]);
    let p = [-2, -1, -4];
    assert_eq!(d.pour(p, FULL + 1), FULL);
    assert_eq!(d.pour(p, 1), 0);
    assert_eq!(d.sample([-1, -1, -1]), None);
    assert_eq!(d.sample([-2, -1, 0]), None);
    assert_eq!(d.sample([-2, -1, -33]), None);
    for z in -3..=-1 {
        assert_eq!(d.detail_count(), 1);
        assert_eq!(d.tick([0, 0]).fallen, u64::from(FULL));
        assert_eq!(d.sample([-2, -1, z]), Some(FULL));
        assert_eq!(d.inventory(), u64::from(FULL));
    }
    assert_eq!(d.detail_count(), 0);
    for _ in 0..4 {
        assert_eq!(d.tick([0, 0]).active, 1);
    }
    assert_eq!(d.tick([0, 0]), Movement::default());
    assert_eq!(d.take([-2, -1, -1], FULL + 100), FULL);
    assert_eq!(d.inventory(), 0);
}

#[test]
fn a_wall_stops_wind_and_a_low_breach_passes_sand_under_the_roof() {
    let mut d = Drift::new([0, -3], [1, 9]);
    for z in -32..=-1 {
        assert!(d.wall([0, 0, z], true));
    }
    for y in -3..0 {
        assert!(d.wall([0, y, -5], true));
    }
    for y in 1..6 {
        for z in -3..0 {
            d.pour([0, y, z], FULL);
        }
    }
    let start = d.inventory();
    assert!(!d.wall([0, 2, -1], true));
    assert_eq!(d.pour([0, 0, -1], FULL), 0);
    for _ in 0..80 {
        d.tick([0, -1]);
    }
    assert_eq!(d.sample([0, -1, -1]), Some(0));
    assert_eq!(d.inventory(), start);
    assert!(d.wall([0, 0, -1], false));
    for _ in 0..30 {
        d.tick([0, -1]);
    }
    assert!(d.sample([0, -1, -1]).unwrap() > 0);
    assert_eq!(d.inventory(), start);
}

#[test]
fn dense_reference_and_a_travelling_detail_window_agree_even_mid_avalanche() {
    let mut a = Drift::new([-6, -3], [12, 7]);
    for x in -2..=2 {
        a.wall([x, 0, -5], true);
    }
    for x in -6..0 {
        for z in -8..0 {
            a.pour([x, 2, z], FULL - 7);
        }
    }
    let mut b = a.clone();
    b.refine(|_| true);
    let total = a.inventory();
    for t in 0..80 {
        a.refine(|[x, _]| (x - t % 12 + 6).abs() < 2);
        let wind = if t < 40 { [1, 0] } else { [-1, 0] };
        assert_eq!(a.tick(wind), b.tick(wind));
        assert_eq!(a.inventory(), total);
        assert_eq!(
            a.occupied().collect::<Vec<_>>(),
            b.occupied().collect::<Vec<_>>()
        );
        assert_eq!(b.detail_count(), 84);
    }
    assert!(a.detail_count() < 84);
}

#[test]
fn save_after_losing_a_roof_and_resume_on_the_far_side_of_the_window() {
    let mut d = Drift::new([-3, 1], [9, 4]);
    for z in -8..-5 {
        d.pour([0, 2, z], FULL);
    }
    d.wall([0, 2, -5], true);
    d.refine(|_| true);
    for _ in 0..10 {
        d.tick([0, 0]);
    }
    d.wall([0, 2, -5], false);
    assert!(d.tick([0, 0]).fallen > 0);
    d.refine(|_| false);
    let mut other = Drift::new([-3, 1], [9, 4]);
    let mut bad = d.snapshot();
    bad.cells.push(bad.cells[0]);
    assert!(!other.restore(bad));
    assert_eq!(other.inventory(), 0);
    assert!(other.restore(d.snapshot()));
    assert!(!other.restore(d.snapshot()));
    for _ in 0..50 {
        assert_eq!(other.tick([-1, 0]), d.tick([-1, 0]));
        assert_eq!(
            other.occupied().collect::<Vec<_>>(),
            d.occupied().collect::<Vec<_>>()
        );
    }
}

#[test]
fn compact_internal_edits_and_both_limits_are_exact() {
    let mut field = Drift::new([1, 1], [1, 1]);
    let bytes = field.storage_bytes();
    for z in -32..0 {
        assert_eq!(field.pour([1, 1, z], FULL), FULL);
    }
    field.tick([0, 0]);
    assert_eq!(bytes, field.storage_bytes());
    assert_eq!(field.take([1, 1, -2], 17), 17);
    assert_eq!(field.detail_count(), 1);
    assert_eq!(field.sample([1, 1, -2]), Some(FULL - 17));
    assert_eq!(field.tick([0, 0]).fallen, 30 * 17);
    assert_eq!(field.storage_bytes(), bytes);
    assert_eq!(field.sample([1, 1, -32]), Some(FULL - 17));
    assert!(!field.wall([2, 1, -1], true));
    assert_eq!(field.take([1, 2, -1], 100), 0);
}

#[test]
fn cardinal_gusts_advance_a_thin_sheet_exactly_one_face() {
    for [dx, dy] in [[1, 0], [0, 1], [-1, 0], [0, -1]] {
        for start in [-2, 0, 2] {
            let mut field = Drift::new([-2, -2], [5, 5]);
            let (x, y) = (dy * start, dx * start);
            field.pour([x, y, -1], FULL);
            let m = field.tick([dx, dy]);
            assert_eq!(
                m,
                Movement {
                    active: 1,
                    slid: u64::from(FULL / 2),
                    fallen: 0
                }
            );
            assert_eq!(field.sample([x + dx, y + dy, -1]), Some(FULL / 2));
            assert_eq!(field.sample([x, y, -1]), Some(FULL / 2));
        }
    }
}

#[test]
fn every_face_has_a_turn_before_a_newly_disturbed_patch_can_sleep() {
    for (x, y, t) in [(0, 0, 0), (1, 0, 1), (3, 0, 2), (3, 1, 3)] {
        let mut d = Drift::new([x, y], if t < 2 { [2, 1] } else { [1, 2] });
        d.pour([x, y, -1], FULL);
        for _ in 0..t {
            assert_eq!(d.tick([0, 0]).slid, 0);
        }
        let m = d.tick([0, 0]);
        assert_eq!(m.slid, 9216);
    }
    let mut d = Drift::new([0, 0], [1, 1]);
    d.wall([0, 0, -1], true);
    d.pour([0, 0, -2], FULL);
    for _ in 0..4 {
        assert_eq!(d.tick([0, 0]).active, 1);
    }
    assert_eq!(d.tick([0, 0]).active, 0);
    d.wall([0, 0, -1], false);
    assert_eq!(d.tick([0, 0]).fallen, u64::from(FULL));
}

#[test]
fn the_crest_can_climb_one_layer_but_not_through_the_ceiling() {
    for h in [1, 2, 31, 32] {
        let mut d = Drift::new([0, 0], [1, 2]);
        for y in 0..2 {
            for depth in 1..=h {
                d.pour([0, y, -depth], FULL);
            }
        }
        if h < 32 {
            d.wall([0, 1, -h - 1], true);
            assert_eq!(d.tick([0, 1]).slid, 0);
            d.wall([0, 1, -h - 1], false);
            assert_eq!(d.tick([0, 1]).slid, u64::from(FULL / 2));
            assert_eq!(d.sample([0, 1, -h - 1]), Some(FULL / 2));
        } else {
            assert_eq!(d.tick([0, 1]).slid, 0);
        }
    }
}

#[test]
fn slopes_account_for_voids_below_the_receiving_face_and_a_low_lintel() {
    for h in [2, 3, 32] {
        for (under, expected) in [
            (None, 9216),
            (Some(FULL), 9216),
            (Some(FULL / 2), 19456),
            (Some(0), 29696),
        ] {
            let mut d = Drift::new([0, 0], [2, 1]);
            for depth in 1..=h {
                d.pour([0, 0, -depth], FULL);
            }
            for depth in 1..h - 1 {
                d.wall([1, 0, -depth], true);
            }
            match under {
                Some(q) => {
                    d.pour([1, 0, 1 - h], q);
                }
                None => {
                    d.wall([1, 0, 1 - h], true);
                }
            }
            assert_eq!(d.tick([0, 0]).slid, expected, "{h} {under:?}");
        }
    }
    let mut d = Drift::new([0, 0], [2, 1]);
    d.pour([0, 0, -1], FULL);
    d.pour([0, 0, -2], FULL / 2);
    d.wall([1, 0, -2], true);
    assert_eq!(d.tick([0, 0]).slid, 19456);
}

#[test]
fn reject_torn_frames_and_keep_the_storage_counter_honest() {
    let mut d = Drift::new([i32::MAX, 0], [1, 2]);
    assert_eq!(d.storage_bytes(), 2 * size_of::<Column>());
    d.refine(|_| true);
    assert_eq!(d.storage_bytes(), 2 * size_of::<Column>() + 128);
    for (phase, quiet, q) in [(4, 0, 1), (0, 5, 1), (0, 1, 0), (0, 1, FULL + 1)] {
        assert!(!d.restore(DriftFrame {
            phase,
            quiet,
            cells: vec![([i32::MAX, 0, -1], q)]
        }));
    }
    assert!(d.restore(DriftFrame {
        phase: 0,
        quiet: 4,
        cells: vec![([i32::MAX, 0, -1], 1)]
    }));
    assert_eq!(d.tick([1, 0]).slid, 0);
}

#[test]
fn the_first_open_face_is_still_checked_at_the_last_phase() {
    let mut d = Drift::new([0, 1], [1, 2]);
    d.wall([0, 2, -1], true);
    d.pour([0, 1, -1], FULL);
    for _ in 0..4 {
        d.tick([0, 0]);
    }
    d.wall([0, 2, -1], false);
    for _ in 0..3 {
        assert_eq!(d.tick([0, 0]).active, 1);
    }
    assert_eq!(d.tick([0, 0]).slid, 9216);
}

#[test]
fn a_sheltered_floor_and_a_raised_wall_stop_wind_at_the_actual_face() {
    for z in [-1, -2] {
        let mut d = Drift::new([0, 0], [1, 2]);
        d.pour([0, 0, -1], FULL / 2);
        d.wall([0, 1, z], true);
        let expected = if z == -1 { 0 } else { FULL / 2 };
        assert_eq!(d.tick([0, 1]).slid, u64::from(expected));
    }
    let mut high = Drift::new([0, 0], [2, 1]);
    high.wall([0, 0, -31], true);
    high.wall([1, 0, -31], true);
    high.pour([0, 0, -32], FULL - 1);
    assert_eq!(high.tick([0, 0]).slid, 9215);
    let mut d = Drift::new([0, 0], [2, 1]);
    d.pour([0, 0, -1], FULL);
    d.pour([0, 0, -2], FULL);
    assert_eq!(d.tick([0, 0]).slid, 29696);
}

#[test]
#[should_panic(expected = "assertion failed")]
fn wind_cannot_skip_a_diagonal_wall() {
    Drift::new([0, 0], [1, 1]).tick([1, 1]);
}

#[test]
fn a_smaller_partial_layer_cannot_suppress_reverse_sliding() {
    let mut d = Drift::new([0, 0], [2, 1]);
    d.pour([0, 0, -1], FULL / 10);
    d.pour([1, 0, -1], 9 * FULL / 10);
    assert_eq!(d.tick([0, 0]).slid, u64::from(FULL / 8));
    let mut stripe = Drift::new([0, 0], [3, 1]);
    stripe.pour([1, 0, -1], FULL / 2);
    assert_eq!(stripe.tick([1, 0]).slid, u64::from(FULL / 2));
    assert_eq!(stripe.sample([2, 0, -1]), Some(FULL / 2));
}

#[test]
fn shelter_skips_only_the_local_crest_and_calm_skips_sampling() {
    let mut d = Drift::new([-2, -5], [2, 2]);
    for x in -2..0 {
        d.pour([x, -5, -1], FULL / 2);
    }
    let m = d.tick_with_shelter([0, 1], |[x, y, z]| {
        assert_eq!([y, z], [-5, -1]);
        x == -1
    });
    assert_eq!(m.slid, u64::from(FULL / 2));
    assert_eq!(d.sample([-2, -4, -1]), Some(FULL / 2));
    assert_eq!(d.sample([-1, -5, -1]), Some(FULL / 2));
    d.tick_with_shelter([0, 0], |_| panic!("no wind"));
    assert_eq!(d.inventory(), u64::from(FULL));
}
