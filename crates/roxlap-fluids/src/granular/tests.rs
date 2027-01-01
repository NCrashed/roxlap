use super::*;

fn box_of(side: i32, height: i32) -> Bed {
    Bed::new(
        (-side..=side)
            .flat_map(|x| (-side..=side).flat_map(move |y| (0..height).map(move |z| [x, y, z]))),
    )
}

#[test]
fn falls_one_layer_at_a_time_and_sleeps_on_a_sealed_floor() {
    let mut b = box_of(0, 3);
    assert_eq!(b.pour([0, 0, 0], FULL + 3), FULL);
    assert_eq!(b.pour([0, 0, 3], FULL), 0);
    assert_eq!(b.tick().fallen, FULL.into());
    assert_eq!(b.sample([0, 0, 1]), Some(FULL));
    assert_eq!(b.sample([0, 0, 2]), Some(0));
    b.tick();
    assert_eq!(b.sample([0, 0, 2]), Some(FULL));
    assert_eq!(b.tick().fallen, 0);
    assert_eq!(b.tick(), Movement::default());
    b.flip();
    b.tick();
    b.tick();
    assert_eq!(b.sample([0, 0, 0]), Some(FULL));
}

#[test]
fn shutter_seals_both_ways_even_across_a_negative_seam() {
    let mut b = Bed::new([[0, 0, -17], [0, 0, -16]]);
    let p = [0, 0, -17];
    let q = [0, 0, -16];
    assert!(b.gate(p, false));
    assert!(!b.gate(q, false));
    b.pour(p, 47);
    assert_eq!(b.tick().fallen, 0);
    b.gate(p, true);
    assert_eq!(b.tick().fallen, 47);
    b.gate(p, false);
    b.flip();
    assert_eq!(b.tick().fallen, 0);
    b.gate(p, true);
    b.tick();
    assert_eq!(b.sample(p), Some(47));
    assert_eq!(b.take(p, 96), 47);
    assert_eq!(b.inventory(), 0);
}

#[test]
fn stable_sand_keeps_a_slope_but_a_steep_heap_spreads_and_stops() {
    let mut b = box_of(6, 10);
    for z in 0..10 {
        b.pour([0, 0, z], FULL);
    }
    let total = b.inventory();
    assert_eq!(total, 10 * u64::from(FULL));
    for _ in 0..200 {
        b.tick();
        assert_eq!(b.inventory(), total);
    }
    assert_eq!(b.tick(), Movement::default());
    let height = |x: i32, y: i32| (0..10).map(|z| b.sample([x, y, z]).unwrap()).sum::<u32>();
    assert!(height(0, 0) > height(1, 0));
    assert!(height(1, 0) > 0 && height(0, -1) > 0 && height(-1, 1) > 0);
    assert_eq!(height(0, 6), 0);
}

#[test]
fn no_diagonal_leak_or_duplicate_capacity() {
    let p = [-1, -1, 0];
    let mut b = Bed::new([p, p, [0, 0, 0], [0, 0, 1]]);
    b.pour(p, FULL);
    assert_eq!(b.pour(p, FULL), 0);
    b.tick();
    assert_eq!(b.sample(p), Some(FULL));
    assert_eq!(b.sample([0, 0, 0]), Some(0));
}

#[test]
fn empty_sealed_extremes_and_scooping_a_support() {
    let p = [i32::MIN, i32::MAX, i32::MAX];
    let mut b = Bed::new([p, [0, 0, 0], [0, 0, 1]]);
    assert_eq!(b.sample([1; 3]), None);
    assert!(!b.gate(p, true));
    assert!(!b.gate([1; 3], true));
    assert_eq!(b.take([1; 3], 1), 0);
    assert_eq!(b.tick(), Movement::default());
    b.pour(p, 1);
    b.pour([0, 0, 1], FULL);
    b.pour([0, 0, 0], FULL);
    assert_eq!(b.tick().active, 3);
    assert_eq!(b.take([0, 0, 1], 17), 17);
    assert_eq!(b.tick().fallen, 17);
    assert_eq!(b.sample([0, 0, 0]), Some(FULL - 17));
    assert_eq!(b.occupied().count(), 3);
    assert_eq!(b.inventory(), u64::from(2 * FULL - 16));
}

#[test]
fn partial_heights_respect_both_slope_thresholds() {
    let mut b = Bed::new([[0, 0, 0], [1, 0, 0]]);
    let start = FULL * 67 / 100;
    b.pour([0; 3], start);
    assert_eq!(b.tick().slid, 0);
    b.pour([0; 3], 1);
    let slip = (start + 1 - FULL * 55 / 100) / 2;
    assert_eq!(b.tick().slid, u64::from(slip));
    assert_eq!(b.sample([1, 0, 0]), Some(slip));
    assert_eq!(b.tick().slid, 0);
}

#[test]
fn a_diagonal_reaches_over_a_step_only_with_both_sides_open() {
    for dx in [-1, 1] {
        for dy in [-1, 1] {
            let at = [dx, dy, 0];
            let mut b = Bed::new([[0; 3], [dx, 0, 0], [0, dy, 0], at]);
            for p in [[0; 3], [dx, 0, 0], [0, dy, 0]] {
                b.pour(p, FULL);
            }
            b.tick();
            assert_eq!(
                b.sample(at),
                Some(2 * (FULL - FULL * 55 / 100) / 2 + (FULL - 57_926 * 55 / 100) / 2)
            );
        }
    }
}

#[test]
fn free_stream_does_not_spread_until_landing() {
    let mut b = box_of(2, 5);
    for z in 0..2 {
        b.pour([0, 0, z], FULL);
    }
    for _ in 0..2 {
        let motion = b.tick();
        assert_eq!(motion.fallen, u64::from(FULL) * 2);
        assert_eq!(motion.slid, 0);
    }
    assert!(b.tick().slid > 0);
}

#[test]
fn competing_slides_cannot_overfill_a_hole() {
    let mut b = box_of(1, 1);
    for x in -1..=1 {
        for y in -1..=1 {
            if (x, y) != (0, 0) {
                b.pour([x, y, 0], FULL);
            }
        }
    }
    let before = b.inventory();
    assert_eq!(b.tick().slid, u64::from(FULL));
    assert_eq!(b.sample([0; 3]), Some(FULL));
    assert_eq!(b.inventory(), before);
}

#[test]
fn one_blocking_corner_prevents_shortcuts() {
    let mut b = Bed::new([[0, 0, 0], [1, 0, 0], [1, 1, 0]]);
    b.pour([0; 3], FULL);
    b.pour([1, 0, 0], FULL);
    b.tick();
    assert_eq!(b.sample([0; 3]), Some(FULL));
}

#[test]
fn a_single_quantum_can_fall_over_a_lip_in_either_orientation() {
    for dz in [1, -1] {
        let p = [0; 3];
        let mut b = Bed::new([p, [1, 0, 0], [1, 0, dz]]);
        if dz < 0 {
            b.flip();
        }
        b.pour(p, 1);
        assert_eq!(b.tick().slid, 1);
        assert_eq!(b.tick().fallen, 1);
        assert_eq!(b.sample([1, 0, dz]), Some(1));
    }
}

#[test]
fn a_side_outlet_under_a_lintel_takes_the_load_of_the_column_above() {
    for dz in [1, -1] {
        let mut b = Bed::new([[0; 3], [0, 0, -dz], [1, 0, 0]]);
        if dz < 0 {
            b.flip();
        }
        b.pour([0; 3], FULL);
        b.pour([0, 0, -dz], FULL / 2);
        b.pour([1, 0, 0], FULL / 2);
        assert_eq!(b.tick().slid, u64::from((FULL - FULL * 55 / 100) / 2));
    }
}

#[test]
fn a_pile_shears_at_its_free_surface_in_both_orientations() {
    for dz in [1, -1] {
        let mut b = Bed::new([[0; 3], [0, 0, -dz], [1, 0, 0], [1, 0, -dz]]);
        if dz < 0 {
            b.flip();
        }
        b.pour([0; 3], FULL);
        b.pour([0, 0, -dz], FULL / 2);
        b.tick();
        assert_eq!(b.sample([0; 3]), Some(FULL));
        assert_eq!(
            b.sample([1, 0, -dz]),
            Some((FULL + FULL / 2 - FULL * 55 / 100) / 2)
        );
    }
}

#[test]
fn a_scoop_of_one_quantum_wakes_a_sleeping_column() {
    let mut b = box_of(0, 2);
    b.pour([0; 3], 1);
    b.pour([0, 0, 1], FULL);
    b.tick();
    assert_eq!(b.take([0, 0, 1], 1), 1);
    assert_eq!(b.tick().fallen, 1);
}

#[test]
fn symmetric_pours_take_turns_at_equal_slopes() {
    let mut b = box_of(1, 1);
    let mut destinations = std::collections::BTreeSet::new();
    assert!(b.is_sleeping());
    for _ in 0..8 {
        b.pour([0; 3], FULL);
        b.tick();
        let receiver = b.occupied().find(|&(p, _)| p != [0; 3]).unwrap().0;
        if destinations.is_empty() {
            assert_eq!(receiver, [0, -1, 0]);
        }
        destinations.insert(receiver);
        b.take([0; 3], FULL);
        b.take(receiver, FULL);
    }
    assert_eq!(destinations.len(), 4);
}

#[test]
fn the_first_pour_does_not_depend_on_the_order_of_the_input_mask() {
    let mask = [[0, 1, 0], [0, -1, 0], [0; 3]];
    for mut bed in [Bed::new(mask), Bed::new(mask.into_iter().rev())] {
        bed.pour([0; 3], FULL);
        bed.tick();
        assert_eq!(bed.sample([0, 1, 0]), Some((FULL - FULL * 55 / 100) / 2));
        assert_eq!(bed.sample([0, -1, 0]), Some(0));
    }
}

#[test]
fn the_side_of_a_vertical_cliff_can_shed_sand_below_the_crest() {
    let mut b = Bed::new([[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 1], [1, 0, 2]]);
    b.pour([0, 0, 0], FULL);
    b.pour([0, 0, 1], FULL);
    b.tick();
    assert_eq!(b.sample([1, 0, 1]), Some(FULL / 2));
}

#[test]
fn the_lowest_layer_can_spread_in_a_tall_empty_box() {
    let mut b = box_of(1, 3);
    b.pour([0, 0, 2], FULL);
    assert_eq!(b.tick().slid, u64::from((FULL - FULL * 55 / 100) / 2));
}
