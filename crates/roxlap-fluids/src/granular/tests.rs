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

#[test]
fn moving_shutter_reserves_space_or_stays_put() {
    let [a, b, c, d] = [0, 1, 2, 3].map(|x| [x, 0, 0]);
    let mut bed = Bed::new([a, b, c, d]);
    bed.pour(a, FULL);
    bed.pour(b, 12);
    bed.pour(c, FULL - 10);
    assert_eq!(bed.move_solid([], [b, d], 12), Err(Jam::Trapped));
    assert_eq!(bed.sample(c), Some(FULL - 10));
    assert_eq!(bed.sample(b), Some(12));
    assert_eq!(bed.move_solid([], [b], 0), Err(Jam::Budget));
    assert_eq!(bed.move_solid([], [b], 12), Ok(12));
    assert_eq!(bed.sample(b), None);
    assert_eq!(bed.sample(c), Some(FULL));
    assert_eq!(bed.sample(d), Some(2));
    // A sliding wall cannot swap places with trapped material.
    assert_eq!(bed.move_solid([b], [a], 12), Err(Jam::Trapped));
    assert_eq!(bed.sample(a), Some(FULL));
    assert_eq!(bed.move_solid([b], [[7, 0, 0]], 12), Err(Jam::Outside));
    assert_eq!(bed.sample(b), None);
    assert_eq!(bed.inventory(), 2 * u64::from(FULL) + 2);
}

#[test]
fn shutters_survive_wall_edits_and_block_displacement() {
    let top = [0, 0, 0];
    let bottom = [0, 0, 1];
    let mut bed = Bed::new([top, bottom]);
    bed.gate(top, false);
    bed.pour(top, 44);
    assert_eq!(bed.move_solid([], [top], 4), Err(Jam::Trapped));
    bed.move_solid([], [bottom], 0).unwrap();
    bed.move_solid([bottom], [], 0).unwrap();
    assert_eq!(bed.tick().fallen, 0);
    bed.gate(top, true);
    assert_eq!(bed.tick().fallen, 44);
}

#[test]
fn screening_transfers_load_to_the_walls_and_balances_opposing_heads() {
    let grain = Bulk::Wheat;
    let mass = grain.kg(8 * FULL as u64, 0.5);
    assert_eq!(mass, 760.);
    let loads = grain.loads([1., 2.], mass);
    assert!(loads.floor_n > 0. && loads.floor_n < mass * 9.81);
    assert!((loads.floor_n + loads.friction_n - mass * 9.81).abs() < 1e-8);
    assert!(loads.front_n > 0.);
    let tall = grain.loads([1., 2.], mass * 200.);
    assert!(tall.floor_n < loads.floor_n * 10.);
    assert!(tall.front_n > loads.front_n * 200.);
    assert_eq!(grain.loads([1., 2.], 0.), Loads::default());
    assert_eq!(grain.loads([0., 2.], mass), Loads::default());
    assert!(Bulk::Sand.kg(FULL as u64, 0.5) > mass / 8.);
}

#[test]
fn changing_material_releases_a_previously_stable_heap() {
    let a = [0, 0, 0];
    let b = [1, 0, 0];
    let mut bed = Bed::new([a, b]);
    bed.pour(a, FULL * 6 / 10);
    assert_eq!(bed.tick().slid, 0);
    bed.set_material(Bulk::Wheat);
    assert_eq!(
        bed.tick().slid,
        ((FULL * 6 / 10 - FULL * 42 / 100) / 2).into()
    );
    assert_eq!(bed.move_solid([b], [], 3), Err(Jam::Outside));
}

#[test]
fn loads_for_a_three_by_one_and_a_half_metre_bin_filled_two_metres_deep() {
    for (bulk, kg, floor, front) in [
        (Bulk::Sand, 14400., 94751.665, 31008.224),
        (Bulk::Wheat, 6840., 48256.182, 17946.874),
    ] {
        let f = bulk.loads([3., 1.5], kg);
        assert!((f.floor_n - floor).abs() < 0.001);
        assert!((f.front_n - front).abs() < 0.001);
    }
}

#[test]
fn moving_a_boundary_reconnects_every_face_and_corner() {
    for d in [
        [1, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [0, -1, 0],
        [0, 0, 1],
        [0, 0, -1],
    ] {
        let p = [0; 3];
        let mut b = Bed::new([p, d]);
        b.pour(p, 42);
        assert_eq!(b.move_solid([], [p], 1), Ok(42));
        assert_eq!(b.sample(d), Some(42));
    }
    for x in [-1, 1] {
        for y in [-1, 1] {
            let from = [x, y, 0];
            let to = [0; 3];
            let mut b = Bed::new([from, [x, 0, 0], [0, y, 0], to]);
            b.move_solid([], [to], 0).unwrap();
            for p in [from, [x, 0, 0], [0, y, 0]] {
                b.pour(p, FULL);
            }
            assert_eq!(b.tick().slid, 0);
            b.move_solid([to], [], 0).unwrap();
            assert!(b.tick().slid > 0);
            assert!(b.sample(from).unwrap() < FULL);
        }
    }
}

#[test]
fn a_reopened_floor_wakes_the_column_in_both_directions() {
    for flip in [false, true] {
        let mut b = box_of(0, 2);
        if flip {
            b.flip();
        }
        let [a, z] = if flip { [1, 0] } else { [0, 1] };
        let p = [0, 0, z];
        b.move_solid([], [p], 0).unwrap();
        b.pour([0, 0, a], FULL);
        assert_eq!(b.tick().fallen, 0);
        b.move_solid([p], [], 0).unwrap();
        assert_eq!(b.tick().fallen, FULL.into());
        b.gate([0, 0, 0], false);
        b.move_solid([], [[0, 0, a]], 0).unwrap();
        b.move_solid([[0, 0, a]], [], 0).unwrap();
        b.flip();
        assert_eq!(b.tick().fallen, 0);
    }
}

#[test]
fn simultaneous_closures_cannot_book_the_same_space_twice() {
    let a = [0, 0, 0];
    let b = [1, 0, 0];
    let c = [2, 0, 0];
    let mut bed = Bed::new([a, b, c, [0, 0, 1]]);
    bed.gate(a, false);
    bed.pour(a, FULL);
    bed.pour(c, 1);
    assert_eq!(bed.move_solid([], [a, c], 8), Err(Jam::Trapped));
    bed.take(a, 1);
    assert_eq!(bed.move_solid([], [a, c], 8), Ok(FULL.into()));
    assert_eq!(bed.sample(b), Some(FULL));
}

#[test]
fn a_moving_piston_pushes_a_packed_column_ahead_in_either_direction() {
    for step in [-1, 1] {
        let [old, next, full, gap] = [0, 1, 2, 3].map(|z| [0, 0, z * step]);
        let mut bed = Bed::new([old, next, full, gap]);
        bed.move_solid([], [old], 0).unwrap();
        bed.pour(next, FULL - 17);
        bed.pour(full, FULL);
        assert_eq!(bed.move_solid([old], [next], 1), Err(Jam::Budget));
        assert_eq!(bed.sample(old), None);
        assert_eq!(bed.sample(next), Some(FULL - 17));
        assert_eq!(bed.move_solid([old], [next], 2), Ok(u64::from(FULL - 17)));
        assert_eq!(bed.sample(old), Some(0));
        assert_eq!(bed.sample(next), None);
        assert_eq!(bed.sample(full), Some(FULL));
        assert_eq!(bed.sample(gap), Some(FULL - 17));
        assert_eq!(bed.inventory(), u64::from(2 * FULL - 17));
    }
}
