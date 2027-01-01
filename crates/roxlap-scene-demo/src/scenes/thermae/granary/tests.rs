use super::bin::*;
use roxlap_fluids::granular::{Bulk, FULL};

fn run(b: &mut Bin, ticks: usize) {
    for _ in 0..ticks {
        b.step();
    }
    assert_eq!(b.bed.inventory(), b.initial);
    assert_eq!(b.read.bin + b.read.cart + b.read.loose, b.initial);
}

#[test]
fn shut_meter_and_weigh_the_catch() {
    for bulk in [Bulk::Wheat, Bulk::Sand] {
        let mut b = Bin::new(bulk);
        run(&mut b, 5);
        assert_eq!(b.initial, b.read.bin);
        b.toggle_gate();
        run(&mut b, 24);
        assert!(b.read.cart > 0);
        assert!(b.read.loose > 0);
        b.toggle_gate();
        run(&mut b, 20);
        assert_eq!(b.gate, 0);
        let held = b.read.bin;
        run(&mut b, 120);
        assert_eq!(b.read.bin, held);
        assert_eq!(b.read.cart, b.initial - held);
        assert!(b.bed.is_sleeping());
        b.toggle_tip();
        for _ in 0..180 {
            run(&mut b, 1);
            let leaked = b
                .bed
                .occupied()
                .find(|([x, y, z], _)| x.abs() <= 8 && y.abs() <= 6 && *z > deck(*y, b.tip));
            assert_eq!(leaked, None, "{bulk:?}, tick {}, tilt {}", b.tick, b.tip);
        }
        assert_eq!(b.tip, TILT);
        assert_eq!(b.read.bin, held);
        let beyond: u64 = b
            .bed
            .occupied()
            .filter(|([_, y, z], _)| *y > 6 && *z > SILL)
            .map(|(_, q)| u64::from(q))
            .sum();
        assert!(
            beyond > (b.initial - held) * 9 / 10,
            "only {beyond} of {} went over the edge",
            b.initial - held
        );
        eprintln!(
            "{bulk:?} caught {:.2}kg, past the lip {:.2}kg, still on deck {:.2}kg",
            b.kg(b.initial - held),
            b.kg(beyond),
            b.kg(b.read.cart)
        );
    }
}

#[test]
fn high_breach_stays_dry_low_breach_fans_outside_the_cart() {
    let mut b = Bin::new(Bulk::Wheat);
    b.drill(0, -39);
    run(&mut b, 50);
    assert_eq!(b.read.bin, b.initial);
    b.drill(3, -23);
    run(&mut b, 150);
    assert!(b.read.loose > 10 * u64::from(FULL));
    let span = b
        .bed
        .occupied()
        .filter(|([_, y, z], _)| *z == -1 && *y > 9)
        .map(|([x, _, _], _)| x)
        .collect::<std::collections::BTreeSet<_>>();
    assert!(span.len() >= 6, "{span:?}");
}

#[test]
fn the_hatch_opens_by_three_voxels_every_third_tick() {
    let mut b = Bin::new(Bulk::Wheat);
    assert_eq!(b.bed.sample([0, 0, -5]), Some(0));
    assert_eq!((b.face, b.revision, b.tick), (0, 0, 0));
    assert!(!b.broken && !b.jammed);
    assert_eq!(b.initial, 19 * 13 * 15 * u64::from(FULL));
    let expected = b.bulk.loads([2.375, 1.625], b.kg(b.initial));
    assert_eq!(b.read.loads, expected);
    assert_eq!(b.bed.sample([0, 8, -20]), Some(0));
    assert_eq!(b.bed.sample([0, 9, -20]), Some(0));
    assert_eq!(b.bed.sample([0, 10, -20]), None);
    assert_eq!(b.bed.sample([0, 0, 0]), None);
    b.toggle_gate();
    run(&mut b, 3);
    assert_eq!(b.tick, 3);
    assert_eq!(b.gate, 1);
    assert!(b.revision > 0);
    for y in -1..=1 {
        assert_eq!(b.bed.sample([-2, y, -20]), Some(FULL));
        assert_eq!(b.bed.sample([-1, y, -20]), None);
    }
    assert_eq!(b.read.loose, 3 * u64::from(FULL));
    assert_eq!(b.read.ground, 0);
    assert_eq!(b.read.cart, 0);
    b.toggle_gate();
    run(&mut b, 3);
    assert_eq!(b.gate, 0);
    assert!(!b.jammed);
}

#[test]
fn cuts_follow_the_selected_voxels_and_a_broken_door_can_open_only_once() {
    let mut b = Bin::new(Bulk::Sand);
    b.drill(4, -33);
    assert_eq!(b.face, 1);
    assert_eq!(b.bed.sample([6, FRONT, -32]), Some(0));
    assert_eq!(b.bed.sample([6, FRONT, -31]), None);
    assert_eq!(b.bed.sample([-4, FRONT, -33]), None);
    b.drill(4, -33);
    assert_eq!(b.face, 1);
    b.fail();
    assert!(b.broken);
    assert_eq!(b.face, 2);
    for p in panel().filter(|p| p[2] >= -30) {
        assert_eq!(b.bed.sample(p).is_some(), p[0].abs() <= 6);
    }
    assert_eq!(b.bed.sample([0, FRONT, -31]), None);
    run(&mut b, 160);
    assert!(b.read.ground > u64::from(FULL) * 100);
    assert!(b.read.loose >= b.read.ground);
}

#[test]
fn the_wagon_tips_about_its_front_edge_and_can_be_lowered() {
    let mut b = Bin::new(Bulk::Wheat);
    b.toggle_tip();
    run(&mut b, 37);
    assert_eq!((deck(-6, b.tip), deck(6, b.tip)), (-16, -4));
    assert_eq!(b.bed.sample([0, -6, -19]), None);
    assert_eq!(b.bed.sample([0, 6, -6]), Some(0));
    // The guard reaches the paving but leaves the space behind it open.
    for x in -8..=8 {
        for z in -3..0 {
            assert_eq!(b.bed.sample([x, 6, z]), None);
        }
    }
    for x in [-8, 8] {
        assert_eq!(b.bed.sample([x, 3, -3]), None);
        assert_eq!(b.bed.sample([x, 3, -4]), Some(0));
        assert_eq!(b.bed.sample([x, 2, -3]), Some(0));
    }
    assert_eq!(b.bed.sample([0, 0, -4]), Some(0));
    b.toggle_tip();
    run(&mut b, 40);
    assert_eq!(b.tip, 0);
    assert_eq!(b.bed.sample([0, 6, -6]), None);
    assert!(!b.jammed);
}

#[test]
fn the_charge_has_to_land_before_an_impact_and_idle_time_is_silent() {
    let mut b = Bin::new(Bulk::Sand);
    run(&mut b, 6);
    assert_eq!(b.flow, Flow::default());
    b.toggle_gate();
    run(&mut b, 3);
    assert_eq!(b.flow.out, 3 * u64::from(FULL));
    assert_eq!(b.flow.floor + b.flow.tray, 0);
    run(&mut b, 15);
    assert!(b.flow.tray > 0);
    b.toggle_gate();
    run(&mut b, 120);
    assert_eq!(b.flow, Flow::default());
}

#[test]
fn the_actuator_retries_a_jammed_gate_without_losing_grain() {
    let mut b = Bin::new(Bulk::Wheat);
    b.toggle_gate();
    run(&mut b, 3);
    for y in -1..=1 {
        for z in -19..=-5 {
            b.bed.pour([-2, y, z], FULL);
        }
    }
    for z in -40..-35 {
        for y in -6..=6 {
            for x in -9..=9 {
                b.bed.pour([x, y, z], FULL);
            }
        }
    }
    // Seal the full throat on both sides, then release the upper plug.
    for y in -1..=1 {
        b.bed.gate([-2, y, -21], false);
        b.bed.gate([-2, y, -20], false);
    }
    b.initial = b.bed.inventory();
    b.toggle_gate();
    run(&mut b, 3);
    assert!(b.jammed);
    assert_eq!(b.gate, 1);
    for y in -1..=1 {
        b.bed.gate([-2, y, -20], true);
    }
    run(&mut b, 6);
    assert!(!b.jammed);
    assert_eq!(b.gate, 0);
}

#[test]
fn the_chute_lip_and_the_inside_of_the_door_are_separate_volumes() {
    let mut b = Bin::new(Bulk::Wheat);
    assert_eq!(b.bed.sample([2, FRONT, SILL]), None);
    b.drill(4, -33);
    assert_eq!(b.cut_at, [8., 65.]);
    let q = b.bed.take([0, 0, -35], FULL);
    assert_eq!(b.bed.pour([4, FRONT, -33], q), FULL);
    b.bed.gate([4, FRONT, -33], false);
    b.step();
    assert!(b.read.bin < b.initial);
}

#[test]
fn ground_resting_on_ground_counts_but_a_jet_above_an_air_gap_does_not() {
    let mut b = Bin::new(Bulk::Wheat);
    b.bed = roxlap_fluids::granular::Bed::new((-9..0).map(|z| [10, 14, z]));
    for z in [-1, -2, -3, -9] {
        b.bed.pour([10, 14, z], FULL);
    }
    b.step();
    assert_eq!(b.read.ground, 3 * u64::from(FULL));
    assert_eq!(b.read.loose, 4 * u64::from(FULL));
    assert_eq!(b.flow.floor, b.read.ground);
}

#[test]
fn the_scale_includes_load_resting_on_either_rail() {
    let mut b = Bin::new(Bulk::Wheat);
    b.bed = roxlap_fluids::granular::Bed::new([[8, 0, -8], [0, 6, -8], [9, 0, -8], [0, 7, -8]]);
    for p in [[8, 0, -8], [0, 6, -8], [9, 0, -8], [0, 7, -8]] {
        b.bed.pour(p, FULL);
    }
    b.step();
    assert_eq!(b.read.cart, 2 * u64::from(FULL));
}
