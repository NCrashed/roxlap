use super::*;

const SOURCE: Pos = [0, -5, 0];
const WEST: Pos = [-6, 0, 0];
const EAST: Pos = [6, 0, 0];
const TAPS: [Pos; 3] = [SOURCE, WEST, EAST];
const MIN: Pos = [-6, -5, 0];
const MAX: Pos = [6, 3, 0];

fn wet(w: &mut FluidWorld, p: Pos) {
    assert!(w.set_open(p, true));
    w.add(p, Species::Water, FULL);
}
fn column(w: &mut FluidWorld, [x, y, z]: Pos, depth: i32) {
    for h in 1..=16 {
        let p = [x, y, z - h];
        w.set_open(p, true);
        if h <= depth {
            wet(w, p);
        }
    }
}

fn tee() -> FluidWorld {
    let mut w = FluidWorld::default();
    for x in -6..=6 {
        wet(&mut w, [x, 0, 0]);
    }
    for y in -5..0 {
        wet(&mut w, [0, y, 0]);
    }
    for port in TAPS {
        column(&mut w, port, if port == SOURCE { 12 } else { 0 });
    }
    w
}

#[test]
fn one_stem_shares_half_a_cell_fairly_and_then_sleeps() {
    let mut w = tee();
    assert!(w.add_pressure_network(MIN, MAX, &TAPS));
    let mass = w.inventory();
    assert_eq!(w.tick().pressure, u64::from(FULL / 2));
    assert_eq!(w.depth(WEST), Some(1.25));
    assert_eq!(w.depth(EAST), Some(1.25));
    assert_eq!(w.depth(SOURCE), Some(12.5));
    for _ in 0..180 {
        w.tick();
        assert_eq!(w.inventory(), mass);
        assert!((w.depth(WEST).unwrap() - w.depth(EAST).unwrap()).abs() < 0.001);
    }
    for p in TAPS {
        assert!((w.depth(p).unwrap() - 5.).abs() < 0.0001);
    }
    assert_eq!(w.tick(), FlowStats::default());
}

fn network() -> FluidWorld {
    let mut w = tee();
    assert!(w.add_pressure_network(MIN, MAX, &TAPS));
    w
}

#[test]
fn closing_the_only_path_seals_it_until_the_bypass_is_excavated() {
    let mut w = network();
    assert!(w.set_gate([0, -1, 0], [0, 0, 0], false));
    assert_eq!(w.tick().pressure, 0);
    for y in -3..0 {
        wet(&mut w, [1, y, 0]);
    }
    assert!(w.tick().pressure > 0);
    let at = w.depth(EAST);
    w.park([0, -1, 0]).unwrap();
    assert_eq!(w.tick().pressure, 0);
    assert_eq!(w.depth(EAST), at);
    w.unpark([0, -1, 0]).unwrap();
    assert!(w.tick().pressure > 0);
    assert!(w.set_gate([1, -1, 0], [1, 0, 0], false));
    let before = w.depth(SOURCE);
    w.tick();
    assert_eq!(w.depth(SOURCE), before);
    assert!(w.set_gate([0, -1, 0], [0, 0, 0], true));
    assert!(w.tick().pressure > 0);
    assert!(w.set_gate([1, -1, 0], [1, 0, 0], true));
    assert_eq!(w.tick().pressure, u64::from(FULL / 2));
}

#[test]
fn two_disjoint_pipes_in_one_page_do_not_share_supply() {
    let mut w = FluidWorld::default();
    let mut taps = vec![];
    for y in [2, 5] {
        for x in 0..=9 {
            wet(&mut w, [x, y, 9]);
        }
        for x in [0, 9] {
            let p = [x, y, 9];
            column(&mut w, p, if x == 0 { 6 } else { 0 });
            taps.push(p);
        }
    }
    assert!(w.add_pressure_network([0, 2, 9], [9, 5, 9], &taps));
    assert_eq!(w.tick().pressure, u64::from(FULL));
    assert!(w.set_gate([3, 5, 9], [4, 5, 9], false));
    assert_eq!(w.tick().pressure, u64::from(FULL / 2));
    assert_eq!(w.depth(taps[1]), Some(2.));
    assert_eq!(w.depth(taps[3]), Some(1.5));
}

#[test]
fn dry_paths_only_prime_to_the_first_deficit_and_reject_gas_locks() {
    let mut w = network();
    let dry = [0, -3, 0];
    w.take(dry, Species::Water, FULL);
    let mass = w.inventory();
    w.tick();
    assert_eq!(w.depth(WEST), Some(1.));
    assert_eq!(w.depth(EAST), Some(1.));
    for _ in 0..220 {
        w.tick();
    }
    assert_eq!(mass, w.inventory());
    assert!(w.depth(EAST).unwrap() > 4.);
    let mut w = network();
    w.add([-6, 0, -1], Species::Smoke, FULL);
    w.set_gate([-6, 0, -1], [-6, 0, -2], false);
    w.tick();
    assert_eq!(w.depth(WEST), Some(1.));
    assert_eq!(w.depth(EAST), Some(1.5));
}

#[test]
fn replay_rebuilds_routes_and_preserves_heat_and_tick_order() {
    let mut w = network();
    let mut hot = HeatStore::at(FULL * 12, 160).unwrap();
    w.contact([0, -5, -12], &mut hot, 80 * FULL);
    let energy = w.total_energy();
    let mass = w.inventory();
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("network.rxf");
    for _ in 0..5 {
        w.tick();
    }
    w.checkpoint(&file, 14, b"network").unwrap();
    let (mut other, attachment) = FluidWorld::load(&file, 0, 14).unwrap();
    assert_eq!(attachment, b"network");
    for t in 0..80 {
        if t == 5 || t == 31 {
            for world in [&mut w, &mut other] {
                world.set_gate([-2, 0, 0], [-1, 0, 0], t == 31);
            }
        }
        assert_eq!(w.tick(), other.tick());
        assert_eq!(other.total_energy(), energy);
        assert_eq!(other.inventory(), mass);
        for p in TAPS {
            assert_eq!(w.depth(p), other.depth(p));
        }
    }
    let file2 = dir.path().join("copy.rxf");
    w.checkpoint(&file, 14, b"").unwrap();
    other.checkpoint(&file2, 14, b"").unwrap();
    assert_eq!(std::fs::read(file).unwrap(), std::fs::read(file2).unwrap());
}

#[test]
fn same_results_under_single_unit_worker_slices_and_reversed_tap_order() {
    use std::num::NonZeroUsize;
    let mut w = tee();
    assert!(w.add_pressure_network(MIN, MAX, &[EAST, SOURCE, WEST]));
    let mut worker = FlowWorker::spawn(network(), NonZeroUsize::MIN, |_, ()| (true, ())).unwrap();
    let mut view = BTreeMap::new();
    for _ in 0..30 {
        worker.submit(()).unwrap();
        let stats = w.tick();
        let frame = worker.wait().unwrap();
        assert_eq!(stats, frame.stats);
        assert_eq!(w.tick_number(), frame.tick);
        frame.apply_to(&mut view);
        for [x, y, z] in TAPS {
            for h in 0..=12 {
                let p = [x, y, z - h];
                assert_eq!(w.sample(p), view[&address(p).0].sample(p));
            }
        }
    }
}

#[test]
fn bad_or_overlapping_domains_do_not_install() {
    let mut w = FluidWorld::default();
    for max in [
        [-8, 3, 0],
        [6, -6, 0],
        [6, 3, 1],
        [190, 5, 0],
        [i32::MAX, i32::MAX, 0],
    ] {
        assert!(!w.add_pressure_network(MIN, max, &TAPS));
    }
    for taps in [
        vec![EAST],
        vec![WEST, WEST],
        vec![WEST, [4, 0, 1]],
        vec![EAST, [7, 0, 0]],
        vec![EAST, [5, 4, 0]],
    ] {
        assert!(!w.add_pressure_network(MIN, MAX, &taps));
    }
    assert!(w.add_pressure_network(MIN, MAX, &TAPS));
    assert!(!w.add_pressure_network(MIN, MAX, &TAPS));
    assert!(!w.add_pipe(&[EAST, [7, 0, 0]]));
    assert!(w.add_pipe(&[[7, 0, 0], [8, 0, 0]]));
    assert!(!w.add_pressure_network([7, 0, 0], [8, 0, 0], &[[7, 0, 0], [8, 0, 0]]));
    assert!(w.add_pressure_network([9, 0, 0], [1032, 0, 0], &[[9, 0, 0], [10, 0, 0]]));
}

#[test]
fn empty_gallery_fills_without_spending_the_same_face_twice() {
    let mut w = network();
    for x in -6..=6 {
        w.take([x, 0, 0], Species::Water, FULL);
    }
    for y in -4..0 {
        w.take([0, y, 0], Species::Water, FULL);
    }
    for h in 1..=16 {
        wet(&mut w, [0, -5, -h]);
    }
    // Add enough water to fill both halves and both risers.
    for h in 17..=26 {
        wet(&mut w, [0, -5, -h]);
    }
    let mass = w.inventory();
    let mut local = 0;
    let stats = w.tick_with_flow(|a, _, q| {
        if a == SOURCE {
            local += q;
        }
    });
    assert_eq!(local, FULL / 2);
    assert_eq!(stats.pressure, u64::from(FULL / 2));
    assert_eq!(w.sample(SOURCE).unwrap().water, FULL);
    assert_eq!(w.sample([0, -4, 0]).unwrap().water, FULL / 2);
    assert_eq!(w.depth(WEST), Some(0.));
    for _ in 0..500 {
        w.tick();
    }
    assert_eq!(w.inventory(), mass);
    assert!(w.depth(WEST).unwrap() > 3.);
    assert_eq!(w.tick(), FlowStats::default());
}

#[test]
fn meter_tracks_direction_and_only_charges_the_shared_stem_once() {
    let mut w = network();
    let mut faces = BTreeMap::<(Pos, Pos), u32>::new();
    let stats = w.tick_with_pressure(|a, b, q| *faces.entry((a, b)).or_default() += q);
    assert_eq!(faces.len(), 17);
    assert_eq!(u64::from(faces[&(SOURCE, [0, -4, 0])]), stats.pressure);
    assert_eq!(faces[&([0; 3], [-1, 0, 0])], FULL / 4);
    assert_eq!(faces[&([0; 3], [1, 0, 0])], FULL / 4);
    w.set_gate([0; 3], [1, 0, 0], false);
    faces.clear();
    w.tick_with_pressure(|a, b, q| *faces.entry((a, b)).or_default() += q);
    assert_eq!(faces.len(), 11);
    assert_eq!(faces[&([0; 3], [-1, 0, 0])], FULL / 2);
    assert!(faces.keys().all(|(a, b)| a[0] <= 0 && b[0] <= 0));
}

#[test]
fn one_cell_wide_networks_share_no_boundary_and_support_reverse_flow() {
    let a = [2, -1, 4];
    let b = [2, 2, 4];
    let mut w = FluidWorld::default();
    for y in -1..=2 {
        wet(&mut w, [2, y, 4]);
    }
    column(&mut w, a, 0);
    column(&mut w, b, 0);
    assert!(w.add_pressure_network(a, b, &[a, b]));
    for (lo, hi) in [
        ([2, 2, 4], [4, 2, 4]),
        ([2, -2, 4], [2, -1, 4]),
        ([0, 2, 4], [2, 4, 4]),
    ] {
        assert!(!w.add_pressure_network(lo, hi, &[lo, hi]));
    }
    let top = [2, 2, 3];
    w.add(top, Species::Water, 2);
    let mut path = vec![];
    assert_eq!(
        w.tick_with_pressure(|a, b, q| path.push((a, b, q)))
            .pressure,
        1
    );
    assert_eq!(
        path,
        vec![
            (b, [2, 1, 4], 1),
            ([2, 1, 4], [2, 0, 4], 1),
            ([2, 0, 4], a, 1)
        ]
    );
    assert_eq!(w.tick().pressure, 0);
    w.add(top, Species::Water, FULL - 1);
    w.set_gate(a, [2, -1, 3], false);
    assert_eq!(w.tick().pressure, 0);
    w.set_gate(a, [2, -1, 3], true);
    assert_eq!(w.tick().pressure, u64::from(FULL / 2 - 1));
}

#[test]
fn only_the_highest_difference_drives_a_conflicting_middle_port() {
    let mut w = network();
    column(&mut w, WEST, 4);
    let mut activity = vec![];
    w.tick_with_pressure(|a, b, q| activity.push((a, b, q)));
    assert_eq!(w.depth(WEST), Some(5.25));
    assert_eq!(w.depth(EAST), Some(1.25));
    assert!(activity.iter().all(|(a, b, _)| a[0].abs() <= b[0].abs()));
}

#[test]
fn one_quantum_shortage_is_paid_before_branch_flow_and_does_not_repeat() {
    let mut w = network();
    w.take([0, -3, 0], Species::Water, 1);
    let mut sent = 0;
    let stats = w.tick_with_pressure(|a, _, q| {
        if a == SOURCE {
            sent += q;
        }
    });
    assert_eq!(sent, FULL / 2);
    assert_eq!(stats.pressure, u64::from(sent));
    assert_eq!(w.sample([0, -3, 0]).unwrap().water, FULL);
    assert_eq!(w.tick().pressure, u64::from(FULL / 2));
}

#[test]
fn a_local_vertical_fall_spends_the_riser_before_branches_can_draw() {
    let mut w = network();
    w.take(SOURCE, Species::Water, FULL / 4);
    let mut vertical = 0;
    let stats = w.tick_with_flow(|_, to, n| {
        if to == SOURCE {
            vertical += n;
        }
    });
    assert_eq!(vertical, FULL / 4);
    assert_eq!(stats.pressure, u64::from(FULL / 4));
    assert_eq!(w.depth(WEST), Some(1.125));
    assert_eq!(w.depth(EAST), Some(1.125));
}

#[test]
fn constant_saturation_reuses_routes_while_a_remote_page_keeps_running() {
    let mut w = network();
    let step = |w: &mut FluidWorld| {
        let mut units = 0;
        w.run(&mut |_, _, _| {}, &mut || units += 1, None);
        units
    };
    let first = step(&mut w);
    let repeat = step(&mut w);
    assert!(first >= repeat + TAPS.len());
    for _ in 0..200 {
        w.tick();
    }
    let mut other = FluidWorld::default();
    for world in [&mut w, &mut other] {
        wet(world, [8, 40, -5]);
    }
    assert_eq!(step(&mut w), step(&mut other) + 1);
}

#[test]
fn a_partial_arm_stops_at_trapped_gas_before_the_far_riser() {
    let mut w = network();
    let at = [-3, 0, 0];
    w.take(at, Species::Water, 1);
    w.add(at, Species::Smoke, 1);
    w.tick();
    assert_eq!(w.depth(WEST), Some(1.));
    assert_eq!(w.depth(EAST), Some(1.5));
    w.take(at, Species::Smoke, 1);
    for _ in 0..5 {
        w.tick();
    }
    assert!(w.depth(WEST).unwrap() > 1.);
}

#[test]
fn pressure_is_bounded_by_path_length_in_both_directions() {
    for x in [0, 63] {
        let mut w = FluidWorld::default();
        for i in 0..=63 {
            wet(&mut w, [i, 0, 0]);
        }
        let a = [0; 3];
        let b = [63, 0, 0];
        column(&mut w, a, 0);
        column(&mut w, b, 0);
        assert!(w.add_pressure_network(a, b, &[a, b]));
        w.add([x, 0, -1], Species::Water, 650);
        assert_eq!(w.tick().pressure, 80);
    }
}

#[test]
fn branch_budgets_span_partial_layers_without_bypassing_vertical_stops() {
    let mut w = network();
    w.take([0, -5, -12], Species::Water, FULL - 2);
    w.add([-6, 0, -1], Species::Water, FULL - 1);
    w.add([6, 0, -1], Species::Water, FULL - 1);
    w.set_gate([6, 0, -1], [6, 0, -2], false);
    let mass = w.inventory();
    let top = w.depth(SOURCE).unwrap();
    let mut paid = 0;
    let stats = w.tick_with_pressure(|a, _, q| {
        if a == SOURCE {
            paid += q;
        }
    });
    assert_eq!(u64::from(paid), stats.pressure);
    assert!(paid >= FULL / 4);
    assert_eq!(w.depth(EAST), Some(2.));
    assert_eq!(
        w.depth(SOURCE),
        Some(top - f64::from(paid) / f64::from(FULL))
    );
    assert_eq!(w.inventory(), mass);
}

#[test]
fn nearly_equal_tanks_share_a_two_quantum_difference_without_overshoot() {
    let mut w = network();
    for h in 1..=12 {
        w.take([0, -5, -h], Species::Water, FULL);
    }
    w.add([0, -5, -1], Species::Water, 2);
    let mut readings = vec![];
    let stats = w.tick_with_pressure(|a, b, n| readings.push((a, b, n)));
    assert_eq!(stats.pressure, 1);
    assert_eq!(readings.len(), 11);
    assert!(readings.iter().all(|&(_, _, n)| n == 1));
    assert_eq!(w.tick().pressure, 0);
}

#[test]
fn a_riser_cannot_force_water_through_trapped_gas() {
    let mut w = network();
    w.add([-6, 0, -1], Species::Water, FULL - 2);
    w.add([-6, 0, -1], Species::Smoke, 1);
    w.set_gate(EAST, [6, 0, -1], false);
    w.set_gate([-6, 0, -1], [-6, 0, -2], false);
    assert_eq!(w.tick().pressure, 1);
    assert_eq!(w.tick().pressure, 0);
    assert_eq!(w.sample([-6, 0, -2]).unwrap().water, 0);
}

#[test]
fn a_shared_channel_cannot_reuse_capacity_spent_on_priming() {
    let mut w = network();
    // Spread the deficit along the stem so both priming and through flow use it.
    for y in -4..=-1 {
        w.take([0, y, 0], Species::Water, FULL / 8);
    }
    let mass = w.inventory();
    let mut peak = 0;
    for _ in 0..8 {
        let mut stem = 0;
        w.tick_with_pressure(|a, b, q| {
            if a == [0, -4, 0] && b == [0, -3, 0] {
                stem += q;
            }
        });
        peak = peak.max(stem);
        assert_eq!(w.inventory(), mass);
    }
    assert_eq!(peak, FULL / 2);
}

#[test]
fn a_fluid_record_embeds_in_a_larger_save_with_the_same_tick_and_gates() {
    let mut w = network();
    w.tick();
    w.set_gate(WEST, [-5, 0, 0], false);
    let mut record = Vec::new();
    w.write_checkpoint(&mut record, 77, b"sluice").unwrap();
    let scratch = tempfile::tempdir().unwrap();
    let (mut restored, tag) =
        FluidWorld::read_checkpoint(record.as_slice(), 0, 77, scratch.path()).unwrap();
    assert_eq!(tag, b"sluice");
    assert_eq!(w.tick_number(), restored.tick_number());
    assert_eq!(w.tick(), restored.tick());
    assert!(!restored.connected(WEST, [-5, 0, 0]));
    record.push(0);
    assert!(FluidWorld::read_checkpoint(record.as_slice(), 0, 77, scratch.path()).is_err());
}

fn tee_floor() -> impl DoubleEndedIterator<Item = Pos> {
    (-5..0)
        .map(|y| [0, y, 0])
        .chain((-6..=6).map(|x| [x, 0, 0]))
}

#[test]
fn discovered_tee_shares_the_inlet_and_reallocates_when_a_valve_closes() {
    let mut w = tee();
    let mass = w.inventory();
    let report = w.rebuild_passages(tee_floor().rev().chain(tee_floor()));
    assert_eq!((report.pipes, report.networks, report.skipped), (0, 1, 0));
    assert_eq!(w.tick().pressure, u64::from(FULL / 2));
    assert_eq!(w.depth(WEST), Some(1.25));
    assert_eq!(w.depth(EAST), Some(1.25));
    assert!(w.set_gate([0, 0, 0], [1, 0, 0], false));
    assert_eq!(w.tick().pressure, u64::from(FULL / 2));
    assert_eq!(w.depth(WEST), Some(1.75));
    assert_eq!(w.depth(EAST), Some(1.25));
    assert_eq!(w.inventory(), mass);
}

#[test]
fn a_wide_bend_uses_only_surveyed_lanes_even_after_reload() {
    let mut w = tee();
    let bypass = (-3..0).map(|y| [1, y, 0]);
    for p in bypass.clone() {
        wet(&mut w, p);
    }
    assert!(w.set_gate([0, -1, 0], [0, 0, 0], false));
    let mass = w.inventory();
    assert_eq!(w.rebuild_passages(tee_floor()).networks, 1);
    assert_eq!(w.tick().pressure, 0);
    assert!(w.add_pressure_network([30, 0, 0], [31, 0, 0], &[[30, 0, 0], [31, 0, 0]]));
    let mut bytes = Vec::new();
    w.write_checkpoint(&mut bytes, 42, &[]).unwrap();
    let (mut resumed, _) =
        FluidWorld::read_checkpoint(bytes.as_slice(), 0, 42, std::env::temp_dir()).unwrap();
    assert_eq!(resumed.tick().pressure, 0);
    assert_eq!(
        resumed.rebuild_passages(tee_floor().chain(bypass)).networks,
        1
    );
    assert!(resumed.tick().pressure > 0);
    assert_eq!(resumed.inventory(), mass);
    resumed.rebuild_passages([]);
    assert_eq!(resumed.tick().pressure, 0);
    assert!(!resumed.add_pipe(&[[30, 0, 0], [31, 0, 0]]));
}

#[test]
fn the_survey_reserves_only_the_tee_inside_its_bounding_box() {
    // The small rectangle fits beside the stem. Touching the stem itself
    // would give two solvers authority over the same pressure column.
    let pocket = [[2, -4, 0], [4, -4, 0]];
    let across = [[-1, -3, 0], [1, -3, 0]];
    for manual_first in [false, true] {
        let mut w = tee();
        if manual_first {
            assert!(w.add_pressure_network(pocket[0], pocket[1], &pocket));
        }
        let report = w.rebuild_passages(tee_floor());
        assert_eq!((report.networks, report.skipped), (1, 0));
        if !manual_first {
            assert!(w.add_pressure_network(pocket[0], pocket[1], &pocket));
        }
        assert!(!w.add_pressure_network(across[0], across[1], &across));
        assert_eq!(w.tick().pressure, u64::from(FULL / 2));
    }
}
