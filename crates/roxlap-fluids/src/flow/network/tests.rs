use super::*;
use crate::flow::{FULL, Species};

fn line(n: i32) -> FluidWorld {
    let mut w = FluidWorld::default();
    let a = [0; 3];
    let b = [n, 0, 0];
    assert!(w.add_pressure_network(a, b, &[a, b]));
    for x in 0..=n {
        w.set_open([x, 0, 0], true);
    }
    w
}

#[test]
fn priming_can_drain_across_a_partial_surface() {
    let mut w = line(1);
    let mut ledger = Ledger::new(None);
    for z in -2..=0 {
        let p = [0, 0, z];
        w.set_open(p, true);
        w.add(p, Species::Water, if z == -2 { 2 } else { FULL });
    }
    let mass = w.inventory();
    let path = [[0; 3], [1, 0, 0]];
    assert_eq!(allocation::prime(&mut w, &path, &mut ledger), FULL / 2);
    assert_eq!(w.inventory(), mass);
    assert_eq!(w.sample([0, 0, -2]).unwrap().water, 0);
    assert_eq!(w.sample([0, 0, -1]).unwrap().water, FULL / 2 + 2);
    assert_eq!(allocation::prime(&mut w, &path, &mut ledger), 0);
}

#[test]
fn the_ledger_ignores_outside_faces_and_dry_reports() {
    let w = line(2);
    let net = &w.networks[0];
    let mut unexpected = |_, _, _| panic!("reported a dry route");
    let mut ledger = Ledger::new(Some(&mut unexpected));
    ledger.report(&[[0; 3], [1, 0, 0]], [0; 3], 0);
    for (a, b) in [
        ([-1, 0, 0], [0; 3]),
        ([2, 0, 0], [3, 0, 0]),
        ([0, 0, -1], [1, 0, -1]),
        ([1, 0, 0], [1, 0, -1]),
    ] {
        net.record(&mut ledger, a, b, 1);
    }
    assert!(ledger.local.is_empty());
    net.record(&mut ledger, [0; 3], [1, 0, 0], 2);
    net.record(&mut ledger, [2, 0, -2], [2, 0, -1], 3);
    assert_eq!(ledger.local.values().sum::<u32>(), 5);
}

#[test]
fn a_long_gallery_yields_per_scan_batch_and_reuses_one_route() {
    let mut w = line(256);
    for x in 0..=256 {
        w.add([x, 0, 0], Species::Water, FULL);
    }
    let mut net = w.networks.pop().unwrap();
    let mut ledger = Ledger::new(None);
    let mut batches = 0;
    net.map
        .refresh(&mut w, &net.spec, &mut ledger, &mut || batches += 1);
    assert_eq!(batches, 3 + 2);
    assert_eq!(net.map.routes.len(), 1);
    assert_eq!(net.map.routes[0].len(), 257);
    batches = 0;
    net.map
        .refresh(&mut w, &net.spec, &mut ledger, &mut || batches += 1);
    assert_eq!(batches, 3);
}

#[test]
fn distant_rows_and_columns_do_not_reactivate_a_sleeping_gallery() {
    let mut w = line(1);
    let net = w.networks.pop().unwrap();
    w.awake.clear();
    for p in [[-1, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]] {
        w.awake.insert(p);
        assert!(!net.active(&w));
    }
    w.awake.insert([0, 0, -4]);
    assert!(net.active(&w));
}

#[test]
fn the_dry_front_adds_only_its_deficit_to_the_driving_head() {
    let mut w = line(63);
    let path: Vec<_> = (0..=63).map(|x| [x, 0, 0]).collect();
    for &p in &path {
        w.add(p, Species::Water, FULL);
    }
    w.take([63, 0, 0], Species::Water, 100);
    w.set_open([0, 0, -1], true);
    w.add([0, 0, -1], Species::Water, 100);
    let mut ledger = Ledger::new(None);
    assert_eq!(allocation::prime(&mut w, &path, &mut ledger), 25);
    assert_eq!(allocation::prime(&mut w, &path, &mut ledger), 0);
}

#[test]
fn the_survey_uses_its_own_page_bounds_off_the_diagonal() {
    let mut w = FluidWorld::default();
    let a = [32, 128, 0];
    let b = [64, 144, 0];
    assert!(w.add_pressure_network(a, b, &[a, b]));
    let mut net = w.networks.pop().unwrap();
    for p in [[2, 7, 0], [4, 10, 0], [1, 8, 0], [5, 9, 0]] {
        w.awake.insert(p);
        assert!(!net.active(&w));
    }
    for p in [[2, 8, 0], [4, 9, -2]] {
        w.awake.clear();
        w.awake.insert(p);
        assert!(net.active(&w));
    }
    let mut ledger = Ledger::new(None);
    assert_eq!(
        net.solve(&mut FluidWorld::default(), &mut ledger, &mut || {}),
        0
    );
}

#[test]
fn shared_intake_rechecks_the_head_after_the_first_delivery() {
    let mut w = line(2);
    for (x, n) in [1800, 0, 1000].into_iter().enumerate() {
        let p = [x as i32, 0, -1];
        w.set_open(p, true);
        w.add(p, Species::Water, n);
    }
    let mut ledger = Ledger::new(None);
    let mut plan = Plan::default();
    plan.offer(&w, &[[0, 0, 0], [1, 0, 0]], &ledger.local);
    plan.offer(&w, &[[2, 0, 0], [1, 0, 0]], &ledger.local);
    // Split the largest half-gap (900). After the first 450 quanta arrive,
    // the second surface can give only (1000 - 450) / 2.
    assert_eq!(plan.commit(&mut w, &mut ledger, &mut || {}), 725);
    assert_eq!(w.sample([2, 0, -1]).unwrap().water, 725);
    assert_eq!(w.sample([1, 0, -1]).unwrap().water, 725);
}
