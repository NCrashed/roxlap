use super::circuit::*;
use roxlap_fluids::flow::FULL;

#[test]
fn the_bypass_supplies_the_isolated_tank_without_opening_its_valve() {
    let mut c = Circuit::default();
    let mass = c.world.inventory();
    assert!(c.pump);
    c.pump = false;
    c.toggle(0);
    c.step();
    assert_eq!(c.flux([3, 0, 0], [4, 0, 0]), i64::from(FULL / 2));
    for _ in 1..55 {
        c.step();
    }
    assert_eq!(c.levels()[1], 2.);
    assert!(c.levels()[2] > 3.);
    c.toggle(2);
    let mut bypass = 0;
    for _ in 0..100 {
        c.step();
        bypass += c.flux([1, 5, 0], [0, 5, 0]);
        assert_eq!(c.flux([-3, 0, 0], [-4, 0, 0]), 0);
        assert_eq!(c.world.inventory(), mass);
    }
    assert!(bypass > i64::from(FULL));
    assert!(c.levels()[1] > 3.);
    c.toggle(1);
    let before = c.levels()[0];
    for _ in 0..100 {
        c.step();
    }
    assert!((c.levels()[0] - before).abs() < 0.001);
    assert!((c.levels()[1] - c.levels()[2]).abs() < 0.05);
}

#[test]
fn the_pumps_recirculate_finite_water_and_stop_on_empty_tanks() {
    let mut c = Circuit::default();
    let mass = c.world.inventory();
    let mut moved = 0;
    for _ in 0..450 {
        c.step();
        moved += c.flux([0, -1, 0], [0, 0, 0]);
        assert_eq!(c.world.inventory(), mass);
    }
    assert!(moved > 100 * i64::from(FULL));
    c.toggle(3);
    for _ in 0..200 {
        c.step();
    }
    assert_eq!(c.flux([0, -1, 0], [0, 0, 0]), 0);
    assert!(c.levels()[0] > 11.);
    assert_eq!(c.world.inventory(), mass);
}

#[test]
fn pumps_debit_the_side_tanks_and_move_their_own_wheels() {
    let mut c = Circuit::default();
    c.toggle(0);
    c.toggle(1);
    c.step();
    assert_eq!(c.returned, [FULL / 8; 2]);
    assert_eq!(c.levels()[1..], [143. / 72.; 2]);
    let mut dry = Circuit::default();
    dry.toggle(3);
    for x in -11..=-9 {
        for y in -1..=1 {
            for z in -2..=-1 {
                dry.world
                    .take([x, y, z], roxlap_fluids::flow::Species::Water, FULL);
            }
        }
    }
    dry.step();
    assert_eq!(dry.returned, [0, FULL / 8]);
    dry.pump = false;
    dry.step();
    assert_eq!(dry.returned, [0, 0]);
}

#[test]
fn the_cutaway_counts_every_gallery_cell_once() {
    let c = Circuit::default();
    let cells: std::collections::BTreeSet<_> = bed().collect();
    assert_eq!(cells.len(), 50);
    assert_eq!(bed().count(), cells.len());
    assert_eq!(c.levels(), [12., 2., 2.]);
    assert_eq!(c.world.inventory().water, 194 * u64::from(FULL));
}

#[test]
fn the_tour_reverses_the_meter_and_finishes_at_rest() {
    let mut c = Circuit::default();
    assert_eq!(c.returned, [0; 2]);
    let [a, b] = VALVES[2];
    let mut reverse = 0;
    let mut forward = 0;
    for t in 0..800 {
        c.tour();
        c.step();
        assert_eq!(c.flux(a, b), -c.flux(b, a));
        match t {
            0..100 | 260.. => assert_eq!(c.flux(a, b), 0),
            100..170 => reverse += c.flux(a, b),
            225..260 => forward += c.flux(a, b),
            _ => {}
        }
    }
    assert!(reverse < -i64::from(FULL));
    assert!(forward > i64::from(FULL));
    assert!(!c.pump);
    assert!(c.levels().iter().all(|l| (*l - 16. / 3.).abs() < 0.01));
}

#[test]
fn each_pump_draws_only_from_its_own_intake() {
    let mut c = Circuit::default();
    c.world
        .take([11, 0, -1], roxlap_fluids::flow::Species::Water, FULL);
    c.step();
    assert_eq!(c.returned, [FULL / 8, 0]);
}

#[test]
fn the_surface_follows_net_volume_even_when_the_pumps_leave_gaps() {
    let mut c = Circuit::default();
    let mut side = [18 * i64::from(FULL); 2];
    for _ in 0..450 {
        c.step();
        let levels = c.levels();
        for (i, volume) in side.iter_mut().enumerate() {
            let [a, b] = VALVES[i];
            *volume += c.flux(a, b) - i64::from(c.returned[i]);
            assert_eq!(levels[i + 1], *volume as f64 / (9. * f64::from(FULL)));
        }
        assert!((levels.iter().sum::<f64>() - 16.).abs() < 1e-12);
    }
}
