use super::*;

fn run(b: &mut Bath, n: usize) {
    for _ in 0..n {
        b.tick();
        assert_eq!(b.water_total(), WATER);
    }
}

#[test]
fn the_sluice_floods_the_steps_and_the_lower_valve_controls_the_rise() {
    let mut b = Bath::default();
    run(&mut b, 6);
    assert_eq!(b.stats.faces, 0);
    b.toggle_valve();
    b.toggle_gate();
    run(&mut b, 130);
    assert!(b.level(1) > 4.);
    assert_eq!(b.level(13), 0.);
    b.toggle_gate();
    b.toggle_valve();
    run(&mut b, 400);
    assert!(b.level(13) > 3.);
    assert!((b.level(1) - b.level(13)).abs() < 0.1);
    let initial = b.level(-17);
    b.pump = true;
    run(&mut b, 90);
    assert!(b.level(-17) > initial + 0.5);
}

#[test]
fn trapped_smoke_vents_while_the_cold_roof_returns_rain() {
    let mut b = Bath::default();
    b.toggle_flue();
    b.fire = true;
    run(&mut b, 240);
    let hot = b.inventory;
    assert!(hot.steam > u64::from(FULL));
    assert!(hot.smoke > u64::from(FULL));
    assert_eq!(b.exhaust, 0);
    b.fire = false;
    b.cool = true;
    b.toggle_flue();
    run(&mut b, 400);
    assert!(b.inventory.steam < hot.steam);
    assert!(b.inventory.smoke < hot.smoke / 2);
    assert_eq!(hot.smoke, b.inventory.smoke + b.exhaust);
    assert_eq!(hot.steam, b.inventory.steam + b.drops);
    assert!(b.level(1) > 0.);
}

#[test]
fn meters_distinguish_the_surface_from_falling_drops_and_stop_at_rest() {
    let mut b = Bath::default();
    assert_eq!(b.revision, 0);
    assert!(!b.gate() && b.flue() && b.valve());
    run(&mut b, 5);
    let at_rest = b.revision;
    run(&mut b, 5);
    assert_eq!(b.revision, at_rest);
    b.fire = true;
    run(&mut b, 1);
    assert!(b.revision > at_rest);
    assert_eq!(b.inventory.steam, 21 * u64::from(FULL / 48));
    assert_eq!(b.inventory.smoke, 3 * u64::from(FULL / 6));
    let p = cell(13, 0, 1);
    b.world.add(p, Species::Water, 1);
    b.world.add(cell(13, 0, 3), Species::Water, FULL);
    assert_eq!(b.level(13), 1. / f64::from(FULL));
}

#[test]
fn pump_and_cold_roof_have_finite_throughput() {
    let mut b = Bath::default();
    let intake = cell(17, 0, 1);
    let output = cell(-17, 0, TOP);
    b.world.add(intake, Species::Water, FULL);
    b.recirculate(0);
    assert_eq!(b.world.sample(output).unwrap().water, FULL / 4);
    b.world.add(output, Species::Steam, FULL);
    b.recirculate(0);
    assert_eq!(b.world.sample(intake).unwrap().water, 3 * FULL / 4);
    for x in -12..=-3 {
        b.world.add(cell(x, 0, TOP), Species::Steam, FULL);
    }
    b.collect(0);
    assert_eq!(b.drops, 8 * u64::from(FULL / 12));
    assert_eq!(b.world.sample(cell(-12, 0, TOP)).unwrap().water, 0);
    assert_eq!(b.world.sample(cell(-4, 0, TOP)).unwrap().water, FULL / 12);
}

#[test]
fn continuous_experiment_wets_both_basins_and_circulates_steam() {
    let mut b = Bath::default();
    b.start_circulation();
    run(&mut b, 300);
    assert!(b.level(1) > 0. && b.level(13) > 0.);
    assert!(b.drops > 0 && b.exhaust > 0);
    assert!(b.gate() && b.pump && b.fire && b.cool);
}

#[test]
fn the_stairs_are_outside_the_firebox() {
    let mut b = Bath::default();
    b.world.add(cell(-11, 0, 9), Species::Water, FULL);
    b.firebox(0);
    assert_eq!(b.world.sample(cell(-11, 0, 9)).unwrap().water, FULL);
}
