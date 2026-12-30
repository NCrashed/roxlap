use super::*;

fn run(b: &mut Bath, n: usize) {
    for _ in 0..n {
        b.tick();
        assert_eq!(b.water_total(), WATER);
        assert_eq!(b.energy(), INITIAL_ENERGY);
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
    assert_eq!(b.inventory.steam, 0);
    assert!(b.world.temperature_c(cell(-17, 0, 9)).unwrap() > 20.);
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
    assert_eq!(b.world.temperature_c(cell(-11, 0, 9)), Some(20.));
}

#[test]
fn the_steam_room_can_resume_mid_condensation_without_creating_heat() {
    let mut b = Bath {
        fire: true,
        cool: true,
        ..Bath::default()
    };
    b.toggle_flue();
    run(&mut b, 150);
    assert!(b.inventory.steam > 0 && b.drops > 0);
    assert!(b.roof.temperature_c() > 20.);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("steam.rxf");
    b.save(&path).unwrap();
    let mut again = Bath::load(&path).unwrap();
    assert_eq!(again.revision, 0);
    assert!(again.fire && again.cool && !again.flue() && !again.gate());
    for tick in 0..340 {
        if tick == 8 {
            b.toggle_flue();
            again.toggle_flue();
        }
        if tick == 70 {
            b.start_circulation();
            again.start_circulation();
        }
        run(&mut b, 1);
        run(&mut again, 1);
        assert_eq!(b.inventory, again.inventory);
        assert_eq!(b.stats, again.stats);
        assert_eq!(
            (b.hot, b.roof, b.drops, b.exhaust, b.vent_heat),
            (
                again.hot,
                again.roof,
                again.drops,
                again.exhaust,
                again.vent_heat
            )
        );
        assert_eq!(b.world.tick_number(), again.world.tick_number());
    }
    let final_path = dir.path().join("final.rxf");
    b.save(&path).unwrap();
    again.save(&final_path).unwrap();
    assert_eq!(
        std::fs::read(path).unwrap(),
        std::fs::read(final_path).unwrap()
    );
}

#[test]
fn hot_plate_and_fins_cannot_exchange_unlimited_energy() {
    let mut b = Bath {
        fire: true,
        cool: true,
        ..Bath::default()
    };
    run(&mut b, 1200);
    eprintln!(
        "after 40 s hot={:.2} roof={:.2} steam={:.3} rain={:.3} lost_heat={} smoke={}",
        b.hot.temperature_c(),
        b.roof.temperature_c(),
        b.inventory.steam as f64 / f64::from(FULL),
        b.drops as f64 / f64::from(FULL),
        b.vent_heat,
        b.exhaust
    );
    assert!(b.vent_heat > 0);
    assert!(b.drops > 0);
    assert!(!b.burning());
    let mass = b.inventory.smoke + b.exhaust;
    run(&mut b, 80);
    assert_eq!(mass, b.inventory.smoke + b.exhaust);
}

#[test]
fn broken_heat_or_water_ledgers_cannot_replace_the_live_room() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("nested/steam.rxf");
    let mut b = Bath::default();
    b.save(&path).unwrap();
    assert!(Bath::load(&path).is_ok());
    b.drops = 1;
    b.save(&path).unwrap();
    assert!(Bath::load(&path).is_err());
    b.drops = 0;
    b.exhaust = 1;
    b.save(&path).unwrap();
    assert!(Bath::load(&path).is_err());
    b.exhaust = 0;
    b.vent_heat = 1;
    b.save(&path).unwrap();
    assert!(Bath::load(&path).is_err());
    b.vent_heat = u64::MAX;
    b.save(&path).unwrap();
    assert!(Bath::load(&path).is_err());
    b.vent_heat = 0;
    b.world.take(cell(-12, 0, 9), Species::Water, 1);
    b.save(&path).unwrap();
    assert!(Bath::load(&path).is_err());
    b.world.checkpoint(&path, 1, b"truncated").unwrap();
    assert!(Bath::load(&path).is_err());
}

#[test]
fn smoke_carries_explicit_heat_out_and_the_fins_stop_at_the_limit() {
    let mut b = Bath {
        fire: true,
        ..Bath::default()
    };
    b.tick();
    assert!(b.world.temperature_c(cell(7, 0, 5)).unwrap() > 20.);
    let at = cell(-11, 0, TOP);
    b.world.add(at, Species::Steam, FULL);
    b.roof = HeatStore::at(COLD_CAPACITY, 90).unwrap();
    b.world.contact(at, &mut b.hot, 70 * FULL);
    b.collect(0);
    assert_eq!(b.drops, 0);
    assert_eq!(b.roof.temperature_c(), 90.);
    b.world.take(at, Species::Steam, FULL);
    b.roof = HeatStore::at(COLD_CAPACITY, 20).unwrap();
    b.collect(0);
    assert_eq!(b.drops, 0);
}

#[test]
fn the_firebox_and_fins_respect_per_cell_heat_and_phase_limits() {
    let mut b = Bath::default();
    for _ in 0..7 {
        b.firebox(0);
    }
    let at = cell(-18, 0, 9);
    assert_eq!(b.world.sample(at).unwrap().steam, 4 * FULL / 540);
    let before = b.world.sample(at).unwrap().steam;
    b.firebox(0);
    assert_eq!(b.world.sample(at).unwrap().steam - before, FULL / 48);
    let fin = cell(-11, 0, TOP);
    b.world.add(fin, Species::Steam, FULL);
    b.world.contact(fin, &mut b.hot, 100 * FULL);
    b.collect(0);
    assert_eq!(b.roof.energy(), u64::from(16 * FULL));
    assert_eq!(b.world.temperature_c(fin), Some(104.));
    assert_eq!(b.drops, 0);
    b.hot = HeatStore::at(HOT_CAPACITY, 100).unwrap();
    b.fire = true;
    assert!(!b.burning());
}

#[test]
fn checkpoint_bounds_include_exactly_one_tick_of_emissions() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rates.rxf");
    let mut b = Bath::default();
    b.tick();
    b.exhaust = 3 * u64::from(SMOKE_RATE);
    b.drops = 24 * u64::from(RAIN_RATE);
    b.save(&path).unwrap();
    assert!(Bath::load(&path).is_ok());
    b.drops += 1;
    b.save(&path).unwrap();
    assert!(Bath::load(&path).is_err());
    b.drops -= 1;
    b.world.add(cell(7, 0, 5), Species::Smoke, 1);
    b.save(&path).unwrap();
    assert!(Bath::load(&path).is_err());
}
