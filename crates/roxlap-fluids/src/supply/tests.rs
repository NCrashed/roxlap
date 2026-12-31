use super::*;

fn close(x: f64, expected: f64) {
    assert!((x - expected).abs() < 1e-8, "{x:?} vs {expected:?}");
}

#[test]
fn heating_a_cold_drum_sets_pressure_before_the_regulator_opens() {
    let mut s = SteamSupply::default();
    assert_eq!(s.last(), SteamFlow::default());
    close(s.pressure_pa(), 2339.3);
    close(s.mass_kg(), 0.018);
    close(s.liquid_kg(), 0.018 - 0.0004 * 0.017_314);
    let initial = s.energy_j();
    close(
        initial,
        0.018 * 83910. + 0.0004 * (0.017_314 * (2_537_400. - 83910.) - 2339.3),
    );
    for _ in 0..400 {
        let f = s.tick(true, 1.);
        assert_eq!(f.heat_j, 13.75);
        assert_eq!(f.delivered_kg, 0.);
        assert_eq!(s.mass_kg(), 0.018);
    }
    close(s.energy_j(), initial + 5500.);
    let w = saturated_water(s.kelvin()).unwrap();
    close(s.pressure_pa(), w.pressure_pa);
    close(s.energy_j(), energy(s.mass_kg(), w));
    assert!(s.kelvin() < BOIL.kelvin);
    assert_eq!(s.tick(false, 0.), SteamFlow::default());
}

fn hot() -> SteamSupply {
    let mut s = SteamSupply::default();
    for _ in 0..1200 {
        if s.kelvin() >= 380. {
            return s;
        }
        s.tick(true, 0.);
    }
    panic!("cold boiler failed to heat")
}

#[test]
fn the_line_respects_demand_and_disposes_of_condensate_once() {
    let mut s = hot();
    for bad in [f64::NAN, f64::INFINITY, 0., -1.] {
        assert_eq!(s.tick(false, bad), SteamFlow::default());
    }
    let demand = 1e-6;
    let start = s.mass_kg();
    let w = s.water;
    let first = s.tick(false, demand);
    close(first.delivered_kg, demand);
    close(start - s.mass_kg(), demand / 0.94);
    close(first.drain_kg, demand / 0.94 - demand);
    close(
        first.line_loss_j,
        demand / 0.94 * w.vapour_j_kg
            - demand * BOIL.vapour_j_kg
            - first.drain_kg * BOIL.liquid_j_kg,
    );
    s.feed_open = false;
    let full = s.tick(false, 1.);
    close(full.delivered_kg, 0.0016 / 120. * 0.94);
    for _ in 0..40 {
        s.tick(false, 1.);
    }
    close(s.pressure_pa() / 1000., 120.9);
    close(s.last().delivered_kg, 0.);
    s.ruptured = true;
    for _ in 0..40 {
        s.tick(false, 1.);
    }
    close(s.pressure_pa() / 1000., 101.42);
    close(s.last().leak_kg, 0.);
}

#[test]
fn isolating_a_rupture_leaves_relief_live_with_a_dead_band() {
    let mut s = hot();
    s.valve_open = false;
    s.ruptured = true;
    let mut bursts = 0;
    for _ in 0..2000 {
        let open = s.last().relief_kg > 0.;
        let before = s.kelvin();
        let f = s.tick(true, 1.);
        assert_eq!(f.delivered_kg + f.leak_kg, 0.);
        assert!(f.feed_kg <= 0.0008 / 120.);
        if f.relief_kg > 0. && !open {
            assert!((381.0..381.15).contains(&before));
            close(f.relief_kg, 0.0015 / 120.);
            bursts += 1;
        }
        if open && f.relief_kg == 0. {
            close(before, 378.15);
        }
    }
    assert!(bursts > 10);
}

#[test]
fn low_water_cutout_requires_a_real_refill() {
    let mut s = hot();
    s.ruptured = true;
    s.feed_open = false;
    let mut found = false;
    for _ in 0..4200 {
        let f = s.tick(true, 1.);
        if s.low_water() {
            found = true;
            break;
        }
        assert!(f.leak_kg > 0.);
    }
    assert!(found);
    close(s.mass_kg(), 0.002);
    assert_eq!(s.tick(true, 1.), SteamFlow::default());
    s.feed_open = true;
    for _ in 0..449 {
        let f = s.tick(true, 1.);
        close(f.feed_kg, 0.0008 / 120.);
        assert_eq!(f.heat_j, 0.);
        assert!(s.low_water());
    }
    for _ in 0..2 {
        s.tick(true, 1.);
    }
    assert!(!s.low_water() && s.last().heat_j > 0.);
}

#[test]
fn exact_trip_points_and_flow_limits() {
    let mut s = SteamSupply::default();
    assert!(!s.protection.relieving && !s.low_water());
    close(s.level(), s.liquid_kg() / 0.018);
    s.mass = RESTART;
    s.protection.low = true;
    s.feed_open = false;
    s.energy = energy(s.mass, FEED);
    assert_eq!(s.tick(true, 0.).heat_j, 13.75);
    let at = |kelvin| {
        let water = saturated_water(kelvin).unwrap();
        SteamSupply {
            water,
            energy: energy(CAPACITY, water),
            feed_open: false,
            ..Default::default()
        }
    };
    let mut pop = at(381.15);
    assert!(pop.tick(false, 0.).relief_kg > 0.);
    let mut down = at(BOIL.kelvin);
    down.protection.relieving = true;
    down.tick(false, 0.);
    assert!(!down.protection.relieving);
    let mut max = at(383.15);
    max.ruptured = true;
    let flow = max.tick(true, 0.);
    assert_eq!(flow.heat_j, 0.);
    close(flow.leak_kg, 0.002 / 120.);
    close(flow.vent_j, (flow.leak_kg + flow.relief_kg) * 2_691_100.);
}

#[test]
fn the_vent_exports_hot_steam_then_the_remainder_flashes() {
    let mut hot_main = hot();
    hot_main.ruptured = true;
    hot_main.feed_open = false;
    let mut sealed = hot_main.clone();
    sealed.valve_open = false;
    sealed.tick(true, 0.);
    let f = hot_main.tick(true, 0.);
    assert!(f.leak_kg > 0.);
    close(f.vent_j, sealed.water.vapour_j_kg * f.leak_kg);
    assert!(hot_main.pressure_pa() < sealed.pressure_pa());
    close(
        hot_main.energy_j(),
        energy(hot_main.mass_kg(), hot_main.water),
    );
}

#[test]
fn the_water_tracks_both_cold_feed_and_admission_without_fire() {
    let mut s = hot();
    let before = s.kelvin();
    assert!(s.tick(false, 0.00001).delivered_kg > 0.);
    assert!(s.kelvin() < before);
    close(s.energy_j(), energy(s.mass_kg(), s.water));
    let before = s.kelvin();
    assert!(s.tick(false, 0.).feed_kg > 0.);
    assert!(s.kelvin() < before);
    close(s.energy_j(), energy(s.mass_kg(), s.water));
}
