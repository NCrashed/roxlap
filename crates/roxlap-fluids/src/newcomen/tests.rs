use super::*;

fn stroke(pump: &mut Newcomen) -> Stroke {
    for _ in 0..1200 {
        if let Some(result) = pump.tick() {
            return result;
        }
    }
    panic!("pump stalled in {:?}", pump.phase());
}

#[test]
fn the_water_and_heat_budgets_close_including_the_first_cold_stroke() {
    let mut pump = Newcomen::default();
    for _ in 0..12 {
        let start = pump.cylinder;
        let s = stroke(&mut pump);
        let end = pump.cylinder;
        let change = end.energy() - start.energy();
        let mass = s.feed_kg + s.injected_kg - s.drained_kg;
        assert!((mass - (end.mass - start.mass)).abs() < 1e-14);
        let incoming = s.heat_j + (s.feed_kg + s.injected_kg) * FEED.liquid_j_kg;
        let outgoing = s.drain_j + s.loss_j + s.useful_j;
        assert!((incoming - outgoing - change).abs() < 1e-6);
        assert!(s.loss_j > 0.);
        assert!((s.useful_j - 45.).abs() < 1e-8);
        assert!((0.005..0.04).contains(&s.efficiency()));
        assert!(s.efficiency() < 1. - FEED.kelvin / BOIL.kelvin);
    }
}

#[test]
fn no_heat_no_return_and_no_spray_no_vacuum() {
    let mut p = Newcomen {
        firing: false,
        spraying: false,
        ..Default::default()
    };
    for _ in 0..1200 {
        assert!(p.tick().is_none());
    }
    assert_eq!(p.piston(), 0.);
    assert_eq!(p.boiler_kelvin(), FEED.kelvin);
    p.firing = true;
    for _ in 0..1200 {
        assert!(p.tick().is_none());
    }
    assert_eq!(p.phase(), Phase::Inject);
    assert_eq!(p.piston(), 1.);
    assert!(p.pressure_pa() > ATM);
    assert_eq!(p.boiler_kelvin(), BOIL.kelvin);
    p.spraying = true;
    p.held = true;
    for _ in 0..1200 {
        assert!(p.tick().is_none());
    }
    assert_eq!(p.phase(), Phase::Power);
    assert!(p.pressure_pa() < 40_000.);
    assert_eq!(p.piston(), 1.);
    p.held = false;
    assert!(stroke(&mut p).useful_j > 0.);
}

fn near(x: f64, expected: f64) {
    assert!((x - expected).abs() < 1e-8, "{x} vs {expected}");
}

#[test]
fn boiler_plateau_and_pressure_trace_set_the_period_and_efficiency() {
    let mut p = Newcomen::default();
    assert_eq!(p.boiled(), 0.);
    for _ in 0..60 {
        p.tick();
    }
    near(p.boiled(), 0.222_755_850_571_688_87);
    near(p.boiler_kelvin(), 378.15);
    near(p.pressure_pa(), 8202.3);
    for _ in 60..240 {
        p.tick();
    }
    assert_eq!(p.phase(), Phase::Return);
    near(p.piston(), 0.480_072_989_703_625);
    near(p.pressure_pa(), 103_614.764_418_816_98);
    p.held = true;
    for _ in 0..120 {
        p.tick();
    }
    near(p.piston(), 0.480_072_989_703_625);
    p.held = false;
    for _ in 240..368 {
        p.tick();
    }
    assert_eq!(p.phase(), Phase::Power);
    near(p.pressure_pa(), 18_104.455_342_186_928);
    let first = stroke(&mut p);
    near(first.heat_j, 3_852.913_571_113_244);
    near(first.injected_kg, 0.015);
    near(p.pressure_pa(), 26_160.930_653_595_15);
    for _ in 0..359 {
        assert!(p.tick().is_none());
    }
    let s = p.tick().unwrap();
    near(s.heat_j, 2_803.543_361_158_946);
    near(s.efficiency(), 0.016_051_116_106_65);
    near(s.loss_j, 38.544_382_649_983_68);
    near(s.drain_j, 4_069.145_700_340_438);
}

#[test]
fn overload_stalls_the_piston_until_the_head_is_reduced() {
    let mut p = Newcomen {
        load_pa: 95_000,
        ..Newcomen::default()
    };
    for _ in 0..1800 {
        assert!(p.tick().is_none());
    }
    assert_eq!(p.phase(), Phase::Power);
    near(p.piston(), 1.);
    p.load_pa = 30_000;
    near(stroke(&mut p).useful_j, 30.);
    p.load_pa = 0;
    near(stroke(&mut p).efficiency(), 0.);
}

#[test]
fn continuous_plant_closes_the_ledger_through_a_rupture_and_recovery() {
    let mut p = Newcomen::continuous();
    let mut cycles = 0;
    let mut delivered = 0.;
    let mut leak = 0.;
    let mut relief = 0.;
    let mut drains = 0.;
    let mut heat_loss = 0.;
    let mut water = 0.;
    let mut energy = 0.;
    let initial = p.supply().unwrap().clone();
    for tick in 0..7200 {
        let s = p.supply_mut().unwrap();
        s.ruptured = (1800..3600).contains(&tick);
        s.valve_open = !(3600..4500).contains(&tick);
        let done = p.tick();
        let s = p.supply().unwrap();
        let f = s.last();
        delivered += f.delivered_kg;
        leak += f.leak_kg;
        relief += f.relief_kg;
        drains += f.drain_kg;
        heat_loss += f.line_loss_j;
        water += f.feed_kg - f.delivered_kg - f.leak_kg - f.relief_kg - f.drain_kg;
        energy += f.heat_j + f.feed_kg * FEED.liquid_j_kg
            - f.delivered_kg * BOIL.vapour_j_kg
            - f.drain_kg * BOIL.liquid_j_kg
            - f.line_loss_j
            - f.vent_j;
        near(s.mass_kg() - initial.mass_kg(), water);
        assert!((s.energy_j() - initial.energy_j() - energy).abs() < 1e-6);
        assert!(s.pressure_pa() <= 143_380.);
        if (2200..4500).contains(&tick) {
            assert_eq!(p.phase(), Phase::Boiler);
            assert_eq!(f.delivered_kg, 0.);
        }
        if let Some(stroke) = done {
            near(stroke.feed_kg, delivered);
            near(stroke.useful_j, 45.);
            delivered = 0.;
            cycles += 1;
        }
    }
    assert!(cycles >= 6);
    assert!(heat_loss > 0. && drains > 0. && leak > 0. && relief > 0.);
}

#[test]
fn shutting_the_feed_trips_the_burner_until_water_returns() {
    let mut p = Newcomen::continuous();
    p.supply_mut().unwrap().feed_open = false;
    for _ in 0..8000 {
        p.tick();
    }
    let s = p.supply().unwrap();
    assert!(s.low_water());
    assert_eq!(s.last().heat_j, 0.);
    assert_eq!(s.last().feed_kg, 0.);
    assert!(s.mass_kg() > 0.);
    assert_eq!(p.phase(), Phase::Boiler);
    p.supply_mut().unwrap().feed_open = true;
    for _ in 0..2500 {
        if p.tick().is_some() {
            return;
        }
    }
    panic!("pump failed to restart");
}

#[test]
fn the_beam_lock_stops_admission_but_keeps_the_boiler_hot() {
    let mut p = Newcomen::continuous();
    p.held = true;
    for _ in 0..1200 {
        p.tick();
        near(p.boiled(), 0.);
    }
    assert!(p.boiler_kelvin() >= BOIL.kelvin);
    p.held = false;
    let mut kg = 0.;
    let charge = p.stroke.feed_kg;
    for _ in 0..600 {
        p.tick();
        kg += p.supply().unwrap().last().delivered_kg;
        near(p.boiled(), kg / charge);
        if p.phase() == Phase::Return {
            near(p.boiled(), 1.);
            return;
        }
    }
    panic!("chest never filled");
}

#[test]
fn continuous_burner_cost_includes_warmup_and_idle_heat() {
    let mut pump = Newcomen::continuous();
    let mut work = 0.;
    let mut heat = 0.;
    let mut strokes = 0;
    for _ in 0..120 * 120 {
        if let Some(stroke) = pump.tick() {
            work += stroke.useful_j;
            strokes += 1;
        }
        heat += pump.supply().unwrap().last().heat_j;
    }
    assert_eq!(strokes, 31);
    near(work, 1395.);
    near(heat, 198_000.);
    near(work / heat, 0.007_045_455);
}
