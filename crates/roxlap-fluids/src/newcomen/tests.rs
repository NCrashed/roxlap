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
