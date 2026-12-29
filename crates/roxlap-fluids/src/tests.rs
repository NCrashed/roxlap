use super::*;
use std::f64::consts::{FRAC_PI_2, TAU};

fn engine() -> Stirling {
    Stirling::new(0.0001, 0.0005, 0.0001, 70. / 300.).unwrap()
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-8, "{a} vs {b}");
}

#[test]
fn forward_work_matches_integrated_pressure_on_both_pistons() {
    let c = engine().cycle(450., 300.).unwrap();
    let mut integral = 0.;
    let da = TAU / 512.;
    for i in 0..512 {
        let a = (f64::from(i) + 0.5) * da;
        integral += c.pressure_pa(a) * 0.0002 * (a.cos() - a.sin()) * da;
    }
    close(c.work_j(), integral);
    close(c.work_j(), 9.984_905_272_814);
    close(c.hot_j() / 450., c.cold_j() / 300.);
    close(c.work_j(), c.hot_j() - c.cold_j());
}

#[test]
fn driving_backwards_pumps_heat_including_the_shaft_input() {
    let c = engine().cycle(300., 270.).unwrap();
    close(c.work_j(), 2.046_308_901_64);
    close(c.cold_j(), 18.416_780_114_77);
    close(c.hot_j(), 20.463_089_016_4);
    assert!(engine().cycle(270., 300.).unwrap().work_j() < 0.);
}

#[test]
fn isothermal_charge_and_dead_space_contribute_to_pressure_without_work() {
    let c = engine().cycle(300., 300.).unwrap();
    close(c.work_j(), 0.);
    close(c.pressure_pa(0.), 70. / 0.0009);
    close(c.pressure_pa(FRAC_PI_2), 70. / 0.0009);
    close(c.pressure_pa(TAU - FRAC_PI_2), 70. / 0.0005);
    assert!(engine().cycle(300. + 1e-12, 300.).unwrap().work_j().abs() < 1e-9);
}

#[test]
fn reject_impossible_geometry_and_nonphysical_states() {
    for invalid in [0., -1., f64::INFINITY, f64::NAN] {
        assert!(Stirling::new(invalid, 2., 1., 1.).is_none());
        assert!(Stirling::new(1., invalid, 1., 1.).is_none());
        assert!(Stirling::new(1., 2., invalid, 1.).is_none());
        assert!(Stirling::new(1., 2., 1., invalid).is_none());
        assert!(engine().cycle(invalid, 300.).is_none());
        assert!(engine().cycle(300., invalid).is_none());
    }
    assert!(Stirling::new(2., 2., 1., 1.).is_none());
    assert!(Stirling::new(3., 2., 1., 1.).is_none());
}
