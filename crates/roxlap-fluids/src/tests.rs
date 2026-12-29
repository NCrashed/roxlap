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

#[test]
fn steam_table_is_bounded_and_interpolates_in_si_units() {
    for k in [293.14, 383.16, f64::NAN, f64::INFINITY] {
        assert!(saturated_water(k).is_none());
    }
    let s = saturated_water(373.15).unwrap();
    close(s.pressure_pa, 101_420.);
    close(s.vapour_kg_m3, 0.59817);
    close(s.vapour_j_kg - s.liquid_j_kg, 2_256_430.);
    close(saturated_water(293.15).unwrap().liquid_j_kg, 83_910.);
    close(saturated_water(383.15).unwrap().pressure_pa, 143_380.);
    let mid = saturated_water(370.65).unwrap();
    close(mid.liquid_j_kg, 408_630.);
    close(mid.pressure_pa, 93_014.);
    close(mid.vapour_kg_m3, 0.55154);
    close(mid.vapour_j_kg, 2_671_600.);
}
