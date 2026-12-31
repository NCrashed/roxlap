use super::*;

fn shaft() -> (FluidWorld, Draft) {
    let mut w = FluidWorld::default();
    let cells = (-3..=4).map(|z| [0, 0, z]);
    for p in cells.clone() {
        w.set_open(p, true);
    }
    let mut d = Draft::new(cells);
    assert!(d.vent([0, 0, -3], Some(0.)));
    assert!(d.vent([0, 0, 4], Some(0.)));
    (w, d)
}

#[test]
fn hot_smoke_draws_air_through_a_chimney_and_cooling_weakens_the_draft() {
    let (mut w, mut d) = shaft();
    for z in -3..=4 {
        w.add([0, 0, z], Species::Smoke, FULL / 3);
    }
    let out = [0, 0, -3];
    for _ in 0..5 {
        d.tick(&mut w);
    }
    assert_eq!(d.exhaust(out).smoke, 0);
    assert_eq!(d.airflow(out), 0.);
    let mut hot = HeatStore::at(FULL * 40, 300).unwrap();
    let mut cold = HeatStore::at(FULL * 40, 20).unwrap();
    let mut smoke = w.inventory().smoke;
    let mut energy = w.total_energy() + hot.energy();
    let initial = energy;
    for z in -3..=4 {
        w.contact([0, 0, z], &mut hot, u32::MAX);
    }
    let mut peak = 0f32;
    for t in 0..32 {
        if t >= 5 {
            for z in -3..=4 {
                w.contact([0, 0, z], &mut cold, u32::MAX);
            }
        }
        let lost = d.tick(&mut w);
        assert!(d.airflow(out).is_finite());
        peak = peak.max(d.airflow(out));
        smoke -= lost.smoke;
        energy -= lost.energy;
        assert_eq!(w.inventory().smoke, smoke);
        assert_eq!(w.total_energy() + hot.energy() + cold.energy(), energy);
    }
    assert!(peak > 0.15 && d.airflow(out) < peak * 0.1);
    assert!(energy < initial);
}

#[test]
fn a_closed_valve_stops_a_crosswind_at_a_page_seam() {
    let (mut w, mut d) = shaft();
    let p = [0, 0, 0];
    let q = [0, 0, -1];
    d.vent([0, 0, 4], Some(2.));
    w.set_gate(p, q, false);
    w.add(p, Species::Smoke, FULL / 2);
    w.add(p, Species::Steam, FULL / 2);
    for _ in 0..48 {
        d.tick(&mut w);
    }
    assert_eq!(w.sample(q).unwrap(), Fill::default());
    assert_eq!(d.exhaust([0, 0, -3]).steam, 0);
    w.set_gate(p, q, true);
    let mut lost = Exhaust::default();
    let initial = w.inventory();
    let energy = w.total_energy();
    for _ in 0..60 {
        let e = d.tick(&mut w);
        lost.smoke += e.smoke;
        lost.steam += e.steam;
        lost.energy += e.energy;
    }
    assert!(lost.steam > 0 && lost.smoke > 0);
    assert_eq!(w.inventory().steam + lost.steam, initial.steam);
    assert_eq!(w.inventory().smoke + lost.smoke, initial.smoke);
    assert_eq!(w.total_energy() + lost.energy, energy);
    assert!(!d.vent(p, Some(f32::NAN)));
    assert!(!d.vent([3; 3], Some(1.)));
    assert!(d.vent([0, 0, -3], None));
    d.tick(&mut w);
    assert_eq!(d.airflow([0, 0, -3]), 0.);
}

#[test]
fn flooded_and_missing_vents_are_sealed_and_air_reverses_with_wind() {
    let a = [-1, 2, 0];
    let b = [0, 2, 0];
    let mut w = FluidWorld::default();
    let mut d = Draft::new([a, b, a]);
    w.set_open(a, true);
    d.vent(a, Some(0.));
    d.vent(b, Some(1.));
    w.add(a, Species::Smoke, FULL / 2);
    assert_eq!(d.tick(&mut w), Exhaust::default());
    assert_eq!(d.airflow(b), 0.);
    w.set_open(b, true);
    w.add(b, Species::Water, FULL);
    for p in [a, b] {
        w.set_gate(a, b, false);
        assert_eq!(d.airflow(p), 0.);
    }
    assert_eq!(d.tick(&mut w), Exhaust::default());
    w.take(b, Species::Water, FULL);
    w.set_gate(a, b, true);
    for _ in 0..4 {
        d.tick(&mut w);
    }
    assert!((d.airflow(a) - 1. / 3.).abs() < 1e-4);
    assert_eq!(d.exhaust([0; 3]), Exhaust::default());
    assert_eq!(d.airflow([0; 3]), 0.);
    d.vent(b, Some(-1.));
    for _ in 0..4 {
        d.tick(&mut w);
    }
    assert!((d.airflow(b) - 1. / 3.).abs() < 1e-4);
}

#[test]
fn sealed_heated_cells_conserve_heat_and_water_across_a_page_edge() {
    let mut w = FluidWorld::default();
    let mut cells = vec![];
    for x in 14..18 {
        for z in -2..2 {
            let p = [x, 0, z];
            cells.push(p);
            w.set_open(p, true);
        }
    }
    let mut d = Draft::new(cells);
    let at = [15, 0, 1];
    let mut plate = HeatStore::at(FULL * 3, 240).unwrap();
    w.add(at, Species::Steam, FULL / 3);
    w.add(at, Species::Smoke, FULL / 3);
    w.add([16, 0, 0], Species::Water, FULL / 2);
    let initial = w.inventory();
    let energy = w.total_energy() + plate.energy();
    for _ in 0..100 {
        w.contact(at, &mut plate, u32::MAX);
        assert_eq!(d.tick(&mut w), Exhaust::default());
        assert_eq!(w.total_energy() + plate.energy(), energy);
        assert_eq!(w.inventory(), initial);
    }
    assert!(w.sample([16, 0, -1]).unwrap().smoke > 0);
}

#[test]
fn shutting_the_inlet_cancels_the_net_draft_in_each_isolated_room() {
    let (mut w, mut d) = shaft();
    d.vent([0, 0, 4], Some(1.));
    for _ in 0..10 {
        d.tick(&mut w);
    }
    assert!(d.airflow([0, 0, -3]) > 0.08);
    w.set_gate([0, 0, -1], [0, 0, 0], false);
    d.tick(&mut w);
    for z in [-3, 4] {
        assert!(
            d.airflow([0, 0, z]).abs() < 1e-6,
            "{z}: {}",
            d.airflow([0, 0, z])
        );
    }
}

#[test]
fn ambient_tracers_diffuse_in_both_directions_without_legacy_rise() {
    for axis in 0..3 {
        let a = [0; 3];
        let b = offset(a, axis, 1).unwrap();
        let mut d = Draft::new([a, b]);
        let mut w = FluidWorld::default();
        for p in [a, b] {
            w.set_open(p, true);
        }
        w.add(b, Species::Smoke, FULL / 2);
        w.add(b, Species::Steam, FULL / 4);
        d.tick(&mut w);
        assert_eq!(
            w.sample(a).unwrap(),
            Fill {
                water: 0,
                smoke: FULL / 64,
                steam: FULL / 128
            }
        );
    }
}

#[test]
fn water_reduces_the_clear_section_and_limits_transport_of_both_tracers() {
    let a = [0; 3];
    let b = [1, 0, 0];
    let mut d = Draft::new([a, b]);
    let mut w = FluidWorld::default();
    for p in [a, b] {
        w.set_open(p, true);
        w.add(p, Species::Water, FULL / 2);
        w.add(p, Species::Smoke, FULL / 8);
        w.add(p, Species::Steam, FULL / 8);
    }
    d.vent(a, Some(1.5));
    d.vent(b, Some(0.));
    let lost = d.tick(&mut w);
    assert!((d.airflow(b) - 0.25).abs() < 0.001);
    for n in [lost.smoke, lost.steam] {
        assert!(n.abs_diff(u64::from(FULL / 32)) < 5);
    }
    assert!(w.sample(a).unwrap().steam < w.sample(b).unwrap().steam);
}

#[test]
fn dilute_mixed_gas_produces_the_expected_head_in_a_two_cell_riser() {
    let a = [0, 0, -1];
    let b = [0, 0, 0];
    let mut w = FluidWorld::default();
    let mut d = Draft::new([a, b]);
    for p in [a, b] {
        w.set_open(p, true);
        w.add(p, Species::Smoke, FULL / 64);
        w.add(p, Species::Steam, FULL / 64);
        w.set_heat(p, 30 * (FULL / 32));
        d.vent(p, Some(0.));
    }
    // A quarter of the thermal lift at half strength across two
    // external ports and a single internal link in series.
    d.tick(&mut w);
    assert!(
        (d.airflow(a) - 0.125 / 3.).abs() < 0.002,
        "flux {}",
        d.airflow(a)
    );
    assert_eq!(d.airflow(a), -d.airflow(b));
    assert!(!d.vent(a, Some(4.01)));
    assert!(!d.vent(b, Some(f32::INFINITY)));
}

#[test]
fn fast_fork_splits_only_the_starting_inventory_even_when_air_turns_over_twice() {
    let left = [-1, 0, 0];
    let mid = [0, 0, 0];
    let right = [1, 0, 0];
    let cells = [left, mid, right];
    let mut w = FluidWorld::default();
    let mut d = Draft::new(cells);
    for p in cells {
        w.set_open(p, true);
        d.vent(p, Some(if p == mid { 4. } else { -4. }));
    }
    w.add(mid, Species::Smoke, FULL / 2);
    assert_eq!(d.tick(&mut w), Exhaust::default());
    for end in [left, right] {
        let q = w.sample(end).unwrap().smoke;
        assert!((FULL / 5..FULL / 3).contains(&q), "{q}");
    }
    for p in cells {
        d.vent(p, Some(if p == mid { -4. } else { 4. }));
    }
    let old = w.sample(mid).unwrap().smoke;
    let out = d.tick(&mut w);
    assert!(out.smoke.abs_diff(u64::from(old)) <= 1);
    assert_eq!(out.smoke + w.inventory().smoke, u64::from(FULL / 2));
}

#[test]
fn weak_wind_moves_a_fraction_of_the_upstream_tracer() {
    let a = [0, 0, 0];
    let b = [1, 0, 0];
    let mut w = FluidWorld::default();
    let mut d = Draft::new([a, b]);
    for p in [a, b] {
        w.set_open(p, true);
    }
    d.vent(a, Some(0.75));
    d.vent(b, Some(0.));
    for _ in 0..10 {
        d.tick(&mut w);
    }
    w.add(a, Species::Smoke, FULL / 2);
    assert_eq!(d.tick(&mut w), Exhaust::default());
    // Quarter of the donor followed by symmetric mixing of 1/32
    // of the remaining concentration difference.
    let expected = FULL / 8 + FULL / 128;
    assert!(w.sample(b).unwrap().smoke.abs_diff(expected) <= 1);
}
