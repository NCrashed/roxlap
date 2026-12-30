use super::*;

const A: Pos = [15, 0, 0];
const B: Pos = [16, 0, 0];

fn pool() -> FluidWorld {
    let mut w = FluidWorld::default();
    for x in 14..=17 {
        w.set_open([x, 0, 0], true);
    }
    w.add(A, Species::Water, FULL);
    w
}

#[test]
fn heating_precedes_boiling_and_the_roof_can_fill_up() {
    let mut w = pool();
    let mut fire = HeatStore::at(FULL * 40, 220).unwrap();
    let mut roof = HeatStore::at(FULL, 20).unwrap();
    let initial = fire.energy();
    assert_eq!(w.temperature_c(A), Some(20.));
    assert_eq!(w.temperature_c(B), None);
    assert_eq!(w.contact(A, &mut fire, 80 * FULL), i64::from(80 * FULL));
    assert_eq!(w.boil(A, FULL), 0);
    assert_eq!(w.temperature_c(A), Some(100.));
    w.contact(A, &mut fire, 54 * FULL);
    let vapour = w.boil(A, FULL);
    assert_eq!(vapour, FULL / 10);
    assert_eq!(w.condense_into(A, &mut roof, FULL), 0);
    assert_eq!(
        w.contact(A, &mut roof, u32::MAX),
        -i64::from(40 * FULL + (54 * FULL % LATENT) / 2)
    );
    let drops = w.condense_into(A, &mut roof, FULL);
    assert_eq!(drops, (30 * FULL - (54 * FULL % LATENT) / 2) / LATENT);
    assert!(roof.temperature_c() <= 90.);
    assert_eq!(w.condense_into(A, &mut roof, FULL), 0);
    assert_eq!(w.total_energy() + fire.energy() + roof.energy(), initial);
    assert_eq!(w.inventory().steam, u64::from(vapour - drops));
}

#[test]
fn hot_water_through_a_gate_then_a_pump_and_a_drain_closes_the_ledger() {
    let mut w = pool();
    let mut fire = HeatStore::at(FULL, 220).unwrap();
    w.contact(A, &mut fire, u32::MAX);
    let start = w.total_energy();
    w.set_gate(A, B, false);
    w.tick();
    assert_eq!(w.temperature_c(B), None);
    assert_eq!(w.temperature_c([14, 0, 0]), Some(120.));
    w.set_gate(A, B, true);
    w.tick();
    assert_eq!(w.temperature_c(B), Some(120.));
    assert_eq!(w.transfer(B, B, Species::Water, FULL), 0);
    let n = w.transfer(B, [17, 0, 0], Species::Water, FULL);
    assert!(n > 0);
    assert_eq!(w.total_energy(), start);
    let (out, energy) = w.withdraw([17, 0, 0], Species::Water, n);
    assert_eq!(out, n);
    assert_eq!(energy, 100 * u64::from(n));
    assert_eq!(w.total_energy() + energy, start);
}

#[test]
fn conduction_wakes_full_cells_and_stops_at_closed_faces() {
    let mut w = pool();
    for x in [14, 16, 17] {
        w.add([x, 0, 0], Species::Water, FULL);
    }
    for _ in 0..5 {
        w.tick();
    }
    w.set_gate(A, B, false);
    let mut fire = HeatStore::at(FULL, 220).unwrap();
    w.contact(A, &mut fire, u32::MAX);
    let heat = w.total_energy();
    for _ in 0..16 {
        w.tick();
    }
    assert!(w.temperature_c([14, 0, 0]).unwrap() > 60.);
    assert_eq!(w.temperature_c(B), Some(20.));
    w.set_gate(A, B, true);
    for _ in 0..600 {
        w.tick();
    }
    for x in 14..=17 {
        assert!((w.temperature_c([x, 0, 0]).unwrap() - 45.).abs() < 0.01);
    }
    assert_eq!(w.total_energy(), heat);
    assert_eq!(w.tick(), FlowStats::default());
}

#[test]
fn smoke_steam_water_move_with_their_heat_and_survive_cold_restart() {
    let mut w = pool();
    w.take(A, Species::Water, 30000);
    w.add(A, Species::Steam, 12000);
    w.add(A, Species::Smoke, 18000);
    let mut fire = HeatStore::at(FULL, 220).unwrap();
    w.contact(A, &mut fire, u32::MAX);
    let heat = w.total_energy();
    let body = BTreeSet::from([A, [14, 0, 0]]);
    let empty = BTreeSet::new();
    assert!(w.move_solid(&empty, &body, 0).is_err());
    assert_eq!(w.total_energy(), heat);
    w.move_solid(&empty, &body, 12).unwrap();
    assert_eq!(w.temperature_c(B), Some(120.));
    w.move_solid(&body, &empty, 0).unwrap();
    for _ in 0..10 {
        w.tick();
        assert_eq!(w.total_energy(), heat);
    }
    w.park([1, 0, 0]).unwrap();
    assert_eq!(w.total_energy(), heat);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("warm");
    w.checkpoint(&path, 1, b"smoke").unwrap();
    let (mut copy, _) = FluidWorld::load(&path, 0, 1).unwrap();
    assert_eq!(copy.total_energy(), heat);
    copy.unpark([1, 0, 0]).unwrap();
    w.unpark([1, 0, 0]).unwrap();
    for _ in 0..60 {
        assert_eq!(w.tick(), copy.tick());
        assert_eq!(copy.total_energy(), heat);
        for x in 14..=17 {
            let p = [x, 0, 0];
            assert_eq!(w.sample(p), copy.sample(p));
            assert_eq!(w.temperature_c(p), copy.temperature_c(p));
        }
    }
}

#[test]
fn reservoir_limits_and_exported_steam_are_explicit() {
    assert!(HeatStore::at(0, 100).is_none());
    assert!(HeatStore::at(1, 19).is_none());
    assert!(HeatStore::at(1, 533).is_none());
    assert!(HeatStore::from_energy(1, 513).is_none());
    let mut hot = HeatStore::at(u32::MAX, 532).unwrap();
    let mut w = pool();
    let missing = [-40, 0, 0];
    assert_eq!(w.contact(missing, &mut hot, 1), 0);
    assert_eq!(w.boil(missing, 1), 0);
    assert_eq!(w.condense_into(missing, &mut hot, 1), 0);
    assert_eq!(w.withdraw(missing, Species::Smoke, FULL), (0, 0));
    assert_eq!(w.transfer(missing, A, Species::Water, 1), 0);
    assert_eq!(w.contact(B, &mut hot, u32::MAX), 0);
    assert_eq!(w.contact(A, &mut hot, 0), 0);
    let initial = hot.energy();
    w.contact(A, &mut hot, 100 * FULL);
    assert_eq!(w.boil(A, 100), 100);
    assert_eq!(w.transfer(A, B, Species::Steam, 100), 100);
    let (m, q) = w.withdraw(B, Species::Steam, FULL);
    assert_eq!(m, 100);
    assert_eq!(
        q,
        u64::from(100 * (LATENT + 100) - 100 * 100 * LATENT / FULL - 1)
    );
    assert_eq!(w.total_energy() + q + hot.energy(), initial);
    assert_eq!(w.total_energy(), w.pages[&[0; 3]].energy());
}

#[test]
fn counterflow_and_pipe_pressure_conserve_enthalpy() {
    let mut w = FluidWorld::default();
    let mut fire = HeatStore::at(FULL * 3, 180).unwrap();
    for x in 14..=17 {
        for z in -2..=0 {
            let p = [x, 0, z];
            w.set_open(p, true);
            if z == 0 || x == 14 {
                w.add(p, Species::Water, FULL);
            }
        }
    }
    let p = [14, 0, -2];
    w.contact(p, &mut fire, u32::MAX);
    assert!(w.add_pipe(&[[14, 0, 0], A, B, [17, 0, 0]]));
    let heat = w.total_energy();
    assert!(w.tick().pressure > 0);
    assert!(w.temperature_c([17, 0, -1]).unwrap() > 20.);
    assert_eq!(w.total_energy(), heat);
    let mut w = FluidWorld::default();
    let above = [15, 0, -1];
    for p in [above, A] {
        w.set_open(p, true);
    }
    w.add(above, Species::Water, FULL);
    w.add(A, Species::Smoke, FULL);
    w.contact(A, &mut fire, 80 * FULL);
    let heat = w.total_energy();
    w.tick();
    assert_eq!(w.sample(above).unwrap().smoke, FULL);
    assert_eq!(w.temperature_c(above), Some(95.));
    assert_eq!(w.temperature_c(A), Some(25.));
    assert_eq!(w.total_energy(), heat);
}

#[test]
fn one_unit_and_noop_contacts_do_not_wake_a_sleeping_page() {
    let mut w = FluidWorld::default();
    let mut hot = HeatStore::at(FULL, 120).unwrap();
    let mut cold = HeatStore::at(FULL, 20).unwrap();
    assert_eq!(hot.temperature_c(), 120.);
    for p in [A, B] {
        w.set_open(p, true);
    }
    w.set_gate(A, B, false);
    w.add(A, Species::Water, 1);
    assert_eq!(w.contact(A, &mut hot, 1), 1);
    assert_eq!(w.temperature_c(A), Some(21.));
    assert_eq!(w.transfer(A, B, Species::Water, 1), 1);
    assert_eq!(w.temperature_c(B), Some(21.));
    assert_eq!(w.withdraw(B, Species::Water, 1), (1, 1));
    assert_eq!(w.total_energy(), 0);
    w.add(A, Species::Steam, 1);
    w.contact(A, &mut hot, 70);
    assert_eq!(w.temperature_c(A), Some(90.));
    assert_eq!(w.condense_into(A, &mut cold, 1), 1);
    w.add(B, Species::Smoke, FULL);
    for _ in 0..3 {
        w.tick();
    }
    assert_eq!(w.boil(A, 1), 0);
    assert_eq!(w.withdraw(A, Species::Smoke, 1), (0, 0));
    assert_eq!(w.transfer(A, B, Species::Water, 1), 0);
    assert_eq!(w.tick(), FlowStats::default());
}

#[test]
fn a_drop_beside_a_deeper_column_exchanges_heat_by_capacity() {
    let mut w = FluidWorld::default();
    let mut fire = HeatStore::at(FULL, 220).unwrap();
    for p in [A, B] {
        w.set_open(p, true);
    }
    w.add(A, Species::Water, 100);
    w.add(B, Species::Water, 99);
    w.contact(A, &mut fire, 10000);
    w.tick();
    // The single quantum imbalance is too small to move water.
    assert_eq!(w.temperature_c(B), Some(20. + 621. / 99.));
    assert_eq!(w.temperature_c(A), Some(20. + 9379. / 100.));
    w.add(A, Species::Water, 100);
    w.tick();
    assert_eq!(w.temperature_c(B), Some(20. + 3217. / 149.));
    assert_eq!(w.total_energy(), 10000);
}
