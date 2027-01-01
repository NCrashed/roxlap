//! Public surface tests for a local wet bank and its ambient ports.
use roxlap_fluids::{
    flow::{FULL as V, FluidWorld, Species, WaterColumn},
    granular::{Bank, FULL as S, Soil},
};

#[test]
fn fractional_floor_limits_an_inlet_and_rejects_a_sealed_squeeze() {
    assert!(WaterColumn::new(4, 3).is_none());
    let mut w = FluidWorld::default();
    let p = [15, 0, 0];
    w.set_open(p, true);
    w.add(p, Species::Water, V);
    let mut c = WaterColumn::new(V / 4, V).unwrap();
    assert_eq!(c.feed(&mut w, p, V), 3 * V / 4);
    assert_eq!(w.inventory().water, u64::from(V / 4));
    assert!(!c.set_floor(V / 4 + 1));
    assert_eq!((c.floor(), c.level(), c.room()), (V / 4, V, 0));
    assert_eq!(c.release(&mut w, [16, 0, 0], V), 0);
    assert_eq!(c.release(&mut w, p, V), 3 * V / 4);
    assert!(c.set_floor(V));
    assert_eq!(w.inventory().water, u64::from(V));
    assert_eq!(w.tick().changed, 0);
}

#[test]
fn equal_heads_stop_even_with_different_depths() {
    let mut a = WaterColumn::new(0, V).unwrap();
    let mut b = WaterColumn::new(V / 2, V).unwrap();
    assert_eq!(a.pour(u32::MAX), V);
    assert_eq!(a.flow_to(&mut b, 42), 42);
    assert_eq!(b.flow_to(&mut a, V), 0);
    assert_eq!(a.flow_to(&mut b, V), V / 4 - 42);
    assert_eq!(a.flow_to(&mut b, V), 0);
    assert_eq!((a.depth(), b.depth()), (3 * V / 4, V / 4));
}

fn bank(sand: u32, water: u32) -> Bank {
    let mut b = Bank::new(0, 8 * V).unwrap();
    assert_eq!(b.deposit(sand), sand);
    assert_eq!(b.pour(water), water);
    b
}
fn totals(b: &Bank) -> [u32; 2] {
    [b.water() + b.pores(), b.sand() + b.suspended()]
}

#[test]
fn damp_slope_holds_while_dry_and_saturated_slump() {
    let soil = Soil::default();
    for q in [0, (V - S) / 2, V - S] {
        let mut a = bank(S, q);
        let mut b = bank(0, 0);
        for _ in 0..100 {
            a.finish(soil);
        }
        assert_eq!(a.pores(), q);
        let moved = a.slump_to(&mut b);
        assert_eq!(moved == 0, q == (V - S) / 2);
        assert_eq!(a.sand() + b.sand(), S);
        assert_eq!(totals(&a)[0] + totals(&b)[0], q);
    }
}

#[test]
fn seepage_uses_connected_pores_and_clean_discharge() {
    let mut a = bank(S, V - S);
    let mut b = bank(S, 0);
    let mut high = Bank::new(V, 3 * V).unwrap();
    high.deposit(S);
    let soil = Soil::default();
    for _ in 0..100 {
        a.finish(soil);
    }
    assert_eq!(a.seep_to(&mut high, soil.permeability), 0);
    assert_eq!(a.seep_to(&mut b, 0), 0);
    assert_eq!(a.seep_to(&mut b, 11), 11);
    assert_eq!(b.seep_to(&mut a, V), 0);
    let p = [0; 3];
    let mut w = FluidWorld::default();
    assert_eq!(b.drain_to(&mut w, p, 11), 0);
    w.set_open(p, true);
    assert_eq!(b.drain_to(&mut w, p, 11), 11);
    assert_eq!(a.pores() + w.sample(p).unwrap().water, V - S);
    assert_eq!(b.sand(), S);
}

#[test]
fn static_pool_does_not_erode_and_a_sealed_bed_cannot_grow() {
    let mut a = bank(S, 7 * V);
    assert_eq!(a.deposit(S), 0);
    let mut b = a.clone();
    for _ in 0..200 {
        assert_eq!(a.runoff_to(&mut b, Soil::default()).water, 0);
        a.finish(Soil::default());
        b.finish(Soil::default());
        assert_eq!(a.suspended(), 0);
        assert_eq!(totals(&a), [7 * V, S]);
    }
    assert_eq!(a.pour(V), V - S);
    assert_eq!(a.pour(1), 0);
    assert_eq!(a.dig(S), S);
    assert_eq!(totals(&a), [8 * V - S, 0]);
    assert_eq!(a.pores(), 0);
}

#[test]
fn recirculation_and_metered_outfall_conserve_both_inventories() {
    let soil = Soil::default();
    for open in [false, true] {
        let mut a = bank(4 * S, 0);
        let mut b = bank(0, 0);
        let mut w = FluidWorld::default();
        let p = [0; 3];
        w.set_open(p, true);
        w.add(p, Species::Water, V);
        let mut out = [0, 0];
        let mut peak = 0;
        for _ in 0..400 {
            a.feed(&mut w, p, V / 2);
            let flux = a.runoff_to(&mut b, soil);
            peak = peak.max(flux.sediment);
            if open {
                let f = b.withdraw(V / 128);
                out[0] += f.water;
                out[1] += f.sediment;
            }
            b.drain_to(&mut w, p, V / 4);
            a.finish(soil);
            b.finish(soil);
            let [wa, sa] = totals(&a);
            let [wb, sb] = totals(&b);
            assert_eq!(wa + wb + out[0] + w.sample(p).unwrap().water, V);
            assert_eq!(sa + sb + out[1], 4 * S);
        }
        assert!(peak > 0);
        assert!(b.sand() > 0);
        assert_eq!(out[1] > 0, open);
        for _ in 0..300 {
            b.finish(soil);
        }
        assert_eq!(b.suspended(), 0);
    }
}

#[test]
fn port_preserves_heat_and_rejects_unavailable_water() {
    use roxlap_fluids::flow::HeatStore;
    let mut w = FluidWorld::default();
    let mut a = bank(S, 0);
    let p = [0; 3];
    assert_eq!(a.feed(&mut w, p, V), 0);
    w.set_open(p, true);
    w.add(p, Species::Water, V);
    w.contact(p, &mut HeatStore::at(V, 100).unwrap(), 100);
    assert_eq!(a.feed(&mut w, p, V), 0);
    assert_eq!(w.total_energy(), 100);
}
#[test]
fn discharge_threshold_and_stranding_are_measured_at_the_face() {
    let mut a = bank(S, 2 * V);
    let mut b = bank(0, 0);
    let mut soil = Soil::default();
    soil.discharge = soil.shear;
    assert_eq!(a.runoff_to(&mut b, soil).water, soil.shear);
    assert_eq!(a.sand(), S);
    soil.discharge = soil.shear + 1200;
    let f = a.runoff_to(&mut b, soil);
    assert_eq!(a.sand(), S - 100);
    assert_eq!(f.water + f.sediment, soil.discharge);
    assert_eq!(a.suspended() + b.suspended(), 100);
    let mut w = FluidWorld::default();
    let p = [0; 3];
    for _ in 0..2 {
        w.set_open(p, true);
        a.drain_to(&mut w, p, V);
        w.take(p, Species::Water, V);
    }
    assert_eq!((a.water(), a.suspended()), (0, 0));
    assert_eq!(a.sand() + b.suspended(), S);
}

#[test]
fn preset_budgets_and_one_quantum_edges() {
    let soil = Soil::default();
    assert_eq!(
        [soil.permeability, soil.discharge, soil.shear, soil.settling],
        [512, 21845, 2048, 320]
    );
    let mut stone = Bank::new(1, 1).unwrap();
    assert_eq!(stone.saturation(), 0.);
    assert_eq!(stone.pour(1), 0);
    let mut a = bank(S, 1);
    let mut b = bank(0, 0);
    assert_eq!(a.runoff_to(&mut b, soil).water, 1);
    assert_eq!(a.slump_to(&mut b), 6826);
    let mut partial = bank(S, (V - S) / 2);
    partial.finish(Soil {
        permeability: V,
        ..soil
    });
    assert_eq!(partial.table(), V / 2);
    assert_eq!(partial.seep_to(&mut b, V), V / 16);
    let mut target = bank(1, 0);
    assert_eq!(partial.seep_to(&mut target, V), 1);
    assert_eq!((target.pores(), target.water()), (1, 0));
    let mut bare = bank(0, 0);
    assert_eq!(partial.seep_to(&mut bare, 5), 5);
    assert_eq!(bare.water(), 5);
    let mut wet = bank(S, V);
    wet.finish(Soil {
        permeability: V,
        ..soil
    });
    let mut w = FluidWorld::default();
    let p = [0; 3];
    w.set_open(p, true);
    assert_eq!(wet.drain_to(&mut w, p, S + 1), S + 1);
    assert_eq!(wet.pores(), V - S - 1);
}

#[test]
fn suspended_load_and_settlement_use_the_accepted_rate() {
    let soil = Soil {
        permeability: 0,
        discharge: 12000,
        shear: 0,
        settling: 2,
    };
    let mut a = bank(S, V);
    let mut b = bank(0, 0);
    let flow = a.runoff_to(&mut b, soil);
    assert_eq!(flow.sediment, 180);
    let mut w = FluidWorld::default();
    let p = [0; 3];
    w.set_open(p, true);
    // Retain one carrier per suspended quantum at the transport limit.
    b.drain_to(&mut w, p, flow.water - flow.sediment);
    assert_eq!(b.suspended(), 180);
    b.finish(soil);
    assert_eq!(b.suspended(), 180);
    b.finish(soil);
    assert_eq!(b.suspended(), 178);
    let mut high = Bank::new(2 * V, 8 * V).unwrap();
    high.deposit(S);
    high.pour(V);
    high.runoff_to(&mut a, soil);
    let stock = high.sand();
    high.drain_to(&mut w, p, high.water() - high.suspended());
    high.runoff_to(&mut b, soil);
    assert_eq!(stock, high.sand());
}

#[test]
fn nearly_full_pores_and_damp_cliff() {
    let soil = Soil {
        permeability: V,
        ..Soil::default()
    };
    let mut wet = bank(2 * S, V - S);
    wet.finish(soil);
    let mut dry = bank(0, 0);
    assert_eq!(wet.slump_to(&mut dry), 17066);
    let mut high = bank(2 * S, 2 * (V - S));
    let mut low = bank(S, V - S - 1);
    high.finish(soil);
    low.finish(soil);
    assert_eq!(high.seep_to(&mut low, V), 1);
    assert_eq!(low.saturation(), 1.);
    let mut near = bank(S, V - S - 6);
    near.finish(soil);
    assert_eq!(low.seep_to(&mut near, V), 2);
}
