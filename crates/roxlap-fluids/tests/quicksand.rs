//! Contact experiments in quarter-metre sand columns.
use roxlap_fluids::flow::FULL as WATER;
use roxlap_fluids::granular::{Bank, FULL, Footing, Quicksand, Soil};

const DT: f32 = 1. / 60.;
const BOX: Footing = Footing {
    mass_kg: 450.,
    area_m2: 0.64,
    volume_m3: 0.64,
    height_m: 1.,
};
fn column(layers: u32, water: u32) -> Bank {
    let mut b = Bank::new(WATER, 16 * WATER).unwrap();
    b.deposit(layers * FULL);
    b.pour(water);
    b.finish(Soil {
        permeability: u32::MAX,
        ..Soil::default()
    });
    b
}
#[test]
fn only_loose_wet_poorly_drained_sand_yields() {
    for (n, water, loose, drain, gives) in [
        (4, 2 * WATER, 1., 0.35, true),
        (4, 0, 1., 0.35, false),
        (4, WATER / 2, 1., 0.35, false),
        (4, 2 * WATER, 0.12, 0.35, false),
        (4, 2 * WATER, 1., 20., false),
        (0, 2 * WATER, 1., 0.35, false),
    ] {
        let b = column(n, water);
        let mut sand = Quicksand::new(loose, drain);
        let mut depth = 0.;
        for _ in 0..300 {
            sand.advance(&b, 1., 0., DT);
            depth = BOX.settle(depth, sand.support(&b, 0.25), 0., DT);
        }
        assert_eq!(depth > 0.1, gives, "{sand:?} {depth}");
        if !gives {
            assert_eq!(depth, 0.);
        }
        assert_eq!(b.water() + b.pores(), water);
        assert_eq!(b.sand(), n * FULL);
    }
}
#[test]
fn excess_drains_but_the_next_disturbance_meets_denser_sand() {
    let mut b = column(4, 2 * WATER);
    let mut s = Quicksand::new(1., 0.45);
    for _ in 0..180 {
        s.advance(&b, 1., 0., DT);
    }
    let first = s.pressure();
    let packed = s.compaction();
    assert!(first > 0.7 && packed > 0.);
    for _ in 0..600 {
        s.advance(&b, 0., 0., DT);
    }
    assert!(s.pressure() < 0.02);
    assert_eq!(s.compaction(), packed);
    for _ in 0..180 {
        s.advance(&b, 1., 0., DT);
    }
    assert!(s.pressure() < first);
    b.dig(4 * FULL);
    s.advance(&b, 1., 1., DT);
    assert_eq!(s.pressure(), 0.);
    assert_eq!(s.compaction(), 0.);
}

#[test]
fn one_spring_three_loads_and_a_slow_extraction() {
    let b = column(4, 2 * WATER);
    let mut s = Quicksand::new(1., 0.3);
    let plank = Footing {
        area_m2: 3.2,
        ..BOX
    };
    let rock = Footing {
        mass_kg: 1450.,
        height_m: 1.3,
        ..BOX
    };
    let loads = [BOX, plank, rock];
    let mut z = [0.; 3];
    for _ in 0..600 {
        s.advance(&b, 0., 1., DT);
        for (d, l) in z.iter_mut().zip(loads) {
            let prev = *d;
            *d = l.settle(prev, s.support(&b, 0.25), 0., DT);
            assert!(*d >= prev && *d <= 1.);
        }
    }
    assert!(z[0] > 0.15 && z[0] < 0.37, "{z:?}");
    assert_eq!(z[1], 0.);
    assert_eq!(z[2], 1.);
    let at = s.support(&b, 0.25);
    let upward = |force| z[0] - BOX.settle(z[0], at, force, DT);
    assert!(upward(6000.) > 0. && upward(24000.) < 4. * upward(6000.));
    assert!(upward(24000.) < z[0] / 4.);
    for _ in 0..150 {
        z[0] = BOX.settle(z[0], at, 6000., DT);
    }
    assert_eq!(z[0], 0.);
}

#[test]
fn pressure_builds_over_time_and_does_not_depend_on_tick_count() {
    let b = column(4, 2 * WATER);
    let mut a = Quicksand::new(1., 1.);
    let mut binned = a;
    a.advance(&b, 0., 0.25, 0.5);
    for _ in 0..30 {
        binned.advance(&b, 0., 0.25, DT);
    }
    assert!((a.pressure() - 0.31606).abs() < 0.0001);
    assert!((a.pressure() - binned.pressure()).abs() < 0.0001);
    for _ in 0..3600 {
        a.advance(&b, 1., 1., DT);
    }
    assert!((0.23..=0.24).contains(&a.compaction()));
}

#[test]
fn coarse_and_fine_contacts_approach_the_same_equilibrium_without_ejection() {
    let b = column(6, 3 * WATER);
    let mut soil = Quicksand::new(1., 0.);
    soil.advance(&b, 0., 1., 10.);
    let at = soil.support(&b, 0.25);
    let target = (BOX.mass_kg * 9.81 - at.strength_kpa * 1000. * BOX.area_m2)
        / (BOX.volume_m3 * 1900. * 9.81);
    let coarse = BOX.settle(0., at, 0., 3.);
    assert!(coarse < target && coarse > 0.8 * target);
    let first = BOX.settle(0., at, 0., DT);
    assert!((0.009..0.011).contains(&first));
    let tall = Footing {
        height_m: 2.,
        ..BOX
    };
    let short = Footing {
        height_m: 1.,
        volume_m3: 0.32,
        ..BOX
    };
    assert!(short.settle(0.35, at, 6500., DT) > tall.settle(0.35, at, 6500., DT));
    let mut z = 0.;
    for _ in 0..900 {
        z = BOX.settle(z, at, 0., DT);
    }
    assert!((z - target).abs() < 0.00001);
    let dry = Quicksand::new(0., 1.).support(&b, 0.25);
    assert_eq!(BOX.settle(z, dry, 0., DT), z);
}
