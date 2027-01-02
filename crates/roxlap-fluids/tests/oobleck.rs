//! Impact response, relaxation and conservative exchange in a shallow starch bath.
use roxlap_fluids::{
    flow::{FULL, WaterColumn},
    granular::{Dilatant, Footing, Suspension},
};

const DT: f32 = 1. / 60.;
fn cell(depth: u32) -> Suspension {
    let mut c = WaterColumn::new(0, 8 * FULL).unwrap();
    c.pour(depth);
    Suspension::new(c, Dilatant::default())
}

#[test]
fn the_same_uneven_pool_locks_and_levels_again_without_losing_a_drop() {
    let (mut high, mut low) = (cell(4 * FULL), cell(0));
    high.advance(3., DT);
    assert_eq!(high.locked(), 1.);
    assert_eq!(high.exchange(&mut low, DT), 0);
    for _ in 0..180 {
        high.advance(0., DT);
        high.exchange(&mut low, DT);
        assert_eq!(high.column().depth() + low.column().depth(), 4 * FULL);
    }
    assert!(high.locked() < 0.05);
    assert!(high.column().depth().abs_diff(low.column().depth()) <= 1);
}

#[test]
fn jammed_receivers_resist_inflow_and_empty_columns_cannot_store_a_lock() {
    let (mut low, mut high) = (cell(0), cell(4 * FULL));
    low.advance(4., DT);
    assert_eq!(low.locked(), 0.);
    assert!(low.exchange(&mut high, DT) > 0);
    low.advance(4., DT);
    assert_eq!(high.exchange(&mut low, DT), 0);
    let held = low.column().depth();
    assert_eq!(low.take(u32::MAX), held);
    assert_eq!(low.locked(), 0.);
    assert_eq!(low.pour(u32::MAX), 8 * FULL);
    assert_eq!(low.locked(), 0.);
    assert_eq!(low.exchange(&mut high, 0.), 0);
}

#[test]
fn static_weight_sinks_while_repeated_impacts_hold_the_same_load_up() {
    let stamp = Footing {
        mass_kg: 740.,
        area_m2: 0.64,
        volume_m3: 0.46,
        height_m: 1.2,
    };
    let trial = |speed, repeat| {
        let mut sample = cell(4 * FULL);
        let mut z = 0.;
        let mut early = 0.;
        for tick in 0..360 {
            let contact = tick == 0 || (repeat && tick % 24 == 0);
            sample.advance(if contact { speed } else { 0. }, DT);
            z = stamp.settle_in(z, sample.support(0.25), 0., DT, 1250.);
            if tick == 45 {
                early = z;
            }
        }
        (early, z)
    };
    let slow = trial(0.25, true);
    let drop = trial(4., false);
    assert!(slow.0 > 0.3 && drop.0 < 0.03);
    assert_eq!(trial(4., true), (0., 0.));
    assert_eq!(slow.1, 1.);
    assert_eq!(drop.1, 1.);
}

#[test]
fn response_scales_with_speed_and_relaxes_in_seconds() {
    let mut c = WaterColumn::new(FULL, 6 * FULL).unwrap();
    c.pour(2 * FULL);
    let mut a = Suspension::new(
        c,
        Dilatant {
            onset_m_s: 2.,
            relaxation_s: 0.5,
            locked_kpa: 60.,
            ..Default::default()
        },
    );
    a.advance(3., DT);
    assert_eq!(a.locked(), 0.5);
    assert_eq!(a.support(0.25).depth_m, 0.5);
    assert_eq!(a.support(0.25).strength_kpa, 30.);
    let mut b = a.clone();
    a.advance(0., 0.5);
    for _ in 0..30 {
        b.advance(0., DT);
    }
    assert!((a.locked() - 0.5 / std::f32::consts::E).abs() < 1e-6);
    assert!((a.locked() - b.locked()).abs() < 1e-5);
}

#[test]
fn partial_locks_slow_down_both_directions_and_respect_the_sill() {
    let mut a = cell(4 * FULL);
    let mut b = cell(2 * FULL);
    a.advance(1.35, DT);
    let mut high = a.clone();
    let mut low = b.clone();
    let flux = a.exchange(&mut b, DT);
    assert!((6220..6260).contains(&flux));
    assert_eq!(low.exchange(&mut high, DT), flux);
    assert_eq!(a.column().depth(), 4 * FULL - flux);
    assert_eq!(b.column().depth(), 2 * FULL + flux);
    let mut blocked = Suspension::new(WaterColumn::new(0, 7).unwrap(), Dilatant::default());
    assert_eq!(b.exchange(&mut blocked, 60.), 7);
    assert_eq!(b.exchange(&mut blocked, 60.), 0);
    let mut step = Suspension::new(
        WaterColumn::new(6 * FULL, 8 * FULL).unwrap(),
        Dilatant::default(),
    );
    assert_eq!(a.exchange(&mut step, 10.), 0);
    a.advance(1.8, 0.);
    assert!((a.locked() - 0.5).abs() < 0.001);
}

#[test]
fn density_sets_the_float_line_in_a_relaxed_bath() {
    let bath = cell(6 * FULL);
    let load = Footing {
        mass_kg: 125.,
        area_m2: 0.25,
        volume_m3: 0.25,
        height_m: 1.,
    };
    let mut depth = 0.;
    for _ in 0..300 {
        depth = load.settle_in(depth, bath.support(0.25), 0., DT, 1250.);
    }
    assert!((depth - 0.4).abs() < 0.001);
}

#[test]
fn displacement_pushes_a_head_without_squeezing_away_volume() {
    let (mut a, mut b) = (cell(4 * FULL), cell(4 * FULL));
    assert!(!a.set_floor(5 * FULL));
    assert_eq!(a.column().level(), 4 * FULL);
    a.advance(4., DT);
    assert!(a.set_floor(FULL));
    assert_eq!(a.column().level(), 5 * FULL);
    assert_eq!(b.exchange(&mut a, DT), 0);
    a.advance(0., 2.);
    assert!(a.exchange(&mut b, DT) > 0);
    assert_eq!(a.column().depth() + b.column().depth(), 8 * FULL);
}
