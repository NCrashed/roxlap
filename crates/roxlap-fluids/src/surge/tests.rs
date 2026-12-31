use super::*;

#[test]
fn a_box_at_rest_and_a_dry_valley_are_fixed_points() {
    let mut p = Floodplain::new([8, 6], 2., 9.81);
    for y in 0..6 {
        assert!(p.wall([3, y], true));
        for x in 4..8 {
            assert!(p.pour([x, y], 10., [0., 0.]));
        }
    }
    for _ in 0..50 {
        assert_eq!(p.advance(0.1), 0.);
    }
    assert_eq!(p.volume(), 240.);
    assert_eq!(p.sample([1, 1]), (0., [0., 0.]));
    assert_eq!(p.sample([5, 2]), (2.5, [0., 0.]));
    assert!(!p.pour([3, 0], 10., [1., 0.]));
    assert!(!p.wall([4, 1], true));
    assert!(p.wall([3, 2], false));
    p.advance(0.1);
    let (h, velocity) = p.sample([3, 2]);
    assert!(h > 0. && velocity[0] < 0.);
    assert!((p.volume() - 240.).abs() < 1e-8);
}

#[test]
fn a_fast_jet_diverts_around_a_pier_and_drains_only_at_the_sea() {
    let mut p = Floodplain::new([18, 9], 8., 157.);
    for y in 3..6 {
        p.wall([9, y], true);
    }
    let mut out = 0.;
    let mut sideways: f64 = 0.;
    for i in 0..300 {
        if i < 30 {
            p.pour([17, 4], 1500., [-160., 0.]);
        }
        out += p.advance(1. / 30.);
        sideways = sideways.max(p.sample([10, 5]).1[1]);
        assert!((out + p.volume() - 1500. * f64::from((i + 1).min(30))).abs() < 1e-6);
        for c in &p.cells {
            assert!(c.h >= 0. && c.h.is_finite());
        }
        assert_eq!(p.sample([9, 4]).0, 0.);
    }
    assert!(sideways > 10.);
    assert!(out > 30_000.);
    let mut restored: Floodplain = bincode::deserialize(&bincode::serialize(&p).unwrap()).unwrap();
    assert!(restored.matches([18, 9], 8., 157.));
    assert_eq!(p.advance(0.01), restored.advance(0.01));
    restored.cells[0].h = f64::NAN;
    assert!(!restored.matches([18, 9], 8., 157.));
}

#[test]
fn volume_and_momentum_are_mixed_before_bed_drag() {
    let mut p = Floodplain::new([3, 5], 2., 4.);
    for y in 0..5 {
        for x in 0..3 {
            p.pour([x, y], 4., [6., 0.]);
            p.pour([x, y], 4., [-2., 6.]);
        }
    }
    assert_eq!(p.sample([1, 4]), (2., [2., 3.]));
    let lost = p.advance(0.01);
    let wave = (8_f64).sqrt();
    let expected = 0.01 * 2. * 5. * wave;
    assert!((lost - expected).abs() < 1e-10);
    let (h, [u, v]) = p.sample([1, 2]);
    let decay = 1. + 0.01 * (0.12 + 0.014 * 13_f64.sqrt() / 2.4);
    assert!((h - 2.).abs() < 1e-10);
    assert!((u - 2. / decay).abs() < 1e-10);
    assert!((v - 3. / decay).abs() < 1e-10);
}

#[test]
fn courant_limit_keeps_a_local_disturbance_local_during_one_safe_step() {
    let mut p = Floodplain::new([7, 7], 8., 32.);
    p.pour([3, 3], 128., [0.; 2]);
    p.advance(0.25);
    assert_eq!(p.sample([3, 3]).0, 1.);
    assert_eq!(p.sample([1, 3]).0, 0.);
}

#[test]
fn reject_bad_parcels_without_touching_a_thin_film() {
    let mut p = Floodplain::new([1, 1], 1., 1.);
    assert!(p.pour([0, 0], 1e-8, [1., 0.]));
    assert!(!p.pour([0, 0], 0., [0.; 2]));
    assert!(!p.pour([0, 0], -1e-9, [0.; 2]));
    assert!(!p.pour([0, 0], 1., [f64::INFINITY, 0.]));
    assert_eq!(p.sample([0, 0]), (1e-8, [1., 0.]));
}

#[test]
fn flow_along_the_quay_is_not_outflow_perpendicular_to_it() {
    let mut p = Floodplain::new([1, 1], 1., 1.);
    p.pour([0, 0], 1., [-4., 0.]);
    assert!((p.advance(0.01) - 0.045).abs() < 1e-10);
}

#[test]
#[should_panic(expected = "unrepresentable flood time step")]
fn unrepresentable_time_step_does_not_loop_forever() {
    let mut field = Floodplain::new([2, 1], 1., 1.);
    assert!(field.pour([1, 0], 1., [1e30, 0.]));
    field.advance(1.);
}

#[test]
fn a_step_holds_back_shallow_water_and_balances_a_level_surface() {
    let bed = [0., 0., 3., 3., 0., 0., 3., 3.];
    let mut p = Floodplain::new([4, 2], 1., 10.);
    for y in 0..2 {
        p.wall([0, y], true);
        p.pour([1, y], 3., [0.; 2]);
    }
    assert_eq!(p.advance_over(0.5, &bed), 0.);
    assert_eq!(p.sample([2, 0]), (0., [0.; 2]));
    assert_eq!(p.sample([1, 1]), (3., [0.; 2]));
    for y in 0..2 {
        for x in 1..4 {
            p.pour([x, y], 2., [0.; 2]);
        }
    }
    p.advance_over(1., &bed);
    for y in 0..2 {
        for x in 1..4 {
            let (h, v) = p.sample([x, y]);
            assert_eq!(v, [0., 0.]);
            assert_eq!(h + bed[x + y * 4], 5.);
        }
    }
}

#[test]
fn overtopping_a_sill_preserves_volume_and_reverses_as_the_lower_pool_drains() {
    let mut p = Floodplain::new([6, 3], 2., 32.);
    let bed = [0., 0., 0., 2., 2., 2.].repeat(3);
    p.pour([2, 1], 120., [3., 0.]);
    let mut out = p.advance_over(0.04, &bed);
    assert!(p.sample([3, 1]).0 > 0.);
    assert!(p.sample([3, 1]).1[0] > 0.);
    for _ in 0..150 {
        out += p.advance_over(0.03, &bed);
        assert!(p.cells.iter().all(|c| c.valid()));
        assert!((p.volume() + out - 120.).abs() < 1e-8);
    }
    assert!(out > 95.);
}

#[test]
#[should_panic(expected = "bed")]
fn reject_wrong_bed_dimensions() {
    Floodplain::new([2, 2], 1., 1.).advance_over(1., &[0.]);
}

#[test]
fn the_vertical_step_supports_only_the_lower_bank_in_both_directions() {
    let shallow = Cell {
        h: 2.,
        ..Cell::default()
    };
    let deep = Cell {
        h: 5.,
        ..Cell::default()
    };
    for axis in 0..2 {
        let [a, b] = face(shallow, deep, -3., axis, 10.);
        assert_eq!((a.h, b.h), (0., 0.));
        assert_eq!((a.q[axis], b.q[axis]), (20., 125.));
        let [a, b] = face(deep, shallow, 3., axis, 10.);
        assert_eq!((a.q[axis], b.q[axis]), (125., 20.));
    }
}
