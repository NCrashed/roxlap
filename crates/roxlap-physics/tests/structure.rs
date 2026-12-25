//! Ground paths, shared loads and delayed structural failure.
use roxlap_physics::{DT, LoadGraph, MemberLoad, MemberState};

fn load(kg: f64, capacity: f64) -> MemberLoad {
    MemberLoad {
        mass_kg: kg,
        capacity_n: capacity,
    }
}

fn stress(state: MemberState) -> (f64, f64, f64) {
    let MemberState::Carrying {
        force_n,
        utilization,
        damage,
    } = state
    else {
        panic!("expected a load")
    };
    (force_n, utilization, damage)
}

#[test]
fn weight_follows_only_complete_paths_to_the_ground() {
    let mut g = LoadGraph::new(1.).unwrap();
    for bearings in [&[][..], &[], &[0], &[1], &[2, 3], &[4]] {
        g.add_member(bearings).unwrap();
    }
    let mut values = [
        Some(load(1., 500.)),
        Some(load(2., 500.)),
        Some(load(3., 500.)),
        Some(load(4., 500.)),
        Some(load(5., 500.)),
        Some(load(6., 500.)),
    ];
    let full = g.step(&values).unwrap();
    let force = |s| stress(s).0;
    assert!((force(full[0]) - 9.5 * 9.81).abs() < 1e-10);
    assert!((force(full[1]) - 11.5 * 9.81).abs() < 1e-10);
    values[0] = None;
    let left = g.step(&values).unwrap();
    assert_eq!(left[0], MemberState::Missing);
    assert!(!left[0].failed());
    assert_eq!(left[2], MemberState::Unsupported);
    assert!(left[2].failed());
    assert!((force(left[1]) - 17. * 9.81).abs() < 1e-10);
    values[1] = None;
    assert_eq!(g.step(&values).unwrap()[5], MemberState::Unsupported);
}

#[test]
fn overload_requires_sustained_weight_and_waits_for_the_host_cut() {
    let mut g = LoadGraph::new(4. * DT).unwrap();
    assert_eq!(g.add_member(&[]).unwrap(), 0);
    g.add_member(&[]).unwrap();
    g.add_member(&[0, 1]).unwrap();
    let mut v = [
        Some(load(0., 9.81)),
        Some(load(0., 9.81)),
        Some(load(2., 100.)),
    ];
    for _ in 0..10 {
        let s = g.step(&v).unwrap();
        assert_eq!(stress(s[0]), (9.81, 1., 0.));
    }
    v[0] = Some(load(0., 4.905));
    for i in 1..=4 {
        let s = g.step(&v).unwrap();
        assert_eq!(stress(s[0]), (9.81, 2., f64::from(i) / 4.));
        assert_eq!(s[0].failed(), i == 4);
        assert!(!s[1].failed());
    }
    assert_eq!(stress(g.step(&v).unwrap()[0]).2, 1.);
    v[0] = None;
    assert_eq!(stress(g.step(&v).unwrap()[1]), (19.62, 2., 0.25));
    v[0] = Some(load(0., 9.81));
    assert_eq!(stress(g.step(&v).unwrap()[1]).2, 0.);
    v[1] = Some(load(0., 0.1));
    assert!(g.step(&v).unwrap()[1].failed());
    v[1] = None;
    g.step(&v).unwrap();
    v[1] = Some(load(0., 4.905));
    assert_eq!(stress(g.step(&v).unwrap()[1]).2, 0.25);
}

#[test]
fn reject_invalid_topology_and_input_before_advancing_damage() {
    for bad in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(LoadGraph::new(bad).is_err());
    }
    let mut g = LoadGraph::new(2. * DT).unwrap();
    assert!(g.add_member(&[0]).is_err());
    g.add_member(&[]).unwrap();
    assert!(g.add_member(&[0, 0]).is_err());
    assert!(g.add_member(&[1]).is_err());
    g.add_member(&[]).unwrap();
    assert!(g.step(&[]).is_err());
    let a = Some(load(2., 9.81));
    for b in [
        Some(load(-1., 1.)),
        Some(load(f64::NAN, 1.)),
        Some(load(f64::MAX, 1.)),
        Some(load(0., 0.)),
        Some(load(0., -1.)),
        Some(load(0., f64::NAN)),
        Some(load(0., f64::INFINITY)),
    ] {
        assert!(g.step(&[a, b]).is_err());
    }
    assert_eq!(stress(g.step(&[a, None]).unwrap()[0]).2, 0.5);
}
