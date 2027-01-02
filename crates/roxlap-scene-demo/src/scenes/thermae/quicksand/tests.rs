use super::pit::*;

#[test]
fn the_spring_traps_the_box_and_stone_but_the_raft_stays_dry() {
    let mut p = Pit::new();
    for _ in 0..120 {
        p.step(Controls::default());
    }
    assert_eq!(p.sunk, [0.; 3]);
    p.spring = true;
    for _ in 0..360 {
        p.step(Controls::default());
    }
    assert!((0.2..0.35).contains(&p.sunk[0]));
    assert_eq!(p.sunk[1], 0.);
    assert_eq!(p.sunk[2], 1.);
    p.spring = false;
    for _ in 0..360 {
        p.step(Controls::default());
    }
    assert!(p.sunk[0] > 0.2);
    let pull = Controls {
        winch: true,
        ..Controls::default()
    };
    p.step(pull);
    assert!(p.sunk[0] > 0.18);
    for _ in 0..120 {
        p.step(pull);
    }
    assert_eq!(p.sunk[0], 0.);
}

#[test]
fn a_walker_can_get_stuck_wait_and_back_out() {
    let mut p = Pit::new();
    let walk = Controls {
        wish: [0., -1.],
        ..Controls::default()
    };
    for _ in 0..100 {
        p.step(walk);
    }
    let depth = p.person.depth;
    assert!(p.person.pos[1] < 20.);
    let struggle = Controls {
        struggle: true,
        ..Controls::default()
    };
    for _ in 0..180 {
        p.step(struggle);
    }
    assert!(p.person.depth > depth + 0.25 && p.person.depth < 1.);
    assert!(p.pressure() > 0.65);
    let stuck = p.person.depth;
    for _ in 0..360 {
        p.step(Controls::default());
    }
    assert!(p.pressure() < 0.1);
    assert!((p.person.depth - stuck).abs() < 0.02);
    let spread = Controls {
        wish: [0., 1.],
        spread: true,
        ..Controls::default()
    };
    for _ in 0..360 {
        p.step(spread);
    }
    assert_eq!(p.person.depth, 0.);
    assert!(p.person.pos[1] > 40.);
}

#[test]
fn walking_on_firm_ground_pulls_the_boots_free() {
    let mut p = Pit::new();
    p.person.depth = 0.35;
    for _ in 0..100 {
        p.step(Controls {
            wish: [1., 0.],
            ..Default::default()
        });
    }
    assert_eq!(p.person.depth, 0.);
    assert!(p.person.pos[0] > 10.);
    assert!((p.person.yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-4);
}

#[test]
fn the_hoist_and_marked_edges_bound_walking_but_leave_a_route_in() {
    for x in [-75., 75.] {
        assert!(clear([x, 55.]));
        assert!(!clear([x * 1.01, 30.]));
    }
    assert!(clear([0., -55.]));
    assert!(!clear([0., 56.]));
    assert!((-55..56).all(|y| clear([0., y as f32])));
    for [x, y] in CARGO {
        assert!(!clear([x, y]));
    }
    assert!(!clear([-20., 11.]));
    assert!(clear([-19., 11.]));
    assert!(clear([-20., 12.]));
}

#[test]
fn steps_disturb_the_nearest_cells_and_spreading_reduces_shear() {
    let mut p = Pit::new();
    assert_eq!(p.tick, 0);
    assert_eq!(p.person.pos, [0., 50.]);
    for (i, s) in p.sites.iter().enumerate() {
        assert_eq!(index(s.pos), i);
    }
    p.person.pos = [-10., 14.];
    let mut c = Controls {
        wish: [0., -1.],
        spread: true,
        ..Default::default()
    };
    for _ in 0..15 {
        p.step(c);
    }
    assert_eq!(p.tick, 15);
    assert_eq!(p.pressure(), 0.);
    assert!((p.person.pos[1] - 10.75).abs() < 0.001);
    assert!(p.person.action > 0.9 && p.person.action < 1.);
    assert!((0.8..0.9).contains(&p.person.reach));
    assert!((p.person.phase - 2.25).abs() < 0.001);
    c.spread = false;
    for _ in 0..15 {
        p.step(c);
    }
    assert!((0.21..0.35).contains(&p.pressure()));
    for pos in [[10., 6.], [-10., -10.]] {
        assert_eq!(p.sites[index(pos)].sand.pressure(), 0.);
    }
    let here = p.person.pos;
    for _ in 0..90 {
        p.step(Controls::default());
    }
    assert_eq!(p.person.pos, here);
    assert!(p.person.action < 0.01 && p.person.reach < 0.01);
}

#[test]
fn the_spring_cannot_pull_the_walker_under_or_let_them_pop_back_up() {
    let mut p = Pit::new();
    p.person.pos = [-6., 6.];
    p.spring = true;
    for _ in 0..420 {
        p.step(Controls::default());
    }
    let depth = p.person.depth;
    assert!((0.7..0.9).contains(&depth));
    let slow = Controls {
        spread: true,
        ..Default::default()
    };
    for _ in 0..120 {
        p.step(slow);
    }
    assert!(p.person.depth > 0.4 && p.person.depth < depth);
    p.spring = false;
    for _ in 0..300 {
        p.step(slow);
    }
    assert_eq!(p.person.depth, 0.);
}

#[test]
fn walking_with_trapped_feet_is_slow_and_does_not_extract_them() {
    let mut p = Pit::new();
    p.person.pos = [0., 8.];
    p.person.depth = 0.5;
    let c = Controls {
        wish: [0., -1.],
        ..Default::default()
    };
    for _ in 0..15 {
        p.step(c);
    }
    assert_eq!(p.person.yaw, 0.);
    assert_eq!(p.person.depth, 0.5);
    assert!((7.1..7.3).contains(&p.person.pos[1]));
}
