use super::*;

#[test]
fn diagonals_are_camera_relative_and_never_faster() {
    let input = InputState {
        forward: true,
        right: true,
        up: true,
        ..Default::default()
    };
    let c = controls(input, -std::f32::consts::FRAC_PI_2, true);
    let [x, y] = c.wish;
    assert!((x.hypot(y) - 1.).abs() < 1e-5 && x > 0. && y < 0.);
    assert!(c.struggle && c.winch && !c.spread);
    let along_y = controls(input, std::f32::consts::FRAC_PI_4, false).wish;
    assert!(along_y[0].abs() < 1e-5 && (along_y[1] - 1.).abs() < 1e-5);
    let back = InputState {
        back: true,
        left: true,
        down: true,
        ..Default::default()
    };
    let c = controls(back, 0., false);
    assert!(c.wish[0] < 0. && c.wish[1] < 0. && c.spread && !c.struggle);
}

#[test]
fn the_guided_trial_ends_with_the_walker_and_box_free() {
    let mut p = Pit::new();
    for _ in 0..900 {
        let c = cycle(&mut p);
        p.step(c);
        if p.tick == 360 {
            assert!(p.spring && p.person.depth > 0.6 && p.sunk[0] > 0.18);
        }
    }
    assert!(!p.spring && p.person.pos[1] > 42.);
    assert_eq!(p.person.depth, 0.);
    assert_eq!(p.sunk, [0., 0., 1.]);
}

#[test]
fn the_starch_tour_shows_the_drop_then_a_crossing_and_a_stop() {
    let mut b = oobleck::Bath::new();
    b.release();
    for _ in 0..1100 {
        oobleck::step(&mut b, Controls::default(), true);
        match b.tick {
            300 => {
                let [a, z] = b.depths();
                assert!(a > 0.35 && z < 0.03);
            }
            540 => assert!(b.person.pos[1] < -42. && b.person.depth < 0.04),
            690 => assert!(b.locked() > 0.7 && b.person.depth < 0.08),
            880 => assert!(b.locked() < 0.03 && b.person.depth > 0.55),
            925 => assert!(b.person.pos[1] > 0. && b.person.depth > 0.75),
            _ => {}
        }
    }
    assert!(b.person.pos[1] > 42. && b.person.depth == 0.);
}

#[test]
fn the_starch_tour_finishes_with_a_single_drop_and_a_puddle() {
    let mut b = oobleck::Bath::new();
    b.release();
    for _ in 0..1230 {
        oobleck::step(&mut b, Controls::default(), true);
    }
    let ball = b.ball.as_ref().unwrap();
    assert!(ball.clearance_m() > 0.5);
    for _ in 0..1200 {
        oobleck::step(&mut b, Controls::default(), true);
    }
    assert_eq!(b.ball.as_ref().unwrap().volume(), 0);
    assert!(b.cells.iter().all(|c| c.column().depth() > 0));
}
