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
