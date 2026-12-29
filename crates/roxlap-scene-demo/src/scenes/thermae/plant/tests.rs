use super::*;

fn run(b: &mut Bench, seconds: usize) {
    for _ in 0..seconds * 120 {
        b.step();
    }
}

#[test]
fn heat_starts_the_wheel_and_the_load_slows_it() {
    let mut b = Bench::default();
    assert_eq!(b.speed, 0.);
    run(&mut b, 6);
    let running = b.speed;
    assert!((4.0..7.0).contains(&running));
    b.brake = true;
    run(&mut b, 3);
    assert!(b.speed > 0. && b.speed < running / 3.);
    b.mode = Mode::Coast;
    run(&mut b, 35);
    assert!(b.speed.abs() < 0.001);
}

#[test]
fn reversing_a_hot_engine_freezes_the_sample_then_it_thaws() {
    let mut b = Bench::default();
    run(&mut b, 6);
    b.mode = Mode::Cool;
    run(&mut b, 6);
    assert!(b.speed < 0. && b.sample.kelvin() < 300.);
    run(&mut b, 9);
    assert!((0.05..0.95).contains(&b.sample.frozen()));
    assert_eq!(b.sample.kelvin(), MELT);
    run(&mut b, 40);
    assert_eq!(b.sample.frozen(), 1.);
    assert!(b.sample.kelvin() < MELT);
    b.mode = Mode::Heat;
    run(&mut b, 22);
    assert_eq!(b.sample.frozen(), 0.);
    assert!(b.sample.kelvin() > MELT && b.speed > 0.);
}

#[test]
fn motor_heat_and_friction_explain_all_stored_energy() {
    let mut b = Bench::default();
    let stored = |b: &Bench| b.hot * CAPACITY + b.sample.0 + 0.5 * INERTIA * b.speed * b.speed;
    for mode in [Mode::Heat, Mode::Cool, Mode::Coast] {
        b.mode = mode;
        for i in 0..6000 {
            b.brake = i % 1400 < 120;
            let before = stored(&b);
            let external = b.step();
            assert!((stored(&b) - before - external).abs() < 2e-12);
            assert!((0.0..TAU).contains(&b.angle));
            assert!(b.cycle().pressure_pa(b.angle) > 0.);
        }
    }
}

#[test]
fn sample_temperature_includes_sensible_heat_on_both_sides_of_the_plateau() {
    assert!((Bench::default().sample.kelvin() - ROOM).abs() < 1e-10);
    assert!((Sample(41.8).kelvin() - MELT - 10.).abs() < 1e-9);
    assert!((Sample(-FUSION - 21.).kelvin() - MELT + 10.).abs() < 1e-9);
    assert_eq!(Sample(-167.).frozen(), 0.5);
}

#[test]
fn flywheel_angle_follows_the_signed_motion() {
    let mut b = Bench::default();
    b.step();
    assert!((b.angle - 0.5 * b.speed * STEP).abs() < 1e-12);
}
