use super::tank::*;
use roxlap_scene::Scene;
use std::time::{Duration, Instant};

#[test]
fn sealed_tank_lifts_a_real_crate_and_recovers_after_a_full_stroke() {
    let mut tank = Tank::new();
    let scene = Scene::new();
    let water = tank.water.inventory();
    let mut timings = Vec::new();
    let mut baseline = (0., 0.);
    let mut high = (0., 0.);
    let mut deepest = 0_f64;
    let deadline = Instant::now() + Duration::from_secs(30);
    for tick in 0..860 {
        match tick {
            120 => {
                baseline = (tank.level(), tank.crate_z());
                tank.toggle();
            }
            460 => {
                high = (tank.level(), tank.crate_z());
                tank.toggle();
            }
            760 => {
                tank.drop_crate();
                assert!(tank.crate_z() < baseline.1 - 20.);
            }
            _ => {}
        }
        let start = Instant::now();
        while !tank.step(&scene) {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(1));
        }
        timings.push(start.elapsed());
        assert_eq!(tank.water.inventory(), water);
        assert!(tank.rejected.is_none());
        if tick > 760 {
            deepest = deepest.max(tank.crate_z());
        }
    }
    timings.sort();
    eprintln!(
        "baseline={baseline:?}, high={high:?}, final={:?}, deepest={deepest}, p50={:?} p95={:?} worst={:?}",
        (tank.level(), tank.crate_z()),
        timings[430],
        timings[817],
        timings.last()
    );
    assert!(baseline.0 > 7.1 && baseline.0 < 7.5);
    assert!(high.0 > baseline.0 + 1.35);
    assert!(high.1 < baseline.1 - 4.);
    assert!(deepest > baseline.1 + 2.);
    assert!((tank.level() - baseline.0).abs() < 0.3);
    assert!((tank.crate_z() - baseline.1).abs() < 1.2);
}

#[test]
fn full_tank_refuses_a_stroke_then_retries_after_drainage() {
    use roxlap_fluids::flow::{FULL, MoveFailure, Species};
    let mut t = Tank::new();
    let scene = Scene::new();
    let start = t.piston_z();
    for x in 0..WIDTH as i32 {
        for y in 0..DEPTH as i32 {
            for z in 0..16 {
                t.water.add([x, y, z], Species::Water, FULL);
            }
        }
    }
    let full = t.water.inventory();
    assert_eq!(t.depth(0, 0), 16.);
    t.toggle();
    assert!(t.step(&scene));
    let err = t.rejected.unwrap();
    assert_eq!(err.reason, MoveFailure::NoRoom);
    assert_eq!(err.rejected.water, 64 * u64::from(FULL));
    assert_eq!(t.piston_z(), start);
    assert_eq!(t.water.inventory(), full);
    for x in 0..16 {
        for y in 0..10 {
            t.water.take([x, y, 0], Species::Water, FULL);
        }
    }
    let left = t.water.inventory();
    for _ in 0..4 {
        assert!(t.step(&scene));
    }
    assert_eq!(t.piston_z(), start + CELL);
    assert_eq!(t.water.inventory(), left);
}

#[test]
fn cold_floor_and_a_drop_dont_double_advance_the_piston() {
    use roxlap_scene::{GridTransform, VoxColor};
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    scene.grid_mut(id).unwrap().set_rect(
        glam::IVec3::new(15, -8, 180),
        glam::IVec3::new(36, 12, 181),
        Some(VoxColor(0x8080_8080)),
    );
    let mut t = Tank::new();
    let start = t.piston_z();
    let water = t.water.inventory();
    assert_eq!(
        water.water,
        24 * 10 * 7 * u64::from(roxlap_fluids::flow::FULL)
    );
    assert!(t.water.is_solid([2, 1, 0]));
    t.toggle();
    assert!(!t.step(&scene));
    assert_eq!(t.water.tick_number(), 0);
    t.drop_crate();
    assert!(t.water.is_solid([16, 3, 0]));
    assert!(t.water.is_solid([20, 7, 3]));
    assert!(!t.water.is_solid([20, 7, 4]));
    assert!(!t.water.is_solid([20, 7, 10]));
    let deadline = Instant::now() + Duration::from_secs(5);
    while t.water.tick_number() < 4 {
        if !t.step(&scene) {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(Instant::now() < deadline);
    }
    assert_eq!(t.piston_z(), start + CELL);
    assert_eq!(t.water.inventory(), water);
}
