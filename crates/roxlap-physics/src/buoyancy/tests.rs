use super::*;
use crate::{Body, Config};

const REGION: [Anchor; 1] = [Anchor {
    center: DVec3::ZERO,
    radius: 200.,
}];

fn body(scale: f64, mass: f64) -> (PhysicsWorld, BodyId) {
    let mut w = PhysicsWorld::new(Config {
        units_per_meter: scale,
        ..Config::default()
    })
    .unwrap();
    let id = w
        .spawn(Body::cuboid(DVec3::ZERO, DVec3::splat(0.5 * scale), mass))
        .unwrap();
    (w, id)
}
fn water() -> WaterColumn {
    WaterColumn::new(0., 100., DVec3::ZERO)
}

#[test]
fn half_density_floats_at_half_draft_at_both_scales() {
    for s in [1., 12.] {
        let (mut w, id) = body(s, 500.);
        let scene = Scene::new();
        for _ in 0..60 {
            assert!(
                w.step_with_buoyancy(&scene, &REGION, &[id, id], |_| Some(water()))
                    .unwrap()
                    .advanced
            );
        }
        let state = w.body(id).unwrap();
        assert!(state.position.length() < 1e-6, "{state:?}");
        assert!(state.rotation.is_near_identity());
    }
}

#[test]
fn light_cargo_rises_and_drifts_while_stone_sinks() {
    for (mass, sign) in [(380., -1.), (2000., 1.)] {
        let (mut w, id) = body(1., mass);
        let scene = Scene::new();
        for _ in 0..30 {
            w.step_with_buoyancy(&scene, &REGION, &[id], |_| {
                Some(WaterColumn::new(-1., 100., DVec3::X * 2.))
            })
            .unwrap();
        }
        let state = w.body(id).unwrap();
        assert!(state.position.z * sign > 0.15, "{state:?}");
        assert!(state.position.x > 0.2 && state.velocity.x <= 2.001);
    }
}

#[test]
fn asymmetric_immersion_rolls_the_box_and_dry_samples_do_not_push() {
    let (mut w, id) = body(1., 500.);
    let scene = Scene::new();
    w.step_with_buoyancy(&scene, &REGION, &[id], |p| (p.x > 0.).then(water))
        .unwrap();
    assert!((w.body(id).unwrap().rotation * DVec3::X).z < 0.);
    for column in [
        None,
        Some(WaterColumn::new(-5., -1., DVec3::X)),
        Some(WaterColumn::new(1., 2., DVec3::X)),
        Some(WaterColumn::new(0., 2., DVec3::NAN)),
    ] {
        let (mut w, id) = body(1., 500.);
        w.step_with_buoyancy(&scene, &REGION, &[id], |_| column)
            .unwrap();
        assert!((w.body(id).unwrap().velocity - DVec3::Z * 9.81 * DT).length() < 1e-10);
    }
}

#[test]
fn cold_terrain_cannot_charge_a_body_with_repeated_impulses() {
    use roxlap_scene::{GridTransform, VoxColor};
    let (mut w, id) = body(1., 500.);
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::identity());
    scene.grid_mut(grid).unwrap().set_rect(
        glam::IVec3::new(0, 0, 6),
        glam::IVec3::new(3, 3, 7),
        Some(VoxColor(0x8080_8080)),
    );
    let mut samples = 0;
    let step = w
        .step_with_buoyancy(&scene, &REGION, &[id], |_| {
            samples += 1;
            Some(water())
        })
        .unwrap();
    assert!(!step.advanced);
    assert_eq!(samples, 0);
    assert_eq!(w.body(id).unwrap().velocity, DVec3::ZERO);
}

#[test]
fn leaving_water_removes_the_force_on_an_ordinary_step() {
    let (mut w, id) = body(1., 500.);
    let scene = Scene::new();
    w.step_with_buoyancy(&scene, &REGION, &[id], |_| Some(water()))
        .unwrap();
    let v = w.body(id).unwrap().velocity;
    w.step(&scene, &REGION).unwrap();
    assert!((w.body(id).unwrap().velocity - v - DVec3::Z * 9.81 * DT).length() < 1e-10);
}

#[test]
fn ignores_non_boxes_stale_and_suspended_bodies() {
    let (mut w, id) = body(1., 500.);
    let scene = Scene::new();
    let ball = w.spawn(Body::ball(DVec3::splat(2.), 1., 1.)).unwrap();
    let far = w
        .spawn(Body::cuboid(DVec3::splat(500.), DVec3::ONE, 1.))
        .unwrap();
    w.remove(id);
    w.step_with_buoyancy(&scene, &REGION, &[id, ball, far], |_| panic!("dry"))
        .unwrap();
    assert!(w.body(far).unwrap().suspended);
}

#[test]
fn quarter_draft_at_a_translated_pivot_has_no_spurious_spin() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let centre = DVec3::new(8., -3., 2.);
    let id = w
        .spawn(Body::cuboid(centre, DVec3::splat(0.5), 250.))
        .unwrap();
    w.step_with_buoyancy(&Scene::new(), &REGION, &[id], |_| {
        Some(WaterColumn::new(2.25, 10., DVec3::ZERO))
    })
    .unwrap();
    let b = w.body(id).unwrap();
    assert!(b.rotation.is_near_identity());
    assert!(b.position.distance(centre) < 1e-8);
}

#[test]
fn uniform_current_closes_the_relative_speed_gap_at_the_configured_rate() {
    let (mut w, id) = body(1., 1000.);
    let mut column = WaterColumn::new(-1., 1., DVec3::X * 3.);
    column.drag = 12.;
    w.step_with_buoyancy(&Scene::new(), &REGION, &[id], |_| Some(column))
        .unwrap();
    let state = w.body(id).unwrap();
    let expected = 3. * (1. - (-12. * DT).exp());
    assert!((state.velocity.x - expected).abs() < 1e-9);
    assert!(state.rotation.is_near_identity());
}
