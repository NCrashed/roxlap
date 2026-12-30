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
        Some(WaterColumn {
            density: -1.,
            ..water()
        }),
        Some(WaterColumn {
            density: f64::INFINITY,
            ..water()
        }),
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

fn fragment(w: &mut PhysicsWorld, cells: &[i32]) -> (BodyId, crate::VoxelShape) {
    let mut v = crate::VoxelVolume::default();
    for &x in cells {
        v.set_voxel(
            glam::IVec3::new(x, 0, 0),
            Some(roxlap_scene::VoxColor(0x80ff_ffff)),
        );
    }
    let shape = v.bake(DVec3::splat(0.5), 1.).unwrap().unwrap();
    let id = w
        .spawn_voxels(DVec3::ZERO, DQuat::IDENTITY, DVec3::ZERO, &shape, 0.02)
        .unwrap();
    (id, shape)
}

#[test]
fn voxel_lift_uses_material_density_and_preserves_a_dry_cavity() {
    for density in [500., 2500.] {
        let mut w = PhysicsWorld::new(Config::default()).unwrap();
        let (body, shape) = fragment(&mut w, &[-2, 1, 2]);
        let piece = BuoyantVoxels {
            body,
            shape: &shape,
            density,
        };
        let mut impacts = crate::Impacts::default();
        let mut column = WaterColumn::new(-2., 2., DVec3::X * 2.);
        column.drag = 4.;
        w.step_with_voxel_buoyancy(&Scene::new(), &REGION, &mut impacts, [piece, piece], |p| {
            assert!(p.x.abs() >= 0.5, "sampled empty space");
            Some(column)
        })
        .unwrap();
        let state = w.body(body).unwrap();
        assert!(
            (state.velocity.z - 9.81 * DT * (1. - 1000. / density)).abs() < 1e-8,
            "{state:?}"
        );
        assert!((state.velocity.x - 2. * (1. - (-4. * DT).exp())).abs() < 1e-8);
        assert!(state.rotation.is_near_identity());
        w.step(&Scene::new(), &REGION).unwrap();
        assert!((w.body(body).unwrap().velocity.z - state.velocity.z - 9.81 * DT).abs() < 1e-8);
    }
}

#[test]
fn one_wet_end_turns_a_voxel_beam_around_its_actual_centre() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let (body, shape) = fragment(&mut w, &[1, 2, 3, 4, 5, 6]);
    let piece = BuoyantVoxels {
        body,
        shape: &shape,
        density: 450.,
    };
    w.step_with_voxel_buoyancy(
        &Scene::new(),
        &REGION,
        &mut crate::Impacts::default(),
        [piece],
        |p| (p.x > 4.).then(water),
    )
    .unwrap();
    assert!(w.body(body).unwrap().rotation.y > 0.);
}

#[test]
fn stagnant_water_leaves_sleeping_stone_alone_but_a_flood_wakes_it() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let (body, shape) = fragment(&mut w, &[0]);
    let piece = BuoyantVoxels {
        body,
        shape: &shape,
        density: 2300.,
    };
    let mut out = crate::Impacts::default();
    let scene = Scene::new();
    w.step(&scene, &REGION).unwrap();
    w.sim.bodies[body.0].sleep();
    for (velocity, sleeping) in [(0., true), (2., false)] {
        w.step_with_voxel_buoyancy(&scene, &REGION, &mut out, [piece], |_| {
            Some(WaterColumn::new(-1., 1., DVec3::X * velocity))
        })
        .unwrap();
        assert_eq!(w.sim.bodies[body.0].is_sleeping(), sleeping);
    }
    w.sim.bodies[body.0].sleep();
    let wood = BuoyantVoxels {
        density: 400.,
        ..piece
    };
    w.step_with_voxel_buoyancy(&scene, &REGION, &mut out, [wood], |_| Some(water()))
        .unwrap();
    assert!(w.body(body).unwrap().velocity.z < 0.);
}

#[test]
fn floating_solid_still_reports_impacts_in_the_same_step() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let (body, shape) = fragment(&mut w, &[0]);
    let piece = BuoyantVoxels {
        body,
        shape: &shape,
        density: 1000.,
    };
    let mut ball = Body::cuboid(DVec3::X * 1.1, DVec3::splat(0.5), 1.);
    ball.velocity = DVec3::NEG_X * 5.;
    let other = w.spawn(ball).unwrap();
    let mut out = crate::Impacts::default();
    for _ in 0..6 {
        w.step_with_voxel_buoyancy(&Scene::new(), &REGION, &mut out, [piece], |_| Some(water()))
            .unwrap();
        if out
            .as_slice()
            .iter()
            .any(|e| e.body == body && e.other == Some(other) && e.speed > 4.)
        {
            return;
        }
    }
    panic!("missed collision");
}

#[test]
fn scaled_beam_lifts_a_quarter_of_one_half_at_the_correct_lever_arm() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let mut v = crate::VoxelVolume::default();
    for x in 0..4 {
        v.set_voxel(
            glam::IVec3::new(x, 0, 0),
            Some(roxlap_scene::VoxColor(0x80ff_ffff)),
        );
    }
    let shape = v.bake(DVec3::new(2., 0.5, 0.5), 2.).unwrap().unwrap();
    let body = w
        .spawn_voxels(DVec3::ZERO, DQuat::IDENTITY, DVec3::ZERO, &shape, 0.1)
        .unwrap();
    let piece = BuoyantVoxels {
        body,
        shape: &shape,
        density: 250.,
    };
    w.step_with_voxel_buoyancy(
        &Scene::new(),
        &REGION,
        &mut crate::Impacts::default(),
        [piece],
        |p| (p.x > 0.).then(|| WaterColumn::new(0.5, 10., DVec3::ZERO)),
    )
    .unwrap();
    let b = &w.sim.bodies[body.0];
    assert!((b.linvel().z - 9.81 * DT * 0.5).abs() < 1e-8);
    // Half the weight acting two units off-centre. Iy / m = (8² + 2²) / 12.
    let expected = 9.81 * DT * 12. / 68.;
    assert!((b.angvel().y - expected).abs() < 1e-8, "{:?}", b.angvel());
}

#[test]
fn resting_debris_ignores_neutral_lift_and_ripples_at_the_wake_threshold() {
    let (mut w, id) = body(1., 2.);
    let b = &mut w.sim.bodies[id.0];
    let gravity = DVec3::Z * 10.;
    b.sleep();
    for (linear, torque) in [
        (DVec3::new(1., 0., -20.), DVec3::ZERO),
        (DVec3::X * 2., DVec3::NAN),
        (DVec3::new(0., 0., f64::NEG_INFINITY), DVec3::ZERO),
    ] {
        Load { linear, torque }.apply_to_fragment(b, gravity);
        assert!(b.is_sleeping());
    }
    Load {
        linear: DVec3::X * 1.01,
        torque: DVec3::ZERO,
    }
    .apply_to_fragment(b, gravity);
    assert!(!b.is_sleeping());
}

#[test]
fn an_airborne_stream_drags_cargo_down_without_hydrostatic_lift() {
    let (mut w, id) = body(1., 84.);
    let mut stream = WaterColumn::new(-1., 1., DVec3::new(-2., 0., 1.));
    stream.density = 0.;
    w.step_with_buoyancy(&Scene::new(), &REGION, &[id], |_| Some(stream))
        .unwrap();
    let v = w.body(id).unwrap().velocity;
    assert!(v.z > 9.81 * DT && v.x < 0., "{v:?}");
}

#[test]
fn neutral_voxel_lift_balances_gravity_throughout_the_step() {
    let mut w = PhysicsWorld::new(Config::default()).unwrap();
    let (body, shape) = fragment(&mut w, &[-1, 0, 1]);
    let beam = BuoyantVoxels {
        body,
        shape: &shape,
        density: 500.,
    };
    let mut out = crate::Impacts::default();
    let scene = Scene::new();
    for _ in 0..60 {
        w.step_with_voxel_buoyancy(&scene, &REGION, &mut out, [beam], |_| Some(water()))
            .unwrap();
        let state = w.body(body).unwrap();
        assert!(state.position.length() < 1e-8, "{state:?}");
        assert!(state.velocity.length() < 1e-8, "{state:?}");
    }
}

#[test]
fn heave_damping_opposes_only_surface_motion_and_respects_drag_limits() {
    // A one-cubic-metre sample four metres tall displaces 250 kg per
    // metre of draft. At 98.1 kg the natural frequency is 5 rad/s.
    let (w, id) = body(1., 98.1);
    let b = &w.sim.bodies[id.0];
    let gravity = DVec3::Z * 9.81;
    let sample = Sample {
        body: b,
        gravity,
        volume: 1.,
        weight: 1.,
        radius: 2.,
    };
    let vertical = |surface, drag, velocity| {
        let mut column = WaterColumn::new(surface, 8., DVec3::Z * velocity);
        column.drag = drag;
        let mut load = Load::default();
        sample.add(&mut load, DVec3::Z * 4., column);
        (load.linear.z + 1000. * gravity.z * column.fraction(4., 2.)) * DT / b.mass()
    };
    assert_eq!(vertical(4., 0., 1.), 0.);
    assert_eq!(vertical(6., 6., 1.), 0.);
    let drag = 1. - (-6. * DT).exp();
    assert!((vertical(2., 6., 1.) - drag).abs() < 1e-10);
    // At 10% draft, critical damping acts on the speed left after drag.
    let response = vertical(5.6, 6., 1.);
    let expected = 1. - (1. - 0.1 * drag) * (-10. * DT).exp();
    assert!((response - expected).abs() < 1e-10);
    assert!((response + vertical(5.6, 6., -1.)).abs() < 1e-10);
    assert!(vertical(2.2, 1000., 1.) <= 1.);
}

#[test]
fn the_water_load_wakes_a_box_but_clearing_it_after_sleep_does_not() {
    let (mut w, id) = body(1., 250.);
    w.sim.bodies[id.0].sleep();
    w.float_box(id, &mut |p| (p.x > 0.).then(water));
    assert!(!w.body(id).unwrap().sleeping);
    w.sim.bodies[id.0].sleep();
    w.clear_buoyancy(HashSet::from([id]));
    let b = &w.sim.bodies[id.0];
    assert!(b.is_sleeping());
    assert_eq!(b.user_force(), rp::Vector::ZERO);
    assert_eq!(b.user_torque(), rp::Vector::ZERO);
}
