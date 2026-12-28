use glam::{IVec3, Vec3};
use roxlap_formats::VoxColor;
use roxlap_scene::GridTransform;

use super::super::particle::{fade_alpha, particle_xf};
use super::super::random::cone_dir;
use super::*;

#[test]
fn a_swapped_in_particle_advances_once_with_its_own_drag() {
    let mut sys = ParticleSystem::new(83);
    let short = sys.add_emitter(ParticleEmitterDef {
        lifetime: 0.25..0.25,
        ..base_def()
    });
    sys.burst(short, 2);
    sys.remove_emitter(short);
    sys.add_emitter(ParticleEmitterDef {
        spawn: SpawnMode::Burst(1),
        velocity: VelocityDef {
            base: [4., 0., 0.],
            ..Default::default()
        },
        gravity: [0., 0., 8.],
        drag: 0.5,
        ..base_def()
    });
    let mut facade = Mock::default();
    sys.sync_with(&mut facade);
    sys.update(-0.5);
    assert_eq!(sys.particles()[2].age, 0.0);
    sys.update(0.5);
    let [p] = sys.particles() else {
        panic!("only the last particle should survive")
    };
    assert_eq!(p.age, 0.5);
    assert_eq!(p.vel, [3., 0., 4.]);
    assert_eq!(p.pos, [1.5, 0., 2.]);
    let dead: Vec<_> = sys.drain_dead_instances().map(|id| id.parts().0).collect();
    assert_eq!(dead, [0, 1]);
}

#[test]
fn particles_die_at_lifetime() {
    let mut sys = ParticleSystem::new(5);
    let em = sys.add_emitter(ParticleEmitterDef {
        lifetime: 0.5..0.5,
        ..base_def()
    });
    sys.burst(em, 3);
    sys.update(0.3);
    assert_eq!(sys.particle_count(), 3);
    sys.update(0.3); // age 0.6 ≥ 0.5
    assert_eq!(sys.particle_count(), 0);
    // Never synced ⇒ no facade instances owed.
    assert_eq!(sys.drain_dead_instances().count(), 0);
}

#[test]
fn semi_implicit_euler_gravity() {
    let mut sys = ParticleSystem::new(6);
    let em = sys.add_emitter(ParticleEmitterDef {
        gravity: [0.0, 0.0, 10.0],
        lifetime: 100.0..100.0,
        ..base_def()
    });
    sys.burst(em, 1);
    sys.update(0.1);
    let p = sys.particles()[0];
    // vel += g·dt first, then pos += vel·dt.
    assert!((p.vel[2] - 1.0).abs() < 1e-6);
    assert!((p.pos[2] - 0.1).abs() < 1e-6);
}

#[test]
fn strong_drag_stops_a_particle_but_never_turns_it_back() {
    let mut sys = ParticleSystem::new(85);
    sys.add_emitter(ParticleEmitterDef {
        spawn: SpawnMode::Burst(1),
        velocity: VelocityDef {
            base: [8.0, 0.0, 0.0],
            ..Default::default()
        },
        drag: 100.0,
        ..base_def()
    });
    sys.update(0.0);
    assert_eq!(sys.particles()[0].vel, [8.0, 0.0, 0.0]);
    sys.update(0.1);
    assert_eq!(sys.particles()[0].vel, [0.0, 0.0, 0.0]);
}

/// Not even by a rounding error, and gravity still pulls.
#[test]
fn drag_never_changes_the_direction() {
    for (drag, dt) in [
        (100.0, 0.1),
        (10.0, 0.1),
        (9.999_999, 0.1),
        (3.0, 1.0 / 3.0),
        (59.999_996, 1.0 / 60.0),
    ] {
        for i in 1..=2_000 {
            let speed = i as f32 * 0.013;
            let mut sys = ParticleSystem::new(86);
            sys.add_emitter(ParticleEmitterDef {
                spawn: SpawnMode::Burst(1),
                velocity: VelocityDef {
                    base: [speed, -speed, 0.0],
                    ..Default::default()
                },
                gravity: [0.0, 0.0, 10.0],
                drag,
                ..base_def()
            });
            sys.update(dt);
            let [x, y, z] = sys.particles()[0].vel;
            assert!(x >= 0.0 && y <= 0.0, "drag {drag}, speed {speed}: {x} {y}");
            assert_eq!(z, 10.0 * dt as f32);
        }
    }
}

/// The particle has stopped, so the wall behind it is out of reach.
#[test]
fn a_stopped_particle_does_not_hit_the_wall_behind_it() {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).unwrap();
    grid.set_voxel(IVec3::ZERO, Some(VoxColor(0x80FF_FFFF)));
    let mut sys = ParticleSystem::new(87);
    sys.add_emitter(ParticleEmitterDef {
        pos: [1.25, 0.5, 0.5],
        spawn: SpawnMode::Burst(1),
        velocity: VelocityDef {
            base: [0.9, 0.0, 0.0],
            ..Default::default()
        },
        drag: 100.0,
        collision: CollisionMode::Kill,
        ..base_def()
    });
    sys.update_with_scene(0.1, &scene);
    assert_eq!(sys.particle_count(), 1);
}

#[test]
fn fade_curve_hits_endpoints() {
    assert_eq!(fade_alpha(0.0, 1.0, 0.0, 0.5), 255);
    assert_eq!(fade_alpha(0.5, 1.0, 0.0, 0.5), 255); // window edge
    assert_eq!(fade_alpha(0.75, 1.0, 0.0, 0.5), 127); // mid-fade
    assert_eq!(fade_alpha(1.0, 1.0, 0.0, 0.5), 0);
    assert_eq!(fade_alpha(0.99, 1.0, 0.0, 0.0), 255); // no fade
    // Fade-in (PS.2): born dark, ramps up, then the out-window
    // takes over; overlap picks the darker.
    assert_eq!(fade_alpha(0.0, 1.0, 0.25, 0.0), 0);
    assert_eq!(fade_alpha(0.125, 1.0, 0.25, 0.0), 127);
    assert_eq!(fade_alpha(0.25, 1.0, 0.25, 0.0), 255);
    assert_eq!(fade_alpha(0.5, 1.0, 1.0, 1.0), 127); // crossover
}

#[test]
fn spin_rotates_pose_and_keeps_scale() {
    let mut sys = ParticleSystem::new(22);
    let em = sys.add_emitter(ParticleEmitterDef {
        spin: 2.0..2.0,
        scale: 3.0,
        lifetime: 100.0..100.0,
        ..base_def()
    });
    sys.burst(em, 1);
    sys.update(0.25); // yaw = 0.5 rad
    let p = sys.particles()[0];
    assert!((p.yaw - 0.5).abs() < 1e-6);
    let xf = particle_xf(&p);
    // Columns stay orthogonal with length == scale.
    let len = |v: [f32; 3]| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    assert!((len(xf.right) - 3.0).abs() < 1e-5);
    assert!((len(xf.up) - 3.0).abs() < 1e-5);
    assert!(xf.right[1].abs() > 0.1, "yaw actually rotates the basis");
    let dot = xf.right[0] * xf.up[0] + xf.right[1] * xf.up[1];
    assert!(dot.abs() < 1e-5);
}

#[test]
fn scale_and_tint_lerp_over_life() {
    let mut sys = ParticleSystem::new(23);
    let em = sys.add_emitter(ParticleEmitterDef {
        lifetime: 2.0..2.0,
        scale: 1.0,
        scale_end: Some(3.0),
        tint: Rgb(0x00FF_0000),
        tint_end: Some(Rgb(0x0000_00FF)),
        ..base_def()
    });
    sys.burst(em, 1);
    sys.update(1.0);
    let p = sys.particles()[0];
    assert!((p.scale - 2.0).abs() < 1e-5, "mid-life scale: {}", p.scale);
    let (r, b) = ((p.tint.0 >> 16) & 0xff, p.tint.0 & 0xff);
    assert!(
        (126..=128).contains(&r) && (126..=128).contains(&b),
        "mid tint: {:#08x}",
        p.tint.0
    );

    // sync writes the lerping tint every frame it changes.
    let mut f = Mock::default();
    sys.sync_with(&mut f);
    assert_eq!(f.tints.len(), 1);
    sys.update(0.1);
    sys.sync_with(&mut f);
    assert_eq!(f.tints.len(), 2, "changed tint re-syncs");
}

#[test]
fn particle_xf_scales_and_clamps() {
    let p = Particle {
        pos: [1.0, 2.0, 3.0],
        vel: [0.0; 3],
        age: 0.0,
        lifetime: 1.0,
        scale: 2.0,
        yaw: 0.0,
        spin_rate: 0.0,
        alpha: 255,
        tint: Rgb(0),
        emitter_slot: 0,
        instance: None,
        last_alpha: 255,
        last_tint: Rgb::WHITE,
        tint_start: Rgb(0),
    };
    let xf = particle_xf(&p);
    assert_eq!(xf.pos, [1.0, 2.0, 3.0]);
    assert_eq!((xf.right[0], xf.up[1], xf.forward[2]), (2.0, 2.0, 2.0));
    // Degenerate scale clamps to the visible minimum.
    let tiny = particle_xf(&Particle { scale: 0.0, ..p });
    assert_eq!(tiny.right[0], 0.05);
}

#[test]
fn shapes_sample_within_bounds() {
    let mut sys = ParticleSystem::new(20);
    let sphere = sys.add_emitter(ParticleEmitterDef {
        pos: [10.0, 0.0, 0.0],
        shape: EmitterShape::Sphere { radius: 3.0 },
        ..base_def()
    });
    let boxy = sys.add_emitter(ParticleEmitterDef {
        pos: [-10.0, 0.0, 0.0],
        shape: EmitterShape::Box {
            half: [1.0, 2.0, 0.5],
        },
        ..base_def()
    });
    sys.burst(sphere, 64);
    sys.burst(boxy, 64);
    let mut spread = false;
    for p in sys.particles() {
        if p.pos[0] > 0.0 {
            let d = [p.pos[0] - 10.0, p.pos[1], p.pos[2]];
            let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
            assert!(r <= 3.0 + 1e-4, "sphere sample outside radius: {r}");
            spread |= r > 0.1;
        } else {
            let d = [p.pos[0] + 10.0, p.pos[1], p.pos[2]];
            assert!(
                d[0].abs() <= 1.0 + 1e-4 && d[1].abs() <= 2.0 + 1e-4 && d[2].abs() <= 0.5 + 1e-4,
                "box sample outside half-extents: {d:?}"
            );
            spread |= d[1].abs() > 1.0; // uses the wide axis
        }
    }
    assert!(spread, "samples must actually spread out");
}

#[test]
fn cone_stays_within_half_angle() {
    let mut sys = ParticleSystem::new(21);
    let axis = [0.0, 1.0, -1.0]; // non-unit on purpose
    let em = sys.add_emitter(ParticleEmitterDef {
        velocity: VelocityDef {
            cone: Some(ConeDef {
                axis,
                half_angle_deg: 30.0,
                speed: 5.0..10.0,
            }),
            ..VelocityDef::default()
        },
        ..base_def()
    });
    sys.burst(em, 64);
    let inv = 1.0 / (2.0_f32).sqrt();
    let w = [0.0, inv, -inv];
    let cos_half = 30.0_f32.to_radians().cos();
    for p in sys.particles() {
        let sp = (p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2]).sqrt();
        assert!(
            (5.0 - 1e-3..10.0 + 1e-3).contains(&sp),
            "speed in range: {sp}"
        );
        let cosang = (p.vel[0] * w[0] + p.vel[1] * w[1] + p.vel[2] * w[2]) / sp;
        assert!(
            cosang >= cos_half - 1e-4,
            "direction within the cone: cos {cosang} < {cos_half}"
        );
    }
    // A zero axis falls back to straight up (-z).
    assert_eq!(cone_dir(&mut Pcg32::new(1), [0.0; 3], 0.0), Vec3::NEG_Z);
}
