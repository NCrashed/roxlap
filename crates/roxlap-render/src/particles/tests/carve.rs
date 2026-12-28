use glam::{DQuat, DVec3, IVec3};
use roxlap_formats::VoxColor;
use roxlap_scene::GridTransform;

use super::*;

#[test]
fn carve_debris_samples_colours_and_carves() {
    // A dedicated slab in one recognisable colour.
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform::at(DVec3::ZERO));
    scene.grid_mut(grid).expect("grid").set_rect(
        IVec3::new(-8, -8, 10),
        IVec3::new(8, 8, 12),
        Some(VoxColor(0x80_12_34_56)),
    );
    let mut sys = ParticleSystem::new(40);
    let centre = IVec3::new(0, 0, 11);
    let spawned = sys.carve_debris(
        &mut scene,
        grid,
        centre,
        2,
        4.0..6.0,
        &ParticleEmitterDef {
            lifetime: 100.0..100.0,
            ..base_def()
        },
    );
    assert!(spawned > 0);
    assert_eq!(sys.particle_count() as u32, spawned);
    // Every debris particle wears the sampled voxel colour.
    for p in sys.particles() {
        assert_eq!(p.tint, Rgb(0x0012_3456), "tint is the voxel colour");
    }
    // The ball is actually gone from the grid.
    let g = scene.grid_mut(grid).expect("grid");
    assert!(g.voxel_color(centre).is_none());
    // Radial kick: particles off-centre move away from the centre.
    for p in sys.particles() {
        let d = [p.pos[0] - 0.5, p.pos[1] - 0.5, p.pos[2] - 11.5];
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if r2 > 0.5 {
            let dot = d[0] * p.vel[0] + d[1] * p.vel[1] + d[2] * p.vel[2];
            assert!(dot > 0.0, "debris flies outward: {d:?} vs {:?}", p.vel);
        }
    }
    // The transient emitter retired; it drains with its debris.
    assert_eq!(sys.emitter_count(), 0);
    sys.update(200.0);
    assert_eq!(sys.particle_count(), 0);
    assert!(sys.emitters.iter().all(Option::is_none));
}

/// Debris of a scaled grid spawns where its voxels were in the
/// world: `origin + rotation * (voxel centre * voxel_world_size)`.
#[test]
fn carve_debris_respects_grid_scale() {
    let transform = GridTransform {
        origin: DVec3::new(100.0, -50.0, 20.0),
        rotation: DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2),
        voxel_world_size: 0.25,
    };
    let mut scene = Scene::new();
    let grid = scene.add_grid(transform);
    // One solid voxel, so there is exactly one spawn site.
    let voxel = IVec3::new(10, 4, 40);
    scene
        .grid_mut(grid)
        .expect("grid")
        .set_voxel(voxel, Some(VoxColor(0x80_12_34_56)));
    let mut sys = ParticleSystem::new(4);
    let spawned = sys.carve_debris(&mut scene, grid, voxel, 0, 1.0..1.0, &base_def());
    assert_eq!(spawned, 1);
    // Voxel centre (10.5, 4.5, 40.5), scaled, turned 90° about z, offset.
    let want = [100.0 - 1.125, -50.0 + 2.625, 20.0 + 10.125];
    let got = sys.particles()[0].pos;
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-4, "debris at {got:?}, voxel at {want:?}");
    }
}

/// Far from the origin, neighbouring small voxels round to the
/// same `f32` position; the kick must still point outward.
#[test]
fn carve_debris_kicks_outward_far_from_origin() {
    let mut scene = Scene::new();
    let grid = scene.add_grid(GridTransform {
        origin: DVec3::new(200_000.0, 0.0, 0.0),
        rotation: DQuat::IDENTITY,
        voxel_world_size: 0.01,
    });
    // Only the +X neighbour of the carve centre is solid.
    let voxel = IVec3::new(3, 0, 0);
    scene
        .grid_mut(grid)
        .expect("grid")
        .set_rect(voxel, voxel, Some(VoxColor(0x80_12_34_56)));
    let mut sys = ParticleSystem::new(4);
    let spawned = sys.carve_debris(
        &mut scene,
        grid,
        IVec3::new(2, 0, 0),
        1,
        1.0..1.0,
        &base_def(),
    );
    assert_eq!(spawned, 1);
    assert_eq!(sys.particles()[0].vel, [1.0, 0.0, 0.0]);
}

/// DT.3 — `carve_debris` is byte-compatible with its factored
/// halves: manually sampling the sphere (the same z, y, x order),
/// carving, and calling `voxel_debris` yields **bit-identical**
/// particles from same-seed systems (the RNG is consumed in the
/// same order) — the regression the refactor is gated on.
#[test]
fn carve_debris_equals_sample_plus_voxel_debris() {
    let build = || {
        let mut scene = Scene::new();
        let grid = scene.add_grid(GridTransform::at(DVec3::ZERO));
        scene.grid_mut(grid).expect("grid").set_rect(
            IVec3::new(-8, -8, 10),
            IVec3::new(8, 8, 12),
            Some(VoxColor(0x80_12_34_56)),
        );
        (scene, grid)
    };
    let def = ParticleEmitterDef {
        lifetime: 1.0..3.0,
        spin: -2.0..2.0,
        velocity: VelocityDef {
            spread: 3.0,
            ..VelocityDef::default()
        },
        ..base_def()
    };
    let centre = IVec3::new(0, 0, 11);

    let (mut scene_a, grid_a) = build();
    let mut a = ParticleSystem::new(77);
    let na = a.carve_debris(&mut scene_a, grid_a, centre, 2, 4.0..6.0, &def);

    let (mut scene_b, grid_b) = build();
    let mut b = ParticleSystem::new(77);
    let g = scene_b.grid_mut(grid_b).expect("grid");
    let mut sites = Vec::new();
    let r = 2i32;
    for z in -r..=r {
        for y in -r..=r {
            for x in -r..=r {
                if x * x + y * y + z * z > r * r {
                    continue;
                }
                let v = centre + IVec3::new(x, y, z);
                if let Some(col) = g.voxel_color(v) {
                    let w = v.as_dvec3() + DVec3::splat(0.5); // identity transform
                    sites.push(([w.x as f32, w.y as f32, w.z as f32], col.rgb_part()));
                }
            }
        }
    }
    g.set_sphere(centre, 2, None);
    let cw = centre.as_dvec3() + DVec3::splat(0.5);
    let nb = b.voxel_debris(
        &sites,
        [cw.x as f32, cw.y as f32, cw.z as f32],
        4.0..6.0,
        &def,
    );

    assert_eq!(na, nb, "same debris count");
    assert!(na > 0);
    for (pa, pb) in a.particles().iter().zip(b.particles()) {
        assert_eq!(pa.pos, pb.pos);
        assert_eq!(pa.vel, pb.vel);
        assert_eq!(pa.tint, pb.tint);
        assert_eq!(pa.lifetime, pb.lifetime);
        assert_eq!(pa.spin_rate, pb.spin_rate);
    }
}

#[test]
fn carve_debris_caps_big_carves_and_respects_budget() {
    let mut scene = scene_with_floor();
    let grid = scene.grids().next().expect("one grid").0;
    let mut sys = ParticleSystem::new(41);
    // Radius 6 ball in a 3-thick slab ≫ the cap.
    let spawned = sys.carve_debris(
        &mut scene,
        grid,
        IVec3::new(0, 0, 11),
        6,
        1.0..2.0,
        &ParticleEmitterDef {
            lifetime: 100.0..100.0,
            ..base_def()
        },
    );
    assert!(spawned as usize <= CARVE_DEBRIS_CAP);
    assert!(
        spawned as usize > CARVE_DEBRIS_CAP / 2,
        "stride fills near the cap"
    );

    // A lowered per-system cap throttles the same carve.
    let mut low = ParticleSystem::new(44);
    low.set_carve_debris_cap(16);
    let mut scene3 = scene_with_floor();
    let spawned = low.carve_debris(
        &mut scene3,
        grid,
        IVec3::new(0, 0, 11),
        6,
        1.0..2.0,
        &ParticleEmitterDef {
            lifetime: 100.0..100.0,
            ..base_def()
        },
    );
    assert!(spawned <= 16, "tuned cap respected: {spawned}");
    assert!(spawned >= 8, "stride still fills near the tuned cap");

    // Pool budget on top: a tiny pool drops the rest, counted.
    let mut tiny = ParticleSystem::new(42);
    tiny.set_max_particles(5);
    let mut scene2 = scene_with_floor();
    let spawned = tiny.carve_debris(
        &mut scene2,
        grid,
        IVec3::new(10, 10, 11),
        4,
        1.0..2.0,
        &ParticleEmitterDef {
            lifetime: 100.0..100.0,
            ..base_def()
        },
    );
    assert_eq!(spawned, 5);
    assert!(tiny.dropped_spawns() > 0);
}

#[test]
fn carve_debris_tint_end_lerps_from_voxel_colour() {
    let mut scene = scene_with_floor();
    let grid = scene.grids().next().expect("one grid").0;
    let mut sys = ParticleSystem::new(43);
    sys.carve_debris(
        &mut scene,
        grid,
        IVec3::new(0, 0, 11),
        1,
        0.0..0.0,
        &ParticleEmitterDef {
            lifetime: 1.0..1.0,
            tint_end: Some(Rgb(0x0000_0000)),
            ..base_def()
        },
    );
    assert!(sys.particle_count() > 0);
    sys.update(0.5);
    // Slab colour 0x00FF_FFFF darkening toward black: mid ≈ 127.
    for p in sys.particles() {
        let r = (p.tint.0 >> 16) & 0xff;
        assert!(
            (120..=135).contains(&r),
            "lerp starts at the voxel colour, not def.tint: {:#08x}",
            p.tint.0
        );
    }
}

#[test]
fn debris_reuses_drained_slots_while_an_emitter_is_live() {
    let mut sys = ParticleSystem::new(82);
    let active = sys.add_emitter(base_def());
    let site = [([0.0; 3], Rgb::WHITE)];
    for _ in 0..64 {
        assert_eq!(sys.voxel_debris(&site, [0.0; 3], 0.0..0.0, &base_def()), 1);
        sys.update(1.0);
    }
    assert_eq!(sys.emitter_count(), 1);
    assert_eq!(sys.burst(active, 1), 1);
    assert_eq!(sys.emitters.len(), 2, "one active and one reusable slot");
}
