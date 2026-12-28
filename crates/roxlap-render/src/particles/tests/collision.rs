use glam::{DQuat, DVec3, IVec3, Vec3};
use roxlap_formats::VoxColor;
use roxlap_scene::GridTransform;

use super::*;

/// An emitter dropping one particle straight down (+z) at the slab.
fn falling(collision: CollisionMode) -> ParticleEmitterDef {
    ParticleEmitterDef {
        pos: [0.0, 0.0, 5.0],
        velocity: VelocityDef {
            base: [0.0, 0.0, 20.0],
            ..VelocityDef::default()
        },
        lifetime: 100.0..100.0,
        collision,
        ..base_def() // zero gravity — constant fall speed
    }
}

#[test]
fn collision_kill_dies_on_contact() {
    let scene = scene_with_floor();
    let mut sys = ParticleSystem::new(30);
    let em = sys.add_emitter(falling(CollisionMode::Kill));
    sys.burst(em, 1);
    for _ in 0..20 {
        sys.update_with_scene(0.05, &scene);
    }
    assert_eq!(sys.particle_count(), 0, "dies at the slab");

    // The scene-free update never collides, whatever the mode.
    let mut free = ParticleSystem::new(30);
    let em = free.add_emitter(falling(CollisionMode::Kill));
    free.burst(em, 1);
    for _ in 0..20 {
        free.update(0.05);
    }
    assert_eq!(free.particle_count(), 1);
    assert!(free.particles()[0].pos[2] > 12.0, "fell straight through");
}

#[test]
fn collision_none_passes_through() {
    let scene = scene_with_floor();
    let mut sys = ParticleSystem::new(31);
    let em = sys.add_emitter(falling(CollisionMode::None));
    sys.burst(em, 1);
    for _ in 0..20 {
        sys.update_with_scene(0.05, &scene);
    }
    assert!(sys.particles()[0].pos[2] > 12.0);
}

#[test]
fn collision_bounce_reflects_and_damps() {
    let scene = scene_with_floor();
    let mut sys = ParticleSystem::new(32);
    let em = sys.add_emitter(falling(CollisionMode::Bounce { restitution: 0.5 }));
    sys.burst(em, 1);
    let mut bounced = false;
    for _ in 0..40 {
        sys.update_with_scene(0.05, &scene);
        let p = sys.particles()[0];
        assert!(p.pos[2] < 10.5, "never sinks into the slab: {}", p.pos[2]);
        if p.vel[2] < 0.0 {
            bounced = true;
        }
    }
    assert!(bounced, "velocity reflected upward");
    let p = sys.particles()[0];
    assert!(
        p.vel[2].abs() <= 10.0 + 1e-3,
        "restitution halves the speed: {}",
        p.vel[2]
    );
}

/// Velocity after one bounce with `restitution` 0.5.
fn bounce(scene: &Scene, pos: [f32; 3], vel: [f32; 3]) -> [f32; 3] {
    let mut sys = ParticleSystem::new(84);
    sys.add_emitter(ParticleEmitterDef {
        pos,
        spawn: SpawnMode::Burst(1),
        velocity: VelocityDef {
            base: vel,
            ..Default::default()
        },
        collision: CollisionMode::Bounce { restitution: 0.5 },
        ..base_def()
    });
    sys.update_with_scene(0.25, scene);
    let p = sys.particles()[0];
    assert_eq!(p.pos, pos, "a bounce keeps the position");
    p.vel
}

#[test]
fn bounce_off_a_floor_keeps_the_sideways_direction() {
    let scene = scene_with_floor();
    // Into the floor voxel below, into its neighbour, and stopping just
    // short of the floor.
    for pos in [[0.25, 0.25, 9.5], [0.875, 0.25, 9.5], [0.25, 0.25, 9.25]] {
        assert_eq!(bounce(&scene, pos, [1.0, 0.5, 2.0]), [0.5, 0.25, -1.0]);
    }
}

#[test]
fn bounce_uses_the_grid_of_the_surface() {
    // The same floor as a wall: rotated, scaled and off the integer grid.
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform {
        origin: DVec3::new(0.4, 0.0, 0.0),
        rotation: DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2),
        voxel_world_size: 0.25,
    });
    scene.grid_mut(id).unwrap().set_rect(
        IVec3::new(-16, -16, 10),
        IVec3::new(16, 16, 12),
        Some(VoxColor(0x80FF_FFFF)),
    );
    // The grid's +z is the world's +x, so the wall starts at x = 2.9.
    let vel = bounce(&scene, [2.7, 0.1, 0.1], [1.0, 0.25, -0.5]);
    let want = Vec3::new(-0.5, 0.125, -0.25);
    assert!(Vec3::from_array(vel).distance(want) < 1e-6, "{vel:?}");
}
