use super::*;

#[test]
fn same_seed_is_bit_identical() {
    let run = || {
        let mut sys = ParticleSystem::new(0x00C0_FFEE);
        let em = sys.add_emitter(ParticleEmitterDef {
            spawn: SpawnMode::Rate(120.0),
            lifetime: 0.3..0.9,
            velocity: VelocityDef {
                base: [0.0, 0.0, -10.0],
                spread: 4.0,
                ..VelocityDef::default()
            },
            gravity: [0.0, 0.0, 22.0],
            ..ParticleEmitterDef::new(dummy_model())
        });
        sys.burst(em, 7);
        for _ in 0..60 {
            sys.update(1.0 / 60.0);
        }
        sys.particles()
            .iter()
            .map(|p| (p.pos, p.vel, p.age, p.lifetime))
            .collect::<Vec<_>>()
    };
    let (a, b) = (run(), run());
    assert_eq!(a.len(), b.len());
    for (pa, pb) in a.iter().zip(&b) {
        assert_eq!(pa, pb, "same seed must be bit-identical");
    }
    assert!(!a.is_empty());
}

#[test]
fn rate_accumulates_across_frames() {
    let mut sys = ParticleSystem::new(1);
    sys.add_emitter(ParticleEmitterDef {
        spawn: SpawnMode::Rate(10.0),
        lifetime: 100.0..100.0,
        ..base_def()
    });
    for _ in 0..10 {
        sys.update(0.1);
    }
    assert_eq!(sys.particle_count(), 10);

    // Sub-particle rates accumulate: 0.5/s over 2 s = 1 particle.
    let mut slow = ParticleSystem::new(2);
    slow.add_emitter(ParticleEmitterDef {
        spawn: SpawnMode::Rate(0.5),
        lifetime: 100.0..100.0,
        ..base_def()
    });
    for _ in 0..20 {
        slow.update(0.1);
    }
    assert_eq!(slow.particle_count(), 1);
}

#[test]
fn rates_get_freed_budget_in_registration_order() {
    let mut sys = ParticleSystem::new(81);
    sys.set_max_particles(1);
    let old = sys.add_emitter(ParticleEmitterDef {
        spawn: SpawnMode::Rate(4.0),
        ..base_def()
    });
    sys.burst(old, 1);
    let source = |x| ParticleEmitterDef {
        pos: [x, 0.0, 0.0],
        spawn: SpawnMode::Rate(1.0),
        ..base_def()
    };
    let first = sys.add_emitter(source(1.0));
    assert!(sys.remove_emitter(old));
    sys.update(0.5);
    assert_eq!(sys.dropped_spawns(), 0, "a retired source cannot compete");
    sys.update(0.5);
    let p = sys.particles()[0];
    assert_eq!((p.pos[0], p.age), (1.0, 0.0));
    sys.add_emitter(source(2.0));
    assert!(!sys.set_emitter_pos(old, [9.0; 3]));
    assert!(!sys.remove_emitter(old));
    assert_eq!(sys.burst(old, 1), 0);
    sys.update(1.0);
    assert_eq!(sys.particles()[0].pos[0], 1.0);
    assert_eq!(sys.dropped_spawns(), 1);
    assert!(sys.remove_emitter(first));
    sys.update(1.0);
    assert_eq!(sys.particles()[0].pos[0], 2.0);
}

#[test]
fn lowering_the_budget_drops_spawns_without_sampling_or_allocating() {
    let mut sys = ParticleSystem::new(84);
    let active = sys.add_emitter(base_def());
    assert_eq!(sys.burst(active, 1), 1);
    let rng = sys.rng.state;
    sys.set_max_particles(0);
    sys.set_carve_debris_cap(1);
    let sites = [([0.0; 3], Rgb::WHITE); 3];
    assert_eq!(sys.voxel_debris(&sites, [0.0; 3], 1.0..3.0, &base_def()), 0);
    assert_eq!(sys.burst(active, 2), 0);
    assert_eq!(
        sys.dropped_spawns(),
        3,
        "one sampled site and two manual spawns"
    );
    assert_eq!(sys.particle_count(), 1);
    assert_eq!(sys.emitters.len(), 1);
    assert_eq!(sys.rng.state, rng);
}

#[test]
fn burst_mode_fires_on_add() {
    let mut sys = ParticleSystem::new(3);
    sys.add_emitter(ParticleEmitterDef {
        spawn: SpawnMode::Burst(5),
        ..base_def()
    });
    assert_eq!(sys.particle_count(), 5);
}

#[test]
fn budget_drops_spawns_and_counts_them() {
    let mut sys = ParticleSystem::new(4);
    sys.set_max_particles(5);
    let em = sys.add_emitter(base_def());
    assert_eq!(sys.burst(em, 10), 5);
    assert_eq!(sys.particle_count(), 5);
    assert_eq!(sys.dropped_spawns(), 5);
}

#[test]
fn retired_emitter_drains_then_frees() {
    let mut sys = ParticleSystem::new(7);
    let em = sys.add_emitter(ParticleEmitterDef {
        spawn: SpawnMode::Rate(1000.0),
        lifetime: 0.2..0.2,
        ..base_def()
    });
    sys.update(0.01);
    assert!(sys.particle_count() > 0);
    assert!(sys.remove_emitter(em));
    assert_eq!(sys.emitter_count(), 0);
    // Stale-handle ops are safe no-ops.
    assert!(!sys.remove_emitter(em));
    assert!(!sys.set_emitter_pos(em, [1.0, 2.0, 3.0]));
    assert_eq!(sys.burst(em, 10), 0);
    // In-flight particles live out their lifetime, then the slot
    // frees.
    let live = sys.particle_count();
    sys.update(0.3);
    assert_eq!(sys.particle_count(), 0);
    assert!(live > 0);
    assert!(sys.emitters.iter().all(Option::is_none));
}

#[test]
fn an_exhausted_emitter_slot_never_revives_old_handles() {
    let mut sys = ParticleSystem::new(85);
    let first = sys.add_emitter(base_def());
    // Skip directly to the last generation of this slot.
    let last = EmitterId {
        generation: u32::MAX,
        ..first
    };
    sys.emitters[first.slot as usize]
        .as_mut()
        .expect("active")
        .id = last;
    assert!(sys.remove_emitter(last));
    let next = sys.add_emitter(base_def());
    assert_ne!(next.slot, first.slot);
    assert_eq!(sys.burst(first, 1), 0);
    assert_eq!(sys.burst(last, 1), 0);
    assert_eq!(sys.burst(next, 1), 1);
}

#[test]
fn moved_emitter_spawns_at_new_pos() {
    let mut sys = ParticleSystem::new(8);
    let em = sys.add_emitter(base_def());
    assert!(sys.set_emitter_pos(em, [5.0, 6.0, 7.0]));
    sys.burst(em, 1);
    assert_eq!(sys.particles()[0].pos, [5.0, 6.0, 7.0]);
}
