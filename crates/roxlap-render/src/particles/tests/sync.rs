use super::*;

#[test]
fn sync_spawns_once_then_batch_moves() {
    let mut sys = ParticleSystem::new(10);
    let em = sys.add_emitter(ParticleEmitterDef {
        lifetime: 100.0..100.0,
        ..base_def()
    });
    sys.burst(em, 3);
    let mut f = Mock::default();

    sys.sync_with(&mut f);
    // Newborns spawn pre-posed — no move batch for them.
    assert_eq!(f.spawns.len(), 3);
    assert!(f.batch_sizes.is_empty());
    // Particle shadows default off ≠ facade default (cast+receive)
    // ⇒ set once each; everything else is at facade defaults.
    assert_eq!(f.shadows.len(), 3);
    assert!(f.materials.is_empty() && f.tints.is_empty() && f.lightings.is_empty());
    assert!(f.alphas.is_empty(), "alpha 255 == facade default");

    // Next frame: no new spawns, one batch of 3.
    sys.update(0.01);
    sys.sync_with(&mut f);
    assert_eq!(f.spawns.len(), 3);
    assert_eq!(f.batch_sizes, vec![3]);
}

#[test]
fn sync_one_time_setup_honours_def() {
    let mut sys = ParticleSystem::new(11);
    let em = sys.add_emitter(ParticleEmitterDef {
        lifetime: 100.0..100.0,
        tint: Rgb(0x00FF_0000),
        material: 5,
        lighting: BillboardLighting::FullBright,
        shadows: ShadowFlags::default(), // back to facade default
        ..base_def()
    });
    sys.burst(em, 1);
    let mut f = Mock::default();
    sys.sync_with(&mut f);
    assert_eq!(f.materials, vec![5]);
    assert_eq!(f.tints, vec![Rgb(0x00FF_0000)]);
    assert_eq!(f.lightings, vec![BillboardLighting::FullBright]);
    assert!(f.shadows.is_empty(), "facade-default shadows skip the call");
    // Re-sync repeats none of it: still one call per family.
    sys.update(0.01);
    sys.sync_with(&mut f);
    assert_eq!(f.materials.len() + f.tints.len() + f.lightings.len(), 3);
}

#[test]
fn sync_despawns_dead_and_writes_alpha_on_change_only() {
    let mut sys = ParticleSystem::new(12);
    let em = sys.add_emitter(ParticleEmitterDef {
        lifetime: 1.0..1.0,
        fade_out_frac: 0.5,
        ..base_def()
    });
    sys.burst(em, 2);
    let mut f = Mock::default();
    sys.sync_with(&mut f);

    // Pre-fade window: alpha stays 255, no writes.
    sys.update(0.25);
    sys.sync_with(&mut f);
    assert!(f.alphas.is_empty());

    // Inside the fade window: one write per particle per change.
    sys.update(0.5); // age 0.75 ⇒ alpha 127
    sys.sync_with(&mut f);
    assert_eq!(f.alphas.len(), 2);
    assert!(f.alphas.iter().all(|&(_, a)| a == 127));

    // Death ⇒ despawn of exactly the minted ids.
    sys.update(0.5);
    assert_eq!(sys.particle_count(), 0);
    sys.sync_with(&mut f);
    assert_eq!(f.despawns.len(), 2);
}

#[test]
fn stale_model_spawn_kills_particle() {
    let mut sys = ParticleSystem::new(13);
    let em = sys.add_emitter(base_def());
    sys.burst(em, 2);
    let mut f = Mock {
        fail_spawn: true,
        ..Mock::default()
    };
    sys.sync_with(&mut f);
    assert_eq!(sys.particle_count(), 0);
    assert_eq!(sys.stale_model_kills(), 2);
    // The emitter's live count drained cleanly: removing it frees
    // the slot immediately.
    assert!(sys.remove_emitter(em));
    assert!(sys.emitters.iter().all(Option::is_none));
}

#[test]
fn stress_10k_particles_simulate_and_sync() {
    let mut sys = ParticleSystem::new(50);
    sys.set_max_particles(10_000);
    let em = sys.add_emitter(ParticleEmitterDef {
        // Short life ⇒ the u8 fade actually steps every frame (a
        // 100 s life would quantise alpha to one write per ~12
        // frames); 2 s > the 30 simulated frames, so none die.
        lifetime: 2.0..2.0,
        velocity: VelocityDef {
            spread: 10.0,
            ..VelocityDef::default()
        },
        // Fade the whole life ⇒ alpha changes (and syncs) every frame.
        fade_in_frac: 0.5,
        fade_out_frac: 0.5,
        spin: -3.0..3.0,
        scale_end: Some(2.0),
        tint_end: Some(Rgb(0x0000_0000)),
        gravity: [0.0, 0.0, 5.0],
        ..base_def()
    });
    assert_eq!(sys.burst(em, 10_000), 10_000);
    let mut f = Mock::default();
    for _ in 0..30 {
        sys.update(1.0 / 60.0);
        sys.sync_with(&mut f);
    }
    assert_eq!(sys.particle_count(), 10_000);
    assert_eq!(f.spawns.len(), 10_000);
    // Every later frame batch-moves all 10k and rewrites the
    // churning alpha/tint per instance.
    assert_eq!(*f.batch_sizes.last().expect("batches ran"), 10_000);
    assert!(f.alphas.len() > 100_000, "alpha churns every frame");
}

/// Manual perf probe (release): `cargo test -p roxlap-render
/// --release stress_10k_probe -- --ignored --nocapture`.
#[test]
#[ignore = "manual perf probe — prints timings, asserts nothing"]
fn stress_10k_probe() {
    let mut sys = ParticleSystem::new(51);
    sys.set_max_particles(10_000);
    let em = sys.add_emitter(ParticleEmitterDef {
        // 8 s life: the fade steps ~every frame across the 200
        // timed frames (worst-case alpha churn) and nothing dies.
        lifetime: 8.0..8.0,
        velocity: VelocityDef {
            spread: 10.0,
            ..VelocityDef::default()
        },
        fade_in_frac: 0.5,
        fade_out_frac: 0.5,
        spin: -3.0..3.0,
        scale_end: Some(2.0),
        tint_end: Some(Rgb(0x0000_0000)),
        ..base_def()
    });
    sys.burst(em, 10_000);
    let mut f = Mock::default();
    sys.sync_with(&mut f); // spawn frame excluded from timing
    let t0 = std::time::Instant::now();
    const FRAMES: u32 = 200;
    for _ in 0..FRAMES {
        sys.update(1.0 / 60.0);
        sys.sync_with(&mut f);
    }
    let per_frame = t0.elapsed() / FRAMES;
    eprintln!("10k particles: {per_frame:?}/frame (update + sync w/ alpha+tint churn)");
}
