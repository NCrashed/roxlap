---
[package]
edition = "2024"
[dependencies]
rapier3d-f64 = "=0.36.1"
---
//! Standalone experiments for PORTING-PHYSICS.md. All units are SI with +Z down.
//! Dynamics timings cover PhysicsWorld::step only. Each invocation starts a new world per case.
use rapier3d_f64::prelude::*;
use std::time::Instant;

fn world(hz: usize, iterations: usize) -> PhysicsWorld {
    let mut w = PhysicsWorld::new();
    w.gravity = Vector::Z * 9.81;
    w.integration_parameters.dt = 1.0 / hz as f64;
    w.integration_parameters.num_solver_iterations = iterations;
    w
}

// A single fixed collider in each case. The tiled floor is deliberately over-fragmented.
#[derive(Clone, Copy, Debug)]
enum Floor {
    Slab,
    Voxels(i64),
    Tiled(i64),
}
const FLOORS: [Floor; 3] = [Floor::Slab, Floor::Voxels(10), Floor::Voxels(20)];

fn floor(w: &mut PhysicsWorld, surface: Floor) {
    let ground = match surface {
        Floor::Slab => ColliderBuilder::cuboid(2., 2., 0.05).translation(Vector::Z * 0.05),
        Floor::Voxels(per_m) => {
            let n = 2 * per_m;
            let cells: Vec<_> = (-n..n)
                .flat_map(|x| (-n..n).map(move |y| IVector::new(x, y, 0)))
                .collect();
            ColliderBuilder::voxels(Vector::splat(1. / per_m as f64), &cells)
        }
        Floor::Tiled(per_m) => {
            let n = 2 * per_m;
            let side = 1. / per_m as f64;
            let mut parts = vec![];
            for x in -n..n {
                for y in -n..n {
                    let center =
                        Pose::translation((x as f64 + 0.5) * side, (y as f64 + 0.5) * side, 0.05);
                    parts.push((center, SharedShape::cuboid(side * 0.5, side * 0.5, 0.05)));
                }
            }
            ColliderBuilder::compound(parts)
        }
    };
    w.insert(RigidBodyBuilder::fixed(), ground.friction(0.7));
}

fn p95_us(times: &[f64]) -> f64 {
    let mut sorted = times.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[(sorted.len() * 95).div_ceil(100) - 1]
}

fn pile(n: usize, surface: Floor, iterations: usize, side_count: usize) {
    let center = (side_count - 1) as f64 * 0.15;
    let wall = center + 0.3;
    let mut w = world(60, iterations);
    floor(&mut w, surface);
    let stack = n == 10;
    if !stack {
        for side in [-1., 1.] {
            for (p, s) in [
                (Vector::X, Vector::new(0.05, wall + 0.05, 2.)),
                (Vector::Y, Vector::new(wall + 0.05, 0.05, 2.)),
            ] {
                w.insert(
                    RigidBodyBuilder::fixed().translation(p * side * wall - 2. * Vector::Z),
                    ColliderBuilder::cuboid(s.x, s.y, s.z).friction(0.7),
                );
            }
        }
    }
    let mut bodies = Vec::new();
    for i in 0..n {
        let t = i as f64;
        let (p, r, v, d) = if stack {
            (
                Vector::Z * (-0.25 - t * 0.501),
                Vector::ZERO,
                Vector::ZERO,
                Vector::splat(0.25),
            )
        } else {
            (
                Vector::new(
                    (i % side_count) as f64 * 0.30 - center,
                    (i / side_count % side_count) as f64 * 0.30 - center,
                    -0.22 - (i / (side_count * side_count)) as f64 * 0.18,
                ),
                Vector::new(
                    0.11 * t.sin(),
                    0.13 * (t * 2.7).cos(),
                    t * 2.4 % std::f64::consts::TAU - std::f64::consts::PI,
                ),
                Vector::new(0.23 * (t * 1.9).sin(), 0.23 * (t * 3.1).cos(), 0.),
                Vector::new(0.12, 0.06, 0.04),
            )
        };
        let (h, _) = w.insert(
            RigidBodyBuilder::dynamic()
                .translation(p)
                .rotation(r)
                .linvel(v),
            ColliderBuilder::cuboid(d.x, d.y, d.z)
                .density(1000.)
                .friction(0.7)
                .restitution(0.),
        );
        bodies.push(h);
    }
    let mut times = Vec::new();
    let mut slept = None;
    let mut max_speed = 0_f64;
    let mut escaped = false;
    for frame in 1..=600 {
        let before = Instant::now();
        w.step();
        times.push(before.elapsed().as_secs_f64() * 1e6);
        for &h in &bodies {
            let b = &w.bodies[h];
            assert!(b.translation().is_finite() && b.linvel().is_finite());
            max_speed = max_speed.max(b.linvel().length());
            escaped |=
                b.translation().z > 0.1 || b.translation().truncate().abs().max_element() > 2.;
        }
        if bodies.iter().all(|&h| w.bodies[h].is_sleeping()) {
            slept.get_or_insert(frame);
        } else {
            slept = None;
        }
    }
    let asleep = bodies
        .iter()
        .filter(|&&h| w.bodies[h].is_sleeping())
        .count();
    let p = w.bodies[*bodies.last().unwrap()].translation();
    println!(
        "pile n={n} width={side_count} floor={surface:?} it={iterations} p95_us={:.2}/{:.2} asleep={asleep} since={slept:?} max_v={max_speed:.3} escaped={escaped} last_xyz={p:.4}",
        p95_us(&times[..120]),
        p95_us(&times[540..])
    );
}

fn impact(count: usize, gap: f64, hz: usize, iterations: usize, hinges: bool, reverse: bool) {
    let mut w = world(hz, iterations);
    if !hinges {
        w.gravity = Vector::ZERO;
    }
    let base = w.insert_body(RigidBodyBuilder::fixed());
    let mut bodies = vec![];
    for idx in 0..5 {
        let i = if reverse { 4 - idx } else { idx };
        let pos = Vector::X * (i as f64 - 2.) * (0.1 + gap);
        let speed = if i < count { 1.5 } else { 0. };
        let (h, _) = w.insert(
            RigidBodyBuilder::dynamic()
                .translation(pos)
                .linvel(Vector::X * speed)
                .angvel(if hinges {
                    Vector::Y * speed
                } else {
                    Vector::ZERO
                }),
            ColliderBuilder::ball(0.05).friction(0.).restitution(1.),
        );
        if hinges {
            w.insert_impulse_joint(
                base,
                h,
                RevoluteJointBuilder::new(Vector::Y)
                    .local_anchor1(pos - Vector::Z)
                    .local_anchor2(-Vector::Z),
            );
        }
        bodies.push(h);
    }
    if reverse {
        bodies.reverse();
    }
    for _ in 0..hz / 20 {
        w.step();
    }
    let vx: Vec<_> = bodies.iter().map(|&h| w.bodies[h].linvel().x).collect();
    let energy = vx.iter().map(|v| v * v).sum::<f64>() / (2.25 * count as f64);
    println!(
        "impact n={count} gap={gap} hz={hz} it={iterations} hinged={hinges} reverse={reverse} v={vx:.4?} p_x={:.4} K_x={energy:.4}",
        vx.iter().sum::<f64>() / (count as f64 * 1.5)
    );
}

fn bridge(hz: usize, extra: usize, stiff: bool) {
    let mut w = world(hz, 4);
    let mut boards = vec![];
    let positions: Vec<_> = (0..=10)
        .map(|i| {
            let x = (i as f64 - 5.) * 0.3;
            Vector::new(x, 0., 0.22 * (1. - x * x / 2.25))
        })
        .collect();
    for &p in &positions[1..10] {
        let (h, _) = w.insert(
            RigidBodyBuilder::dynamic().translation(p),
            ColliderBuilder::cuboid(0.137, 0.5, 0.035)
                .mass(6.)
                .friction(0.8),
        );
        boards.push(h);
    }
    for side in [-0.44, 0.44] {
        let path: Vec<_> = positions.iter().map(|p| *p + Vector::Y * side).collect();
        let cable = SoftBodyBuilder::rope(path[0], path[10], 11)
            .positions(path)
            .mass(3.)
            .pinned_particles([0, 10])
            .tension_only()
            .additional_solver_iterations(extra)
            .linear_damping(1.5)
            .no_surface_collider();
        let cable = w.insert_soft_body(if stiff {
            cable.softness(SpringCoefficients::new(240., 1.))
        } else {
            cable
        });
        for (i, &h) in boards.iter().enumerate() {
            w.soft_bodies[cable].attach_particle(i + 1, h, &w.bodies);
        }
    }
    let mut times = vec![];
    let mut simulate = |w: &mut PhysicsWorld, steps: usize| {
        let mut min_z = f64::INFINITY;
        let mut max_z = f64::NEG_INFINITY;
        for _ in 0..steps {
            let before = Instant::now();
            w.step();
            times.push(before.elapsed().as_secs_f64() * 1e6);
            let z = w.bodies[boards[4]].translation().z;
            min_z = min_z.min(z);
            max_z = max_z.max(z);
        }
        (min_z, max_z)
    };
    simulate(&mut w, hz * 4);
    let before = w.bodies[boards[4]].translation();
    let (load, _) = w.insert(
        RigidBodyBuilder::dynamic().translation(before - Vector::Z * 0.26),
        ColliderBuilder::cuboid(0.105, 0.19, 0.125)
            .mass(30.)
            .friction(0.8),
    );
    let (_, peak) = simulate(&mut w, hz * 4);
    let loaded = w.bodies[boards[4]].translation().z;
    let payload = w.bodies[load].translation();
    w.remove_body(load);
    simulate(&mut w, hz * 4);
    let after = w.bodies[boards[4]].translation().z;
    println!(
        "bridge hz={hz} extra={extra} stiff={stiff} z={:.3}/{peak:.3}/{loaded:.3}/{after:.3} payload={payload:.3} p95_us={:.2}",
        before.z,
        p95_us(&times)
    );
}

fn rope(surface: Floor, hz: usize) {
    let mut w = world(hz, 4);
    floor(&mut w, surface);
    let start = Vector::new(-0.5, 0., -0.4);
    let rope = w.insert_soft_body(
        SoftBodyBuilder::rope(start, start + Vector::X, 11).particle_radius(0.03),
    );
    for _ in 0..(2 * hz) {
        w.step();
    }
    println!(
        "wire hz={hz} floor={surface:?} z={:.4}",
        w.soft_bodies[rope].particle_position(5).z
    );
}

fn chain(surface: Floor) {
    let mut w = world(60, 4);
    floor(&mut w, surface);
    let mut links = vec![];
    let offset = Vector::X * 0.05;
    for i in 0..10 {
        let p = Vector::new(-0.45 + 0.1 * i as f64, 0., -0.4);
        let (h, _) = w.insert(
            RigidBodyBuilder::dynamic().translation(p),
            ColliderBuilder::capsule_x(0.05, 0.03),
        );
        if let Some(&prev) = links.last() {
            w.insert_impulse_joint(
                prev,
                h,
                SphericalJointBuilder::new()
                    .local_anchor1(offset)
                    .local_anchor2(-offset)
                    .contacts_enabled(false),
            );
        }
        links.push(h);
    }
    for _ in 0..120 {
        w.step();
    }
    let z: Vec<_> = links.iter().map(|&h| w.bodies[h].translation().z).collect();
    println!("capsules floor={surface:?} z={z:.4?}");
}

fn terrain() {
    for depth in [1, 8, 64, 256] {
        let cells: Vec<_> = (0..128)
            .flat_map(|x| {
                (0..128).flat_map(move |y| (0..depth).map(move |z| IVector::new(x, y, z)))
            })
            .collect();
        let start = Instant::now();
        let shape = rapier3d_f64::parry::shape::Voxels::new(Vector::splat(0.05), &cells);
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        println!(
            "terrain layers={depth} size={} input={} build_ms={elapsed:.3}",
            shape.total_memory_size(),
            std::mem::size_of_val(cells.as_slice())
        );
    }
}

fn door() {
    let mut w = world(60, 4);
    let post = w.insert_body(RigidBodyBuilder::fixed());
    let offset = Vector::X * 0.5;
    let (door, _) = w.insert(
        RigidBodyBuilder::dynamic()
            .translation(offset)
            .angvel(Vector::Z * 5.),
        ColliderBuilder::cuboid(0.5, 0.03, 1.).mass(20.),
    );
    w.insert_impulse_joint(
        post,
        door,
        RevoluteJointBuilder::new(Vector::Z)
            .local_anchor2(-offset)
            .limits([0., std::f64::consts::FRAC_PI_2]),
    );
    let mut peak = 0.0_f64;
    let mut err = 0.0_f64;
    for _ in 0..300 {
        w.step();
        let b = &w.bodies[door];
        let r = *b.rotation() * offset;
        peak = peak.max(r.y.atan2(r.x));
        err = err.max((b.translation() - r).length());
    }
    let b = &w.bodies[door];
    let r = *b.rotation() * offset;
    println!(
        "door peak_deg={:.3} final_deg={:.3} anchor_max_m={err:.6} asleep={}",
        peak.to_degrees(),
        r.y.atan2(r.x).to_degrees(),
        b.is_sleeping()
    );
}

// Isolated one-dimensional Hertz contact reference. Use displacements from initially
// touching centres, unit masses and velocity Verlet. No external forces or damping.
fn hertz(count: usize, steps: usize) {
    fn acceleration(x: [f64; 5]) -> [f64; 5] {
        let mut a = [0.; 5];
        for i in 0..4 {
            let compression = (x[i] - x[i + 1]).max(0.);
            let force = 1.0e9 * compression * compression.sqrt();
            a[i] -= force;
            a[i + 1] += force;
        }
        a
    }
    let mut x = [0.; 5];
    let mut v = [0.; 5];
    v[..count].fill(1.5);
    let dt = 0.05 / steps as f64;
    let mut a = acceleration(x);
    for _ in 0..steps {
        for i in 0..5 {
            v[i] += 0.5 * dt * a[i];
            x[i] += dt * v[i];
        }
        a = acceleration(x);
        for i in 0..5 {
            v[i] += 0.5 * dt * a[i];
        }
    }
    assert!(x.windows(2).all(|p| p[0] <= p[1]));
    let energy = v.iter().map(|u| u * u).sum::<f64>() / (2.25 * count as f64);
    let momentum = v.iter().sum::<f64>() / (1.5 * count as f64);
    assert!((momentum - 1.).abs() < 1e-8 && (energy - 1.).abs() < 1e-4);
    println!("Hertz n={count} steps={steps} v={v:.6?} p_x={momentum:.7} K_x={energy:.7}");
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("pile") => {
            for n in [10, 256] {
                for it in [4, 8] {
                    for surface in FLOORS {
                        pile(n, surface, it, 8);
                    }
                }
            }
        }
        Some("dense") => {
            for it in [4, 8] {
                for surface in FLOORS {
                    pile(256, surface, it, 4);
                }
            }
        }
        Some("tiles") => {
            for surface in [
                Floor::Slab,
                Floor::Tiled(2),
                Floor::Tiled(10),
                Floor::Voxels(10),
            ] {
                pile(10, surface, 4, 8);
                pile(256, surface, 4, 8);
            }
        }
        Some("terrain") => terrain(),
        Some("impact") => {
            for count in [1, 2] {
                for steps in [5000, 10000] {
                    hertz(count, steps);
                }
                for gap in [0., 0.001, 0.005] {
                    for (hz, it) in [(60, 4), (60, 16), (240, 4), (600, 4)] {
                        for (hinge, reverse) in [(false, false), (false, true), (true, false)] {
                            impact(count, gap, hz, it, hinge, reverse);
                        }
                    }
                }
            }
        }
        Some("bridge") => {
            door();
            for surface in FLOORS {
                rope(surface, 60);
                rope(surface, 240);
                chain(surface);
            }
            for hz in [60, 120] {
                for extra in [0, 8] {
                    bridge(hz, extra, false);
                    bridge(hz, extra, true);
                }
            }
        }
        _ => panic!("expected pile, dense, tiles, terrain, impact or bridge"),
    }
}
