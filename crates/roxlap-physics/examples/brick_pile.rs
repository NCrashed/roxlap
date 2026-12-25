//! Headless smoke test and local timing of 256 bricks on a two-chunk floor.
//! cargo run --release -p roxlap-physics --example brick_pile
use glam::{DQuat, DVec3, IVec3};
use roxlap_physics::{Anchor, Body, Config, DT, PhysicsWorld};
use roxlap_scene::{GridTransform, Scene, VoxColor};
use std::time::{Duration, Instant};

const SCALE: f64 = 20.;
const FLOOR: DVec3 = DVec3::new(64., 128., 128.);

fn brick(i: usize) -> Body {
    let t = i as f64;
    let offset = DVec3::new(
        (i % 8) as f64 * 0.3 - 1.05,
        (i / 8 % 8) as f64 * 0.3 - 1.05,
        -0.22 - (i / 64) as f64 * 0.18,
    );
    let half = DVec3::new(0.12, 0.06, 0.04);
    let mut body = Body::cuboid(FLOOR + offset * SCALE, half * SCALE, 2.304);
    body.rotation = DQuat::from_scaled_axis(DVec3::new(
        0.11 * t.sin(),
        0.13 * (t * 2.7).cos(),
        t * 2.4 % std::f64::consts::TAU - std::f64::consts::PI,
    ));
    body.velocity = DVec3::new(0.23 * (t * 1.9).sin(), 0.23 * (t * 3.1).cos(), 0.) * SCALE;
    body
}

fn p95(times: &mut [Duration]) -> Duration {
    times.sort_unstable();
    times[(times.len() * 95).div_ceil(100) - 1]
}

fn main() -> std::io::Result<()> {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).unwrap();
    let rock = Some(VoxColor(0x8077_6655));
    grid.set_rect(IVec3::new(24, 88, 128), IVec3::new(103, 167, 129), rock);
    for edge in [-28, 26] {
        grid.set_rect(
            IVec3::new(64 + edge, 100, 48),
            IVec3::new(65 + edge, 155, 127),
            rock,
        );
        grid.set_rect(
            IVec3::new(36, 128 + edge, 48),
            IVec3::new(91, 129 + edge, 127),
            rock,
        );
    }
    let anchors = [Anchor {
        center: FLOOR,
        radius: 3. * SCALE,
    }];
    let mut world = PhysicsWorld::new(Config {
        units_per_meter: SCALE,
        ..Config::default()
    })?;
    let ids = (0..256)
        .map(|i| world.spawn(brick(i)))
        .collect::<Result<Vec<_>, _>>()?;
    while !world.pump(&scene, &anchors)?.is_ready() {
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut times = vec![];
    let mut asleep_since = None;
    for tick in 1..=600 {
        let start = Instant::now();
        let outcome = world.step(&scene, &anchors)?;
        times.push(start.elapsed());
        assert!(outcome.advanced);
        assert_eq!(outcome.terrain.colliders, 2);
        let mut sleeping = 0;
        for &id in &ids {
            let body = world.body(id).unwrap();
            assert!(body.position.is_finite() && !body.suspended && body.position.z < FLOOR.z);
            sleeping += usize::from(body.sleeping);
        }
        if sleeping == ids.len() {
            asleep_since.get_or_insert(tick);
        } else {
            asleep_since = None;
        }
    }
    let tick = asleep_since.expect("pile did not settle within 10 seconds");
    println!(
        "All 256 asleep from {:.2} s. Step p95 over first 2 s / last 1 s = {:?} / {:?}",
        f64::from(tick) * DT,
        p95(&mut times[..120]),
        p95(&mut times[540..])
    );
    Ok(())
}
