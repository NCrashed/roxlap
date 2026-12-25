//! Bursts of solved contacts may outlive the tick that produced them.
use glam::{DVec3, IVec3};
use roxlap_physics::{
    Body, BodyId, Config, FractureBudget, FractureMaterial, FractureQueue, Impact, PhysicsWorld,
    VoxelShape, VoxelVolume, patterns,
};
use roxlap_scene::VoxColor;
use std::collections::HashMap;

fn rule(id: u8) -> Option<FractureMaterial<'static>> {
    (id == 1).then_some(FractureMaterial {
        threshold: 5.,
        radius: 2,
        pattern: &patterns::stone,
    })
}

fn bar(n: i32) -> (VoxelVolume, VoxelShape) {
    let mut grid = VoxelVolume::default();
    for x in 0..n {
        let p = IVec3::X * x;
        grid.set_voxel(p, Some(VoxColor::rgb(120, 130, 140)));
        grid.set_material(p, u8::from(x != 1));
    }
    let shape = grid.bake(DVec3::ZERO, 1.).unwrap().unwrap();
    (grid, shape)
}

fn hit(body: BodyId, impulse: f64) -> Impact {
    Impact {
        body,
        other: None,
        point: DVec3::new(0.5, 0.5, 0.),
        normal: -DVec3::Z,
        impulse,
        speed: 5.,
    }
}

fn ids() -> [BodyId; 4] {
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    std::array::from_fn(|_| world.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap())
}

#[test]
fn bursts_keep_the_strongest_eligible_hit_in_fifo_order_and_drain_on_quiet_ticks() {
    let [a, b, c, d] = ids();
    let (grid, shape) = bar(6);
    let lookup = |_| Some((&grid, &shape));
    let mut queue = FractureQueue::default();
    let budget = FractureBudget {
        bodies: 1,
        cells: 12,
    };
    let mut immune = hit(b, 99.);
    immune.point.x = 1.5;
    let hits = [
        hit(a, 5.),
        hit(b, 7.),
        immune,
        hit(c, 9.),
        hit(d, 4.),
        hit(b, 6.),
        hit(d, f64::INFINITY),
    ];
    let batch = queue.next_batch(&hits, lookup, rule, budget);
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].body, a);
    assert_eq!(queue.pending(), 2);
    let batch = queue.next_batch(&[hit(d, 12.), hit(b, 8.), immune], lookup, rule, budget);
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].body, b);
    assert_eq!(batch[0].impulse, 8.);
    let batch = queue.next_batch(
        &[],
        lookup,
        rule,
        FractureBudget {
            bodies: 2,
            ..budget
        },
    );
    assert_eq!(batch.iter().map(|h| h.body).collect::<Vec<_>>(), [c, d]);
    assert_eq!(queue.pending(), 0);
}

#[test]
fn cell_budget_accepts_exact_fits_and_one_oversized_body_without_starving_followers() {
    let [a, b, c, d] = ids();
    let shapes = HashMap::from([(a, bar(16)), (b, bar(6)), (c, bar(4)), (d, bar(5))]);
    let lookup = |id| shapes.get(&id).map(|(g, s)| (g, s));
    let mut queue = FractureQueue::default();
    let hits = [a, b, c, d].map(|id| hit(id, 5.));
    let budget = FractureBudget {
        bodies: 4,
        cells: 10,
    };
    let first = queue.next_batch(&hits, lookup, rule, budget);
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].body, a);
    let second = queue.next_batch(&[], lookup, rule, budget);
    assert_eq!(second.iter().map(|h| h.body).collect::<Vec<_>>(), [b, c]);
    assert_eq!(queue.pending(), 1);
    assert_eq!(queue.next_batch(&[], lookup, rule, budget)[0].body, d);
}

#[test]
fn edits_unloads_and_material_changes_discard_waiting_hits_without_spending_slots() {
    let [a, b, c, d] = ids();
    let mut shapes = HashMap::from([(a, bar(4)), (b, bar(4)), (c, bar(4)), (d, bar(4))]);
    let retained = shapes[&a].1.clone();
    let mut queue = FractureQueue::default();
    let budget = FractureBudget {
        bodies: 1,
        cells: 4,
    };
    let hits = [a, b, c, d].map(|id| hit(id, 5.));
    assert!(
        queue
            .next_batch(
                &hits,
                |id| shapes.get(&id).map(|(g, s)| (g, s)),
                rule,
                FractureBudget {
                    bodies: 0,
                    ..budget
                }
            )
            .is_empty()
    );
    assert_eq!(queue.pending(), 4);
    shapes.insert(a, bar(4));
    shapes.remove(&b);
    shapes.get_mut(&c).unwrap().0.set_material(IVec3::ZERO, 2);
    let lookup = |id| shapes.get(&id).map(|(g, s)| (g, s));
    let batch = queue.next_batch(&[hit(a, 20.)], lookup, rule, budget);
    assert_eq!(batch[0].body, d);
    assert_eq!(queue.pending(), 1);
    assert_eq!(queue.next_batch(&[], lookup, rule, budget)[0].impulse, 20.);
    drop(retained);
}

#[test]
fn paused_dispatch_coalesces_ties_and_accepts_a_clone_with_a_one_cell_limit() {
    let [id, ..] = ids();
    let (grid, shape) = bar(4);
    let mut queue = FractureQueue::default();
    let mut last = hit(id, 7.);
    last.point.x = 2.5;
    let paused = FractureBudget {
        bodies: 2,
        cells: 0,
    };
    assert!(
        queue
            .next_batch(
                &[hit(id, 7.), last, hit(id, 5.)],
                |_| Some((&grid, &shape)),
                rule,
                paused
            )
            .is_empty()
    );
    assert_eq!(queue.pending(), 1);
    let same_shape = shape.clone();
    drop(shape);
    let batch = queue.next_batch(
        &[],
        |_| Some((&grid, &same_shape)),
        rule,
        FractureBudget { cells: 1, ..paused },
    );
    assert_eq!(batch[0].point, last.point);
    assert_eq!(queue.pending(), 0);
}

#[test]
fn a_positive_remainder_does_not_admit_a_body_that_would_exceed_it() {
    let [a, b, ..] = ids();
    let (grid, shape) = bar(6);
    let lookup = |_| Some((&grid, &shape));
    let mut queue = FractureQueue::default();
    let budget = FractureBudget {
        bodies: 2,
        cells: 11,
    };
    let batch = queue.next_batch(&[hit(a, 12.), hit(b, 8.)], lookup, rule, budget);
    assert_eq!(batch.len(), 1);
    assert_eq!(batch[0].body, a);
    assert_eq!(queue.pending(), 1);
    assert_eq!(queue.next_batch(&[], lookup, rule, budget)[0].body, b);
}

#[test]
fn busy_worker_defers_large_bodies_without_blocking_small_fractures() {
    let [a, b, c, d] = ids();
    let shapes = HashMap::from([(a, bar(20)), (b, bar(22)), (c, bar(6)), (d, bar(4))]);
    let lookup = |id| shapes.get(&id).map(|(g, s)| (g, s));
    let mut queue = FractureQueue::default();
    let budget = FractureBudget {
        bodies: 2,
        cells: 10,
    };
    let hits = [a, b, c, d].map(|id| hit(id, 5.));
    let small = queue.next_batch_with_limit(&hits, lookup, rule, budget, 6);
    assert_eq!(small.iter().map(|h| h.body).collect::<Vec<_>>(), [c, d]);
    assert!(
        queue
            .next_batch_with_limit(&[hit(b, 8.)], lookup, rule, budget, 6)
            .is_empty()
    );
    assert_eq!(queue.pending(), 2);
    for id in [a, b] {
        let batch = queue.next_batch(&[], lookup, rule, budget);
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].body, id);
        assert_eq!(batch[0].impulse, if id == b { 8. } else { 5. });
    }
}

#[test]
fn a_busy_worker_still_accepts_an_exact_fit() {
    let [a, b, ..] = ids();
    let shapes = HashMap::from([(a, bar(11)), (b, bar(10))]);
    let mut queue = FractureQueue::default();
    let batch = queue.next_batch_with_limit(
        &[hit(a, 5.), hit(b, 5.)],
        |id| shapes.get(&id).map(|(g, s)| (g, s)),
        rule,
        FractureBudget {
            bodies: 2,
            cells: 16,
        },
        10,
    );
    assert_eq!(batch[0].body, b);
    assert_eq!(queue.pending(), 1);
}
