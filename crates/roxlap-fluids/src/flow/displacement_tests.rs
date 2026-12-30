use super::*;
fn mask(p: &[Pos]) -> BTreeSet<Pos> {
    p.iter().copied().collect()
}
fn tank() -> FluidWorld {
    let mut w = FluidWorld::default();
    for x in -2..2 {
        for z in 0..4 {
            let p = [x, 0, z];
            w.set_open(p, true);
            if z >= 2 {
                w.add(p, Species::Water, FULL);
            }
        }
    }
    w
}
#[test]
fn dipping_a_block_raises_a_closed_tank_and_lifting_it_restores_the_level() {
    let mut w = tank();
    let empty = BTreeSet::new();
    let block = mask(&[[-1, 0, 2], [0, 0, 2], [-1, 0, 1], [0, 0, 1]]);
    let total = w.inventory();
    let moved = w.move_solid(&empty, &block, 256).unwrap();
    assert_eq!(moved.displaced.water, 2 * u64::from(FULL));
    assert!(w.is_solid([-1, 0, 2]));
    assert!(!w.set_open([-1, 0, 2], true));
    for _ in 0..100 {
        w.tick();
        assert_eq!(w.inventory(), total);
    }
    for &p in &block {
        assert_eq!(w.sample(p), None);
    }
    for x in [-2, 1] {
        assert!((w.depth([x, 0, 3]).unwrap() - 3.).abs() < 0.0001);
    }
    w.move_solid(&block, &empty, 0).unwrap();
    for _ in 0..100 {
        w.tick();
    }
    for x in -2..2 {
        assert!((w.depth([x, 0, 3]).unwrap() - 2.).abs() < 0.0001);
    }
    assert_eq!(w.inventory(), total);
}
#[test]
fn sealed_valve_budget_and_overlap_reject_the_whole_move() {
    let mut w = FluidWorld::default();
    let [a, b, c, d] = [[14, 0, 0], [15, 0, 0], [16, 0, 0], [17, 0, 0]];
    for p in [a, b, c, d] {
        w.set_open(p, true);
    }
    for p in [a, b] {
        w.add(p, Species::Water, FULL);
    }
    w.set_gate(b, c, false);
    let empty = mask(&[]);
    let body = mask(&[a, b]);
    let before = w.inventory();
    let err = w.move_solid(&empty, &body, 50).unwrap_err();
    assert_eq!(err.reason, MoveFailure::NoRoom);
    assert_eq!(err.rejected, before);
    assert_eq!(w.sample(a).unwrap().water, FULL);
    assert!(!w.is_solid(b));
    assert!(!w.connected(b, c));
    w.set_gate(b, c, true);
    let err = w.move_solid(&empty, &body, 1).unwrap_err();
    assert_eq!(err.reason, MoveFailure::SearchLimit);
    assert_eq!(err.rejected, before);
    assert_eq!(w.sample(c), Some(Fill::default()));
    w.move_solid(&empty, &body, 8).unwrap();
    assert!(w.sample(a).is_none());
    assert_eq!(w.sample(c).unwrap().water, FULL);
    assert_eq!(
        w.move_solid(&empty, &body, 8).unwrap_err().reason,
        MoveFailure::Obstructed
    );
    assert_eq!(
        w.move_solid(&mask(&[c]), &empty, 8).unwrap_err().reason,
        MoveFailure::StaleFootprint
    );
    let shifted = mask(&[b, c]);
    w.move_solid(&body, &shifted, 8).unwrap_err();
    assert!(w.is_solid(a));
    w.move_solid(&body, &mask(&[c, d]), 16).unwrap();
    assert_eq!(w.sample(a).unwrap().water, FULL);
    assert_eq!(w.inventory(), before);
}
#[test]
fn mixed_inventory_survives_parking_and_restart_with_a_submerged_solid() {
    let [a, b] = [[-1, 0, 0], [0, 0, 0]];
    let mut w = FluidWorld::for_grid(91);
    for p in [a, b] {
        w.set_open(p, true);
    }
    for (s, n) in [
        (Species::Water, 32000),
        (Species::Steam, 12000),
        (Species::Smoke, 3000),
    ] {
        w.add(a, s, n);
    }
    let before = w.inventory();
    let empty = mask(&[]);
    let block = mask(&[a]);
    assert_eq!(w.move_solid(&empty, &block, 5).unwrap().displaced, before);
    w.park([-1, 0, 0]).unwrap();
    assert_eq!(
        w.move_solid(&block, &empty, 5).unwrap_err().reason,
        MoveFailure::StaleFootprint
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tank");
    w.checkpoint(&path, 42, b"block").unwrap();
    let (mut w, bytes) = FluidWorld::load(&path, 91, 42).unwrap();
    assert_eq!(bytes, b"block");
    w.unpark([-1, 0, 0]).unwrap();
    assert!(w.is_solid(a));
    assert_eq!(
        w.move_solid(&block, &mask(&[b]), 8).unwrap().displaced,
        before
    );
    assert_eq!(w.inventory(), before);
    assert_eq!(w.sample(a).unwrap().smoke, 3000);
}

#[test]
fn a_closed_face_allows_a_detour_but_partitioned_donors_cannot_pool_capacity() {
    let [a, b, c, d] = [[15, 0, 0], [16, 0, 0], [15, 1, 0], [16, 1, 0]];
    let mut w = FluidWorld::default();
    for p in [a, b, c, d] {
        w.set_open(p, true);
    }
    for p in [a, c, d] {
        w.add(p, Species::Water, FULL);
    }
    w.set_gate(a, b, false);
    let empty = mask(&[]);
    let wall = mask(&[a]);
    let moved = w.move_solid(&empty, &wall, 4).unwrap();
    assert_eq!(moved.visited, 4);
    assert_eq!(w.sample(b).unwrap().water, FULL);
    w.move_solid(&wall, &empty, 0).unwrap();
    assert!(!w.connected(a, b));
    w.set_gate(c, d, false);
    w.set_open([14, 0, 0], true);
    let before = w.inventory();
    let err = w.move_solid(&empty, &mask(&[c, d]), 8).unwrap_err();
    assert_eq!(err.reason, MoveFailure::NoRoom);
    assert_eq!(w.sample(a), Some(Fill::default()));
    assert_eq!(w.inventory(), before);
}

#[test]
fn packed_slab_shares_a_frontier_and_blocks_flow_until_removed() {
    let mut w = FluidWorld::for_grid(23);
    let empty = mask(&[]);
    let mut slab = BTreeSet::new();
    for x in 0..8 {
        for z in 0..3 {
            w.set_open([x, 0, z], true);
        }
        let p = [x, 0, 1];
        w.add(p, Species::Water, FULL);
        slab.insert(p);
    }
    let before = w.inventory();
    assert_eq!(
        w.move_solid(&empty, &slab, 0).unwrap_err().reason,
        MoveFailure::SearchLimit
    );
    let moved = w.move_solid(&empty, &slab, 24).unwrap();
    assert!(moved.visited <= 24);
    let terrain = TerrainPage::capture(23, [0; 3], 0, 1, |p| !slab.contains(&p)).unwrap();
    assert!(w.install(&terrain).is_err());
    for x in 0..8 {
        assert!(!w.set_open([x, 0, 1], false));
        w.add([x, 0, 0], Species::Water, FULL);
    }
    let trapped = w.inventory();
    for _ in 0..12 {
        w.tick();
    }
    assert_eq!(w.inventory(), trapped);
    assert!(trapped.water > before.water);
    for x in 0..8 {
        assert_eq!(w.sample([x, 0, 0]).unwrap().water, FULL);
    }
    for &p in &slab {
        assert_eq!(w.sample(p), None);
    }
    w.move_solid(&slab, &empty, 0).unwrap();
    for _ in 0..120 {
        w.tick();
    }
    for x in 0..8 {
        assert_eq!(w.sample([x, 0, 2]).unwrap().water, FULL);
    }
}

#[test]
fn shared_front_uses_every_quantum_and_visits_each_cell_once() {
    let mut w = FluidWorld::default();
    for x in 0..4 {
        let p = [x, 0, 0];
        w.set_open(p, true);
        w.add(p, Species::Water, [1, FULL, FULL - 1, 0][x as usize]);
    }
    let mass = w.inventory();
    let moved = w
        .move_solid(&mask(&[]), &mask(&[[0, 0, 0], [1, 0, 0]]), 4)
        .unwrap();
    assert_eq!(moved.visited, 4);
    assert_eq!(moved.displaced.water, u64::from(FULL) + 1);
    assert_eq!(w.inventory(), mass);
    assert_eq!(w.sample([2, 0, 0]).unwrap().water, FULL);
    assert_eq!(w.sample([3, 0, 0]).unwrap().water, FULL);
}

#[test]
fn releasing_a_sleeping_seam_wakes_flow_and_publishes_both_pages() {
    use std::num::NonZeroUsize;
    let [a, b] = [[15, 0, 0], [16, 0, 0]];
    let mut w = FluidWorld::default();
    w.set_open(a, true);
    w.set_open(b, true);
    let plug = mask(&[a]);
    let empty = mask(&[]);
    w.move_solid(&empty, &plug, 0).unwrap();
    w.add(b, Species::Water, FULL);
    for _ in 0..10 {
        w.tick();
    }
    assert_eq!(w.tick(), FlowStats::default());
    let mut worker =
        FlowWorker::spawn(w, NonZeroUsize::new(1).unwrap(), move |w, release: bool| {
            if release {
                w.move_solid(&plug, &empty, 0).unwrap();
            }
            (true, ())
        })
        .unwrap();
    let mut snapshot = BTreeMap::new();
    worker.submit(false).unwrap();
    worker.wait().unwrap().apply_to(&mut snapshot);
    assert_eq!(snapshot[&[0; 3]].sample(a), None);
    assert_eq!(snapshot[&[1, 0, 0]].sample(b).unwrap().water, FULL);
    worker.submit(true).unwrap();
    let frame = worker.wait().unwrap();
    assert_eq!(frame.pages.len(), 2);
    frame.apply_to(&mut snapshot);
    for p in [a, b] {
        assert_eq!(snapshot[&address(p).0].sample(p).unwrap().water, FULL / 2);
    }
}
