use super::*;

const ORIGIN: Pos = [0; 3];
const SOURCE: Pos = [-1, 0, 0];

#[test]
fn the_last_search_credit_can_prime_exactly_one_voxel() {
    let mut w = FluidWorld::default();
    w.set_open(SOURCE, true);
    w.add(SOURCE, Species::Water, FULL);
    let mut c = CutCells::new([(ORIGIN, 1)]);
    let mut jets = vec![];
    let mut t = Transport {
        world: &mut w,
        gravity: 39.24,
        jets: &mut jets,
        limit: 1,
    };
    c.scratch.reset(1);
    c.scratch.remaining = 0;
    assert!(!c.trace(0, SOURCE, 0., &mut t));
    assert_eq!(c.water(), 0);
    c.scratch.remaining = 1;
    assert!(c.trace(0, SOURCE, 0., &mut t));
    assert_eq!(c.scratch.remaining, 0);
    assert_eq!(c.water(), u64::from(CAPACITY));
    assert!(c.scratch.taken[0]);
    c.scratch.reset(1);
    assert!(!c.trace(0, SOURCE, 0., &mut t));
    assert!(!c.scratch.taken[0]);
}

#[test]
fn ports_report_success_only_when_water_reaches_a_receiver() {
    let mut w = FluidWorld::default();
    let mut jets = vec![];
    let p = [3, 0, 2];
    let port = Port {
        cell: [1, 0, 0],
        axis: 0,
        sign: 1,
    };
    w.set_open(SOURCE, true);
    w.add(SOURCE, Species::Water, FULL);
    w.set_open(port.cell, true);
    let mut t = Transport {
        world: &mut w,
        gravity: 39.24,
        jets: &mut jets,
        limit: 0,
    };
    assert!(!t.outlet(SOURCE, 0., p, port));
    t.limit = 1;
    t.gravity = 1e-20;
    assert!(!t.outlet(SOURCE, 0., p, port));
    t.gravity = f64::INFINITY;
    assert!(!t.outlet(SOURCE, 0., p, port));
    t.gravity = 39.24;
    assert!(t.outlet(SOURCE, 0., p, port));
    assert_eq!(t.jets[0].segment()[0], [1., 0.125, 0.625]);
    assert_eq!(
        t.jets[0].water(),
        (0.62 * (2. * 39.24 * 0.625 / 900f64).sqrt() * 4096.).round() as u32
    );
    t.world.add(SOURCE, Species::Water, FULL);
    t.world.add(port.cell, Species::Smoke, FULL);
    t.gravity = 0.;
    assert!(!t.outlet(SOURCE, 0., p, port));
    t.world.take(port.cell, Species::Smoke, FULL);
    t.world.add(port.cell, Species::Water, FULL);
    assert!(!t.outlet(SOURCE, -1., p, port));
    t.world.take(port.cell, Species::Water, 2);
    assert!(t.outlet(SOURCE, 0., p, port));
    assert_eq!(t.world.sample(port.cell).unwrap().water, FULL - 1);
}

#[test]
fn a_dry_crest_must_be_overtopped_before_it_can_conduct() {
    let mut c = CutCells::new([(ORIGIN, CutCells::mask(|[x, y, _]| x == 0 && y == 0))]);
    c.scratch.reset(4);
    c.scratch.begin(3);
    c.expand(3, 0.625);
    assert_eq!(c.scratch.queue, [3]);
    c.expand(3, 0.624);
    assert_eq!(c.scratch.queue, [3, 2]);
}

#[test]
fn an_empty_cell_above_a_lip_neither_feeds_it_nor_prevents_drainage() {
    let mut w = FluidWorld::default();
    w.set_open([0, 0, -1], true);
    w.set_open(SOURCE, true);
    let mut c = CutCells::new([(ORIGIN, 1)]);
    c.step(&mut w, 0., &mut vec![], 0);
    assert_eq!(c.water(), 0);
    c.nodes[0].water = 1;
    c.scratch.remaining = 0;
    c.drain(&mut w);
    assert_eq!(c.water(), 1);
    c.scratch.remaining = 1;
    c.drain(&mut w);
    assert_eq!(w.sample(SOURCE).unwrap().water, 1);
    assert_eq!(c.scratch.remaining, 0);
}

#[test]
fn an_air_gap_breaks_drainage_and_a_level_inlet_supplies_no_head() {
    let mut w = FluidWorld::default();
    w.set_open(SOURCE, true);
    w.set_open([0, -1, 0], true);
    w.add([0, -1, 0], Species::Water, 7 * FULL / 8);
    let mut c = CutCells::new([(ORIGIN, 7)]);
    c.scratch.reset(3);
    c.nodes[2].water = 17;
    c.drain(&mut w);
    assert_eq!(c.scratch.remaining, 48);
    c.nodes[0].water = 5;
    c.drain(&mut w);
    assert_eq!(w.inventory().water, u64::from(7 * FULL / 8 + 5));
    assert_eq!(c.water(), 17);
    assert_eq!(c.scratch.remaining, 47);
    c.scratch.reset(3);
    c.nodes[0].water = 5;
    c.nodes[1].water = 1;
    c.nodes[2].water = 0;
    c.drain(&mut w);
    assert_eq!(c.nodes[0].water, 5);
    assert_eq!(c.nodes[1].water, 0);
}
