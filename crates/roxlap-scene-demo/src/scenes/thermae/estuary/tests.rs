use super::region::*;
use roxlap_fluids::flow::{FULL, FluidWorld};

#[test]
fn breach_stream_and_restore_without_losing_terrain_or_water() {
    let path = std::env::temp_dir().join(format!("estuary-{}.rxf", std::process::id()));
    let (mut owner, mut w, mut mirror) = Region::start(path.clone()).unwrap();
    let total = w.total_inventory();
    assert!(total.water > 1000 * u64::from(FULL));
    let door = [-1, 16, 155];
    assert!(w.sample(door).is_none());
    let mut run = |w: &mut FluidWorld, cam, cmd| {
        let result = owner.apply(w, cam, cmd).unwrap();
        if let Some(new) = result.replace {
            mirror = new;
        }
        mirror.apply(result.delta).unwrap();
        assert_eq!(w.total_inventory(), total);
        mirror
            .scene()
            .grids()
            .next()
            .unwrap()
            .1
            .voxel_solid(door.into())
    };
    assert!(!run(&mut w, HOME, Action::Breach));
    for _ in 0..55 {
        w.tick();
    }
    assert!(w.sample([3, 16, 157]).unwrap().water > 0);
    run(&mut w, FAR, Action::None);
    assert!(w.parked_pages() > 0);
    assert_eq!(w.sample(door), None);
    run(&mut w, FAR, Action::Save);
    assert!(run(&mut w, HOME, Action::Reset));
    assert!(!run(&mut w, FAR, Action::Load));
    assert_eq!(w.tick_number(), 55);
    run(&mut w, HOME, Action::None);
    assert!(w.sample([3, 16, 157]).unwrap().water > 0);
    for _ in 0..10 {
        w.tick();
    }
    assert_eq!(w.total_inventory(), total);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn brush_respects_residency_water_and_revisions() {
    let (mut owner, mut w, _) = Region::start("unused".into()).unwrap();
    let mut edit = |p: [i32; 3], build| {
        owner
            .apply(
                &mut w,
                HOME,
                Action::Edit {
                    center: p.into(),
                    build,
                },
            )
            .unwrap()
            .message
    };
    assert_eq!(edit([-15, 10, 154], true), "Water in the way");
    assert_eq!(edit([125, 10, 154], true), "Move closer to the canal");
    assert_eq!(edit([0, 5, 132], false), "Move closer to the canal");
    assert_eq!(edit([6, 14, 157], true), "Built");
    assert!(w.sample([6, 14, 157]).is_none());
    owner
        .apply(
            &mut w,
            HOME,
            Action::Edit {
                center: [6, 14, 157].into(),
                build: false,
            },
        )
        .unwrap();
    assert!(w.sample([6, 14, 157]).is_some());
    assert!(wanted([0., 400., 150.]).is_empty());
    assert!(wanted([0., 0., 500.]).is_empty());
}

#[test]
fn wet_runs_join_over_a_page_boundary_but_stop_at_rock() {
    use super::water::Columns;
    use roxlap_fluids::flow::Species;
    let mut w = FluidWorld::default();
    for x in [-1, 0] {
        for z in [150, 156, 157] {
            let p = [x, 16, z];
            w.set_open(p, true);
            w.add(p, Species::Water, if x == 0 { FULL } else { FULL / 2 });
        }
    }
    let mut columns = Columns::default();
    for key in [[-1, 1, 9], [0, 1, 9]] {
        columns.replace(
            key,
            super::water::project(&w.evict(key.map(|v| v * 16)).unwrap()),
        );
    }
    assert_eq!(columns.corner([-1, 16, 157], 1, 1), 1.5);
    assert_eq!(columns.corner([0, 16, 157], -1, 1), 1.5);
    assert_eq!(columns.corner([0, 16, 150], -1, -1), 0.75);
    assert_eq!(columns.corner([-1, 16, 157], -1, -1), 1.);
    columns.remove([0, 1, 9]);
    assert_eq!(columns.corner([-1, 16, 157], 1, 1), 1.);
}

#[test]
fn unavailable_save_leaves_the_running_region_alone() {
    let path = std::env::temp_dir().join(format!("nonexistent-estuary-{}.rxf", std::process::id()));
    let (mut owner, mut w, _) = Region::start(path).unwrap();
    owner.apply(&mut w, HOME, Action::Breach).unwrap();
    w.tick();
    let total = w.total_inventory();
    assert!(owner.apply(&mut w, FAR, Action::Load).is_err());
    assert_eq!(w.total_inventory(), total);
    assert_eq!(w.tick_number(), 1);
    assert!(w.sample([-1, 16, 155]).is_some());
    assert_eq!(wanted(HOME).len(), 22);
    assert_eq!(wanted(FAR).len(), 12);
    assert!(wanted([-1e16, 0., 150.]).is_empty());
}

#[test]
fn streamed_breach_publishes_only_complete_surfaces() {
    use roxlap_fluids::flow::FlowWorker;
    use std::{collections::BTreeMap, num::NonZeroUsize, time::Instant};
    let (mut owner, mut w, _) = Region::start("unused".into()).unwrap();
    let total = w.total_inventory();
    owner.apply(&mut w, HOME, Action::Breach).unwrap();
    let mut worker = FlowWorker::spawn_projected(
        w,
        NonZeroUsize::new(120).unwrap(),
        move |w, cam| {
            let change = owner.apply(w, cam, Action::None).unwrap();
            let step = cam == HOME && w.tick_number() < 240;
            if !step {
                assert_eq!(w.total_inventory(), total);
            }
            (step, change.parked)
        },
        super::water::project,
    )
    .unwrap();
    let mut view = BTreeMap::new();
    let mut elapsed = Vec::new();
    for tick in 1..=240 {
        let start = Instant::now();
        worker.submit(HOME).unwrap();
        let frame = worker.wait().unwrap();
        if tick > 10 {
            elapsed.push(start.elapsed().as_micros());
        }
        assert_eq!(frame.tick, tick);
        frame.apply_to(&mut view);
        assert_eq!(view.len(), 22);
    }
    elapsed.sort_unstable();
    eprintln!(
        "Estuary worker round trip p50/p95/p99 in us: {} {} {}",
        elapsed[114], elapsed[218], elapsed[227]
    );
    let wet = [0, 1, 9];
    let saved = view[&wet].clone();
    assert!(!saved.is_empty());
    worker.submit(FAR).unwrap();
    assert!(worker.wait().unwrap().apply_to(&mut view) > 0);
    assert!(!view.contains_key(&wet));
    worker.submit(HOME).unwrap();
    worker.wait().unwrap().apply_to(&mut view);
    assert_eq!(view[&wet], saved);
}
