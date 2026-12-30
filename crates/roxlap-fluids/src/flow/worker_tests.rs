use super::*;
use std::num::NonZeroUsize;

fn canal() -> FluidWorld {
    let mut w = FluidWorld::default();
    for x in -18..=17 {
        for z in -2..=0 {
            assert!(w.set_open([x, 0, z], true));
        }
        w.add([x, 0, 0], Species::Smoke, 128);
    }
    assert!(w.add_pipe(&(-18..=17).map(|x| [x, 0, 0]).collect::<Vec<_>>()));
    w.add([-18, 0, -1], Species::Water, FULL);
    w
}

#[test]
fn slices_preserve_deterministic_flux_and_only_publish_complete_ticks() {
    let mut reference = canal();
    let mut worker = FlowWorker::spawn(canal(), NonZeroUsize::new(1).unwrap(), |w, input| {
        (true, w.add([-18, 0, -1], Species::Water, input))
    })
    .unwrap();
    let mut view = BTreeMap::new();
    for tick in 1..=15 {
        let accepted = reference.add([-18, 0, -1], Species::Water, FULL);
        let stats = reference.tick();
        worker.submit(FULL).unwrap();
        assert_eq!(worker.submit(12), Err(12));
        let frame = worker.wait().unwrap();
        assert_eq!(
            (frame.tick, frame.reply, frame.stats),
            (tick, accepted, stats)
        );
        assert!(frame.slices > 1);
        frame.apply_to(&mut view);
        for x in -18..=17 {
            for z in -2..=0 {
                let p = [x, 0, z];
                assert_eq!(view[&address(p).0].sample(p), reference.sample(p));
            }
        }
    }
    assert!(worker.poll().unwrap().is_none());
}

#[test]
fn command_batches_remove_pages_and_reset_the_reader() {
    let mut worker = FlowWorker::spawn(canal(), NonZeroUsize::new(32).unwrap(), |w, cmd: u8| {
        match cmd {
            1 => {
                w.evict([-1, 0, 0]);
            }
            2 => *w = FluidWorld::default(),
            _ => {}
        }
        (false, cmd)
    })
    .unwrap();
    let mut view = BTreeMap::new();
    assert!(worker.wait().is_err());
    for cmd in 0..=2 {
        worker.submit(cmd).unwrap();
        let frame = loop {
            if let Some(frame) = worker.poll().unwrap() {
                break frame;
            }
            std::thread::yield_now();
        };
        assert_eq!(frame.tick, 0);
        assert_eq!(frame.slices, 1);
        assert_eq!(frame.reset, cmd != 1);
        assert_eq!(frame.apply_to(&mut view), cmd);
        assert_eq!(view.contains_key(&[-1, 0, 0]), cmd == 0);
        assert_eq!(view.is_empty(), cmd == 2);
    }
}

#[test]
fn projections_run_on_the_owner_and_only_visit_changed_pages() {
    let mut worker = FlowWorker::spawn_projected(
        canal(),
        NonZeroUsize::MIN,
        |w, drop_page| {
            if drop_page {
                w.evict([-1, 0, 0]);
            }
            (false, ())
        },
        |p| {
            assert_eq!(std::thread::current().name(), Some("roxlap-fluids"));
            p.inventory().water
        },
    )
    .unwrap();
    let mut view = BTreeMap::new();
    worker.submit(false).unwrap();
    let first = worker.wait().unwrap();
    assert_eq!(first.slices, first.pages.len());
    first.apply_to(&mut view);
    assert_eq!(view.values().sum::<u64>(), u64::from(FULL));
    worker.submit(false).unwrap();
    assert!(worker.wait().unwrap().pages.is_empty());
    worker.submit(true).unwrap();
    let frame = worker.wait().unwrap();
    assert_eq!(frame.pages, vec![([-1, 0, 0], None)]);
    frame.apply_to(&mut view);
    assert!(!view.contains_key(&[-1, 0, 0]));
}

#[test]
fn replacing_a_live_world_with_an_earlier_clone_republishes_all_pages() {
    let mut snapshot = None;
    let mut worker = FlowWorker::spawn(
        canal(),
        NonZeroUsize::new(32).unwrap(),
        move |w, cmd: u8| {
            match cmd {
                1 => {
                    snapshot = Some(w.clone());
                    w.evict([-1, 0, 0]);
                }
                2 => *w = snapshot.take().unwrap(),
                _ => {}
            }
            (false, ())
        },
    )
    .unwrap();
    let mut view = BTreeMap::new();
    for cmd in 0..=2 {
        worker.submit(cmd).unwrap();
        worker.wait().unwrap().apply_to(&mut view);
        assert_eq!(view.contains_key(&[-1, 0, 0]), cmd != 1);
    }
}

#[test]
fn metered_receipts_match_the_synchronous_sweep_across_slices_and_seams() {
    let mut reference = canal();
    let mut worker = FlowWorker::spawn_projected_with_flow(
        reference.clone(),
        NonZeroUsize::MIN,
        |_, advance| (advance, Vec::new()),
        FluidPage::key,
        |out, from, to, n| out.push((from, to, n)),
    )
    .unwrap();
    let mut crossed = false;
    for advance in [true, false, true, true, true] {
        let mut flux = Vec::new();
        if advance {
            reference.tick_with_flow(|a, b, q| flux.push((a, b, q)));
        }
        worker.submit(advance).unwrap();
        let frame = worker.wait().unwrap();
        assert_eq!(frame.tick, reference.tick_number());
        assert_eq!(frame.reply, flux);
        crossed |= flux.iter().any(|(a, b, _)| address(*a).0 != address(*b).0);
    }
    assert!(crossed);
}
