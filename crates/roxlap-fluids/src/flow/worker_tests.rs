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
