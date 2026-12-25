//! Run the actual fixed-step host without an event loop, renderer or audio.
use super::{Controls, Playground, io};
use std::time::{Duration, Instant};

fn step(play: &mut Playground, input: &mut Controls, stalls: &mut usize) -> io::Result<Duration> {
    let start = Instant::now();
    while !play.tick(input)? {
        if start.elapsed() > Duration::from_secs(30) {
            return Err(io::Error::other("physics stalled during demolition"));
        }
        *stalls += 1;
        std::thread::sleep(Duration::from_millis(1));
    }
    Ok(start.elapsed())
}

pub fn bench_demolition() -> io::Result<()> {
    let mut play = Playground::new()?;
    let mut input = Controls::default();
    let mut stalls = 0;
    for _ in 0..180 {
        step(&mut play, &mut input, &mut stalls)?;
    }
    stalls = 0;
    input.demolish = true;
    let mut times = Vec::with_capacity(600);
    let mut peak = 0;
    let mut commit = None;
    for tick in 1..=600 {
        let elapsed = step(&mut play, &mut input, &mut stalls)?;
        times.push(elapsed);
        let count = play.works.fragments();
        if count > 0 && commit.is_none() {
            commit = Some((tick, elapsed, count));
        }
        peak = peak.max(count);
    }
    let (tick, cost, bodies) = commit.ok_or_else(|| io::Error::other("no demolition committed"))?;
    times.sort_unstable();
    println!(
        "Foundry demolition, 600 ticks at radius {} (headless)",
        play.physics_radius
    );
    println!(
        "Commit tick {tick}, {cost:?}, {bodies} resident fragments, peak {peak}, {stalls} retries"
    );
    println!(
        "p50 {:?}, p95 {:?}, p99 {:?}, max {:?}",
        times[299], times[569], times[593], times[599]
    );
    Ok(())
}
