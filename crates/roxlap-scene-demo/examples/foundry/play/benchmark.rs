//! Run the actual fixed-step host without an event loop, renderer or audio.
use super::{Controls, Experiment, Playground, io};
use std::time::{Duration, Instant};

fn step(play: &mut Playground, input: &mut Controls, stalls: &mut usize) -> io::Result<Duration> {
    let start = Instant::now();
    while !play.tick_live(input, 0)? {
        if start.elapsed() > Duration::from_secs(30) {
            return Err(io::Error::other("physics stalled during demolition"));
        }
        *stalls += 1;
        std::thread::sleep(Duration::from_millis(1));
    }
    Ok(start.elapsed())
}

fn supported(play: &Playground, arcade: &super::Arcade) -> (usize, &'static str) {
    match play.experiment {
        Experiment::Gate => (arcade.gate_piers().count(), "gate piers"),
        Experiment::Collapse => (
            arcade.columns().count() + arcade.standing() + arcade.gate_piers().count(),
            "columns, galleries and gate piers",
        ),
        Experiment::Colonnade => (arcade.columns().count(), "columns"),
        Experiment::Default => (arcade.standing(), "galleries"),
    }
}

// Even with no chip budget, a broken pier counts as a commit before
// the first unsupported span drops.
fn report_commit(
    play: &Playground,
    standing: &mut Option<usize>,
    tick: usize,
    elapsed: Duration,
    count: usize,
) -> bool {
    let Some(arcade) = &play.arcade else {
        return count > 0;
    };
    let (n, member) = supported(play, arcade);
    let changed = *standing != Some(n);
    if changed {
        if play.location == super::Location::Temple {
            println!(
                "Tick {tick}, {n} {member} left, {count} fragments, {} secondary hits, {:.1} N, step {elapsed:?}",
                play.works.secondary_hits(),
                arcade.live_newtons()
            );
        } else {
            println!("Tick {tick}, {n} piers left, {count} fragments, step {elapsed:?}");
        }
        *standing = Some(n);
    }
    if arcade.pending() {
        std::thread::sleep(Duration::from_millis(4));
    }
    changed
}

fn report_debris(play: &Playground) {
    println!(
        "Final debris: {} active, {} resident fragments, {} cached, {} merged ({} voxels), {} cached stones",
        play.works.active_fragments(&play.world),
        play.works.fragments(),
        play.debris.archived(),
        play.works.rubble_count(),
        play.works.rubble_voxels(),
        play.works.cached_stones()
    );
}

fn report_city(play: &Playground, initial: Option<usize>, loaded: usize) -> io::Result<()> {
    let city = play.city.as_ref().unwrap();
    report_debris(play);
    let remaining = city.remaining(&play.scene);
    let settle = std::env::args().any(|a| a == "--settle");
    if let Some(total) = initial {
        println!(
            "{}, pressure loads on {loaded} structures, {remaining}/{total} original cells left above the audit levels",
            city.title()
        );
        let complete = city.pending() == 0 && loaded > 0 && remaining < total;
        if settle && !complete {
            return Err(io::Error::other(
                "wave stalled, missed all structures or left no damage",
            ));
        }
    } else {
        println!("{}, {remaining} original cells above cuts", city.title());
        if settle && remaining != 0 {
            return Err(io::Error::other("city demolition incomplete"));
        }
    }
    Ok(())
}

fn report_collapse(play: &Playground) -> io::Result<()> {
    if play.experiment == Experiment::Collapse {
        let a = play.arcade.as_ref().unwrap();
        println!(
            "Remaining supports: {} columns, {} galleries, {} gate piers. {} secondary hits, {} resident fragments, {} merged, {} cached stones",
            a.columns().count(),
            a.standing(),
            a.gate_piers().count(),
            play.works.secondary_hits(),
            play.works.fragments(),
            play.works.rubble_count(),
            play.works.cached_stones()
        );
        let (grid, progress) = a
            .foundation()
            .ok_or_else(|| io::Error::other("foundation collapse never started"))?;
        let remaining = super::Arcade::remaining_masonry(play.scene.grid(grid).unwrap());
        println!(
            "Foundation {progress}%, {remaining} original masonry cells left, {} on tracked supports",
            play.works.resting_stones(&play.world)
        );
        if progress != 100 || remaining != 0 || supported(play, a).0 != 0 {
            return Err(io::Error::other("temple demolition incomplete"));
        }
    }
    Ok(())
}

fn benchmark_ticks(experiment: Experiment) -> usize {
    if std::env::args().any(|a| a == "--settle") {
        2400
    } else {
        experiment.seconds() * 60
    }
}

#[derive(Default)]
struct DestructionPeaks {
    commits: usize,
    queued: usize,
    regions: usize,
    pressure_ticks: [usize; 4],
    fragment_ticks: usize,
    active: usize,
    cells: usize,
    loaded: usize,
}

impl DestructionPeaks {
    fn sample(&mut self, play: &Playground, pressure: usize, fragments: usize) {
        let stats = play.world.destruction_stats();
        self.pressure_ticks[pressure] += 1;
        self.fragment_ticks += fragments;
        self.active = self.active.max(play.works.active_fragments(&play.world));
        if let Some(city) = &play.city {
            self.cells = self.cells.max(city.resident_cells);
            self.loaded = self.loaded.max(city.pressure_sites());
        }
        self.commits = self.commits.max(stats.commits);
        self.queued = self.queued.max(stats.queued);
        self.regions = self.regions.max(
            play.arcade
                .as_ref()
                .map_or(0, super::Arcade::cuts_in_flight),
        );
    }

    fn report(&self, play: &Playground) {
        let ticks: usize = self.pressure_ticks.iter().sum();
        println!("Peak awake fragments {}", self.active);
        if play.city.is_some() {
            println!(
                "Peak structural cells including reservations {}",
                self.cells
            );
        }
        println!(
            "Ticks at debris pressure 0..3 {:?}, mean resident fragments {:.1}",
            self.pressure_ticks,
            self.fragment_ticks as f64 / ticks as f64
        );
        let stats = play.world.destruction_stats();
        println!(
            "Destruction workers {}, peak running {}, peak queued {}, peak regional jobs {}, peak commits/tick {}, finished jobs {}",
            stats.workers,
            stats.peak_running,
            self.queued,
            self.regions,
            self.commits,
            stats.completed
        );
    }
}

fn start_run(play: &mut Playground, input: &mut Controls) -> io::Result<(usize, Option<usize>)> {
    let mut retries = 0;
    for _ in 0..180 {
        step(play, input, &mut retries)?;
    }
    let pressure = std::env::args().any(|a| a == "--bench-wave");
    if let Some(city) = &mut play.city {
        let initial = pressure.then(|| city.remaining(&play.scene));
        city.start_eruption(!pressure);
        Ok((benchmark_ticks(Experiment::Collapse), initial))
    } else if pressure {
        Err(io::Error::other("--bench-wave requires --city"))
    } else {
        play.trigger_demo(input);
        Ok((benchmark_ticks(play.experiment), None))
    }
}

pub fn bench_demolition() -> io::Result<()> {
    let mut play = Playground::new()?;
    if play.location == super::Location::Dune {
        return bench_dune(play);
    }
    let mut input = Controls::default();
    let (ticks, initial) = start_run(&mut play, &mut input)?;
    let mut stalls = 0;
    let mut times = Vec::with_capacity(ticks);
    let mut peak = 0;
    let mut standing = play.arcade.as_ref().map(|a| supported(&play, a).0);
    let mut commit = None;
    let (mut attempts, mut peak_attempts, mut backlog) = (0, 0, 0);
    let mut peaks = DestructionPeaks::default();
    let trigger = Instant::now();
    for tick in 1..=ticks {
        let pressure = play.works.debris_pressure();
        let elapsed = step(&mut play, &mut input, &mut stalls)?;
        times.push(elapsed);
        let (processed, waiting) = play.works.fracture_load();
        attempts += processed;
        peak_attempts = peak_attempts.max(processed);
        backlog = backlog.max(waiting);
        let count = play.works.fragments();
        peaks.sample(&play, pressure, count);
        let committed = report_commit(&play, &mut standing, tick, elapsed, count);
        if commit.is_none() {
            if committed {
                commit = Some((tick, elapsed, count, trigger.elapsed()));
            } else {
                // Leave time for the worker, outside the step measurement.
                let dt = Duration::from_secs_f64(roxlap_physics::DT);
                std::thread::sleep(dt.saturating_sub(elapsed));
            }
        }
        peak = peak.max(count);
    }
    let (tick, cost, bodies, delay) =
        commit.ok_or_else(|| io::Error::other("no demolition committed"))?;
    times.sort_unstable();
    let complete = if play.city.is_some() {
        report_city(&play, initial, peaks.loaded)
    } else {
        report_collapse(&play)
    };
    let dt = Duration::from_secs_f64(roxlap_physics::DT);
    let missed = ticks - times.partition_point(|&t| t <= dt);
    println!("{missed}/{ticks} simulation ticks over {dt:?}, including terrain waits");
    peaks.report(&play);
    println!(
        "Foundry demolition, {ticks} ticks at radius {} (headless)",
        play.anchors[0].radius
    );
    println!(
        "Commit tick {tick} after {delay:?}, step {cost:?}, {bodies} resident fragments, peak {peak}, {stalls} retries"
    );
    println!(
        "Fractures {attempts} attempts, peak {peak_attempts}/tick, peak queue {backlog}, {} pending",
        play.works.fracture_load().1
    );
    println!(
        "p50 {:?}, p95 {:?}, p99 {:?}, max {:?}",
        times[ticks / 2 - 1],
        times[ticks * 95 / 100 - 1],
        times[ticks * 99 / 100 - 1],
        times[ticks - 1]
    );
    complete
}

fn bench_dune(mut play: Playground) -> io::Result<()> {
    let mut input = Controls::default();
    let mut waits = 0;
    for _ in 0..180 {
        step(&mut play, &mut input, &mut waits)?;
    }
    play.trigger_demo(&mut input);
    let mut times = Vec::new();
    let mut retries = 0;
    let now = Instant::now();
    for i in 1..=3000 {
        times.push(step(&mut play, &mut input, &mut retries)?);
        if i % 300 == 0 {
            println!(
                "{}s  {} at {:.1?}  released={} pending={}",
                i / 60,
                play.city.as_ref().unwrap().title(),
                play.centre(),
                play.works.fragments(),
                play.city.as_ref().unwrap().pending()
            );
        }
    }
    let elapsed = now.elapsed();
    times.sort_unstable();
    println!(
        "Tanit, 3000 steps in {elapsed:?}, p95 {:?}, p99 {:?}, peak {:?}, {} >=40ms, {retries} retries",
        times[2849],
        times[2969],
        times[2999],
        times
            .iter()
            .filter(|&&t| t >= Duration::from_millis(40))
            .count()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::play::{Kind, Location, walker};

    #[test]
    #[ignore = "full release-mode collapse and checkpoint"]
    fn court_collapses_to_walkable_persistent_debris() {
        let mut p = Playground::open(Location::Temple).unwrap();
        p.experiment = Experiment::Collapse;
        let (start, yaw, pitch) = p.experiment.spawn(p.location);
        p.world.remove(p.walker);
        p.walker = walker(&mut p.world, start).unwrap();
        p.yaw = yaw;
        p.pitch = pitch;
        let mut c = Controls::default();
        let mut stalls = 0;
        for _ in 0..90 {
            step(&mut p, &mut c, &mut stalls).unwrap();
        }
        let player = p.walker;
        p.trigger_demo(&mut c);
        for _ in 0..1200 {
            step(&mut p, &mut c, &mut stalls).unwrap();
            let a = p.arcade.as_ref().unwrap();
            if !a.pending() && a.collapse_progress() == Some(100) {
                break;
            }
            std::thread::sleep(Duration::from_millis(3));
        }
        report_collapse(&p).unwrap();
        assert_eq!(p.walker, player, "player fell out of the court");
        let bodies = p.works.bodies(Kind::DEBRIS);
        assert!(
            bodies
                .iter()
                .filter(|&&id| p.works.count(id) > 1024)
                .count()
                > 32
        );
        let dir = tempfile::tempdir().unwrap();
        let slot = dir.path().join("ruins");
        let first = p.save(&slot).unwrap();
        let bytes = slot.metadata().unwrap().len();
        let repeat = p.save(&slot).unwrap();
        let appended = slot.metadata().unwrap().len() - bytes;
        eprintln!("Ruins checkpoint {bytes} bytes, repeat +{appended} bytes, {repeat:?}");
        assert!(first.captured_chunks > 0);
        assert_eq!(repeat.captured_chunks, 0);
        assert!(repeat.reused >= first.captured_chunks);
        assert!(appended < bytes);
        let mut loaded = Playground::load(Location::Temple, &slot).unwrap();
        assert_eq!(p.works.fragments(), loaded.works.fragments());
        assert_eq!(p.works.rubble_count(), loaded.works.rubble_count());
        assert_eq!(p.centre(), loaded.centre());
        report_collapse(&loaded).unwrap();
        let player = loaded.walker;
        let start = loaded.centre();
        c.right = 1.;
        for _ in 0..60 {
            step(&mut loaded, &mut c, &mut stalls).unwrap();
        }
        assert_eq!(loaded.walker, player);
        assert!(loaded.centre().truncate().distance(start.truncate()) > 2.);
    }
}
