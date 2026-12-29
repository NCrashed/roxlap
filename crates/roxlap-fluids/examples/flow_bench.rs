//! A repeatable saturated-volume stress case. Time ticks only, excluding setup,
//! cloning and inventory audits. Run with cargo run --release -p roxlap-fluids --example flow_bench.
use roxlap_fluids::flow::{FULL, FlowStats, FluidWorld, Species};
fn main() {
    let mut initial = FluidWorld::default();
    for x in 0..32 {
        for y in 0..32 {
            for z in 0..32 {
                let p = [x, y, z];
                initial.set_open(p, true);
                let seed = (x * 1069 + y * 5003 + z * 2271) as u32;
                initial.add(p, Species::Water, seed % FULL);
                initial.add(p, Species::Smoke, seed % 1281);
                initial.add(p, Species::Steam, seed % 4001);
            }
        }
    }
    let mut times = vec![];
    let mut stats = FlowStats::default();
    for _ in 0..21 {
        let mut w = initial.clone();
        for _ in 0..10 {
            let start = std::time::Instant::now();
            stats = w.tick();
            times.push(start.elapsed().as_micros());
        }
        assert_eq!(initial.inventory(), w.inventory());
    }
    times.drain(0..10);
    times.sort_unstable();
    println!(
        "32^3 mixed p50/p95/p99 (us) {} {} {} {:?}",
        times[99], times[189], times[197], stats
    );
}
