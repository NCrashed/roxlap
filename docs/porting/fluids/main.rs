//! Reproduce PORTING-FLUIDS.md with rustc --edition 2024 -O main.rs.
mod model;
mod tube;
use model::*;
use std::{hint::black_box, time::Instant};
use tube::*;

#[cfg(test)]
mod tests;

fn vessels(width: u32, mode: Mode) {
    let mut tube = Tube::new(width, 17, 1, true);
    let initial = tube.mass();
    let mut settled = None;
    let mut gaps = Vec::new();
    for tick in 1..=1800 {
        tube.step(mode, tick - 1);
        let [a, b] = tube.levels();
        let gap = a.abs_diff(b);
        if gap <= FULL / 4 {
            settled.get_or_insert(tick);
        } else {
            settled = None;
        }
        if matches!(tick, 30 | 300 | 1800) {
            gaps.push(f64::from(gap) / f64::from(FULL));
        }
    }
    assert_eq!(tube.mass(), initial);
    println!(
        "{mode:7?} {width:3}   {:7.3} {:7.3} {:7.3}   {settled:?}",
        gaps[0], gaps[1], gaps[2]
    );
}

fn time_box<T: Copy>(label: &str, faces: &Faces, seed: &[T], pair: impl Fn(T, T, bool) -> (T, T)) {
    let mut cells = seed.to_vec();
    let mut samples = Vec::new();
    for tick in 0..220 {
        // Keep the workload mixed. Initialisation and copying are outside the timer.
        if tick % 10 == 0 {
            cells.copy_from_slice(seed);
        }
        let start = Instant::now();
        faces.step(black_box(&mut cells), tick, &pair);
        black_box(&cells);
        let elapsed = start.elapsed().as_secs_f64() * 1000.0;
        if tick >= 20 {
            samples.push(elapsed);
        }
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "{label:8} {:7} {:8}  {:7.3} {:7.3}",
        seed.len(),
        faces.len(),
        samples[99],
        samples[189]
    );
}

fn main() {
    println!("U: rule, width, equivalent gap at 1/10/60 s, first sustained tick <= 0.25");
    for width in [8, 32, 128, 512] {
        for mode in [Mode::Gravity, Mode::Local, Mode::Linked] {
            vessels(width, mode);
        }
    }
    println!("Dense: rule, cells, faces, p50 ms, p95 ms");
    for side in [16u32, 32, 48, 64] {
        let faces = Faces::new([side; 3], |_, _| true);
        let mut rng = 1u32;
        let seed: Vec<_> = (0..side.pow(3))
            .map(|_| {
                rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                rng >> 16
            })
            .collect();
        let gas: Vec<_> = seed
            .iter()
            .map(|&m| Air {
                steam: m / 16,
                smoke: (FULL - 1 - m) / 16,
            })
            .collect();
        time_box("gravity", &faces, &seed, gravity);
        time_box("local", &faces, &seed, local);
        time_box("gas", &faces, &gas, drift);
    }
    let mut hot = Surface {
        water: FULL,
        heat: HOT + FULL,
    };
    let mut cold = Surface { water: 0, heat: 0 };
    let mut plume = [Air::default(); 8];
    plume[0].smoke = 800;
    let faces = Faces::new([8, 1, 1], |_, _| true);
    for tick in 0..300 {
        hot.exchange(&mut plume[0]);
        faces.step(&mut plume, tick, drift);
        cold.exchange(&mut plume[7]);
    }
    let vapor: u32 = plume.iter().map(|air| air.steam).sum();
    assert_eq!(hot.water + cold.water + vapor, FULL);
    assert_eq!(hot.heat + cold.heat + vapor * LATENT, HOT + FULL);
    println!(
        "Plate test (10s), hot {}, vapour {vapor}, collected {}",
        hot.water, cold.water
    );
}
