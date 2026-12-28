//! Frame times and their summary.

const FRAMES: usize = 300;

/// Collects the times of a few hundred frames.
pub struct Bench {
    times_ms: Vec<f64>,
}

impl Default for Bench {
    fn default() -> Self {
        Self {
            times_ms: Vec::with_capacity(FRAMES),
        }
    }
}

impl Bench {
    /// Add a frame. The last one returns the summary.
    pub fn add(&mut self, frame_ms: f64) -> Option<String> {
        self.times_ms.push(frame_ms);
        (self.times_ms.len() >= FRAMES).then(|| summary(&mut self.times_ms))
    }
}

#[allow(clippy::cast_precision_loss)]
fn summary(times_ms: &mut [f64]) -> String {
    times_ms.sort_by(f64::total_cmp);
    let count = times_ms.len();
    let (min, max) = (times_ms[0], times_ms[count - 1]);
    let p50 = times_ms[count / 2];
    let p99 = times_ms[(count - 1) * 99 / 100];
    let mean = times_ms.iter().sum::<f64>() / count as f64;
    format!(
        "bench: {count} frames | min {min:.2} | p50 {p50:.2} | mean {mean:.2} | \
         p99 {p99:.2} | max {max:.2} ms — {:.0} fps",
        1000.0 / mean
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_frame_brings_the_summary() {
        let mut bench = Bench::default();
        // 300, 299, … 2 ms.
        for ms in (2..=300).rev() {
            assert_eq!(bench.add(f64::from(ms)), None);
        }
        assert_eq!(
            bench.add(1.0).unwrap(),
            "bench: 300 frames | min 1.00 | p50 151.00 | mean 150.50 | \
             p99 297.00 | max 300.00 ms — 7 fps"
        );
    }
}
