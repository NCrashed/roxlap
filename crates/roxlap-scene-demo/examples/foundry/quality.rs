//! Internal resolution for the interactive Foundry and its window benchmarks.
//! Camera projection, input, physics and the native HUD are independent of it.
use std::time::Duration;

const HEIGHTS: [u32; 7] = [180, 216, 270, 360, 450, 540, u32::MAX];
const DEFAULT: usize = 3;

pub(super) struct Quality {
    level: usize,
    sampler: Option<Sampler>,
}

impl Quality {
    pub fn new(low_power: bool, native: bool, fixed: bool) -> Self {
        let level = if native {
            HEIGHTS.len() - 1
        } else if low_power {
            0
        } else {
            DEFAULT
        };
        Self {
            level,
            sampler: (!native && !fixed).then(Sampler::new),
        }
    }

    pub fn height(&self) -> u32 {
        HEIGHTS[self.level]
    }

    pub fn automatic(&self) -> bool {
        self.sampler.is_some()
    }

    pub fn manual(&mut self, step: isize) {
        self.level = self
            .level
            .saturating_add_signed(step)
            .min(HEIGHTS.len() - 1);
        self.sampler = None;
    }

    pub fn resume(&mut self) {
        self.level = self.level.min(DEFAULT);
        self.sampler = Some(Sampler::new());
    }

    pub fn reset_timing(&mut self) {
        if self.automatic() {
            self.resume();
        }
    }

    pub fn observe(&mut self, elapsed: Duration) {
        let Some(sampler) = &mut self.sampler else {
            return;
        };
        let Some((ms, long_frames)) = sampler.frame(elapsed) else {
            return;
        };
        let next = sampler.adjust(self.level, ms, long_frames);
        if next != self.level {
            self.level = next;
            *sampler = Sampler::new();
        }
    }
}

// Mailbox presentation queues frames. Average over real elapsed time,
// including GPU waits, rather than treating a short submit as a fast frame.
struct Sampler {
    warmup: u8,
    elapsed: Duration,
    frames: u32,
    long_frames: u32,
    slow: u8,
    fast: u8,
}

// A mailbox can alternate short submissions with several 40–60 ms waits.
// React to the waits only if throughput also falls below about 55 Hz.
fn slow_window(ms: f64, long_frames: u32) -> bool {
    ms > 21. || (ms > 18. && long_frames >= 3)
}

impl Sampler {
    fn new() -> Self {
        Self {
            warmup: 4,
            elapsed: Duration::ZERO,
            frames: 0,
            long_frames: 0,
            slow: 0,
            fast: 0,
        }
    }

    fn frame(&mut self, dt: Duration) -> Option<(f64, u32)> {
        if dt >= Duration::from_secs(1) {
            *self = Self::new();
            return None;
        }
        if self.warmup > 0 {
            self.warmup -= 1;
            return None;
        }
        self.elapsed += dt;
        self.frames += 1;
        self.long_frames += u32::from(dt >= Duration::from_millis(40));
        if self.elapsed < Duration::from_millis(500) || self.frames < 8 {
            return None;
        }
        let ms = self.elapsed.as_secs_f64() * 1000. / f64::from(self.frames);
        self.frames = 0;
        self.elapsed = Duration::ZERO;
        Some((ms, std::mem::take(&mut self.long_frames)))
    }

    fn adjust(&mut self, level: usize, ms: f64, long_frames: u32) -> usize {
        // Require two slow windows, even for large spikes. Estimate how
        // many pixels can fit in a 60 Hz frame without a series of resizes.
        if slow_window(ms, long_frames) {
            self.fast = 0;
            self.slow = self.slow.saturating_add(1);
            if self.slow < 2 {
                return level;
            }
            let target = f64::from(HEIGHTS[level]) * (1000. / (60. * ms)).sqrt();
            return HEIGHTS[..level]
                .iter()
                .rposition(|&h| f64::from(h) <= target)
                .unwrap_or(0);
        }
        self.slow = 0;
        // Only step up after 2.5 seconds with enough spare time for the
        // larger pixel count. Keep headroom for the next preset.
        if level >= DEFAULT {
            return level;
        }
        let ratio = f64::from(HEIGHTS[level + 1]) / f64::from(HEIGHTS[level]);
        if ms * ratio * ratio < 18. {
            self.fast += 1;
        } else {
            self.fast = 0;
        }
        if self.fast >= 5 { level + 1 } else { level }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(q: &mut Quality, frames: usize, ms: u64) {
        for _ in 0..frames {
            q.observe(Duration::from_millis(ms));
        }
    }

    #[test]
    fn slow_discrete_gpu_recovers_detail_only_with_sustained_headroom() {
        let mut q = Quality::new(false, false, false);
        assert_eq!(q.height(), 360);
        feed(&mut q, 40, 50);
        assert_eq!(q.height(), 180);
        feed(&mut q, 120, 18);
        assert_eq!(q.height(), 180);
        feed(&mut q, 100, 8);
        assert_eq!(q.height(), 180);
        feed(&mut q, 1200, 8);
        assert_eq!(q.height(), 360);
    }

    #[test]
    fn exact_timing_boundaries_keep_detail_until_the_second_slow_window() {
        let mut q = Quality::new(false, false, false);
        feed(&mut q, 4 + 2 * 24, 21);
        assert_eq!(q.height(), 360);
        feed(&mut q, 2 * 20 - 1, 25);
        assert_eq!(q.height(), 360);
        feed(&mut q, 1, 25);
        assert_eq!(q.height(), 270);
    }

    #[test]
    fn low_power_gpu_waits_for_five_affordable_windows_before_climbing() {
        let mut q = Quality::new(true, false, false);
        // 12.5 ms at 180p would cost exactly 18 ms at 216p.
        for _ in 0..4 + 40 * 5 {
            q.observe(Duration::from_micros(12_500));
        }
        assert_eq!(q.height(), 180);
        feed(&mut q, 50 * 5 - 1, 10);
        assert_eq!(q.height(), 180);
        feed(&mut q, 1, 10);
        assert_eq!(q.height(), 216);
    }

    #[test]
    fn slow_windows_need_eight_frames_each_and_restart_after_a_pause() {
        let mut q = Quality::new(false, false, false);
        feed(&mut q, 4 + 8, 80);
        q.observe(Duration::from_secs(1));
        feed(&mut q, 4 + 8 + 7, 80);
        assert_eq!(q.height(), 360);
        feed(&mut q, 1, 80);
        assert_eq!(q.height(), 180);
    }

    #[test]
    fn a_slow_window_interrupts_recovery_even_at_the_lowest_preset() {
        let mut q = Quality::new(true, false, false);
        feed(&mut q, 4 + 4 * 50, 10);
        assert_eq!(q.height(), 180);
        feed(&mut q, 20, 25);
        feed(&mut q, 4 * 50, 10);
        assert_eq!(q.height(), 180);
        feed(&mut q, 50, 10);
        assert_eq!(q.height(), 216);
    }

    #[test]
    fn a_preset_that_fits_the_pixel_budget_exactly_is_kept() {
        let mut sampler = Sampler::new();
        let ms = 1000. / (60. * 0.75 * 0.75);
        assert_eq!(sampler.adjust(DEFAULT, ms, 0), DEFAULT);
        assert_eq!(HEIGHTS[sampler.adjust(DEFAULT, ms, 0)], 270);
    }

    #[test]
    fn isolated_stalls_and_queued_gpu_frames_do_not_reduce_quality() {
        let mut q = Quality::new(false, false, false);
        feed(&mut q, 40, 16);
        q.observe(Duration::from_secs(3));
        feed(&mut q, 30, 16);
        q.observe(Duration::from_millis(180));
        feed(&mut q, 80, 16);
        for _ in 0..80 {
            feed(&mut q, 2, 1);
            feed(&mut q, 1, 47);
        }
        assert_eq!(q.height(), 360);
    }

    #[test]
    fn frequent_long_frames_matter_only_with_sustained_low_throughput() {
        // Each row fills exactly one sampling window. Only the first has
        // both three long waits and an average between 18 and 21 ms.
        for (normal, stalls, wait, height) in [
            (24, 3, 40, 270),
            (24, 3, 39, 360),
            (24, 2, 60, 360),
            (25, 3, 40, 360),
        ] {
            let mut q = Quality::new(false, false, false);
            feed(&mut q, 4, 16);
            for _ in 0..2 {
                assert_eq!(q.height(), 360);
                for _ in 0..normal {
                    q.observe(Duration::from_micros(384_000 / normal));
                }
                feed(&mut q, stalls, wait);
            }
            assert_eq!(q.height(), height, "{stalls} waits of {wait} ms");
        }
    }

    #[test]
    fn one_blocked_present_and_a_scene_reload_are_not_sustained_load() {
        let mut q = Quality::new(false, false, false);
        feed(&mut q, 11, 16);
        q.observe(Duration::from_millis(450));
        assert_eq!(q.height(), 360);
        q.reset_timing();
        feed(&mut q, 25, 24);
        assert_eq!(q.height(), 360);
        assert!(q.automatic());
        q.manual(-1);
        q.reset_timing();
        assert!(!q.automatic());
        assert_eq!(q.height(), 270);
    }

    #[test]
    fn moderate_overload_drops_one_level_and_does_not_oscillate() {
        let mut q = Quality::new(false, false, false);
        feed(&mut q, 50, 24);
        assert_eq!(q.height(), 270);
        feed(&mut q, 360, 16);
        assert_eq!(q.height(), 270);
    }

    #[test]
    fn fixed_native_and_manual_settings_survive_overload_until_reset() {
        for (low, native, height) in [
            (true, false, 180),
            (false, false, 360),
            (false, true, u32::MAX),
        ] {
            let mut q = Quality::new(low, native, true);
            feed(&mut q, 120, 40);
            feed(&mut q, 1000, 6);
            assert_eq!(q.height(), height);
        }
        let mut q = Quality::new(false, false, false);
        q.manual(1);
        feed(&mut q, 120, 50);
        assert_eq!(q.height(), 450);
        q.manual(-1);
        assert_eq!(q.height(), 360);
        q.manual(-20);
        assert_eq!(q.height(), 180);
        q.manual(20);
        assert_eq!(q.height(), u32::MAX);
        q.resume();
        assert_eq!(q.height(), 360);
        feed(&mut q, 50, 50);
        assert_eq!(q.height(), 180);
    }
}
