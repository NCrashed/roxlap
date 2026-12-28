//! Foundry adapts the cost of loose stone to the simulation thread's
//! available time. The solver rate and structural cuts stay fixed.
use super::Works;
use std::time::Duration;

#[derive(Default)]
pub(super) struct Budget {
    max_debris: Option<usize>,
    pub(super) min_shard_cells: Option<u32>,
    fixed: bool,
    pressure: usize,
    cool_windows: u8,
    window: Window,
}

#[derive(Clone, Copy, Default)]
struct Window {
    ticks: u8,
    late: u8,
    fast: u8,
}

impl Budget {
    fn observe(&mut self, elapsed: Duration) {
        if self.fixed {
            return;
        }
        let target = Duration::from_secs_f64(roxlap_physics::DT);
        self.window.ticks += 1;
        self.window.late += u8::from(elapsed > target);
        self.window.fast += u8::from(elapsed < target.mul_f64(0.7));
        if self.window.ticks == 8 {
            let window = std::mem::take(&mut self.window);
            self.adjust(window);
        }
    }

    fn adjust(&mut self, window: Window) {
        // Ignore isolated spikes. Restore detail only after three windows
        // with spare time, so a busy pile doesn't oscillate between limits.
        if window.late >= 6 {
            self.pressure = (self.pressure + 1).min(3);
        }
        if window.fast >= 6 {
            self.cool_windows += 1;
            if self.cool_windows == 3 {
                self.pressure = self.pressure.saturating_sub(1);
                self.cool_windows = 0;
            }
        } else {
            self.cool_windows = 0;
        }
    }
}

impl Works {
    pub fn observe_destruction_time(&mut self, elapsed: Duration) {
        self.budget.observe(elapsed);
    }

    pub fn debris_pressure(&self) -> usize {
        self.budget.pressure
    }

    pub fn fix_debris_budget(&mut self) {
        self.budget.fixed = true;
        self.budget.pressure = 0;
    }

    pub fn set_debris_budget(&mut self, max: usize) {
        self.budget.max_debris = Some(max);
    }

    pub fn set_min_shard_cells(&mut self, min: u32) {
        self.budget.min_shard_cells = Some(min);
    }

    pub(super) fn chip_slots(&self) -> usize {
        let limit = self
            .budget
            .max_debris
            .unwrap_or([64, 48, 32, 16][self.debris_pressure()]);
        limit.saturating_sub(self.fragments())
    }

    pub(super) fn shard_limit(&self) -> u32 {
        if let Some(min) = self.budget.min_shard_cells {
            return min;
        }
        let level = self.debris_pressure();
        if self.secondary.is_none() {
            return [32, 64, 128, 256][level];
        }
        // Keep the first impacts of a falling slab even on a slow machine.
        match self.fragments() {
            0..16 => 192,
            16..=80 => [256, 320, 384, 512][level],
            _ => [384, 384, 448, 512][level],
        }
    }

    // Stop creating new pairs of loose stones when the solver is saturated.
    // The limit never culls existing bodies or changes structural damage.
    pub(super) fn limit_secondary_splits(&self) -> bool {
        self.secondary.is_some()
            && self.budget.min_shard_cells.is_none()
            && self.fragments() >= [96, 80, 64, 48][self.debris_pressure()]
    }

    pub(super) fn landing_limit(&self) -> Option<u32> {
        let (crowded, cells) = [(80, 96), (64, 128), (48, 160), (36, 192)][self.debris_pressure()];
        (self.budget.min_shard_cells.is_none() && self.fragments() > crowded).then_some(cells)
    }

    pub(super) fn falling_limit(&self) -> usize {
        use super::stonework::STRUCTURAL_CELLS;
        if self.secondary.is_none() {
            return 0;
        }
        if let Some(min) = self.budget.min_shard_cells {
            return min.min(STRUCTURAL_CELLS) as usize;
        }
        if self.fragments() < 16 {
            return STRUCTURAL_CELLS as usize;
        }
        [STRUCTURAL_CELLS as usize, 128, 192, 256][self.debris_pressure()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(works: &mut Works, ms: u64, ticks: usize) {
        for _ in 0..ticks {
            works.observe_destruction_time(Duration::from_millis(ms));
        }
    }

    #[test]
    fn debris_budget_ignores_outliers_and_requires_sustained_headroom() {
        let mut w = Works::default();
        sample(&mut w, 180, 1);
        sample(&mut w, 4, 7);
        assert_eq!(w.chip_slots(), 64);
        sample(&mut w, 18, 5);
        sample(&mut w, 15, 3);
        assert_eq!(w.chip_slots(), 64);
        sample(&mut w, 18, 6);
        sample(&mut w, 15, 2);
        assert_eq!(w.chip_slots(), 48);
        sample(&mut w, 27, 24);
        assert_eq!(w.chip_slots(), 16);
        sample(&mut w, 15, 40);
        assert_eq!(w.chip_slots(), 16);
        sample(&mut w, 9, 16);
        sample(&mut w, 14, 8);
        sample(&mut w, 9, 23);
        assert_eq!(w.chip_slots(), 16);
        sample(&mut w, 9, 1);
        assert_eq!(w.chip_slots(), 32);
        sample(&mut w, 9, 48);
        assert_eq!(w.chip_slots(), 64);
    }

    #[test]
    fn debris_budget_keeps_the_target_rate_and_needs_six_fast_ticks_to_recover() {
        let mut w = Works::default();
        for _ in 0..8 {
            w.observe_destruction_time(Duration::from_secs_f64(roxlap_physics::DT));
        }
        assert_eq!(w.chip_slots(), 64);
        sample(&mut w, 17, 8);
        let boundary = Duration::from_secs_f64(roxlap_physics::DT).mul_f64(0.7);
        for _ in 0..24 {
            w.observe_destruction_time(boundary);
        }
        assert_eq!(w.chip_slots(), 48);
        for fast in [5, 6] {
            for _ in 0..3 {
                sample(&mut w, 11, fast);
                sample(&mut w, 12, 8 - fast);
            }
            assert_eq!(w.chip_slots(), if fast == 5 { 48 } else { 64 });
        }
    }

    #[test]
    fn debris_budget_respects_each_pinned_limit_and_the_full_opt_out() {
        let mut w = Works::default();
        w.set_min_shard_cells(0);
        sample(&mut w, 28, 24);
        assert_eq!((w.shard_limit(), w.chip_slots()), (0, 16));
        w.set_debris_budget(83);
        assert_eq!(w.chip_slots(), 83);
        let mut w = Works::default();
        w.set_debris_budget(0);
        sample(&mut w, 25, 24);
        assert_eq!(w.chip_slots(), 0);
        assert!(w.shard_limit() > 32);
        let mut w = Works::default();
        w.fix_debris_budget();
        sample(&mut w, 45, 80);
        assert_eq!((w.shard_limit(), w.chip_slots()), (32, 64));
    }
}
