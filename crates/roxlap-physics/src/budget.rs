use std::time::Duration;

#[derive(Clone, Copy, Default)]
struct Window {
    ticks: u8,
    late: u8,
    fast: u8,
}

/// Adaptive pressure for discretionary simulation work. Observe one full
/// tick at a time. This never changes the solver time step or culls bodies.
/// Hosts map each level to their own fragment, particle or fracture limits.
pub struct SimulationBudget {
    target: Duration,
    maximum: u8,
    pressure: u8,
    cool_windows: u8,
    window: Window,
}

impl Default for SimulationBudget {
    fn default() -> Self {
        Self::new(Duration::from_secs_f64(crate::DT), 3)
    }
}

impl SimulationBudget {
    /// Start at full detail. A maximum of zero disables adaptation.
    #[must_use]
    pub fn new(target: Duration, maximum: u8) -> Self {
        Self {
            target,
            maximum,
            pressure: 0,
            cool_windows: 0,
            window: Window::default(),
        }
    }

    /// Current level from zero (full detail) to the configured maximum.
    #[must_use]
    pub fn pressure(&self) -> usize {
        usize::from(self.pressure)
    }

    /// Increase after six late ticks in eight. Reduce after three consecutive
    /// windows with at least six ticks each below 70% of the target.
    pub fn observe(&mut self, elapsed: Duration) {
        if self.maximum == 0 {
            return;
        }
        let target = self.target;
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
            self.pressure = self.pressure.saturating_add(1).min(self.maximum);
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_sustained_pressure_changes_work_and_recovery_needs_headroom() {
        let mut budget = SimulationBudget::new(Duration::from_millis(10), 2);
        let mut run = |ticks, ms| {
            for _ in 0..ticks {
                budget.observe(Duration::from_millis(ms));
            }
            budget.pressure()
        };
        assert_eq!(run(5, 11), 0);
        assert_eq!(run(3, 10), 0);
        assert_eq!(run(6, 11), 0);
        assert_eq!(run(2, 10), 1);
        assert_eq!(run(16, 12), 2);
        assert_eq!(run(16, 6), 2);
        assert_eq!(run(8, 7), 2);
        assert_eq!(run(23, 6), 2);
        assert_eq!(run(1, 6), 1);
        assert_eq!(run(48, 6), 0);
        assert_eq!(run(8, 11), 1);
        for _ in 0..3 {
            run(6, 6);
            run(2, 10);
        }
        assert_eq!(budget.pressure(), 0);
    }

    #[test]
    fn pinned_work_is_unaffected_by_load() {
        let mut budget = SimulationBudget::new(Duration::ZERO, 0);
        for _ in 0..24 {
            budget.observe(Duration::from_secs(1));
        }
        assert_eq!(budget.pressure(), 0);
    }
}
