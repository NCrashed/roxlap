//! Pace interactive frames without changing the fixed simulation step.
use super::DT;
use std::time::Duration;

/// The callback returns time spent since the frame began, or None while a
/// worker is blocking progress. Only completed steps consume simulation time.
pub(super) fn advance(
    budget: &mut f64,
    elapsed: f64,
    mut step: impl FnMut() -> Option<Duration>,
) -> u32 {
    *budget = (*budget + elapsed).min(6. * DT);
    let mut ticks = 0;
    while *budget >= DT {
        let Some(spent) = step() else { break };
        *budget -= DT;
        ticks += 1;
        // A 30 FPS window needs two steps to stay current. Allow a longer
        // catch-up only when simulation still fits in the frame.
        if ticks >= 2 && spent >= Duration::from_millis(16) {
            break;
        }
    }
    ticks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slow_steps_leave_debt_for_a_cheaper_frame() {
        let mut budget = 0.;
        let mut spent = Duration::ZERO;
        let done = advance(&mut budget, 5.5 * DT, || {
            spent += Duration::from_millis(8);
            Some(spent)
        });
        assert_eq!(done, 2);
        assert!((budget - 3.5 * DT).abs() < 1e-10);
        assert_eq!(advance(&mut budget, 0., || Some(Duration::ZERO)), 3);
        assert!((budget - DT * 0.5).abs() < 1e-10);
    }

    #[test]
    fn cheap_ticks_catch_up_but_a_blocked_tick_is_never_charged() {
        let mut budget = 0.;
        assert_eq!(advance(&mut budget, 1., || None), 0);
        assert_eq!(budget, 6. * DT);
        assert_eq!(
            advance(&mut budget, 0., || Some(Duration::from_millis(15))),
            6
        );
        assert!(budget.abs() < 1e-10);
        assert_eq!(advance(&mut budget, 0.5 * DT, || unreachable!()), 0);
        assert_eq!(
            advance(&mut budget, 2. * DT, || Some(Duration::from_millis(100))),
            2
        );
        let mut due = DT;
        assert_eq!(advance(&mut due, 0., || Some(Duration::ZERO)), 1);
    }
}
