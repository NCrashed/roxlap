//! Conservative pair rule. A moving liquid slug displaces just enough
//! tracer back through the same open face to leave both volumes feasible.
use super::{FULL, Fill};

fn pour(from: &mut Fill, to: &mut Fill, n: u32) {
    let displaced = n.saturating_sub(to.free());
    let steam = displaced.min(to.steam);
    let smoke = displaced - steam;
    from.water -= n;
    to.water += n;
    from.steam += steam;
    to.steam -= steam;
    from.smoke += smoke;
    to.smoke -= smoke;
}

fn drift<const DRAFT: bool>(a: u32, b: u32, upper: Fill, lower: Fill, vertical: bool) -> i64 {
    // Convection already transports tracers through the room. Keep only
    // a small, symmetric mixing term to avoid washing out the plume.
    let divisor = if DRAFT { 32 } else { 8 };
    let bias = if vertical && !DRAFT { 3 } else { 1 };
    let up = bias * i64::from(b) * i64::from(FULL - upper.water);
    let down = i64::from(a) * i64::from(FULL - lower.water);
    (up - down) / (divisor * i64::from(FULL))
}

fn exchange<const DRAFT: bool>(
    a: u32,
    b: u32,
    upper: Fill,
    lower: Fill,
    vertical: bool,
) -> (u32, u32) {
    let n = drift::<DRAFT>(a, b, upper, lower, vertical)
        .clamp(-i64::from(lower.free()), i64::from(upper.free()));
    ((i64::from(a) + n) as u32, (i64::from(b) - n) as u32)
}

pub(super) fn pair<const DRAFT: bool>(mut a: Fill, mut b: Fill, vertical: bool) -> (Fill, Fill) {
    if a == b && (!vertical || a == Fill::default()) {
        return (a, b);
    }
    let gap = a.water.abs_diff(b.water);
    if vertical {
        let n = a.water.min(FULL - b.water);
        pour(&mut a, &mut b, n);
    } else if a.water > b.water {
        pour(&mut a, &mut b, gap / 2);
    } else {
        pour(&mut b, &mut a, gap / 2);
    }
    tracers::<DRAFT>(a, b, vertical)
}

pub(super) fn tracers<const DRAFT: bool>(mut a: Fill, mut b: Fill, vertical: bool) -> (Fill, Fill) {
    if a.steam | b.steam | a.smoke | b.smoke != 0 {
        (a.steam, b.steam) = exchange::<DRAFT>(a.steam, b.steam, a, b, vertical);
        (a.smoke, b.smoke) = exchange::<DRAFT>(a.smoke, b.smoke, a, b, vertical);
    }
    (a, b)
}
