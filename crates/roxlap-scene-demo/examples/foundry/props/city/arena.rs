//! Twenty-four bays around an elliptical sand floor. The arch, its orders,
//! and the seating all share angular coordinates across the four load domains.
use super::{coast::grain, plan::Mason};
use std::f64::consts::TAU;

const CREAM: u32 = 0xff_eb_bc;
const TRAVERTINE: u32 = 0xe7_c7_96;
const SHADE: u32 = 0xa9_73_4b;
const OCHRE: u32 = 0xd5_96_58;
const GOLD: u32 = 0xff_b9_35;
const RED: u32 = 0xb3_30_21;
const BLUE: u32 = 0x16_5e_78;

struct Bay {
    depth: i32,
    offset: i32,
    number: i32,
    gate: bool,
    aisle: bool,
}

impl Bay {
    fn at(x: i32, y: i32) -> Self {
        let u = (f64::from(x) - 88.5) / 124.;
        let v = (f64::from(y) - 326.5) / 100.;
        let bay = v.atan2(u) * 24. / TAU;
        Self {
            depth: (100. * (1. - u.hypot(v))).round() as i32,
            offset: ((bay - bay.round()).abs() * 28.).round() as i32,
            number: bay.round() as i32,
            gate: u.abs() < 0.09,
            aisle: v.abs() < 0.095,
        }
    }

    fn fabric(&self) -> u32 {
        if self.number.rem_euclid(4) < 2 {
            RED
        } else {
            BLUE
        }
    }
}

pub(super) fn paving(x: i32, y: i32) -> Option<u32> {
    let b = Bay::at(x, y);
    let sandy = 0xe3_af_6a + (grain(x, y) % 18) * 0x01_01_01;
    match b.depth {
        54.. => Some(sandy),
        50..=53 => Some(OCHRE),
        -6 | -12 => Some(RED),
        -11..=-7 if (x + y).rem_euclid(8) < 4 => Some(GOLD),
        -16.. => Some(super::coast::paving(x, y)),
        _ => None,
    }
}

impl Mason<'_> {
    pub(super) fn amphitheatre(&mut self) {
        let [lo, hi] = self.plot.bounds();
        for x in lo.x..=hi.x {
            for y in lo.y..=hi.y {
                let b = Bay::at(x, y);
                let mut span = |a: i32, h: i32, c: u32| {
                    let u = x - self.plot.centre.x;
                    let v = y - self.plot.centre.y;
                    self.block([u, v, a], [u, v, h], c);
                };
                if (-3..=5).contains(&b.depth) {
                    facade(&b, &mut span);
                }
                if (5..=53).contains(&b.depth) && !b.gate {
                    seats(&b, &mut span);
                }
            }
        }
    }
}

type Span<'a> = dyn FnMut(i32, i32, u32) + 'a;

fn seats(b: &Bay, span: &mut Span<'_>) {
    let run = (54 - b.depth).min(45);
    let h = if b.aisle {
        (run * 3 + 3) / 4
    } else {
        (run + 3) / 4 * 3
    };
    // Leave the vaults under the benches hollow except for radial ribs.
    if b.offset >= 12 || b.depth % 16 <= 1 {
        span(1, h, SHADE);
    }
    let top = if b.aisle {
        CREAM
    } else if run % 4 == 1 {
        OCHRE
    } else {
        TRAVERTINE
    };
    span((h - 3).max(1), h, top);
    if b.depth == 52 && !b.aisle {
        span(1, 6, RED);
        span(7, 8, CREAM);
    }
}

// One storey. A semicircle spans the straight jambs. Pilasters and the
// projecting cornice keep the arches legible from across the bay.
fn arcade(b: &Bay, span: &mut Span<'_>, base: i32, top: i32) {
    let d = b.offset;
    let spring = top - 15;
    if (0..=4).contains(&b.depth) {
        let start = if d >= 10 {
            base + 1
        } else {
            spring + f64::from(100 - d * d).sqrt() as i32
        };
        span(start, top - 3, TRAVERTINE);
        let rim = if d <= 1 { GOLD } else { CREAM };
        span(start, start + 2, rim);
    }
    if b.depth <= 0 && d >= 12 {
        span(
            base + 1,
            top - 5,
            if b.depth == -3 { CREAM } else { TRAVERTINE },
        );
    }
    if d >= 11 && b.depth <= 1 {
        span(base + 1, base + 3, OCHRE);
        span(top - 8, top - 6, CREAM);
    }
    span(top - 4, top - 3, SHADE);
    span(top - 2, top, CREAM);
}

fn facade(b: &Bay, span: &mut Span<'_>) {
    arcade(b, span, 0, 40);
    arcade(b, span, 40, 70);
    // The high side backs the sea. The low side opens a view of the volcano.
    let top = if b.number.abs() <= 7 {
        arcade(b, span, 70, 100);
        100
    } else {
        70
    };
    if (0..=3).contains(&b.depth) {
        span(top + 1, top + 7, TRAVERTINE);
        if b.offset > 2 {
            span(top + 8, top + 11, CREAM);
        }
        if (5..=8).contains(&b.offset) {
            span(top + 2, top + 6, SHADE);
        }
    }
    if b.depth == -1 && b.number % 2 == 0 && b.offset <= 4 {
        span(41, 67, b.fabric());
        span(41, 42, GOLD);
        if b.offset <= 1 {
            span(55, 61, GOLD);
        }
    }
}

/// A field-to-harbour flyover, a pass through the main arch and the
/// reverse angle from the sea, with both the volcano and arena in frame.
pub(crate) fn tour_camera(t: f64) -> roxlap_core::Camera {
    use glam::DVec3;
    let ease = |start: f64, duration: f64| {
        let p = ((t - start) / duration).clamp(0., 1.);
        p * p * (3. - 2. * p)
    };
    let (eye, yaw, pitch) = if t < 5. {
        let p = ease(-0.4, 6.);
        (
            DVec3::new(-109., -469., 30.).lerp(DVec3::new(-236., -138., -137.), p),
            1.37 - p * 0.63,
            0.18 + p * 0.31,
        )
    } else if t < 12. {
        let y = 99. + 229. * ease(4.5, 5.75);
        let z = 129. - ((y - 150.) / 2.).clamp(0., 32.);
        let pan = ease(9., 3.2);
        (
            DVec3::new(88., y, z),
            std::f64::consts::FRAC_PI_2 - pan * 1.72,
            -0.27 + 0.29 * ease(5.1, 2.) - 0.31 * pan,
        )
    } else {
        let p = ease(11., 19.5);
        let angle = 1.04 - p * 1.28;
        let eye = DVec3::new(
            88. + 326. * angle.cos(),
            326. + 326. * angle.sin(),
            -80. - p * 95.,
        );
        (
            eye,
            angle - std::f64::consts::PI + 0.18 * (1. - p),
            0.23 + 0.45 * p,
        )
    };
    roxlap_core::Camera::from_yaw_pitch(eye.to_array(), yaw, pitch)
}
