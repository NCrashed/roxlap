//! Distant islands, lateen sails and water beyond the walkable cliff.
use super::coast::grain;
use crate::view::mix;

fn sail(x: f64, h: f64) -> Option<[f64; 3]> {
    if x.abs() > 1. || !(-0.15..=1.35).contains(&h) {
        return None;
    }
    if h < 0. {
        return Some([117., 222., 222.]);
    }
    if h < 0.15 + 0.14 * x * x {
        return Some([120., 62., 41.]);
    }
    if x.abs() < 0.045 {
        return Some([116., 78., 55.]);
    }
    if h > 0.34 && h < 1.32 - x.abs() * 1.45 {
        return Some(if x < 0. {
            [255., 243., 193.]
        } else {
            [239., 174., 98.]
        });
    }
    None
}

fn sea(u: f64, v: f64) -> [f64; 3] {
    for (x, y, size) in [
        (-0.42, -0.107, 0.050),
        (0.37, -0.064, 0.035),
        (0.48, -0.095, 0.026),
        (-1.35, -0.15, 0.065),
        (1.6, -0.09, 0.041),
    ] {
        if let Some(rgb) = sail((u - x) / size, (v - y) / size) {
            return rgb;
        }
    }
    let distance = -v;
    let water = mix([12., 104., 177.], [10., 202., 218.], distance * 3.1);
    // Break the near horizontal highlights into streaks of varying lengths.
    let row = (v * 320.).floor() as i32;
    let azimuth = (u * 73. + f64::from(grain(0, row))).floor() as i32;
    let n = grain(azimuth, row);
    let wave = (v * 231. + (u * 24.).sin() + 0.63 * (u * 67. + v * 10.).sin()).cos();
    let shine = if n > 241 { 0.36 } else { 0. };
    let band = (wave * 0.08 + f64::from(n) * 0.00042 + shine) * (-v * 8.).min(1.);
    mix(water, [170., 245., 245.], band)
}

fn sky(u: f64, v: f64) -> [f64; 3] {
    let sky = mix([247., 236., 201.], [55., 158., 222.], (v * 2.2).sqrt());
    let bank = (u * 6. + 1.2).sin() + 0.36 * (u * 25.).sin() + 0.20 * (u * 66. + v * 47.).cos();
    let thickness = (v - 0.18 - 0.025 * (u * 12.).cos()).abs() * 17.;
    let haze = (bank - thickness).clamp(0., 0.78);
    let sun = (u + 0.68).hypot(v - 0.33);
    mix(sky, [255., 252., 223.], haze.max((0.045 / sun).powf(1.4)))
}

pub(crate) fn panorama(u: f64, v: f64) -> [u8; 3] {
    let ridge = 0.075 * (u * 5.).cos()
        + 0.031 * (u * 15.).sin()
        + 0.01 * (u * 51.).cos()
        + 0.004 * (u * 135.).sin();
    let color = if v < 0. {
        sea(u, v)
    } else if v < ridge {
        mix([75., 142., 148.], [173., 203., 204.], v * 6.)
    } else {
        sky(u, v)
    };
    color.map(|c| c as u8)
}

#[test]
fn city_water_lightens_towards_the_shore_and_sails_stand_out() {
    let far = panorama(0., -0.01);
    let near = panorama(0., -0.5);
    assert!(near[1] > far[1] && far[2] > far[1] && near[2] > near[0]);
    assert!(panorama(0., 0.01)[0] > far[0]);
    assert!(panorama(0., 0.45)[2] > 200);
    let u = -0.42;
    let v = -0.107;
    let hull = panorama(u, v + 0.001);
    let canvas = panorama(u - 0.01, v + 0.03);
    assert!(canvas[0] > hull[0] && hull[0] > hull[2]);
    assert!(panorama(u + 0.01, v + 0.03)[0] > hull[0]);
    assert!(panorama(u, v - 0.002)[1] > hull[1]);
    assert!(panorama(u, v + 0.03)[0] < canvas[0]);
}
