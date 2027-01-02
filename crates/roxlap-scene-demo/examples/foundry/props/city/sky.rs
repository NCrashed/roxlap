//! The last band of water meets the silhouettes on the horizon.
use super::coast::grain;
use crate::view::mix;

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
        super::sea::horizon(v)
    } else if v < ridge {
        mix([75., 142., 148.], [173., 203., 204.], v * 6.)
    } else {
        sky(u, v)
    };
    color.map(|c| c as u8)
}

#[test]
fn city_water_fades_into_haze_at_the_horizon() {
    let far = panorama(0., -0.01);
    let near = panorama(0., -0.5);
    assert!(near[1] < far[1] && far[2] > far[1] && near[2] > near[0]);
    assert!(panorama(0., 0.01)[0] > far[0]);
    assert!(panorama(0., 0.45)[2] > 200);
}

// Smooth periodic noise, stretched along the horizon. Adjacent panorama
// rows meet at the back of the sky directly above the vent.
fn cloud(u: f64, v: f64, period: i32) -> f64 {
    let n = f64::from(period);
    let x = (0.5 + u / std::f64::consts::TAU) * n;
    let y = v * n * 0.49;
    let smooth = |t: f64| t * t * (3. - 2. * t);
    let (a, b) = (smooth(x.fract()), smooth(y.fract()));
    let row = |j| {
        let c = |i: i32| f64::from(grain(i.rem_euclid(period), j)) / 255. - 0.5;
        let i = x as i32;
        c(i) * (1. - a) + c(i + 1) * a
    };
    row(y as i32) * (1. - b) + row(y as i32 + 1) * b
}

/// Crimson light under a rolling ceiling of ash. Keep silhouettes
/// and the sea horizon aligned with the clear sky.
pub(crate) fn ash_sky(u: f64, v: f64, day: [u8; 3]) -> [u8; 3] {
    let [r, g, b] = day.map(f64::from);
    if v < 0. {
        return [r, g * 87. / 255., b * 112. / 255.].map(|c| c as u8);
    }
    let ash =
        cloud(u, v, 19) + cloud(u, v, 41) * 0.51 + cloud(u, v, 93) * 0.28 + cloud(u, v, 189) * 0.16;
    let high = v + 0.38 * ash;
    let sky = mix([255., 167., 82.], [222., 51., 35.], high * 3.);
    let sky = mix(sky, [47., 19., 42.], (high - 0.18) * 1.25);
    let glare = (u + 0.68).hypot(v - 0.33);
    let glow = (0.065 / glare).powf(1.7);
    mix(sky, [255., 232., 156.], glow).map(|c| c as u8)
}

#[test]
fn city_sky_turns_red_all_the_way_to_the_seam() {
    for a in [-3., -1., 0., 1., 3.] {
        let [r, g, b] = ash_sky(a, 0.42, panorama(a, 0.42));
        assert!(r > g && r > b);
    }
    let foam = ash_sky(0., -0.5, [255, 255, 255]);
    assert!(foam[0] > foam[2]);
}

#[test]
fn the_distant_water_has_no_fixed_boats_or_streaks_attached_to_the_camera() {
    for elevation in [-0.107, -0.5, -1.2] {
        assert_eq!(panorama(-0.42, elevation), panorama(1.7, elevation));
    }
}

/// Late sun, pale dust and two ridges of distant mesas. The horizon
/// continues underneath the edge of the walkable patch.
pub(crate) fn desert(u: f64, v: f64) -> [u8; 3] {
    let far = 0.065 + 0.052 * (u * 7.).sin() + 0.018 * (u * 26.).cos() + 0.009 * (u * 74.).sin();
    let near = 0.005 + 0.045 * (u * 5.).cos() + 0.014 * (u * 17.).sin() + 0.009 * (u * 39.).cos();
    let light = (u + 0.66).hypot(v - 0.31);
    let rgb = if v < near {
        let dunes = (v * 80. + (u * 19.).sin() * 2.).cos() * 0.06;
        mix([194., 110., 72.], [239., 173., 101.], 0.5 - v * 3. + dunes)
    } else if v < far {
        mix(
            [201., 133., 96.],
            [234., 167., 129.],
            0.5 + 0.35 * (u * 18.).cos(),
        )
    } else {
        let clear = mix(
            [255., 203., 144.],
            [58., 155., 204.],
            (v * 2.15).min(1.).powf(0.82),
        );
        let streak = ((u * 12. + v * 13.).sin() + 0.4 * (u * 48.).sin() - (v - 0.28).abs() * 11.)
            .clamp(0., 0.46);
        mix(
            clear,
            [255., 243., 193.],
            streak.max((0.045 / light).powf(1.46)),
        )
    };
    rgb.map(|c| c as u8)
}
