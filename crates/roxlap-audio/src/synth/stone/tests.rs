use super::*;

fn power(x: &[[f32; 2]]) -> f64 {
    x.iter()
        .map(|[a, b]| f64::from((a + b) * 0.5).powi(2))
        .sum()
}
fn when(x: &[[f32; 2]], fraction: f64) -> usize {
    let target = power(x) * fraction;
    let mut total = 0.;
    x.chunks(48)
        .position(|frame| {
            total += power(frame);
            total >= target
        })
        .unwrap()
}

#[test]
fn material_controls_when_weight_arrives() {
    for seed in 1..=12 {
        for (pair, mid, late) in [
            (Granite, 170..370, 395..850),
            (Sandstone, 200..445, 405..815),
            (Soil, 30..163, 195..536),
        ] {
            let s = render(pair, 1., seed);
            let m = when(&s, 0.5);
            let end = when(&s, 0.9);
            assert!(
                mid.contains(&m) && late.contains(&end),
                "{pair:?} seed {seed}, median {m} ms and 90% {end} ms"
            );
        }
    }
}

#[test]
fn export_is_repeatable_bounded_and_folds_to_mono() {
    for pair in [Granite, Sandstone, Soil] {
        let a = render(pair, 1., 1);
        assert_eq!(a, render(pair, 1., 1));
        assert_ne!(a, render(pair, 1., 2));
        for size in [0.55, 1.] {
            let b = render(pair, size, 1);
            let sum: f64 = b.iter().flatten().map(|&v| f64::from(v).powi(2)).sum();
            assert!(b.iter().flatten().all(|v| v.is_finite() && v.abs() <= 0.95));
            assert_eq!(b.first(), Some(&[0., 0.]));
            assert_eq!(b.last(), Some(&[0., 0.]));
            assert!(power(&b) > 0.17 * sum && sum > 1.);
        }
        let small = render(pair, 0.55, 1);
        assert!(when(&small, 0.9) < when(&a, 0.9));
    }
}

#[test]
fn sand_sheds_grains_after_the_main_impact() {
    fn bright_tail(pair: Pair) -> f64 {
        let x = render(pair, 1., 7);
        let start = 48 * 420;
        let high: f64 = x[start..]
            .windows(3)
            .map(|p| f64::from(p[0][0] - 2. * p[1][0] + p[2][0]).powi(2))
            .sum();
        high / power(&x)
    }
    assert!(bright_tail(Sandstone) > 10. * bright_tail(Granite));
}

#[test]
fn spatial_voices_keep_the_same_direct_sound_and_fit_the_mixer() {
    for pair in [Granite, Sandstone, Soil] {
        let stereo = render(pair, 1., 3);
        let mono = spatial(pair, 1., 3);
        assert_eq!(mono.sample_rate, 48_000);
        assert_eq!(stereo.len(), mono.samples.len());
        let gain = (energy(&mono.samples) / power(&stereo)).sqrt() as f32;
        assert!(gain > 0.1);
        for ([l, r], s) in stereo.into_iter().zip(mono.samples) {
            assert!(s.abs() <= 0.901);
            assert!((s - l.midpoint(r) * gain).abs() < 0.00001);
        }
        assert_eq!(render(pair, f32::NAN, 1), render(pair, 1., 1));
    }
}
