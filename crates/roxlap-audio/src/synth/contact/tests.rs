use super::*;
use crate::synth::test_support::when;

#[test]
fn wood_is_shorter_than_glass_and_pottery_settles_in_stages() {
    for seed in 1..=8 {
        for (pair, early, late) in [
            (WoodStone, 0..10, 2..18),
            (WoodSoil, 0..12, 12..45),
            (CeramicStone, 3..48, 125..355),
            (GlassStone, 9..40, 60..155),
        ] {
            let sound = render(pair, 1., seed);
            let (m, t) = (when(&sound, 0.5), when(&sound, 0.9));
            assert!(
                early.contains(&m) && late.contains(&t),
                "{pair:?} seed {seed}, median {m}, 90% {t}"
            );
        }
    }
}

#[test]
fn all_takes_are_stable_distinct_and_safe_for_the_spatial_mixer() {
    let mut takes = Vec::new();
    for pair in ALL {
        let full = spatial(pair, 1., 1);
        assert_eq!(full, spatial(pair, f32::NAN, 1));
        assert_ne!(full, spatial(pair, 1., 2));
        assert!(!takes.contains(&full));
        let chip = spatial(pair, 0.55, 1);
        assert!(chip.duration() < full.duration());
        for v in [&chip, &full] {
            assert_eq!(v.sample_rate, 48_000);
            assert!(v.samples.iter().all(|s| s.abs() <= 0.901));
            assert!(v.samples.iter().any(|s| s.abs() > 0.2));
            assert_eq!(v.samples[0], 0.);
            assert_eq!(v.samples.last(), Some(&0.));
        }
        takes.push(full);
    }
}

#[test]
fn pottery_has_a_low_body_and_glass_has_a_bright_persistent_ring() {
    // First difference energy tracks brightness independently of level.
    let brightness = |p, size| {
        let x = spatial(p, size, 3).samples;
        let delta: f32 = x.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum();
        delta / x.iter().map(|v| v * v).sum::<f32>()
    };
    assert!(brightness(GlassStone, 1.) > 5. * brightness(CeramicStone, 1.));
    assert!(brightness(GlassStone, 0.55) > 1.55 * brightness(GlassStone, 1.));
    assert!(brightness(GlassWood, 1.) < brightness(GlassStone, 1.));
    for (hard, soft) in [(GlassStone, GlassSoil), (CeramicStone, CeramicSoil)] {
        assert!(when(&render(hard, 1., 2), 0.9) > when(&render(soft, 1., 2), 0.9));
    }
}
