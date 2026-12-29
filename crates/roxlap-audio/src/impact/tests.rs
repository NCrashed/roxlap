use super::*;
use glam::DVec3;
use std::time::Duration;

#[test]
fn two_blocks_use_reduced_mass_and_an_impact_is_emitted_only_once() {
    let mut best = Strongest::default();
    let glass = (Surface::Glass, 48.);
    let wood = (Surface::Wood, 48.);
    best.consider(2., 1., || Contact::between(glass, wood, DVec3::Y));
    best.consider(2., 1., || panic!("duplicate contact"));
    let cue = best.cue().unwrap();
    assert_eq!(cue.effect, Effect::Contact(Pair::GlassWood, Size::Block));
    assert_eq!(cue.at, DVec3::Y);
    let mut bank = Bank::from_fn(|effect, i| (effect, i));
    let mut played = Vec::new();
    bank.play_frame(DVec3::ZERO, Duration::ZERO, [cue, cue], |v| {
        played.push((*v.sound, v.at, v.gain));
    });
    assert_eq!(played.len(), 1);
    assert_eq!(played[0].0, (cue.effect, 0));
    assert_eq!(played[0].1, cue.at);
    assert!(played[0].2 > 0.);
}

#[test]
fn slow_unknown_and_invalid_hits_cannot_displace_a_valid_hit() {
    let mut best = Strongest::default();
    for (speed, impulse) in [(1.9, 100.), (f64::NAN, 1.), (9., f64::INFINITY), (9., 0.1)] {
        best.consider(speed, impulse, || panic!("no surface lookup needed"));
    }
    best.consider(9., 200., || None);
    best.consider(9., 190., || {
        Contact::fixed((Surface::Soil, 12.), Surface::Soil, DVec3::X)
    });
    best.consider(9., 140., || {
        Contact::fixed((Surface::Wood, f64::NAN), Surface::Glass, DVec3::X)
    });
    best.consider(9., 90., || {
        Contact::fixed((Surface::Glass, 10.), Surface::Glass, DVec3::NAN)
    });
    assert!(best.cue().is_none());
    best.consider(8., 4.5, || {
        Contact::fixed((Surface::Sandstone, 10.), Surface::Granite, DVec3::X)
    });
    let cue = best.cue().unwrap();
    assert_eq!(cue.effect, Effect::Contact(Pair::Sandstone, Size::Chip));
    best.consider(8., 4., || panic!("weaker"));
    assert_eq!(best.cue(), Some(cue));
}

#[test]
fn the_weaker_surface_sets_the_response_in_either_order() {
    for (a, b, expect) in [
        (Surface::Granite, Surface::Granite, Some(Pair::Granite)),
        (
            Surface::Sandstone,
            Surface::Sandstone,
            Some(Pair::Sandstone),
        ),
        (Surface::Sandstone, Surface::Granite, Some(Pair::Sandstone)),
        (Surface::Soil, Surface::Granite, Some(Pair::Soil)),
        (Surface::Sandstone, Surface::Soil, Some(Pair::Soil)),
        (Surface::Wood, Surface::Granite, Some(Pair::WoodStone)),
        (Surface::Wood, Surface::Sandstone, Some(Pair::WoodStone)),
        (Surface::Wood, Surface::Soil, Some(Pair::WoodSoil)),
        (Surface::Wood, Surface::Wood, Some(Pair::WoodWood)),
        (Surface::Ceramic, Surface::Granite, Some(Pair::CeramicStone)),
        (
            Surface::Ceramic,
            Surface::Sandstone,
            Some(Pair::CeramicStone),
        ),
        (Surface::Glass, Surface::Granite, Some(Pair::GlassStone)),
        (Surface::Ceramic, Surface::Soil, Some(Pair::CeramicSoil)),
        (Surface::Ceramic, Surface::Wood, Some(Pair::CeramicWood)),
        (
            Surface::Ceramic,
            Surface::Ceramic,
            Some(Pair::CeramicCeramic),
        ),
        (Surface::Glass, Surface::Sandstone, Some(Pair::GlassStone)),
        (Surface::Glass, Surface::Soil, Some(Pair::GlassSoil)),
        (Surface::Glass, Surface::Wood, Some(Pair::GlassWood)),
        (Surface::Glass, Surface::Ceramic, Some(Pair::GlassCeramic)),
        (Surface::Glass, Surface::Glass, Some(Pair::GlassGlass)),
        (Surface::Soil, Surface::Soil, None),
    ] {
        assert_eq!(a.pair(b), expect);
        assert_eq!(b.pair(a), expect);
    }
}
#[test]
fn energy_thresholds_include_the_first_audible_contact() {
    for (pair, threshold) in [(Pair::Granite, 18.), (Pair::CeramicStone, 1.)] {
        let mut best = Strongest::default();
        let collision = || {
            Some(Contact {
                pair,
                mass_kg: 1.,
                at: DVec3::ZERO,
            })
        };
        best.consider(2., threshold - 0.01, collision);
        assert!(best.cue().is_none());
        best.consider(2., threshold, collision);
        assert_eq!(
            best.cue().unwrap().effect,
            Effect::Contact(pair, Size::Chip)
        );
    }
}

#[test]
fn the_game_can_change_the_speed_mass_and_energy_cutoffs() {
    let thresholds = Thresholds {
        min_speed: 1.,
        stone_joules: 2.,
        other_joules: 4.,
        block_kg: 0.5,
    };
    let mut best = Strongest::new(thresholds);
    let stone = || Contact::fixed((Surface::Granite, 0.5), Surface::Granite, DVec3::X);
    best.consider(0.99, 300., stone);
    best.consider(1., 5., || {
        Contact::fixed((Surface::Glass, 1.), Surface::Soil, DVec3::Y)
    });
    assert!(best.cue().is_none());
    best.consider(1., 4., stone);
    let cue = best.cue().unwrap();
    assert_eq!(cue.effect, Effect::Contact(Pair::Granite, Size::Block));
    let shot = |v, j, m| thresholds.projectile(v, j, m, DVec3::X);
    assert!(shot(0.99, 6., None).is_none());
    assert!(shot(1., f64::NAN, None).is_none());
    assert!(shot(1., -1., None).is_none());
    let dull = shot(1., 5., None).unwrap();
    assert_eq!(dull.effect, Effect::Projectile);
    assert_eq!(shot(1., 5., Some(Surface::Granite)), Some(dull));
    let glass = shot(1., 100., Some(Surface::Glass)).unwrap();
    assert_eq!(glass.effect, Effect::Strike(Pair::GlassStone));
    assert!(dull.gain < glass.gain && glass.gain <= 0.52);
}

fn event(effect: Effect) -> Cue {
    Cue {
        effect,
        at: DVec3::ZERO,
        gain: 0.59,
    }
}

#[test]
fn the_loudest_landing_wins_at_the_listener_and_a_silent_hit_spends_nothing() {
    let mut bank = Bank::from_fn(|effect, i| (effect, i));
    bank.mix.units_per_meter = 16.;
    let stone = event(Effect::Contact(Pair::Granite, Size::Block));
    let far = Cue {
        at: DVec3::X * 8000.,
        ..stone
    };
    let grit = Cue {
        at: DVec3::X,
        gain: 0.28,
        ..event(Effect::Contact(Pair::Sandstone, Size::Chip))
    };
    let shot = event(Effect::Projectile);
    let mut heard = vec![];
    bank.play_frame(DVec3::ZERO, Duration::ZERO, [far], |_| panic!("inaudible"));
    bank.play_frame(
        DVec3::ZERO,
        Duration::ZERO,
        [
            Cue {
                at: DVec3::X * 900.,
                ..stone
            },
            shot,
            grit,
            Cue {
                at: DVec3::X * 290.,
                gain: 0.21,
                ..stone
            },
        ],
        |v| heard.push(*v.sound),
    );
    assert_eq!(heard, [(shot.effect, 0), (grit.effect, 0)]);
}

#[test]
fn strikes_share_variants_but_have_an_independent_clock_and_reset() {
    let mut bank = Bank::from_fn(|effect, i| (effect, i));
    let hit = Effect::Strike(Pair::GlassStone);
    let landing = Effect::Contact(Pair::GlassStone, Size::Block);
    let mut heard = vec![];
    for (ms, e) in [
        (0, landing),
        (0, hit),
        (164, Effect::Projectile),
        (165, hit),
        (319, landing),
        (320, landing),
        (640, landing),
    ] {
        bank.play_frame(DVec3::ZERO, Duration::from_millis(ms), [event(e)], |v| {
            heard.push(*v.sound);
        });
    }
    assert_eq!(heard, [0, 1, 2, 3, 0].map(|i| (landing, i)));
    bank.reset();
    let mut frame = bank.frame(DVec3::ZERO, Duration::ZERO);
    assert_eq!(*frame.push(event(hit)).unwrap().sound, (landing, 0));
}

#[test]
fn a_collapse_masks_landings_even_if_it_arrives_last() {
    let mut bank = Bank::from_fn(|effect, i| (effect, i));
    let landing = event(Effect::Contact(Pair::WoodWood, Size::Chip));
    let collapse = Cue::collapse(DVec3::ZERO);
    let mut heard = vec![];
    for ms in [0, 219, 220, 539, 540, 760, 1080] {
        let events = [
            Some(landing),
            (ms == 0 || ms == 539 || ms == 540).then_some(collapse),
        ];
        bank.play_frame(
            DVec3::ZERO,
            Duration::from_millis(ms),
            events.into_iter().flatten(),
            |v| heard.push((ms, v.sound.0)),
        );
    }
    assert_eq!(
        heard,
        [
            (0, Effect::Collapse),
            (220, landing.effect),
            (540, Effect::Collapse),
            (760, landing.effect),
            (1080, landing.effect)
        ]
    );
}

#[test]
fn the_listener_scale_and_trim_are_independent_of_the_backend() {
    let mut mix = Mix::default();
    let wood = event(Effect::Strike(Pair::WoodStone));
    let block = event(Effect::Contact(Pair::WoodStone, Size::Block));
    let strength = |cue| mix.level(cue, DVec3::ZERO).unwrap();
    let hit = strength(wood);
    assert!(hit < 1. && hit > 1.6 * strength(event(Effect::Strike(Pair::GlassStone))));
    assert_eq!(hit, strength(block));
    let level = mix.level(block, DVec3::X * 3.);
    mix.units_per_meter = 16.;
    assert_eq!(level, mix.level(block, DVec3::X * 48.));
    mix.min_gain = hit;
    assert_eq!(mix.level(wood, DVec3::ZERO), Some(hit));
    assert!(mix.level(wood, DVec3::X).is_none());
    mix.units_per_meter = 0.;
    assert!(mix.level(wood, DVec3::ZERO).is_none());
}

#[test]
fn procedural_bank_registers_each_distinct_take_once_with_clean_ends() {
    let mut registered = 0;
    let mut bank = Bank::new(|clip| {
        registered += 1;
        assert_eq!(clip.sample_rate, 48_000);
        assert!(clip.samples.iter().all(|v| v.abs() <= 1.));
        assert_eq!(clip.samples[0], 0.);
        assert_eq!(*clip.samples.last().unwrap(), 0.);
        assert!(clip.samples.iter().any(|v| v.abs() > 0.2));
        clip
    });
    assert_eq!(registered, 7 + 5 + 15 * 2 * 4);
    let mut frame = bank.frame(DVec3::ZERO, Duration::ZERO);
    assert!(
        frame
            .push(event(Effect::Projectile))
            .unwrap()
            .sound
            .samples
            .len()
            < 24000
    );
    assert!(
        frame
            .push(Cue::collapse(DVec3::ZERO))
            .unwrap()
            .sound
            .samples
            .len()
            > 48000
    );
    let hit = Effect::Strike(Pair::GlassStone);
    assert_eq!(hit.clip(4), hit.clip(0));
    assert_ne!(hit.clip(0), hit.clip(1));
}
