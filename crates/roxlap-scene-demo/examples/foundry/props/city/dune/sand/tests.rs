use super::*;
use roxlap_scene::{GridTransform, VoxColor};

fn empty() -> Grid {
    Grid::new(GridTransform::identity())
}

#[test]
fn the_survey_tracks_the_last_bearing_even_when_the_first_sample_is_cut() {
    let mut g = empty();
    let at = [-3, 5, -4];
    let a = IVec3::new(-20, 44, 148);
    let b = IVec3::new(-23, 41, 145);
    let c = IVec3::new(4, 4, BED + 4);
    let stone = Some(VoxColor(0x8012_3456));
    for v in [a, b, c] {
        g.set_rect(v, v, stone);
    }
    let mut sand = Drift::new(LO, SIZE);
    let mut survey = Survey::new(&g, &mut sand);
    assert_eq!(survey.walls, [(at, a)]);
    assert!(!survey.refresh(&g, &mut sand));
    g.set_rect(c, c, None);
    assert!(!survey.refresh(&g, &mut sand));
    g.set_rect(a, a, None);
    assert!(!survey.refresh(&g, &mut sand));
    assert_eq!(survey.walls, [(at, b)]);
    assert_eq!(sand.sample(at), None);
    g.set_rect(b, b, None);
    assert!(survey.refresh(&g, &mut sand));
    assert!(survey.walls.is_empty());
    assert_eq!(sand.sample(at), Some(0));
}

#[test]
fn the_crest_has_two_downwind_horns_and_a_steeper_lee_face() {
    let mut d = Drift::new(LO, SIZE);
    ridge(&mut d);
    let mut profile = vec![[0u32; 152]; 56];
    for ([x, y, _], q) in d.occupied() {
        profile[(y - LO[1]) as usize][(x - LO[0]) as usize] += q;
    }
    let peak = |y: i32| {
        let row = profile[(y - LO[1]) as usize];
        row.iter().enumerate().max_by_key(|(_, q)| **q).unwrap().0 as i32 + LO[0]
    };
    assert_eq!(
        [peak(-20), peak(-5), peak(0), peak(13), peak(20)],
        [54, 65, 67, 60, 50]
    );
    let row = profile[28];
    assert!(row[107] > 25 * FULL && row[107] < 26 * FULL);
    assert!(row[96] < row[118]);
    assert!((d.inventory() as i64 - 1_129_700_000).abs() < 500_000);
}

#[test]
fn a_single_scattered_layer_sticks_to_paving_and_each_outlet_slows_the_front() {
    let mut s = Storm::default();
    assert_eq!(s.wind, -1);
    assert!(!s.open);
    assert_eq!((s.left, s.clock, s.carried, s.pulse), (0, 0, 0, 0));
    s.toggle();
    let g = s.gust();
    assert_eq!((g.tick, g.reach, g.lift, g.budget), (0, 6, 3, 3 * FULL / 4));
    let series = |p, wind| {
        (0..13)
            .filter(|tick| {
                exposed(
                    p,
                    Gust {
                        tick: *tick,
                        direction: [wind, 0],
                        ..g
                    },
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(series([1, 1, -1], -1), [9, 10]);
    assert_eq!(series([1, 1, -2], -1).len(), 13);
    for wind in [-1, 1] {
        let edge = if wind < 0 { -40 } else { 111 };
        for i in 0..18 {
            assert_eq!(
                series([edge - i * wind, 3, -2], wind).len(),
                (i - 4).clamp(0, 13) as usize
            );
        }
    }
}

#[test]
fn check_capacity_limits_and_reject_corrupt_saves() {
    let g = empty();
    let frame = Drift::new(LO, SIZE).snapshot();
    let s = Storm {
        carried: SCOOP,
        left: SEASON,
        ..Storm::default()
    };
    for corrupt in [
        Storm { wind: 0, ..s },
        Storm { wind: 2, ..s },
        Storm {
            carried: SCOOP + 1,
            ..s
        },
        Storm {
            left: SEASON + 1,
            ..s
        },
    ] {
        assert!(Field::new(&g, Some((corrupt, frame.clone()))).is_err());
    }
    let mut f = Field::new(&g, Some((s, frame))).unwrap();
    assert_eq!(f.moved, 0);
    for h in 1..=4 {
        let pos = [0, 0, -h];
        assert!(f.transfer(pos, true));
        assert!(!f.transfer(pos, true));
        assert_eq!(f.depth(0, 0), f64::from(h * PITCH));
    }
    assert!(!f.transfer([0, 0, -5], true));
    assert!(f.transfer([0, 0, -2], false));
    assert!(!f.transfer([0, 0, -2], false));
    assert_eq!(f.depth(0, 0), 8.);
    assert_eq!(f.storm.carried, FULL);
    assert!(!f.advance(&g));
    assert!(!f.advance(&g));
    assert_eq!(f.sand.sample([0, 0, -2]), Some(FULL));
    for _ in 0..4 {
        f.advance(&g);
    }
    assert_eq!(f.storm.left, SEASON - 1);
    assert!(f.moved > 0);
    f.storm.toggle();
    for _ in 0..120 {
        f.advance(&g);
    }
    assert_eq!(f.moved, 0);
    for _ in 0..12 {
        assert!(!f.advance(&g));
    }
    assert_eq!(f.sand.inventory(), 3 * u64::from(FULL));
}

#[test]
fn the_final_quantum_cannot_overflow_a_full_shovel_or_skip_publication() {
    let g = empty();
    let mut d = Drift::new(LO, SIZE);
    d.pour([0, 0, -1], 1);
    d.pour([1, 0, -1], FULL);
    let s = Storm {
        carried: SCOOP - 1,
        ..Storm::default()
    };
    let mut f = Field::new(&g, Some((s, d.snapshot()))).unwrap();
    assert!(!f.dirty);
    assert!(f.transfer([1, 0, -1], false));
    assert_eq!(f.storm.carried, SCOOP);
    assert!(!f.transfer([0, 0, -1], false));
    assert_eq!(f.sand.sample([1, 0, -1]), Some(FULL - 1));
    let mut grains = Drift::new(LO, SIZE);
    grains.pour([0, 0, -1], 1);
    let one = Storm {
        left: 1,
        ..Storm::default()
    };
    let mut f = Field::new(&g, Some((one, grains.snapshot()))).unwrap();
    for _ in 0..5 {
        assert!(!f.advance(&g));
    }
    assert!(f.advance(&g));
    assert_eq!((f.moved, f.storm.left), (1, 0));
    f.sand.pour([14, 0, -2], 1);
    for _ in 0..5 {
        assert!(!f.advance(&g));
    }
    assert!(f.advance(&g));
    assert_eq!(f.moved, 0);
    assert_eq!(f.sand.sample([14, 0, -1]), Some(1));
}

#[test]
fn a_sealed_roof_shields_the_street_from_the_sand_above_it() {
    let mut d = Drift::new(LO, SIZE);
    d.wall([0, 0, -1], true);
    d.pour([0, 0, -2], FULL);
    assert_eq!(burden(&d, [0, 0, -1]), 0.);
    assert_eq!(burden(&d, [0, 0, -2]), 1.);
    let mut f = Field::new(&empty(), None).unwrap();
    f.storm.clock = 1;
    f.sand = Drift::new(LO, SIZE);
    f.sand.pour([0, 0, -2], 1);
    assert!(!f.advance(&empty()));
    assert!(f.dirty);
}
