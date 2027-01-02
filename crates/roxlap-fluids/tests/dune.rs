//! Finite wind transport in a valley with a roof and editable walls.
use roxlap_fluids::granular::{Drift, FULL, Gust};

fn charge(d: &mut Drift, x: i32, y: i32, n: i32) {
    for h in 1..=n {
        assert_eq!(d.pour([x, y, -h], FULL), FULL);
    }
}

fn wind(direction: i32, tick: u64) -> Gust {
    Gust {
        direction: [direction, 0],
        tick,
        reach: 4,
        lift: 2,
        budget: FULL / 2,
    }
}

#[test]
fn a_ridge_travels_stops_and_returns_without_a_source() {
    let mut d = Drift::new([-36, -2], [72, 4]);
    for y in -2..2 {
        for x in -31..0 {
            charge(&mut d, x, y, (9 - (x + 16_i32).abs() * 3 / 5).max(0));
        }
    }
    let stock = d.inventory();
    let centre = |d: &Drift| {
        d.occupied()
            .map(|([x, _, _], q)| f64::from(x) * f64::from(q))
            .sum::<f64>()
            / stock as f64
    };
    let start = centre(&d);
    for tick in 0..120 {
        d.gust(wind(1, tick), |_| true);
        d.tick([0, 0]);
        assert_eq!(d.inventory(), stock);
    }
    let peak = centre(&d);
    assert!(peak > start + 16., "{peak}");
    for _ in 0..600 {
        d.tick([0, 0]);
    }
    assert_eq!(d.tick([0, 0]).active, 0);
    for tick in 0..120 {
        d.gust(wind(-1, tick), |_| true);
        d.tick([0, 0]);
        assert_eq!(d.inventory(), stock);
    }
    assert!(centre(&d) < peak - 16.);
}

#[test]
fn a_hop_cannot_tunnel_through_a_wall_or_reuse_new_arrivals() {
    let mut d = Drift::new([-2, 0], [16, 1]);
    charge(&mut d, 0, 0, 1);
    for h in 1..=4 {
        d.wall([2, 0, -h], true);
    }
    let moved = d.gust(wind(1, 1), |_| true);
    assert!(moved <= u64::from(FULL / 2));
    assert!(d.occupied().all(|([x, _, _], _)| x < 2));
    assert_eq!(d.inventory(), u64::from(FULL));
    let mut d = Drift::new([0, 0], [1, 24]);
    charge(&mut d, 0, 0, 1);
    let g = Gust {
        direction: [0, 1],
        ..wind(1, 0)
    };
    assert_eq!(d.gust(g, |_| true), u64::from(FULL / 2));
    assert!(d.occupied().all(|([_, y, _], _)| y <= 4));
    assert_eq!(d.gust(g, |_| false), 0);
}

#[test]
fn wind_turn_and_removal_of_the_windbreak_change_the_shelter() {
    let mut d = Drift::new([-6, -5], [13, 10]);
    charge(&mut d, 0, 0, 1);
    for h in 1..=9 {
        d.wall([-1, 0, -h], true);
    }
    for tick in 0..20 {
        assert_eq!(d.gust(wind(1, tick), |_| true), 0);
    }
    let mut turned = d.clone();
    assert!(
        turned.gust(
            Gust {
                direction: [0, -1],
                ..wind(1, 0)
            },
            |_| true
        ) > 0
    );
    for h in 1..=9 {
        d.wall([-1, 0, -h], false);
    }
    assert!(d.gust(wind(1, 0), |_| true) > 0);
    assert_eq!(d.inventory(), turned.inventory());
}

#[test]
fn a_sealed_house_stays_dry_while_a_high_hop_can_land_on_its_roof() {
    let mut d = Drift::new([0, 0], [12, 1]);
    charge(&mut d, 1, 0, 3);
    for x in 2..=8 {
        d.wall([x, 0, -3], true);
    }
    for x in [2, 8] {
        for h in 1..3 {
            d.wall([x, 0, -h], true);
        }
    }
    let mut low = d.clone();
    assert_eq!(
        low.gust(
            Gust {
                lift: 0,
                ..wind(1, 0)
            },
            |_| true
        ),
        0
    );
    assert!(d.gust(wind(1, 0), |_| true) > 0);
    assert!(d.occupied().any(|([x, _, z], _)| x >= 2 && z == -4));
    for t in 0..40 {
        d.tick([0, 0]);
        d.gust(wind(1, t), |_| true);
    }
    assert!(
        d.occupied()
            .all(|([x, _, z], _)| !(3..8).contains(&x) || z < -3)
    );
}

#[test]
fn hops_have_a_minimum_clearance_and_no_escape_through_the_ceiling() {
    let mut lengths = std::collections::BTreeSet::new();
    for tick in 0..64 {
        let mut d = Drift::new([0, 0], [12, 1]);
        charge(&mut d, 0, 0, 1);
        assert!(d.wall([1, 0, -2], true));
        let g = Gust {
            lift: 2,
            ..wind(1, tick)
        };
        assert_eq!(d.gust(g, |p| p == [0, 0, -1]), u64::from(FULL / 2));
        lengths.insert(d.occupied().last().unwrap().0[0]);
    }
    assert_eq!(lengths.into_iter().collect::<Vec<_>>(), [2, 3, 4]);
    let mut d = Drift::new([0, 0], [2, 1]);
    charge(&mut d, 0, 0, 32);
    charge(&mut d, 1, 0, 32);
    assert_eq!(d.gust(wind(1, 0), |_| true), 0);
    for _ in 0..8 {
        d.tick([0, 0]);
    }
    assert_eq!(d.gust(wind(1, 0), |_| true), 0);
    assert_eq!(d.tick([0, 0]).active, 0);
}

#[test]
fn south_wind_and_a_single_quantum_wake_a_sleeping_patch() {
    let mut d = Drift::new([0, 0], [1, 8]);
    d.pour([0, 0, -1], 1);
    for _ in 0..5 {
        d.tick([0, 0]);
    }
    assert_eq!(d.tick([0, 0]).active, 0);
    let g = Gust {
        direction: [0, 1],
        reach: 1,
        ..wind(1, 2)
    };
    assert_eq!(d.gust(g, |_| true), 1);
    assert_eq!(d.sample([0, 1, -1]), Some(1));
    for _ in 0..4 {
        assert_eq!(d.tick([0, 0]).active, 1);
    }
    assert_eq!(d.tick([0, 0]).active, 0);
    d.wall([0, 0, -4], true);
    assert_eq!(d.gust(g, |_| true), 0);
    assert_eq!(
        d.gust(
            Gust {
                direction: [0, -1],
                ..g
            },
            |_| true
        ),
        0
    );
}

#[test]
fn tracing_transfers_replays_the_exact_drift_without_changing_the_solver() {
    use roxlap_fluids::granular::{Transfer, Transport};
    let mut plain = Drift::new([-5, -1], [11, 4]);
    charge(&mut plain, -3, 1, 6);
    plain.pour([3, 0, -6], FULL / 3);
    plain.wall([1, 1, -1], true);
    let mut traced = plain.clone();
    let mut replay = plain.clone();
    let mut kinds = [false; 3];
    for tick in 0..32 {
        let mut moves = Vec::new();
        let g = wind(if tick < 16 { 1 } else { -1 }, tick);
        let exposed = |[_, y, _]: [i32; 3]| y == 1;
        let gust = traced.gust_traced(g, exposed, |m| moves.push(m));
        assert_eq!(gust, plain.gust(g, exposed));
        assert_eq!(moves.iter().map(|m| u64::from(m.amount)).sum::<u64>(), gust);
        assert!(moves.iter().all(|m| m.kind == Transport::Wind));
        let offset = moves.len();
        let sheltered = |[x, _, _]: [i32; 3]| x == 0;
        let step = traced.tick_traced([0, 1], sheltered, |m| moves.push(m));
        assert_eq!(step, plain.tick_with_shelter([0, 1], sheltered));
        let mut counted = [0; 2];
        for (
            i,
            Transfer {
                from,
                to,
                amount,
                kind,
            },
        ) in moves.into_iter().enumerate()
        {
            assert!(amount > 0);
            assert_eq!(replay.take(from, amount), amount);
            assert_eq!(replay.pour(to, amount), amount);
            kinds[match kind {
                Transport::Fall => {
                    assert_eq!(to, [from[0], from[1], from[2] + 1]);
                    0
                }
                Transport::Slide => {
                    assert_eq!(to[2], from[2]);
                    1
                }
                Transport::Wind => {
                    if i >= offset {
                        assert_eq!(from[1] + 1, to[1]);
                    }
                    2
                }
            }] = true;
            if i >= offset {
                counted[usize::from(kind != Transport::Fall)] += u64::from(amount);
            }
        }
        assert_eq!(counted, [step.fallen, step.slid]);
        let cells = plain.occupied().collect::<Vec<_>>();
        assert_eq!(traced.occupied().collect::<Vec<_>>(), cells);
        assert_eq!(replay.occupied().collect::<Vec<_>>(), cells);
    }
    assert_eq!(kinds, [true; 3]);
    let mut calm = Drift::new([0, 0], [2, 1]);
    calm.pour([0, 0, -1], FULL);
    assert_eq!(
        calm.gust_traced(
            Gust {
                budget: 0,
                ..wind(1, 0)
            },
            |_| true,
            |_| panic!()
        ),
        0
    );
}
