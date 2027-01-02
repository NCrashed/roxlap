use super::bath::*;
use roxlap_fluids::flow::FULL;

#[test]
fn the_released_ridge_fills_a_dry_channel_without_a_source() {
    let mut b = Bath::new();
    b.release();
    let depth = |b: &Bath| b.cells[W / 2].column().depth();
    assert_eq!(depth(&b), 0);
    for _ in 0..360 {
        b.step(Command::default());
        let inventory: u64 = b.cells.iter().map(|s| u64::from(s.column().depth())).sum();
        assert_eq!(inventory, (W * H) as u64 * 4 * u64::from(FULL));
    }
    assert!(depth(&b) > FULL * 39 / 10);
}

#[test]
fn the_fast_weight_stops_before_it_follows_the_slow_one_down() {
    let mut b = Bath::new();
    b.drop_pair();
    for _ in 0..90 {
        b.step(Command::default());
    }
    let [gentle, fast] = b.depths();
    assert!(gentle > 0.35 && fast < 0.025);
    for _ in 0..360 {
        b.step(Command::default());
    }
    for d in b.depths() {
        assert!((1.01..1.04).contains(&d));
    }
    b.drop_pair();
    for _ in 0..180 {
        b.step(Command::default());
    }
    assert!(b.depths()[0] > b.depths()[1] + 0.18);
}

#[test]
fn sprinting_can_cross_but_stopping_in_the_middle_is_not_safe() {
    let mut b = Bath::new();
    let run = Command {
        wish: [0., -1.],
        run: true,
        ..Default::default()
    };
    for _ in 0..50 {
        b.step(run);
    }
    assert!(b.person.pos[1].abs() < 10. && b.person.depth < 0.04);
    assert!(b.locked() > 0.25);
    for _ in 0..300 {
        b.step(Command::default());
    }
    assert!(b.person.depth > 0.85 && b.person.depth <= 1.);
    for _ in 0..360 {
        b.step(run);
    }
    assert!(b.person.pos[1] < -42. && b.person.depth == 0.);
    let mut b = Bath::new();
    for _ in 0..100 {
        b.step(run);
        assert!(b.person.depth < 0.04);
    }
    assert!(b.person.pos[1] < -42.);
}

#[test]
fn walking_sinks_and_stomping_locks_only_the_nearby_bath() {
    let mut b = Bath::new();
    let walk = Command {
        wish: [0., -1.],
        ..Default::default()
    };
    for _ in 0..100 {
        b.step(walk);
    }
    assert!(b.person.depth > 0.3 && b.locked() == 0.);
    let stuck = b.person.depth;
    for _ in 0..75 {
        b.step(Command {
            stomp: true,
            ..Default::default()
        });
    }
    assert!(b.locked() > 0.5 && b.cells[0].locked() == 0.);
    assert!((b.person.depth - stuck).abs() < 0.02);
}

#[test]
fn the_slow_plunger_displaces_liquid_while_the_fast_one_is_still_on_top() {
    let mut b = Bath::new();
    b.drop_pair();
    for _ in 0..90 {
        b.step(Command::default());
    }
    let area = |x: f32| {
        b.cells
            .iter()
            .enumerate()
            .filter(|(i, _)| (centre(*i)[0] - x).abs() < 6.)
            .map(|(_, s)| s.column().floor() as u64)
            .sum::<u64>()
    };
    let shifted_m3 = area(POSTS[0][0]) as f32 * 0.25_f32.powi(3) / FULL as f32;
    assert!((shifted_m3 - 0.46 * b.depths()[0] / 1.2).abs() < 0.00001);
    assert_eq!(area(POSTS[1][0]), 0);
    let sum: u64 = b.cells.iter().map(|s| u64::from(s.column().depth())).sum();
    assert_eq!(sum, (W * H) as u64 * 4 * u64::from(FULL));
    assert!(b.at([-42., -6.]).unwrap().column().level() > 4 * FULL);
}

#[test]
fn the_two_guides_block_passage_but_both_banks_are_reachable() {
    let b = Bath::new();
    for (i, c) in b.cells.iter().enumerate() {
        assert_eq!(index(centre(i)), Some(i));
        assert_eq!(c.column().floor(), 0);
    }
    assert_eq!(centre(0), [-78., -38.]);
    for p in [[75., 55.], [-75., -55.], [25., -6.], [42., 7.]] {
        assert!(free(p));
    }
    for p in [[76., 0.], [0., 56.], [26., -6.], [42., 6.], [-42., -18.]] {
        assert!(!free(p));
    }
    assert!(b.at([0., 40.]).is_none());
    assert!(b.at([80., 0.]).is_none());
}

#[test]
fn the_two_loads_arrive_together_from_different_heights() {
    let mut b = Bath::new();
    assert_eq!(b.tick, 0);
    for _ in 0..45 {
        b.step(Command::default());
    }
    assert_eq!(b.depths(), [0.; 2]);
    b.drop_pair();
    for _ in 0..18 {
        b.step(Command::default());
    }
    let [a, z] = b.clearance;
    assert!((a - 0.108).abs() < 0.0001 && (z - 1.32435).abs() < 0.0001);
    for _ in 0..17 {
        b.step(Command::default());
    }
    assert!(b.clearance.iter().all(|h| *h > 0.));
    assert_eq!(b.at(POSTS[1]).unwrap().locked(), 0.);
    b.step(Command::default());
    assert_eq!(b.clearance, [0.; 2]);
    assert_eq!(b.at(POSTS[1]).unwrap().locked(), 1.);
    assert!((0.85..0.95).contains(&b.at([54., -2.]).unwrap().locked()));
    assert_eq!(b.at(POSTS[0]).unwrap().locked(), 0.);
    b.step(Command::default());
    assert!(b.at(POSTS[1]).unwrap().locked() < 1.);
}

#[test]
fn stride_follows_actual_travel_and_eases_after_stopping() {
    let mut b = Bath::new();
    let run = Command {
        run: true,
        wish: [1., 0.],
        stomp: false,
    };
    for _ in 0..10 {
        b.step(run);
    }
    let p = &b.person;
    assert_eq!(p.pos, [10., 50.]);
    assert!((p.phase - 17. / 6.).abs() < 0.001);
    assert!((p.yaw - std::f32::consts::FRAC_PI_2).abs() < 0.001);
    assert!((0.89..0.95).contains(&p.action) && (0.73..0.82).contains(&p.reach));
    for _ in 0..50 {
        b.step(Command::default());
    }
    assert!(b.person.action < 0.01 && b.person.reach < 0.01);
    b.person.pos = [0., 0.];
    b.person.depth = 0.5;
    b.step(Command {
        wish: [0., -1.],
        ..run
    });
    assert_eq!(b.person.yaw, 0.);
    assert!((b.person.pos[1] + 0.5).abs() < 1e-5);
    b.person.pos = [0., -38.];
    b.step(Command::default());
    assert!((b.person.depth - 0.2).abs() < 0.001);
}

#[test]
fn release_reaches_every_edge_in_both_sweep_directions() {
    let mut b = Bath::new();
    b.release();
    assert_eq!(b.tick, 0);
    for site in &mut b.cells {
        site.take(u32::MAX);
    }
    b.cells[0].pour(FULL);
    b.step(Command::default());
    let first = b.cells[W].column().depth();
    assert!(first > 0 && b.cells[2 * W].column().depth() > 0);
    for site in &mut b.cells {
        site.take(u32::MAX);
    }
    b.cells[0].pour(FULL);
    b.step(Command::default());
    assert!(b.cells[W].column().depth() > first);
    assert_eq!(b.cells[2 * W].column().depth(), 0);
}

#[test]
fn the_dry_deck_does_not_stamp_the_pool_and_an_idle_walker_cannot_jam_it() {
    let mut b = Bath::new();
    b.person.pos = [14., 42.];
    b.step(Command {
        stomp: true,
        ..Default::default()
    });
    assert!(b.cells.iter().all(|c| c.locked() == 0.));
    b.person.pos = [14., 14.];
    for _ in 0..15 {
        b.step(Command::default());
    }
    assert_eq!(b.locked(), 0.);
}

#[test]
fn the_return_sweep_includes_the_far_corner() {
    let mut b = Bath::new();
    b.step(Command::default());
    b.cells.last_mut().unwrap().pour(FULL);
    b.step(Command::default());
    assert!(b.cells.last().unwrap().column().depth() < 5 * FULL);
}

#[test]
fn the_dry_trial_spreads_the_whole_dose_and_can_press_it_back_into_one_ball() {
    let mut b = Bath::new();
    b.drop_pair();
    for _ in 0..180 {
        b.step(Command::default());
    }
    b.drop_ball(3.2);
    let initial = b.ball.as_ref().unwrap().volume();
    assert_eq!(initial, 100 * FULL);
    assert_eq!(b.depths(), [0., 0.]);
    let mut wet = 0;
    for tick in 1..=480 {
        b.step(Command::default());
        let ball = b.ball.as_ref().unwrap();
        let sum: u32 = b.cells.iter().map(|s| s.column().depth()).sum();
        assert_eq!(ball.volume() + sum, initial);
        assert!(b.cells.iter().all(|s| s.column().floor() == 0));
        if tick == 70 {
            assert!(ball.clearance_m() > 0.9 && ball.velocity_m_s() > 0.);
            assert_eq!(sum, 0);
        }
        if tick == 210 {
            assert!(ball.at_rest() && ball.volume() > 0 && sum > 0);
            wet = b
                .cells
                .iter()
                .filter(|s| s.column().depth() > FULL / 100)
                .count();
            assert!(wet > 12);
            assert_eq!(b.cells[0].column().depth(), 0);
        }
    }
    assert_eq!(b.ball.as_ref().unwrap().volume(), 0);
    assert_eq!(b.solid_fraction(), 0.);
    assert!(
        b.cells
            .iter()
            .filter(|s| s.column().depth() > FULL / 100)
            .count()
            > 2 * wet
    );
    b.drop_ball(0.04);
    assert_eq!(b.ball.as_ref().unwrap().volume(), initial);
    assert!(b.cells.iter().all(|s| s.column().depth() == 0));
    for _ in 0..12 {
        b.step(Command::default());
    }
    assert!(b.ball.as_ref().unwrap().at_rest());
    b.drop_pair();
    assert!(b.ball.is_none());
    assert_eq!(b.cells[0].column().depth(), 4 * FULL);
}

#[test]
fn resetting_a_partial_drop_has_no_leftover_material_or_locked_patches() {
    let mut b = Bath::new();
    b.drop_ball(0.04);
    for _ in 0..54 {
        b.step(Command::default());
    }
    let partial = b.ball.as_ref().unwrap().volume();
    assert!(partial > 0 && partial < 100 * FULL);
    b.drop_ball(3.2);
    assert_eq!(b.ball.as_ref().unwrap().volume(), 100 * FULL);
    assert!(
        b.cells
            .iter()
            .all(|s| s.column().depth() == 0 && s.locked() == 0.)
    );
    b.release();
    assert!(b.ball.is_none());
    assert_eq!(b.cells[0].column().depth(), 0);
    assert_eq!(b.at([0., 0.]).unwrap().column().depth(), 8 * FULL);
}

#[test]
fn the_first_spill_feeds_a_round_patch_below_the_ball() {
    let mut b = Bath::new();
    b.drop_ball(LOW);
    assert_eq!(b.tick, 0);
    assert_eq!(b.solid_fraction(), 1.);
    assert!(b.person.pos[0] < -32.);
    let ball = b.ball.as_mut().unwrap();
    ball.advance(5.);
    drain(ball, &mut b.cells);
    assert_eq!(ball.volume(), 0);
    for (i, c) in b.cells.iter().enumerate() {
        let [x, y] = centre(i);
        let expected = if x.hypot(y) < 12. { DOSE / 32 } else { 0 };
        assert_eq!(c.column().depth(), expected);
    }
    b.drop_ball(HIGH);
    assert_eq!(b.ball.as_ref().unwrap().clearance_m(), HIGH);
}
