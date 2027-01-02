//! A packed dose stays together in flight and returns to a shallow surface at rest.
use roxlap_fluids::{
    flow::{FULL, WaterColumn},
    granular::{Dilatant, Suspension, SuspensionBall},
};

fn site(depth: u32) -> Suspension {
    let mut c = WaterColumn::new(0, 4 * FULL).unwrap();
    c.pour(depth);
    Suspension::new(c, Dilatant::default())
}

#[test]
fn the_dose_returns_to_the_grid_only_after_the_last_bounce() {
    let mut cells = [site(FULL), site(2 * FULL), site(0)];
    let mut ball = SuspensionBall::gather(&mut cells, 3.2, 0.62).unwrap();
    assert!(cells.iter().all(|c| c.column().depth() == 0));
    let mut peaks = vec![];
    let mut previous = 0.;
    let mut peak = 0_f32;
    let mut partial = false;
    for _ in 0..480 {
        ball.advance(1. / 60.);
        assert!(ball.clearance_m() >= 0.);
        if ball.velocity_m_s() > 0. {
            peak = ball.clearance_m();
        } else if previous > 0. {
            peaks.push(peak);
        }
        previous = ball.velocity_m_s();
        let moved = ball.pour_into(&mut cells[2], u32::MAX);
        if !ball.at_rest() {
            assert_eq!(moved, 0);
        }
        assert_eq!(ball.volume() + cells[2].column().depth(), 3 * FULL);
        partial |= moved > 0 && ball.volume() > 0;
    }
    assert!(partial);
    assert_eq!(peaks.len(), 4);
    for (a, b) in peaks.into_iter().zip([1.230, 0.473, 0.182, 0.070]) {
        assert!((a - b).abs() < 0.002, "{a} vs {b}");
    }
    assert!(ball.at_rest());
    assert_eq!(ball.volume(), 0);
    assert_eq!(ball.clearance_m(), 0.);
    assert_eq!(ball.velocity_m_s(), 0.);
    assert_eq!(ball.pour_into(&mut cells[0], FULL), 0);
    let next = SuspensionBall::gather(&mut cells, 1., 0.4).unwrap();
    assert_eq!(next.volume(), 3 * FULL);
}

#[test]
fn a_full_receiver_can_reject_the_puddle_and_drain_later() {
    let mut cells = [site(FULL)];
    let mut b = SuspensionBall::gather(&mut cells, 0., 0.).unwrap();
    assert!(b.at_rest());
    assert_eq!(b.locked(), 1.);
    assert_eq!(b.pour_into(&mut cells[0], FULL), 0);
    b.advance(5.);
    cells[0].pour(4 * FULL - 17);
    assert_eq!(b.pour_into(&mut cells[0], 24), 17);
    assert_eq!(b.pour_into(&mut cells[0], FULL), 0);
    assert_eq!(b.volume(), FULL - 17);
    cells[0].take(2 * FULL);
    assert_eq!(b.pour_into(&mut cells[0], 7), 7);
    assert_eq!(b.pour_into(&mut cells[0], FULL), FULL - 24);
}

#[test]
fn a_drop_with_no_restitution_has_a_single_contact() {
    let mut cells = [site(FULL)];
    let mut b = SuspensionBall::gather(&mut cells, 4.905, 0.).unwrap();
    b.advance(0.);
    assert!(!b.at_rest());
    b.advance(0.5);
    assert!((b.clearance_m() - 3.67875).abs() < 0.00001);
    assert!((b.velocity_m_s() + 4.905).abs() < 0.00001);
    assert!((b.locked() - (-0.5_f32 / 0.65).exp()).abs() < 1e-5);
    b.advance(0.5);
    assert_eq!(b.locked(), 1.);
    assert!(b.at_rest());
    b.advance(0.65);
    assert!((b.locked() - (-1_f32).exp()).abs() < 1e-5);
    assert!(b.mobile() > 0 && b.mobile() < FULL);
}

#[test]
fn resolving_multiple_impacts_in_a_tick_does_not_change_the_result() {
    let run = |n| {
        let mut b = SuspensionBall::gather(&mut [site(FULL)], 3.2, 0.62).unwrap();
        for _ in 0..n {
            b.advance(2.2 / n as f32);
        }
        b
    };
    let a = run(1);
    let b = run(220);
    assert!((-0.81..-0.77).contains(&a.velocity_m_s()));
    assert!((a.velocity_m_s() - b.velocity_m_s()).abs() < 0.0001);
    assert!((a.clearance_m() - b.clearance_m()).abs() < 0.0001);
    assert!((a.locked() - b.locked()).abs() < 0.0001);
}

#[test]
fn rejected_inputs_leave_the_batch_intact() {
    for (height, restitution) in [
        (0., 1.),
        (-0.1, 0.5),
        (1., -0.1),
        (f32::INFINITY, 0.),
        (0., f32::NAN),
    ] {
        let mut cells = [site(FULL)];
        assert!(SuspensionBall::gather(&mut cells, height, restitution).is_none());
        assert_eq!(cells[0].column().depth(), FULL);
    }
    assert!(SuspensionBall::gather(&mut [], 1., 0.).is_none());
    assert!(SuspensionBall::gather(&mut [site(0)], 1., 0.).is_none());
    let mut mixed = [
        site(FULL),
        Suspension::new(
            WaterColumn::new(0, FULL).unwrap(),
            Dilatant {
                relaxation_s: 2.,
                ..Default::default()
            },
        ),
    ];
    mixed[1].pour(1);
    assert!(SuspensionBall::gather(&mut mixed, 1., 0.).is_none());
    assert_eq!(mixed[0].column().depth(), FULL);
    let mut huge = Suspension::new(WaterColumn::new(0, u32::MAX).unwrap(), Dilatant::default());
    huge.pour(u32::MAX);
    assert!(SuspensionBall::gather(&mut [huge, site(1)], 1., 0.).is_none());
}

#[test]
fn relaxation_controls_delivery_and_a_different_material_cannot_take_it() {
    let mut cells = [site(FULL)];
    let mut ball = SuspensionBall::gather(&mut cells, 0., 0.95).unwrap();
    ball.advance(-0.65 * 0.325_f32.ln());
    assert!(ball.mobile().abs_diff(FULL / 2) < 2);
    let mut water = Suspension::new(
        WaterColumn::new(0, FULL).unwrap(),
        Dilatant {
            relaxation_s: 2.,
            ..Default::default()
        },
    );
    assert_eq!(ball.pour_into(&mut water, FULL), 0);
    assert_eq!(ball.volume(), FULL);
    let half = ball.pour_into(&mut cells[0], FULL);
    assert!(half.abs_diff(FULL / 2) < 2);
    assert_eq!(ball.mobile(), 0);
    ball.advance(2.);
    assert_eq!(ball.mobile(), FULL - half);
}

#[test]
fn weak_impacts_do_not_sustain_bouncing() {
    let mut b = SuspensionBall::gather(&mut [site(FULL)], 0.06, 0.95).unwrap();
    b.advance(0.25);
    assert!(b.at_rest());
    assert!((b.locked() - (-0.25_f32 / 0.65).exp()).abs() < 1e-5);
}

#[test]
fn the_minimum_return_speed_still_lifts_the_ball() {
    // Drop through g/2 metres. At full lock the impact speed is g after one second.
    let mut b = SuspensionBall::gather(&mut [site(FULL)], 4.905, 0.9 / 9.81).unwrap();
    b.advance(1.);
    assert_eq!(b.velocity_m_s(), 0.9);
    b.advance(0.01);
    assert!(b.clearance_m() > 0.);
}

#[test]
fn arbitrarily_small_onset_cannot_keep_a_rounded_rebound_alive() {
    let mut cell = Suspension::new(
        WaterColumn::new(0, FULL).unwrap(),
        Dilatant {
            onset_m_s: f32::from_bits(1),
            ..Default::default()
        },
    );
    cell.pour(FULL);
    let mut b = SuspensionBall::gather(&mut [cell], 0.1, 0.95).unwrap();
    b.advance(10.);
    assert!(b.at_rest());
}
