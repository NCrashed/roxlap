use super::*;

#[test]
fn sparse_flows_survive_sampling_but_fine_dust_does_not() {
    let m = Transfer {
        from: [0, 0, -1],
        to: [1, 0, -2],
        kind: Transport::Wind,
        amount: FULL,
    };
    assert!(!sample(Transfer { amount: 1, ..m }, 1, 1));
    let seed = (0..100).find(|&k| noise(k) > 0.6).unwrap();
    assert!(sample(m, seed, 47));
    assert!(!sample(m, seed, 48));
    let p = Flight::launch(m, 4., 180., 0x305);
    assert!(p.life <= 6.);
    assert!(p.visible(p.start + Vec3::X * 499.));
    assert!(!p.visible(p.start + Vec3::X * 500.));
    let mut flecks = Vec::new();
    p.grain(0, 0.5, p.start, &mut |g| flecks.push(g));
    assert!(flecks.is_empty());
    p.grain(0, 0.5, p.start + Vec3::X * 120., &mut |g| flecks.push(g));
    let width = flecks[0].pose.up[1];
    assert!(width > 0.14 && width < 0.6);
    let mut large = Vec::new();
    let q = Flight::launch(m, 8., 180., 0x305);
    q.grain(0, 0.5, q.start + Vec3::X * 120., &mut |g| large.push(g));
    assert!(large[0].pose.up[1] > width);
}

#[test]
fn last_grain_of_a_fall_retires_at_the_end_of_the_tick() {
    let m = Transfer {
        from: [0, 0, -2],
        to: [0, 0, -1],
        kind: Transport::Fall,
        amount: FULL,
    };
    let mut spray = Spray {
        flights: Arc::new(vec![Flight::launch(m, 4., 180., 0x4a)]),
        ..Spray::default()
    };
    for _ in 0..3 {
        spray.step(&[], 4, 180);
    }
    assert!(spray.is_empty());
}
