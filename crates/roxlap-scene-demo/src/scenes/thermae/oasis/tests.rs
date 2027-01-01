use super::wadi::*;
use roxlap_fluids::{flow::FULL as V, granular::FULL as S};

#[test]
fn gate_cuts_a_channel_and_builds_a_delta() {
    let mut w = Wadi::new();
    let start = w.inventory();
    let before = w.cells.clone();
    for _ in 0..60 {
        w.step();
    }
    assert_eq!(w.inventory().tank, start.tank);
    assert_eq!(w.inventory().silt, 0);
    w.gate = true;
    let mut peak = 0;
    for t in 1..=900 {
        if t == 480 {
            w.gate = false;
        }
        w.step();
        let now = w.inventory();
        assert_eq!(now.total(), start.total());
        peak = peak.max(now.silt);
        if t % 120 == 0 {
            eprintln!("t={t} {now:?}");
        }
    }
    let end = w.inventory();
    let cut = before
        .iter()
        .zip(&w.cells)
        .take(W * 35)
        .map(|(a, b)| a.sand().saturating_sub(b.sand()))
        .max()
        .unwrap();
    let delta: i64 = before
        .iter()
        .zip(&w.cells)
        .skip(W * 40)
        .map(|(a, b)| i64::from(b.sand()) - i64::from(a.sand()))
        .sum();
    eprintln!(
        "cut {} delta {} peak {}",
        cut as f32 / S as f32,
        delta as f32 / S as f32,
        peak as f32 / S as f32
    );
    assert!(end.tank < start.tank - u64::from(100 * V));
    assert!(peak > u64::from(S));
    assert!(cut > S && delta > i64::from(3 * S));
    assert!(end.silt < peak / 8);
}
#[test]
fn changing_the_bank_and_pumping_back_preserve_the_inventory() {
    let mut w = Wadi::new();
    let start = w.inventory();
    w.shovel([0, 2], true);
    assert!(w.bag > 0);
    w.shovel([W - 1, 4], false);
    assert_eq!(w.bag, 0);
    w.gate = true;
    for _ in 0..40 {
        w.step();
    }
    w.gate = false;
    let tank = w.inventory().tank;
    w.pump = true;
    for _ in 0..40 {
        w.step();
    }
    assert!(w.inventory().tank > tank);
    assert_eq!(w.inventory().total(), start.total());
}

#[test]
fn the_lake_is_level_and_the_inlet_starts_dry() {
    let mut w = Wadi::new();
    assert_eq!((w.tick, w.feed, w.bag), (0, 0, 0));
    let m = w.inventory();
    assert_eq!(m.tank, 1440 * u64::from(V));
    let pool = &w.cells[55 * W + 29];
    assert_eq!(pool.surface().level(), 6 * V);
    assert_eq!(pool.saturation(), 1.);
    assert!(pool.water() > 4 * V);
    let shore = &w.cells[40 * W + 24];
    assert_eq!(shore.water(), 0);
    assert!(shore.table().abs_diff(6 * V) < 3);
    // The intake is above the starting bed, the left shoulder slopes
    // towards the stream and the retaining ridge divides the flow.
    for (x, y, z) in [
        (0, 0, 23.19),
        (13, 14, 16.15),
        (28, 35, 9.32),
        (10, 32, 13.48),
        (24, 10, 14.995),
    ] {
        let bank = &w.cells[y * W + x];
        assert!((bank.surface().floor() as f32 / V as f32 - z).abs() < 0.015);
    }
    let crest = w.cells[22 * W + 28].surface().floor();
    assert!(crest > 13 * V);
    w.gate = true;
    for _ in 0..4 {
        w.step();
    }
    assert_eq!(w.tick, 4);
    assert_eq!(w.feed, 4 * (V / 3));
    assert!(w.inventory().silt.abs_diff(36_549) < 100);
    w.gate = false;
    w.step();
    assert_eq!(w.feed, 0);
}

#[test]
fn corner_tools_only_touch_their_clipped_footprint() {
    for [x, y] in [[0, 0], [W - 1, H - 1], [W - 1, 0], [0, H - 1]] {
        let mut w = Wadi::new();
        let initial = w.inventory().total();
        let before = w.cells.clone();
        w.shovel([x, y], true);
        assert_eq!(w.bag, 18 * S);
        assert_eq!(w.inventory().total(), initial);
        for (i, b) in w.cells.iter().enumerate() {
            let inside = (i % W).abs_diff(x) <= 2 && (i / W).abs_diff(y) <= 2;
            assert_eq!(before[i].sand() - b.sand(), if inside { 2 * S } else { 0 });
        }
    }
}

#[test]
fn closed_ports_leave_the_pump_and_gate_dry() {
    let mut w = Wadi::new();
    w.tank = roxlap_fluids::flow::FluidWorld::default();
    let inlet = [11, 11, 5];
    let outlet = [10, 0, 0];
    w.tank.set_open(inlet, true);
    w.tank.set_open(outlet, true);
    w.tank.add(inlet, roxlap_fluids::flow::Species::Water, V);
    w.gate = true;
    w.pump = true;
    for b in &mut w.cells {
        *b = roxlap_fluids::granular::Bank::new(0, 0).unwrap();
    }
    w.cells[29] = roxlap_fluids::granular::Bank::new(0, V).unwrap();
    let drain = 55 * W + 28;
    w.cells[drain] = roxlap_fluids::granular::Bank::new(0, V).unwrap();
    w.cells[drain].pour(V);
    w.step();
    assert_eq!(w.feed, V / 3);
    assert_eq!(w.cells[29].water(), V / 3);
    assert_eq!(w.cells[drain].water(), V - V / 3);
    assert_eq!(w.tank.sample(outlet).unwrap().water, V / 3);
}

#[test]
fn the_first_corner_has_both_open_neighbours() {
    let mut w = Wadi::new();
    w.cells[0].pour(2 * V);
    w.step();
    assert!(w.cells[1].water() > 0 && w.cells[W].water() > 0);
}

#[test]
fn the_stream_does_not_skip_alternating_cells_beyond_the_ridge() {
    let mut w = Wadi::new();
    let mut depth = vec![0f32; W * H];
    let mut dry = 0;
    for tick in 0..392 {
        if tick == 45 {
            w.gate = true;
        }
        w.step();
        for (f, b) in depth.iter_mut().zip(&w.cells) {
            *f += (b.surface().depth() as f32 / V as f32 - *f) * 0.32;
        }
        if tick >= 300 {
            for i in 12 * W..35 * W {
                if depth[i] < 0.02
                    && [i - 1, i + 1, i - W, i + W]
                        .iter()
                        .all(|&j| depth[j] >= 0.02)
                {
                    dry += 1;
                }
            }
        }
    }
    assert_eq!(dry, 0);
}

#[test]
fn shovel_changes_the_raycast_only_inside_the_patch() {
    use super::land;
    use glam::DVec3;
    let mut scene = roxlap_scene::Scene::new();
    let mut ground = land::Ground::new(&mut scene);
    let mut w = Wadi::new();
    ground.sync(&mut scene, &w.cells);
    let at = DVec3::new(1., -40., 0.);
    let hit = |s: &roxlap_scene::Scene| s.raycast(at, DVec3::Z, 300.).unwrap().world;
    let before = hit(&scene);
    let p = land::address(before).unwrap();
    assert_eq!(p, [28, 20]);
    assert!(land::address(DVec3::new(-113., 0., 0.)).is_none());
    w.shovel(p, true);
    ground.sync(&mut scene, &w.cells);
    assert_eq!(hit(&scene).z - before.z, 8.);
    w.shovel(p, false);
    ground.sync(&mut scene, &w.cells);
    assert_eq!(hit(&scene), before);
    for [x, y] in [[112., 0.], [0., 184.], [0., -120.01]] {
        assert!(land::address(DVec3::new(x, y, 0.)).is_none());
    }
    assert_eq!(
        land::address(DVec3::new(111.99, 183.99, 0.)),
        Some([W - 1, H - 1])
    );
}

#[test]
fn pigment_darkens_with_depth_and_clamps_to_the_palette() {
    use super::water;
    assert_eq!(water::tint(0., 4.), 0x1f_b2_c7);
    assert_eq!(water::tint(0., 16.), 0x07_82_b7);
    assert_eq!(water::tint(1., 16.), 0x0083_4e20);
    assert_eq!(water::tint(1.5, 50.), water::tint(1., 16.));
    assert_eq!(water::tint(0., 0.), 0x37_e2_d6);
    assert_eq!(water::tint(1., 0.), 0xcc_7f_3d);
    assert_ne!(water::tint(0.5, 2.), water::tint(1., 2.));
}

#[test]
fn balance_displays_both_inventories_even_with_a_loaded_shovel() {
    let mut w = Wadi::new();
    let before = super::readout(&w.inventory(), true);
    w.shovel([23, 21], true);
    assert_eq!(super::readout(&w.inventory(), true), before);
    assert!(before.contains("Water") && before.contains("Sand"));
    assert!(super::readout(&w.inventory(), false).contains("Bag 0.49"));
}
