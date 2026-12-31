use super::*;

fn wet(w: &FluidWorld, p: Pos) -> u32 {
    w.sample(p).unwrap().water
}

fn line(n: i32) -> FluidWorld {
    let mut w = FluidWorld::default();
    for x in -n..n {
        assert!(w.set_open([x, 0, 0], true));
    }
    w
}

#[test]
fn signed_seam_sleeps_and_reopens_without_losing_a_quantum() {
    let mut w = line(1);
    let [a, b] = [[-1, 0, 0], [0; 3]];
    assert!(w.connected(a, b) && w.connected(b, a));
    assert!(!w.connected(a, a));
    assert!(!w.connected(a, [0, 0, 1]));
    assert_eq!(w.add(a, Species::Water, u32::MAX), FULL);
    assert!(!w.set_open(a, false));
    assert!(w.set_gate(a, b, false));
    assert!(!w.connected(b, a));
    for _ in 0..5 {
        w.tick();
    }
    assert_eq!(w.tick(), FlowStats::default());
    assert_eq!(wet(&w, a), FULL);
    let left = w.evict(a).unwrap();
    assert!(w.sample(a).is_none());
    assert_eq!(left.inventory().water, u64::from(FULL));
    assert_eq!(w.inventory().water, 0);
    assert!(w.restore(left).is_ok());
    w.tick();
    assert_eq!(wet(&w, b), 0);
    assert!(w.set_gate(b, a, true));
    assert!(w.connected(b, a));
    assert_eq!(w.tick().changed, 1);
    assert_eq!(wet(&w, b), FULL / 2);
    assert_eq!(w.take(b, Species::Water, u32::MAX), FULL / 2);
    assert!(w.set_open(b, false));
    assert_eq!(w.add(b, Species::Water, FULL), 0);
    assert!(!w.connected(a, b));
    assert!(!w.set_gate(a, b, true));
    assert_eq!(w.take(a, Species::Water, 2), 2);
    assert_eq!(wet(&w, a), FULL / 2 - 2);
}

#[test]
fn falling_water_displaces_gas_and_phase_changes_close_both_ledgers() {
    let mut w = FluidWorld::default();
    for z in -2..2 {
        w.set_open([4, 8, z], true);
    }
    let top = [4, 8, -2];
    let bottom = [4, 8, 1];
    w.add(top, Species::Water, FULL);
    w.add(bottom, Species::Smoke, FULL / 2);
    assert_eq!(w.add(bottom, Species::Steam, FULL), FULL / 2);
    for _ in 0..40 {
        w.tick();
    }
    assert_eq!(wet(&w, bottom), FULL);
    let gas = w.sample(top).unwrap();
    assert!(gas.steam > FULL / 5 && gas.smoke > FULL / 5);
    assert_eq!(w.evaporate(bottom, FULL / 4), FULL / 4);
    for _ in 0..40 {
        w.tick();
    }
    assert_eq!(w.condense(top, 100), 100);
    let m = w.inventory();
    assert_eq!(m.smoke, u64::from(FULL / 2));
    assert_eq!(m.water + m.steam, u64::from(FULL + FULL / 2));
    assert_eq!(m.steam, u64::from(3 * FULL / 4 - 100));
}

fn tube(n: i32) -> (FluidWorld, Vec<Pos>) {
    let mut w = FluidWorld::default();
    let path: Vec<_> = (0..n).map(|x| [x - 16, 0, 0]).collect();
    for &p in &path {
        w.set_open(p, true);
    }
    for x in [-16, n - 17] {
        for h in 1..=24 {
            w.set_open([x, 0, -h], true);
        }
    }
    assert!(w.add_pipe(&path));
    (w, path)
}

#[test]
fn an_empty_pipe_primes_from_both_directions_and_sleeps() {
    for x in [-16, -9] {
        let (mut w, _) = tube(8);
        for z in -17..0 {
            w.add([x, 0, z], Species::Water, FULL);
        }
        for _ in 0..300 {
            w.tick();
        }
        assert_eq!(w.inventory().water, 17 * u64::from(FULL));
        assert_eq!(w.depth([-16, 0, 0]), Some(5.5));
        assert_eq!(w.depth([-9, 0, 0]), Some(5.5));
        assert_eq!(w.tick(), FlowStats::default());
    }
}

#[test]
fn mid_flow_gate_and_missing_page_block_pressure_until_reconnected() {
    let (mut w, path) = tube(48);
    for &p in &path {
        w.add(p, Species::Water, FULL);
    }
    for h in 1..=17 {
        w.add([-16, 0, -h], Species::Water, FULL);
    }
    let end = [31, 0, 0];
    assert!(w.tick().pressure > 0);
    let first = w.depth(end);
    assert_eq!(first, Some(1.5));
    assert!(w.set_gate(path[15], path[16], false));
    for _ in 0..50 {
        w.tick();
    }
    assert_eq!(w.depth(end), first);
    w.set_gate(path[15], path[16], true);
    let missing = w.evict([0; 3]).unwrap();
    for _ in 0..50 {
        w.tick();
    }
    assert_eq!(w.depth(end), first);
    w.restore(missing).unwrap();
    let mut replay = w.clone();
    for _ in 0..300 {
        assert_eq!(w.tick(), replay.tick());
    }
    assert_eq!(w.depth(end), Some(9.5));
    assert_eq!(w.inventory().water, 65 * u64::from(FULL));
}

#[test]
fn rejects_broken_routes_and_preserves_a_rejected_page() {
    let mut w = line(2);
    let a = [0; 3];
    let b = [1, 0, 0];
    assert!(w.set_open([i32::MIN, 10, 0], false));
    assert!(!w.set_gate(a, a, false));
    assert!(!w.set_gate(a, [1, 1, 0], false));
    assert!(!w.add_pipe(&[a]));
    assert!(!w.add_pipe(&[a, [0, 0, 1]]));
    assert!(!w.add_pipe(&[a, b, a]));
    assert!(w.add_pipe(&[a, b]));
    assert!(!w.add_pipe(&[[-1, 0, 0], a]));
    w.add(a, Species::Water, 42);
    let page = w.evict(a).unwrap();
    w.set_open(b, true);
    let rejected = w.restore(page).unwrap_err();
    assert_eq!(rejected.inventory().water, 42);
    assert_eq!(w.depth(a), None);
    assert_eq!(w.evaporate(a, 5), 0);
    assert_eq!(w.condense(b, 1), 0);
}

#[test]
fn compare_mixed_basin_on_eight_pages_with_an_unbroken_one() {
    let mut a = FluidWorld::default();
    let mut b = FluidWorld::default();
    let mut positions = Vec::new();
    for x in 0..6 {
        for y in 0..6 {
            for z in 0..6 {
                let p = [x, y, z];
                let q = p.map(|v| v - 4);
                positions.push((p, q));
                let n = (x * 967 + y * 109 + z * 353) as u32;
                for (domain, cell) in [(&mut a, p), (&mut b, q)] {
                    domain.set_open(cell, true);
                    domain.add(cell, Species::Water, n * 7);
                    domain.add(cell, Species::Steam, (n * 13) % 5000);
                    domain.add(cell, Species::Smoke, (n * 17) % 7000);
                }
            }
        }
    }
    let start = a.inventory();
    for i in 0..35 {
        if i == 12 || i == 22 {
            for axis in 0..3 {
                let mut high = [3; 3];
                high[axis] += 1;
                a.set_gate([3; 3], high, i == 22);
                b.set_gate(high.map(|v| v - 4), [-1; 3], i == 22);
            }
        }
        let sa = a.tick();
        let sb = b.tick();
        assert_eq!(sa.changed, sb.changed);
        assert_eq!(a.inventory(), start);
        for &(p, q) in &positions {
            let fill = a.sample(p).unwrap();
            assert!(fill.water + fill.steam + fill.smoke <= FULL);
            assert_eq!(Some(fill), b.sample(q));
        }
    }
}

#[test]
fn sparse_gauge_reaches_quarter_cell_within_the_dense_probe_budget() {
    for (width, expected) in [(8, 17), (32, 20), (128, 38), (512, 136)] {
        let (mut w, path) = tube(width);
        for &p in &path {
            w.add(p, Species::Water, FULL);
        }
        for h in 1..=17 {
            w.add([-16, 0, -h], Species::Water, FULL);
        }
        w.add([width - 17, 0, -1], Species::Water, FULL);
        for tick in 1..=expected {
            w.tick();
            let gap = w.depth([-16, 0, 0]).unwrap() - w.depth([width - 17, 0, 0]).unwrap();
            assert!(gap >= 0.);
            if gap <= 0.25 {
                assert_eq!(tick, expected);
                break;
            }
            assert!(tick < expected, "width {width}, tick {tick}, gap {gap}");
        }
    }
}

#[test]
fn one_face_counts_work_and_needs_two_quiet_ticks() {
    for x in [-1, 0] {
        let mut w = FluidWorld::default();
        for p in [[x, 0, 0], [x + 1, 0, 0]] {
            assert!(w.set_open(p, true));
            assert!(w.set_open(p, true));
        }
        w.add([x, 0, 0], Species::Water, 20);
        assert_eq!(
            w.tick(),
            FlowStats {
                faces: 1,
                changed: 1,
                pressure: 0
            }
        );
        for _ in 0..2 {
            assert_eq!(w.tick().faces, 1);
        }
        assert_eq!(w.tick().faces, 0);
        w.take([x, 0, 0], Species::Water, 1);
        assert_eq!(w.tick().faces, 1);
        assert_eq!(w.tick().faces, 1);
        assert_eq!(w.tick().faces, 0);
        assert_eq!(w.depth([x, 0, 0]), Some(9. / 65536.));
    }
}

#[test]
fn gas_exchange_uses_void_and_resolves_single_quanta() {
    let a = Fill {
        water: FULL / 4,
        steam: 1000,
        smoke: 1000,
    };
    let b = Fill {
        water: FULL * 3 / 4,
        steam: 3000,
        smoke: 3000,
    };
    let (a, b) = flux::pair::<false>(a, b, true);
    assert_eq!(a.water, 0);
    assert_eq!(a.steam, 4000);
    assert_eq!(
        b,
        Fill {
            water: FULL,
            ..Default::default()
        }
    );
    let upper = Fill {
        water: FULL / 2,
        steam: 20,
        smoke: 10,
    };
    let lower = Fill {
        water: FULL / 2,
        steam: 36,
        smoke: 26,
    };
    let (a, b) = flux::pair::<false>(upper, lower, false);
    assert_eq!((a.steam, b.steam, a.smoke, b.smoke), (21, 35, 11, 25));
    let (a, b) = flux::pair::<false>(
        Fill {
            steam: 20,
            ..Default::default()
        },
        Fill {
            water: FULL / 2,
            steam: 20,
            ..Default::default()
        },
        true,
    );
    assert_eq!((a.steam, b.steam), (26, 14));
    let (a, b) = flux::pair::<false>(
        Fill {
            steam: 32,
            ..Default::default()
        },
        Fill {
            water: FULL / 2,
            ..Default::default()
        },
        true,
    );
    assert_eq!((a.steam, b.steam), (30, 2));
    let (a, b) = flux::pair::<false>(
        Fill::default(),
        Fill {
            steam: 8,
            smoke: 8,
            ..Default::default()
        },
        false,
    );
    assert_eq!((a.steam, a.smoke, b.steam, b.smoke), (1, 1, 7, 7));
}

#[test]
fn a_riser_valve_blocks_pressure_and_tiny_gaps_do_not_oscillate() {
    let (mut w, path) = tube(3);
    for &p in &path {
        w.add(p, Species::Water, FULL);
    }
    let a = [-16, 0, -1];
    let b = [-14, 0, -1];
    w.add(a, Species::Water, 101);
    w.set_gate(path[2], b, false);
    assert_eq!(w.tick().pressure, 0);
    w.set_gate(path[2], b, true);
    assert_eq!(w.tick().pressure, 50);
    assert_eq!(w.tick().pressure, 0);
    assert_eq!(wet(&w, b), 50);
    assert_eq!(wet(&w, a), 51);
}

#[test]
fn deficit_and_path_resistance_share_the_same_budget() {
    let (mut w, path) = tube(128);
    for &p in &path {
        w.add(p, Species::Water, FULL);
    }
    assert_eq!(w.balance(&path), 0);
    w.take(path[0], Species::Water, 1);
    w.take(path[79], Species::Water, FULL / 2);
    assert_eq!(w.balance(&path), 0);
    w.add([-16, 0, -1], Species::Water, FULL);
    let initial = w.inventory();
    let budget = (8 * (FULL - 1 + FULL / 2)).div_ceil(80);
    assert_eq!(w.balance(&path), u64::from(budget));
    assert_eq!(wet(&w, path[0]), FULL);
    assert_eq!(wet(&w, path[79]), FULL / 2 + budget - 1);
    assert_eq!(w.inventory(), initial);
}

#[test]
fn one_tick_can_finish_a_nearly_full_layer_and_start_the_next() {
    let (mut w, path) = tube(8);
    for &p in &path {
        w.add(p, Species::Water, FULL);
    }
    for h in 1..=4 {
        w.add([-16, 0, -h], Species::Water, FULL);
    }
    w.add([-16, 0, -5], Species::Water, 11);
    w.add([-9, 0, -1], Species::Water, FULL - 2);
    w.take(path[3], Species::Water, 1);
    let before = w.inventory();
    assert_eq!(w.balance(&path), u64::from(FULL / 2));
    assert_eq!(w.inventory(), before);
    assert_eq!(wet(&w, [-9, 0, -2]), FULL / 2 - 3);
}

#[test]
fn axis_parity_changes_after_an_idle_tick() {
    let mut w = line(2);
    w.tick();
    w.add([-2, 0, 0], Species::Water, FULL);
    w.tick();
    assert_eq!(wet(&w, [0, 0, 0]), 0);
    assert_eq!(wet(&w, [-1, 0, 0]), FULL / 2);
}

#[test]
fn equal_partial_layers_fall_and_a_sealed_bore_never_reports_pressure() {
    let a = Fill {
        water: FULL / 2,
        ..Fill::default()
    };
    assert_eq!(flux::pair::<false>(a, a, true).0.water, 0);
    let (mut w, path) = tube(3);
    w.set_gate(path[0], path[1], false);
    assert_eq!(w.tick().pressure, 0);
}

#[test]
fn priming_debits_a_partially_wet_corner_before_the_long_run() {
    let (mut w, path) = tube(128);
    for &p in &path {
        w.add(p, Species::Water, FULL);
    }
    w.take(path[0], Species::Water, FULL / 32);
    w.take(path[79], Species::Water, FULL / 2);
    w.add([-16, 0, -1], Species::Water, FULL);
    let expected = (8 * (FULL - FULL / 32 + FULL / 2)).div_ceil(80);
    assert_eq!(w.balance(&path), u64::from(expected));
    assert_eq!(wet(&w, path[79]), FULL / 2 + expected - FULL / 32);
}

#[test]
fn pressure_pays_for_both_risers_and_stops_before_a_trapped_gas_pocket() {
    let (mut w, path) = tube(128);
    for &p in &path {
        w.add(p, Species::Water, FULL);
    }
    w.add([-16, 0, -1], Species::Water, FULL);
    let far = [111, 0, -1];
    let mut blocked = w.clone();
    blocked.add(far, Species::Smoke, FULL);
    assert_eq!(blocked.balance(&path), 0);
    assert_eq!(blocked.inventory().smoke, u64::from(FULL));
    let expected = (8 * FULL).div_ceil(129);
    assert_eq!(w.balance(&path), u64::from(expected));
    assert_eq!(wet(&w, far), expected);
}

#[test]
fn observed_water_moves_reconstruct_each_cell_including_page_seams() {
    let mut w = FluidWorld::default();
    let mut amounts = BTreeMap::new();
    for x in -2..2 {
        for y in 14..18 {
            for z in -2..2 {
                let p = [x, y, z];
                w.set_open(p, true);
                let n = ((x * 7 + y * 13 + z * 37).rem_euclid(5) as u32) * FULL / 4;
                w.add(p, Species::Water, n);
                w.add(p, Species::Smoke, FULL / 3);
                amounts.insert(p, n);
            }
        }
    }
    let mut plain = w.clone();
    let mut crossed = [false; 3];
    for _ in 0..15 {
        let stats = w.tick_with_flow(|from, to, n| {
            assert_ne!(n, 0);
            let (lo, axis) = edge(from, to).expect("adjacent cells");
            crossed[axis] |= lo[axis].rem_euclid(SIDE) == SIDE - 1;
            *amounts.get_mut(&from).unwrap() -= n;
            *amounts.get_mut(&to).unwrap() += n;
        });
        assert_eq!(plain.tick(), stats);
        for (&p, &n) in &amounts {
            assert_eq!(n, wet(&w, p));
            assert_eq!(w.sample(p), plain.sample(p));
        }
    }
    assert_eq!(crossed, [true; 3]);
}

#[test]
fn gate_load_integrates_both_waterlines_and_caps_wetted_height() {
    let flooded = water_load(2., 3., 4., 1.);
    assert_eq!(flooded.moment, 173_310.);
    assert_eq!(water_load(2., 3., 1., 4.).moment, -flooded.moment);
    assert_eq!(water_load(2., 3., 2., 2.).moment, 0.);
    // Triangle below one waterline, trapezoid when the lintel is submerged.
    assert_eq!(water_load(2., 3., 2., 0.).force, 39_240.);
    assert_eq!(water_load(2., 3., 4., 1.).force, 137_340.);
    assert_eq!(water_load(2., 3., 1., 4.).force, -137_340.);
    assert_eq!(water_load(2., 3., 4., 4.).force, 0.);
    assert_eq!(water_load(2., 3., -1., -2.).force, 0.);
    assert_eq!(water_load(0., 3., 2., 1.).force, 0.);
}

#[test]
fn a_falling_jet_waits_for_support_before_spreading_across_a_seam() {
    for x in [0, 1, 15] {
        let mut w = FluidWorld::default();
        w.set_free_fall(true);
        for xx in x - 1..=x + 1 {
            for z in 13..=19 {
                w.set_open([xx, 0, z], true);
            }
        }
        w.add([x, 0, 13], Species::Water, FULL);
        let mut fall = 0;
        for _ in 0..12 {
            w.tick_with_flow(|a, b, n| {
                if a[2] == b[2] {
                    assert_eq!(a[2], 19, "spread in free fall from {a:?} to {b:?}");
                    fall += n;
                }
            });
        }
        assert!(fall > 0);
        assert_eq!(w.inventory().water, u64::from(FULL));
    }
}

#[test]
fn free_fall_respects_vertical_valves_and_survives_saving() {
    let mut w = FluidWorld::default();
    for x in 14..=16 {
        for z in 15..=17 {
            w.set_open([x, 0, z], true);
        }
    }
    let top = [15, 0, 15];
    let below = [15, 0, 16];
    w.add(top, Species::Water, FULL);
    w.set_free_fall(true);
    w.set_gate(top, below, false);
    let mut record = Vec::new();
    w.write_checkpoint(&mut record, 0, &[]).unwrap();
    let (mut restored, _) =
        FluidWorld::read_checkpoint(record.as_slice(), 0, 0, std::env::temp_dir()).unwrap();
    assert!(restored.free_fall);
    restored.tick();
    assert!(restored.sample(top).unwrap().water < FULL);
    assert_eq!(restored.sample(below).unwrap().water, 0);
    restored.set_free_fall(false);
    assert!(!restored.free_fall);
}

#[test]
fn free_fall_distinguishes_a_sealed_floor_from_a_drop_at_a_page_edge() {
    // At z=15 the lower page may be absent, full, or empty.
    for depth in [None, Some(FULL), Some(0)] {
        let mut w = FluidWorld::default();
        for x in 15..=16 {
            w.set_open([x, 0, 15], true);
        }
        let source = [15, 0, 15];
        let dest = [16, 0, 15];
        let below = [15, 0, 16];
        if let Some(n) = depth {
            w.set_open(below, true);
            w.add(below, Species::Water, n);
        }
        w.add(source, Species::Water, FULL / 2);
        w.set_free_fall(true);
        assert!(w.pages.values().all(|p| p.quiet == 0));
        w.tick();
        assert_eq!(w.sample(dest).unwrap().water > 0, depth != Some(0));
    }
}

#[test]
fn free_fall_can_be_disabled_and_does_not_pin_smoke() {
    for enabled in [true, false] {
        let mut w = FluidWorld::default();
        let top = [15, 4, -1];
        let src = [15, 4, 0];
        let dst = [16, 4, 0];
        for p in [top, src, dst, [15, 4, 1]] {
            w.set_open(p, true);
        }
        w.add(top, Species::Water, FULL / 2);
        w.add(src, Species::Smoke, FULL / 4);
        w.set_free_fall(!enabled);
        w.set_free_fall(enabled);
        w.tick();
        let f = w.sample(dst).unwrap();
        assert!(f.smoke > 0);
        assert_eq!(f.water == 0, enabled);
    }
}

#[test]
fn survey_finds_a_submerged_cut_and_retires_it_when_the_roof_is_removed() {
    let (mut w, path) = tube(5);
    for &p in &path {
        w.add(p, Species::Water, FULL);
    }
    let top = [-16, 0, -1];
    let far = [-12, 0, -1];
    w.add(top, Species::Water, FULL);
    assert_eq!(w.rebuild_pipes(path.iter().copied().rev()), 1);
    let initial = w.inventory();
    assert_eq!(w.tick().pressure, u64::from(FULL / 2));
    assert_eq!(wet(&w, far), FULL / 2);
    assert_eq!(w.inventory(), initial);
    for x in -15..-12 {
        w.set_open([x, 0, -1], true);
    }
    assert_eq!(w.rebuild_pipes(path.iter().copied()), 0);
    assert!(w.add_pipe(&path));
}

#[test]
fn survey_needs_two_risers_and_a_complete_route() {
    let mut w = FluidWorld::default();
    let path = (13..=19).map(|y| [0, y, 4]).collect::<Vec<_>>();
    for &p in &path {
        w.set_open(p, true);
    }
    w.set_open([0, 13, 3], true);
    assert_eq!(w.rebuild_pipes(path.clone()), 0);
    w.set_open([0, 19, 3], true);
    w.set_open(path[2], false);
    assert_eq!(w.rebuild_pipes(path.clone()), 0);
    w.set_open(path[2], true);
    assert_eq!(w.rebuild_pipes(path.clone()), 1);
    assert!(w.set_gate(path[2], path[3], false));
    for &p in &path {
        w.add(p, Species::Water, FULL);
    }
    w.add([0, 13, 3], Species::Water, FULL);
    assert_eq!(w.tick().pressure, 0);
    w.set_gate(path[2], path[3], true);
    assert!(w.tick().pressure > 0);
}

#[test]
fn survey_does_not_invent_roofs_on_unloaded_pages() {
    // At z=0 the centre roof would have to live on a missing page.
    let mut w = FluidWorld::default();
    let path: Vec<_> = (15..=32).map(|x| [x, 0, 0]).collect();
    for &p in &path {
        w.set_open(p, true);
    }
    for x in [15, 32] {
        w.set_open([x, 0, -1], true);
    }
    assert_eq!(w.rebuild_pipes(path.iter().copied()), 0);
    w.set_open([17, 1, -1], true);
    assert_eq!(w.rebuild_pipes(path), 1);
}
