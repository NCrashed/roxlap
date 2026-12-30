use crate::flow::{FULL, FluidWorld, Pos, Species::Water};

// Three turns through four horizontal pages. Only the two risers have headroom.
const WINDING: [Pos; 11] = [
    [14, 14, 8],
    [15, 14, 8],
    [16, 14, 8],
    [17, 14, 8],
    [17, 15, 8],
    [17, 16, 8],
    [17, 17, 8],
    [16, 17, 8],
    [15, 17, 8],
    [15, 18, 8],
    [15, 19, 8],
];

fn gallery(path: &[Pos]) -> FluidWorld {
    let mut w = FluidWorld::default();
    for &p in path {
        w.set_open(p, true);
        w.add(p, Water, FULL);
    }
    for p in [path[0], *path.last().unwrap()] {
        for h in 1..=4 {
            let q = [p[0], p[1], p[2] - h];
            w.set_open(q, true);
            if p == path[0] {
                w.add(q, Water, FULL);
            }
        }
    }
    w
}

#[test]
fn survey_follows_elbows_and_winding_gallery_like_an_authored_pipe() {
    for path in [&WINDING[2..5], &WINDING[..7], &WINDING[..]] {
        let mut automatic = gallery(path);
        let mut authored = automatic.clone();
        let initial = automatic.inventory();
        assert!(authored.add_pipe(path));
        let interior = &path[1..path.len() - 1];
        assert_eq!(automatic.rebuild_pipes(interior.iter().rev().copied()), 1);
        assert_eq!(automatic.pipes, authored.pipes);
        for _ in 0..40 {
            assert_eq!(automatic.tick(), authored.tick());
            assert_eq!(automatic.inventory(), initial);
            for &p in path {
                assert_eq!(automatic.depth(p), authored.depth(p));
            }
        }
        assert_eq!(automatic.depth(*path.last().unwrap()), Some(3.));
    }
}

#[test]
fn a_valve_at_the_bend_and_a_missing_page_suspend_pressure_until_reopened() {
    let mut w = gallery(&WINDING);
    let initial = w.inventory();
    let [a, b] = [WINDING[4], WINDING[5]];
    assert!(w.set_gate(a, b, false));
    assert_eq!(w.rebuild_pipes(WINDING), 1);
    assert_eq!(w.tick().pressure, 0);
    assert!(w.set_gate(a, b, true));
    let page = w.evict(b).unwrap();
    assert_eq!(w.tick().pressure, 0);
    assert_eq!(w.rebuild_pipes(WINDING), 0);
    w.restore(page).unwrap();
    assert_eq!(w.rebuild_pipes(WINDING), 1);
    assert!(w.tick().pressure > 0);
    let mut bytes = Vec::new();
    w.write_checkpoint(&mut bytes, 42, &[]).unwrap();
    let (mut resumed, _) =
        FluidWorld::read_checkpoint(bytes.as_slice(), 0, 42, std::env::temp_dir()).unwrap();
    for _ in 0..32 {
        assert_eq!(w.tick(), resumed.tick());
        assert_eq!(w.depth(WINDING[10]), resumed.depth(WINDING[10]));
        assert_eq!(resumed.inventory(), initial);
    }
    assert_eq!(resumed.depth(WINDING[10]), Some(3.));
}

#[test]
fn turns_do_not_shortcut_through_a_diagonal_or_a_dry_crest() {
    let mut w = gallery(&WINDING);
    let corner = WINDING[3];
    w.take(corner, Water, FULL);
    w.set_open(corner, false);
    assert_eq!(w.rebuild_pipes(WINDING), 0);
    // The shafts rise above the donor surface. Only the very top
    // connects them. The elbow underneath is still solid.
    w.set_open([17, 14, 2], true);
    for p in [WINDING[2], WINDING[4]] {
        for z in 2..p[2] {
            w.set_open([p[0], p[1], z], true);
        }
    }
    let initial = w.inventory();
    w.rebuild_pipes((2..=8).flat_map(|z| WINDING.map(|[x, y, _]| [x, y, z])));
    for _ in 0..30 {
        w.tick();
    }
    assert_eq!(w.sample([17, 14, 2]).unwrap().water, 0);
    assert_eq!(w.depth(WINDING[10]), Some(1.));
    assert_eq!(w.inventory(), initial);
}

#[test]
fn one_cell_elbows_work_in_every_orientation_and_in_reverse() {
    for x in [-1, 1] {
        for y in [-1, 1] {
            let path = [[x, 0, 8], [0, 0, 8], [0, y, 8]];
            let mut w = gallery(&path);
            assert_eq!(w.rebuild_pipes([path[1]]), 1);
            let first = w.pipes.clone();
            assert_eq!(w.rebuild_pipes(path.into_iter().rev().chain(path)), 1);
            assert_eq!(w.pipes, first);
            let initial = w.inventory();
            assert!(w.tick().pressure > 0);
            assert!(w.depth(path[2]).unwrap() > 1.);
            assert_eq!(w.inventory(), initial);
        }
    }
}

#[test]
fn survey_does_not_guess_at_forks_or_route_through_unsurveyed_cells() {
    let mut w = gallery(&WINDING);
    assert_eq!(
        w.rebuild_pipes(WINDING.into_iter().filter(|&p| p != WINDING[5])),
        0
    );
    let branch = [18, 14, 8];
    w.set_open(branch, true);
    assert_eq!(w.rebuild_pipes(WINDING.into_iter().chain([branch])), 0);
    w.set_open([18, 14, 7], true);
    // The straight outlet wins. Removing it restores the winding route.
    assert_eq!(w.rebuild_pipes(WINDING), 1);
    assert_eq!(w.pipes[0].last(), Some(&branch));
    w.set_open(branch, false);
    assert_eq!(w.rebuild_pipes(WINDING), 1);
    assert_eq!(w.pipes[0], WINDING);
}

#[test]
fn a_newly_opened_bend_fills_in_order_without_bypassing_an_air_lock() {
    let mut w = gallery(&WINDING);
    let plug = WINDING[3];
    for &p in &WINDING[2..5] {
        w.take(p, Water, FULL);
    }
    w.add(plug, crate::flow::Species::Smoke, FULL);
    let initial = w.inventory();
    assert_eq!(w.rebuild_pipes(WINDING), 1);
    // Isolate the pressure pass. The local sweep would spread the smoke.
    let pipe = w.pipes[0].clone();
    for _ in 0..10 {
        w.balance(&pipe);
    }
    assert_eq!(w.sample(WINDING[2]).unwrap().water, FULL);
    assert_eq!(w.sample(WINDING[4]).unwrap().water, 0);
    assert_eq!(w.inventory(), initial);
    w.take(plug, crate::flow::Species::Smoke, FULL);
    for _ in 0..20 {
        w.tick();
    }
    assert_eq!(w.depth(WINDING[10]), Some(1.5));
    assert_eq!(w.inventory().water, initial.water);
}

#[test]
fn a_ring_returning_to_the_same_shaft_has_no_pressure_outlet() {
    let path = [[2, 2, 8], [3, 2, 8], [3, 3, 8], [2, 3, 8]];
    let mut w = gallery(&path);
    for z in 4..8 {
        w.set_open([2, 3, z], false);
    }
    assert_eq!(w.rebuild_pipes(path), 0);
    assert_eq!(w.tick().pressure, 0);
}

#[test]
fn an_elbow_at_the_coordinate_limit_never_wraps_to_the_other_side() {
    let path = [
        [i32::MAX - 1, i32::MIN, 8],
        [i32::MAX, i32::MIN, 8],
        [i32::MAX, i32::MIN + 1, 8],
    ];
    let mut w = gallery(&path);
    assert_eq!(w.rebuild_pipes(path), 1);
    assert_eq!(w.pipes[0], path);
}

#[test]
fn a_two_lane_elbow_routes_around_a_closed_face_across_page_seams() {
    let path = [
        [13, 14, 8],
        [14, 14, 8],
        [15, 14, 8],
        [16, 14, 8],
        [17, 14, 8],
        [17, 15, 8],
        [17, 16, 8],
        [17, 17, 8],
        [17, 18, 8],
    ];
    let mut w = gallery(&path);
    let inner = [
        [14, 15, 8],
        [15, 15, 8],
        [16, 15, 8],
        [16, 16, 8],
        [16, 17, 8],
    ];
    for p in inner {
        w.set_open(p, true);
        w.add(p, Water, FULL);
    }
    let mass = w.inventory();
    let cells = path[1..8].iter().copied().chain(inner);
    let report = w.rebuild_passages(cells);
    assert_eq!((report.pipes, report.networks, report.skipped), (0, 1, 0));
    assert!(w.set_gate(path[2], path[3], false));
    assert!(w.tick().pressure > 0);
    assert!(w.set_gate(inner[1], inner[2], false));
    assert_eq!(w.tick().pressure, 0);
    assert!(w.set_gate(path[2], path[3], true));
    assert!(w.tick().pressure > 0);
    assert_eq!(w.inventory(), mass);
    assert!(w.add_pipe(&[[14, 17, 8], [15, 17, 8]]));
    assert!(!w.add_pipe(&[path[2], path[3]]));
}

#[test]
fn automatic_survey_joins_separate_arms_at_a_common_shaft() {
    let path = [[1, 1, 8], [2, 1, 8], [3, 1, 8], [4, 1, 8], [5, 1, 8]];
    let mut w = gallery(&path);
    w.set_open([3, 1, 7], true);
    let report = w.rebuild_passages([path[1], path[3]]);
    assert_eq!((report.pipes, report.networks), (0, 1));
    assert!(w.tick().pressure > 0);
    assert!(w.depth(path[4]).unwrap() > 1.);
    assert_eq!(w.rebuild_passages([path[1]]).pipes, 1);
    let before = w.depth(path[4]);
    w.tick();
    assert_eq!(w.depth(path[4]), before);
}

#[test]
fn neighbouring_shafts_cannot_shortcut_a_sealed_u_bend() {
    let path = [
        [3, 1, 8],
        [3, 2, 8],
        [3, 3, 8],
        [4, 3, 8],
        [4, 2, 8],
        [4, 1, 8],
    ];
    let mut w = gallery(&path);
    // Keep the bottom faces of the shafts open, but close the two lanes
    // of the buried U. Local flow between the risers is accounted separately.
    for z in 4..8 {
        assert!(w.set_gate([3, 1, z], [4, 1, z], false));
    }
    assert!(w.set_gate(path[1], path[4], false));
    assert!(w.set_gate(path[2], path[3], false));
    assert_eq!(w.rebuild_passages(path).networks, 1);
    assert_eq!(w.tick().pressure, 0);
    assert!(w.set_gate(path[2], path[3], true));
    assert!(w.tick().pressure > 0);
}

#[test]
fn over_budget_or_reserved_galleries_report_skips_without_claiming_a_pipe() {
    let mut w = FluidWorld::default();
    for x in 0..=16 {
        for p in [[x, 1, 8], [x, 2, 8], [x, 2, 7]] {
            w.set_open(p, true);
        }
    }
    let report = w.rebuild_passages((0..=16).map(|x| [x, 1, 8]));
    assert_eq!((report.pipes, report.networks, report.skipped), (0, 0, 1));
    assert_eq!(w.rebuild_passages((0..16).map(|x| [x, 1, 8])).networks, 1);
    w.rebuild_passages([]);
    assert!(w.add_pressure_network([0, 1, 8], [1, 1, 8], &[[0, 1, 8], [1, 1, 8]]));
    assert_eq!(w.rebuild_passages((0..16).map(|x| [x, 1, 8])).skipped, 1);
    let mut w = gallery(&WINDING);
    let side = [17, 13, 8];
    w.set_open(side, true);
    let long = (18..=400).map(|x| [x, 13, 8]);
    for p in long.clone() {
        w.set_open(p, true);
    }
    let report = w.rebuild_passages(WINDING.into_iter().chain([side]).chain(long));
    assert_eq!((report.networks, report.skipped), (0, 1));
    assert_eq!(w.rebuild_passages(WINDING).networks, 1);
}
