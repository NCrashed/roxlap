use super::*;

#[test]
fn tiny_changes_in_fill_do_not_toggle_the_shadow_caster() {
    let mut scene = Scene::new();
    let mut s = Surface::new(&mut scene);
    let mut d = Drift::new(LO, DIMS);
    let p = [0, 0, -2];
    let i = (-LO[0]) as usize * 2 + W * (-LO[1]) as usize * 2;
    d.pour([0, 0, -1], FULL);
    d.pour(p, FULL / 4 - 1);
    s.sync(&mut scene, &d);
    assert_eq!(s.old[i], 3);
    for _ in 0..6 {
        d.pour(p, 2);
        s.sync(&mut scene, &d);
        assert_eq!(s.old[i], 3);
        d.take(p, 2);
        s.sync(&mut scene, &d);
        assert!(s.lifted.is_empty());
    }
    d.pour(p, FULL / 4 + 1);
    s.sync(&mut scene, &d);
    assert_eq!(s.old[i], 7);
    d.take(p, FULL / 4 + 1);
    s.sync(&mut scene, &d);
    assert_eq!(s.old[i], 7);
    d.take(p, FULL);
    s.sync(&mut scene, &d);
    assert_eq!(s.old[i], 3);
}

#[test]
fn a_real_gap_in_a_drift_stays_open_even_with_sand_above_it() {
    let mut scene = Scene::new();
    let mut s = Surface::new(&mut scene);
    let mut d = Drift::new(LO, DIMS);
    for h in 1..=32 {
        d.pour([LO[0], LO[1], -h], FULL);
    }
    s.sync(&mut scene, &d);
    assert_eq!(s.old[0], u64::MAX);
    d.take([LO[0], LO[1], -2], FULL);
    s.sync(&mut scene, &d);
    assert_eq!(s.old[0], u64::MAX ^ 0b1100);
    d.take([LO[0], LO[1], -1], FULL);
    s.sync(&mut scene, &d);
    assert_eq!(s.old[0], u64::MAX ^ 0b1111);
}

#[test]
fn moving_sand_does_not_redraw_the_whole_dune_each_gust() {
    let mut scene = Scene::new();
    let mut s = Surface::new(&mut scene);
    let mut p = Plot::new();
    p.wind = -1;
    let mut changes = 0;
    for t in 0..140 {
        p.step();
        s.raster(&p.sand);
        if t >= 100 {
            // The yard ahead of the house, across 13 gusts.
            changes += s
                .old
                .iter()
                .zip(&s.next)
                .skip(80 * W)
                .filter(|(a, b)| a != b)
                .count();
        }
        std::mem::swap(&mut s.old, &mut s.next);
    }
    assert!(
        (1000..40000).contains(&changes),
        "{changes} changed columns"
    );
}

#[test]
fn the_visible_grid_and_dust_follow_the_old_top_at_the_same_world_position() {
    let mut scene = Scene::new();
    let mut s = Surface::new(&mut scene);
    let mut d = Drift::new(LO, DIMS);
    s.sync(&mut scene, &d);
    assert!(s.lifted.is_empty());
    assert_eq!(
        scene.grid(s.id).unwrap().transform,
        GridTransform::at_scale(DVec3::new(-168., -144., 20.), 2.)
    );
    for h in 1..=3 {
        d.pour([3, 5, -h], FULL);
    }
    s.sync(&mut scene, &d);
    let id = s.id;
    let check = |scene: &Scene, layers: i32| {
        let grid = scene.grid(id).unwrap();
        for x in 90..92 {
            for y in 82..84 {
                for h in 0..=7 {
                    assert_eq!(
                        grid.voxel_solid(IVec3::new(x, y, BASE - h)),
                        (1..=layers).contains(&h)
                    );
                }
            }
        }
    };
    check(&scene, 6);
    assert!(s.lifted.is_empty());
    d.take([3, 5, -3], FULL);
    s.sync(&mut scene, &d);
    check(&scene, 4);
    assert_eq!(
        s.lifted,
        [
            [13., 21., 166.],
            [15., 21., 166.],
            [13., 23., 166.],
            [15., 23., 166.]
        ]
    );
    d.take([3, 5, -1], FULL);
    s.sync(&mut scene, &d);
    assert!(s.lifted.is_empty());
}

#[test]
fn the_last_trace_of_grain_clears_and_smoothing_stops_at_a_cliff() {
    let mut scene = Scene::new();
    let mut s = Surface::new(&mut scene);
    let mut d = Drift::new(LO, DIMS);
    let x = LO[0] + i32::from(DIMS[0]) - 1;
    let y = LO[1] + 2;
    let i = W * 4 + W - 2;
    for h in 1..=2 {
        d.pour([x, y, -h], FULL);
    }
    d.pour([x, y, -3], FULL / 2);
    for [u, v] in [[x - 1, y], [x, y - 1], [x, y + 1]] {
        d.pour([u, v, -1], FULL);
    }
    s.raster(&d);
    assert_eq!(
        [s.next[i], s.next[i + 1], s.next[i + W], s.next[i + W + 1]],
        [0b111, 0b1111, 0b111, 0b1111]
    );
    d.pour([x, y, -3], 1);
    s.raster(&d);
    assert_eq!(s.next[i], 0b11111);
    d.pour([0, 0, -1], FULL);
    s.sync(&mut scene, &d);
    d.take([0, 0, -1], FULL - 1);
    s.sync(&mut scene, &d);
    assert!(
        !scene
            .grid(s.id)
            .unwrap()
            .voxel_solid(IVec3::new(84, 72, BASE - 1))
    );
}

#[test]
fn the_east_edge_never_reads_the_west_edge_of_the_next_row() {
    let mut scene = Scene::new();
    let mut s = Surface::new(&mut scene);
    let mut d = Drift::new(LO, DIMS);
    let edge = LO[0] + i32::from(DIMS[0]) - 1;
    let row = LO[1] + 1;
    for h in 1..=2 {
        d.pour([edge, row, -h], FULL);
    }
    d.pour([edge, row, -3], FULL / 2);
    d.pour([LO[0], row + 1, -1], FULL);
    s.raster(&d);
    let east = 3 * W - 1;
    assert_eq!(s.next[east], 0b11111);
    d.pour([edge - 1, row, -1], FULL);
    s.raster(&d);
    assert_eq!(s.next[east - 1], 0b1111);
    assert_eq!(s.next[east], 0b11111);
    let middle = LO[0] + 3;
    d.pour([middle, row, -1], FULL);
    d.pour([middle + 1, row, -1], 1);
    s.raster(&d);
    assert_eq!(s.next[2 * W + 7], 1);
}

#[test]
fn the_roof_and_floor_keep_their_own_bands_when_published_together() {
    let mut spans = Vec::new();
    insert(&mut spans, 9, 13, 0b11 | (0b11 << 26));
    let runs = spans.iter().map(|s| (s.z0, s.z1)).collect::<Vec<_>>();
    assert_eq!(runs, [(78, 79), (52, 53)]);
    // Reference swatches in grid space keep the ripple and fleck
    // pattern registered as wind uncovers the lower course.
    let swatch = |z| {
        (13..47)
            .map(|y| match shade(IVec3::new(9, y, z)).0 {
                0x80ff_d17b => 'L',
                0x80d7_782f => 'D',
                0x80e3_8636 => 'r',
                0x80ff_b64e => 'y',
                0x80f2_9c40 => '.',
                _ => panic!("unknown sand colour"),
            })
            .collect::<String>()
    };
    assert_eq!(swatch(79), "y....L.D......rrrrrryy..........rr");
    assert_eq!(swatch(52), "rrry...............LrDrry.........");
}

#[test]
fn one_loaded_corner_reserves_room_for_the_entire_drift() {
    let mut scene = Scene::new();
    let mut s = Surface::new(&mut scene);
    let mut d = Drift::new(LO, DIMS);
    d.pour([LO[0], LO[1], -1], FULL);
    s.sync(&mut scene, &d);
    let grid = scene.grid(s.id).unwrap();
    assert_eq!(grid.chunk_count(), 1);
    let region = grid
        .gpu_residency_hint
        .expect("reserve room for the moving dune");
    assert_eq!(region, ([0; 3], [2, 2, 1]));

    // The dune can reach the opposite corner without changing the pool.
    let far = [
        LO[0] + i32::from(DIMS[0]) - 1,
        LO[1] + i32::from(DIMS[1]) - 1,
        -32,
    ];
    d.pour(far, FULL);
    s.sync(&mut scene, &d);
    let grid = scene.grid(s.id).unwrap();
    assert_eq!(grid.gpu_residency_hint, Some(region));
    assert!(grid.has_chunk(IVec3::new(1, 1, 0)));
}
