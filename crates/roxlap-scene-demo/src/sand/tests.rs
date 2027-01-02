use super::*;
const LO: [i32; 2] = [-42, -36];
const DIMS: [u16; 2] = [84, 92];
const W: usize = 168;

#[test]
fn tiny_changes_in_fill_do_not_toggle_the_shadow_caster() {
    let mut scene = Scene::new();
    let mut s = Surface::new(&mut scene, LO, DIMS, 180, 4);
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
    let mut s = Surface::new(&mut scene, LO, DIMS, 180, 4);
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
fn the_visible_grid_and_dust_follow_the_old_top_at_the_same_world_position() {
    let mut scene = Scene::new();
    let mut s = Surface::new(&mut scene, LO, DIMS, 180, 4);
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
    let mut s = Surface::new(&mut scene, LO, DIMS, 180, 4);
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
    let mut s = Surface::new(&mut scene, LO, DIMS, 180, 4);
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
    spans.clear();
    insert(&mut spans, 9, 13, u64::MAX);
    assert_eq!(spans.len(), 1);
    assert_eq!((spans[0].z0, spans[0].z1), (16, 79));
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
    let mut s = Surface::new(&mut scene, LO, DIMS, 180, 4);
    let mut d = Drift::new(LO, DIMS);
    d.pour([LO[0], LO[1], -1], FULL);
    s.sync(&mut scene, &d);
    let grid = scene.grid(s.id).unwrap();
    assert_eq!(grid.chunk_count(), 1);
    assert_eq!(grid.gpu_color_words_per_chunk, 131_072);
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

#[test]
#[should_panic(expected = "pitch")]
fn a_zero_pitch_cannot_represent_a_half_cell() {
    Surface::new(&mut Scene::new(), LO, DIMS, 180, 0);
}

#[test]
fn the_moving_skin_eases_at_quarter_pitch_but_the_shovel_hits_the_new_bed() {
    let mut scene = Scene::new();
    let mut s = Surface::new(&mut scene, [0; 2], [1, 1], 176, 8).with_motion(&mut scene);
    let mut d = Drift::new([0; 2], [1, 1]);
    let p = [0, 0, -1];
    d.pour(p, FULL);
    s.sync(&mut scene, &d);
    let support = s.id;
    let top = |scene: &Scene| {
        let (id, g) = scene.render_grids().next().unwrap();
        assert_ne!(id, support);
        assert_eq!(g.transform.voxel_world_size, 2.);
        (1..=128)
            .filter(|h| g.voxel_solid(IVec3::new(0, 0, 160 - h)))
            .count()
    };
    assert_eq!(
        scene.query_grids().map(|(id, _)| id).collect::<Vec<_>>(),
        [s.id]
    );
    assert_eq!(scene.render_grids().count(), 1);
    assert_eq!(top(&scene), 4);
    d.take(p, FULL);
    s.step(&mut scene, &d, &[], true);
    assert_eq!(s.masks(), [0; 4]);
    assert!((1..=4).contains(&top(&scene)));
    let mut last = 4;
    for _ in 0..40 {
        s.step(&mut scene, &d, &[], false);
        let now = top(&scene);
        assert!(now <= last && last - now <= 1);
        last = now;
    }
    assert_eq!(last, 0);
    d.pour(p, FULL);
    s.sync(&mut scene, &d);
    assert_eq!(top(&scene), 4);
    d.take(p, FULL);
    s.sync(&mut scene, &d);
    assert_eq!(top(&scene), 0);
}

#[test]
fn visual_sand_stays_on_both_sides_of_a_roof_and_inside_the_patch() {
    let mut scene = Scene::new();
    let mut s = Surface::new(&mut scene, [-1, 0], [2, 1], 180, 4).with_motion(&mut scene);
    let mut d = Drift::new([-1, 0], [2, 1]);
    d.wall([-1, 0, -5], true);
    for layer in [1, 2, 6, 7] {
        d.pour([-1, 0, -layer], FULL);
    }
    for layer in 1..=32 {
        d.pour([0, 0, -layer], FULL);
    }
    s.sync(&mut scene, &d);
    let (_, g) = scene.render_grids().next().unwrap();
    assert_eq!(
        g.transform,
        GridTransform::at_scale(DVec3::new(-4., 0., 20.), 1.)
    );
    for h in 1..=128 {
        for y in 0..4 {
            assert_eq!(
                g.voxel_solid(IVec3::new(3, y, 160 - h)),
                matches!(h,1..=8|21..=28)
            );
            assert!(g.voxel_solid(IVec3::new(4, y, 160 - h)));
        }
    }
}

#[test]
fn flights_interpolate_both_axes_keep_their_heading_and_expire() {
    use roxlap_fluids::granular::Transport;
    for (axis, sign) in [(0, -1), (1, 1)] {
        let mut scene = Scene::new();
        let mut s = Surface::new(&mut scene, [-8; 2], [16; 2], 180, 4).with_motion(&mut scene);
        let d = Drift::new([-8; 2], [16; 2]);
        s.sync(&mut scene, &d);
        let from = [0, 0, -1];
        let mut to = from;
        to[axis] = sign * 4;
        let hop = Transfer {
            from,
            to,
            amount: FULL,
            kind: Transport::Wind,
        };
        let batch = vec![hop; 3000];
        s.step(&mut scene, &d, &batch, true);
        for _ in 0..3 {
            s.step(&mut scene, &d, &[], false);
        }
        let frame = s.spray().clone();
        let positions = |f: &Spray, t| {
            let mut out = vec![];
            f.visit([1., -40., 170.], t, |p| out.push(p));
            out
        };
        let a = positions(&frame, 0.);
        let b = positions(&frame, 0.5);
        assert!(a.len() > 30 && a.len() <= 1500);
        let mut checked = 0;
        for g in &a {
            if let Some(q) = b.iter().find(|q| q.key == g.key) {
                let delta = (q.pose.pos[axis] - g.pose.pos[axis]) * sign as f32;
                assert!(delta > 0. && delta < 3.);
                assert!(g.pose.pos[2] < 180.);
                checked += 1;
            }
        }
        assert!(checked > 20);
        for _ in 0..24 {
            s.step(&mut scene, &d, &[], false);
        }
        assert!(s.spray().is_empty());
        assert_eq!(positions(&frame, 0.).len(), a.len());
        s.step(&mut scene, &d, &batch, true);
        s.sync(&mut scene, &d);
        assert!(s.spray().is_empty());
    }
}

#[test]
fn shovelling_one_bank_does_not_make_the_other_bank_jump() {
    use roxlap_fluids::granular::Transport;
    let mut scene = Scene::new();
    let mut s = Surface::new(&mut scene, [0; 2], [6, 1], 176, 8).with_motion(&mut scene);
    let mut d = Drift::new([0; 2], [6, 1]);
    let from = [0, 0, -1];
    let to = [1, 0, -1];
    let far = [5, 0, -1];
    d.pour(from, FULL);
    d.pour(far, FULL);
    s.sync(&mut scene, &d);
    d.take(from, FULL);
    d.pour(to, FULL);
    s.step(
        &mut scene,
        &d,
        &[Transfer {
            from,
            to,
            amount: FULL,
            kind: Transport::Wind,
        }],
        true,
    );
    d.take(far, FULL);
    s.edit(&mut scene, &d);
    let (_, g) = scene.render_grids().next().unwrap();
    assert!(g.voxel_solid(IVec3::new(1, 1, 157)));
    assert!(!g.voxel_solid(IVec3::new(21, 1, 159)));
    assert!(!s.spray().is_empty());
}

#[test]
fn the_display_patch_blends_a_diagonal_slope_and_leaves_the_opposite_bank_alone() {
    let mut scene = Scene::new();
    let mut s = Surface::new(&mut scene, [-2, -1], [4, 3], 180, 4).with_motion(&mut scene);
    let mut d = Drift::new([-2, -1], [4, 3]);
    for (i, height) in [5, 10, 16, 2, 10, 13, 15, 3, 14, 17, 17, 2]
        .into_iter()
        .enumerate()
    {
        let mut left = height * FULL / 8;
        for z in 1..=3 {
            left -= d.pour([i as i32 % 4 - 2, i as i32 / 4 - 1, -z], left);
        }
    }
    s.sync(&mut scene, &d);
    let rows = |s: &Scene| {
        let (_, g) = s.render_grids().next().unwrap();
        (0..12)
            .map(|y| {
                (0..16)
                    .map(|x| {
                        let h = (1..=12)
                            .filter(|h| g.voxel_solid(IVec3::new(x, y, 160 - h)))
                            .count();
                        char::from_digit(h as u32, 16).unwrap()
                    })
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
    };
    let initial = rows(&scene);
    d.take([-1, 0, -2], FULL);
    s.edit(&mut scene, &d);
    let edited = rows(&scene);
    s.sync(&mut scene, &d);
    assert_eq!(edited, rows(&scene));
    assert_ne!(initial, edited);
    assert_eq!(
        initial,
        [
            "3333555677762211",
            "3333455677763211",
            "3334555677763211",
            "3344556677763211",
            "5555666777763222",
            "5555666777764222",
            "5556677777754222",
            "5666777777763222",
            "7777788888872111",
            "7777888888881111",
            "7777888888881111",
            "7777888888881111"
        ]
    );
}

#[test]
fn a_mixed_gust_has_stable_grain_and_streak_poses_at_subticks() {
    use roxlap_fluids::granular::Transport;
    let mut spray = Spray::default();
    let mut moves = Vec::new();
    for x in -18..=18 {
        for y in -12..=12 {
            let from = [x, y, -3];
            let (kind, to) = match (x + 2 * y + 43) % 4 {
                0 => (Transport::Wind, [x + 1, y, -3]),
                1 => (Transport::Slide, [x, y - 1, -3]),
                2 => (Transport::Wind, [x - 4, y, -1]),
                _ => (Transport::Fall, [x, y, -2]),
            };
            moves.push(Transfer {
                from,
                to,
                kind,
                amount: FULL * ((x + 19) as u32) / 37,
            });
        }
    }
    spray.step(&moves, 8, 176);
    let mut frames = vec![];
    for _ in 0..16 {
        let mut counts = [0; 2];
        // Quantize the drawing commands instead of comparing driver-specific
        // image bytes. This includes grain orientation and the opacity ramp.
        let mut swatch = 0_u64;
        spray.visit([12., -47., 90.], 0.375, |g| {
            counts[usize::from(g.alpha < 255)] += 1;
            let p = g.pose;
            assert!(g.alpha > 0);
            for v in [p.pos, p.right, p.up, p.forward].into_iter().flatten() {
                assert!(v.is_finite());
                swatch = swatch.rotate_left(7) ^ u64::from((v * 256.).round() as i32 as u32);
            }
            swatch = swatch.wrapping_mul(31) ^ u64::from(g.alpha);
        });
        frames.push((counts, swatch));
        spray.step(&[], 8, 176);
    }
    assert!(spray.is_empty());
    assert_eq!(
        frames,
        vec![
            ([11, 4], 0xee86_a108_d245_603b),
            ([89, 28], 0xdb53_8906_4c97_ed29),
            ([227, 61], 0x75f9_4dc2_64f3_f884),
            ([323, 96], 0x11fe_635c_558f_0c82),
            ([352, 98], 0x26cb_6832_1b79_8ae0),
            ([321, 84], 0x6f94_ca8a_5167_a3c6),
            ([268, 72], 0xb74e_e546_40a4_50db),
            ([223, 58], 0xfb3e_766b_2495_1460),
            ([184, 48], 0x5d6e_0189_8a58_2e05),
            ([150, 40], 0xf790_b288_0246_6f01),
            ([111, 22], 0x1b6f_dfc1_17dd_6d25),
            ([72, 14], 0xe0d5_88f7_3386_b9b6),
            ([34, 0], 0xb51d_5c20_5e7c_a29f),
            ([13, 0], 0x2165_bba1_9b57_fd03),
            ([5, 0], 0x3994_c3ab_e1f9_73a4),
            ([0, 0], 0)
        ]
    );
}

#[test]
fn moving_across_a_chunk_border_flushes_each_changed_chunk_once() {
    let mut scene = Scene::new();
    let mut bed = Drift::new([0; 2], [64, 34]);
    let mut s = Surface::new(&mut scene, [0; 2], [64, 34], 176, 8).with_motion(&mut scene);
    for x in 30..=33 {
        bed.pour([x, 32, -1], FULL);
    }
    s.sync(&mut scene, &bed);
    let versions = |scene: &Scene| {
        let (_, g) = scene.render_grids().next().unwrap();
        [0, 1].map(|x| g.chunk_version(IVec3::new(x, 1, 0)))
    };
    let old = versions(&scene);
    for x in [30, 33] {
        bed.take([x, 32, -1], FULL);
    }
    for x in [31, 32] {
        bed.pour([x, 32, -2], FULL);
    }
    s.edit(&mut scene, &bed);
    assert_eq!(versions(&scene), old.map(|n| n + 1));
    let (_, g) = scene.render_grids().next().unwrap();
    for x in 120..136 {
        for y in 128..132 {
            assert_eq!(
                g.voxel_solid(IVec3::new(x, y, 155)),
                (124..132).contains(&x)
            );
        }
    }
}

#[test]
fn the_visible_front_advances_between_walkable_publications() {
    use roxlap_fluids::granular::Transport;
    let mut scene = Scene::new();
    let mut s = Surface::new(&mut scene, [0; 2], [2, 1], 176, 8).with_motion(&mut scene);
    let mut d = Drift::new([0; 2], [2, 1]);
    let from = [0, 0, -1];
    let to = [1, 0, -1];
    d.pour(from, FULL);
    s.sync(&mut scene, &d);
    let old = s.masks().to_vec();
    d.take(from, FULL);
    d.pour(to, FULL);
    s.step(
        &mut scene,
        &d,
        &[Transfer {
            from,
            to,
            amount: FULL,
            kind: Transport::Wind,
        }],
        false,
    );
    assert_eq!(s.masks(), old);
    let (_, g) = scene.render_grids().next().unwrap();
    assert!(g.voxel_solid(IVec3::new(4, 0, 159)));
    s.step(&mut scene, &d, &[], true);
    assert_ne!(s.masks(), old);
}

#[test]
fn a_new_bank_publishes_only_the_dirty_chunk_and_its_exposed_faces() {
    use roxlap_scene::DirtyExtent;
    let mut scene = Scene::new();
    let mut s = Surface::new(&mut scene, [0; 2], [64, 64], 180, 4).with_motion(&mut scene);
    let mut d = Drift::new([0; 2], [64, 64]);
    d.pour([37, 43, -1], FULL);
    s.sync(&mut scene, &d);
    let (_, g) = scene.render_grids_mut().next().unwrap();
    assert_eq!(g.chunk_count(), 1);
    let key = IVec3::new(1, 1, 0);
    assert_eq!(
        g.take_chunk_dirty(key),
        Some(DirtyExtent::Bbox(
            IVec3::new(19, 43, 156),
            IVec3::new(24, 48, 160)
        ))
    );
    for x in 148..152 {
        for y in 172..176 {
            let at = (156..160)
                .map(|z| IVec3::new(x, y, z))
                .find(|&at| g.voxel_solid(at))
                .unwrap();
            assert_eq!(g.voxel_color(at), Some(skin::tint(at)));
        }
    }
}
