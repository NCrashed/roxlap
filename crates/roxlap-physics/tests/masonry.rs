//! Structural contacts are inferred from the voxel shape alone.
use glam::IVec3;
use roxlap_physics::{Masonry, MasonryMaterial};

const STONE: MasonryMaterial = MasonryMaterial {
    mass_kg: 1.,
    compression_n: 100.,
    tension_n: 10.,
};

fn solve(points: Vec<IVec3>) -> Masonry {
    Masonry::solve(points.into_iter().map(|p| (p, STONE)), |p| p.z == 1).unwrap()
}

fn at(x: i32, z: i32) -> IVec3 {
    IVec3::new(x, 0, z)
}

#[test]
fn two_contacts_take_the_weight_until_one_side_is_cut() {
    let deck = || (-3..=3).map(|x| at(x, -1)).collect::<Vec<_>>();
    let mut left = deck();
    left.extend([at(-3, 0), at(-2, 0), at(-3, 1), at(-2, 1)]);
    let mut both = left.clone();
    both.extend([at(2, 0), at(3, 0), at(2, 1), at(3, 1)]);
    let intact = solve(both);
    assert!(intact.loose().is_empty());
    let feet = intact
        .bearings()
        .iter()
        .filter(|b| b.peak.z == 0)
        .collect::<Vec<_>>();
    assert_eq!(feet.len(), 2);
    for foot in feet {
        assert!((foot.force_n - 5.5 * 9.81).abs() < 1e-9);
        assert!(foot.utilization < 1.);
    }
    let cut = solve(left);
    let joint = cut.bearings().iter().find(|b| b.peak.z == -1).unwrap();
    assert!(joint.utilization > 1.);
    assert_eq!(joint.peak, at(-3, -1));
    assert!(joint.tension);
    let unsupported = solve(deck());
    assert_eq!(unsupported.loose().len(), 7);
}

#[test]
fn same_area_off_centre_is_weaker_and_material_can_reinforce_it() {
    let shape = |x: i32| {
        let mut points = (-2..=2).map(|x| at(x, -1)).collect::<Vec<_>>();
        for z in 0..=1 {
            points.extend((x..=x + 2).map(|x| at(x, z)));
        }
        points
    };
    let peak = |m: &Masonry| {
        m.bearings()
            .iter()
            .map(|b| b.utilization)
            .fold(0., f64::max)
    };
    let centered = solve(shape(-1));
    let offset = solve(shape(0));
    assert!(peak(&offset) > peak(&centered) * 2.);
    let strong = MasonryMaterial {
        compression_n: 1000.,
        tension_n: 100.,
        ..STONE
    };
    let reinforced =
        Masonry::solve(shape(0).into_iter().map(|p| (p, strong)), |p| p.z == 1).unwrap();
    assert!((peak(&reinforced) * 10. - peak(&offset)).abs() < 1e-10);
}

#[test]
fn diagonal_neighbours_and_hanging_sections_are_not_mortar_bonds() {
    let m = solve(vec![at(0, 1), at(0, 0), at(1, -1), at(0, -1), at(2, 0)]);
    assert_eq!(m.loose(), &[at(2, 0)]);
    assert!(m.bearings().iter().any(|b| b.peak == at(0, 0)));
}

#[test]
fn rejects_duplicate_voxels_bad_materials_and_overflow() {
    let v = at(0, 0);
    let a = (v, STONE);
    assert!(Masonry::solve([a, a], |_| true).is_err());
    for x in [0., -1., f64::NAN, f64::INFINITY] {
        for m in [
            MasonryMaterial {
                mass_kg: x,
                ..STONE
            },
            MasonryMaterial {
                compression_n: x,
                ..STONE
            },
            MasonryMaterial {
                tension_n: x,
                ..STONE
            },
        ] {
            assert!(Masonry::solve([(v, m)], |_| false).is_err());
        }
        assert!(Masonry::default().step(x).is_err());
    }
    assert!(
        Masonry::solve(
            [
                (
                    v,
                    MasonryMaterial {
                        mass_kg: f64::MAX,
                        ..STONE
                    }
                ),
                (at(0, 1), STONE)
            ],
            |p| p.z == 1
        )
        .is_err()
    );
    assert!(solve(vec![]).bearings().is_empty());
}

#[test]
fn cracks_follow_the_weaker_side_of_the_joint_and_stop_on_relief() {
    let weak = MasonryMaterial {
        compression_n: 9.81 / 2.,
        ..STONE
    };
    let bearing =
        |top, bottom| Masonry::solve([(at(0, 0), top), (at(0, 1), bottom)], |p| p.z == 1).unwrap();
    let mut m = bearing(STONE, weak);
    assert_eq!(m.bearings()[0].utilization, 2.);
    m.step(2. * roxlap_physics::DT).unwrap();
    assert_eq!(m.bearings()[0].damage(), 0.5);
    let mut changed = bearing(weak, STONE);
    changed.resume(&m);
    changed.step(2. * roxlap_physics::DT).unwrap();
    assert_eq!(changed.bearings()[0].damage(), 1.);
    assert_eq!(
        changed.bearings()[0].crack().collect::<Vec<_>>(),
        [at(0, 0)]
    );
    let rated = MasonryMaterial {
        compression_n: 9.81,
        ..STONE
    };
    let mut safe = bearing(STONE, rated);
    safe.resume(&changed);
    assert_eq!(safe.bearings()[0].damage(), 0.);
}

#[test]
fn rotating_an_asymmetric_footprint_and_reversing_input_preserves_stress() {
    let mut shape = vec![];
    for z in [0, 1] {
        for (x, y) in [(0, 0), (1, 0), (0, 1), (0, 2)] {
            shape.push(IVec3::new(x, y, z));
        }
    }
    shape.extend((-4..=1).map(|x| at(x, -1)));
    let rotated = shape
        .iter()
        .rev()
        .map(|p| IVec3::new(1_000_000 - p.y, p.x - 7, p.z))
        .collect();
    let a = solve(shape);
    let b = solve(rotated);
    assert_eq!(a.bearings().len(), 2);
    for (a, b) in a.bearings().iter().zip(b.bearings()) {
        assert!((a.utilization - b.utilization).abs() < 1e-10);
        assert_eq!(a.tension, b.tension);
        assert!((a.force_n - b.force_n).abs() < 1e-10);
    }
}

#[test]
fn one_cell_wide_support_conserves_bending_moment_down_the_stack() {
    let m = solve(vec![at(0, 1), at(0, 0), at(0, -1), at(1, -1)]);
    let top = &m.bearings()[0];
    let foot = &m.bearings()[1];
    // M = 9.81 N voxels. Stress at the outer fibre is F/A - 6M.
    assert!((top.utilization - 4. * 9.81 / 10.).abs() < 1e-10);
    assert!((foot.utilization - 3. * 9.81 / 10.).abs() < 1e-10);
    assert!(foot.tension);
}

#[test]
fn an_l_shaped_footprint_couples_the_two_bending_axes() {
    // At the three face centres the second moment matrix has diagonal
    // 11/12 and cross term -1/3. One extra mass rests on the long arm.
    let m = MasonryMaterial {
        tension_n: 100.,
        ..STONE
    };
    let mut cells = vec![(at(2, -1), m)];
    for z in -1..=1 {
        for p in [at(0, z), at(1, z), IVec3::new(0, 1, z)] {
            cells.push((p, m));
        }
    }
    let report = Masonry::solve(cells, |p| p.z == 1).unwrap();
    let top = &report.bearings()[0];
    assert_eq!(top.peak, at(1, -1));
    assert!(!top.tension);
    let load = |b: &roxlap_physics::Bearing| b.utilization * 100. / 9.81;
    assert!((load(top) - 128. / 35.).abs() < 1e-10);
    // The next layer adds three unit weights centred on the same footprint.
    assert!((load(&report.bearings()[1]) - load(top) - 1.).abs() < 1e-10);
}

#[test]
fn an_authored_anchor_can_hold_a_floating_platform_in_the_same_scene() {
    let tower = [at(0, 0), at(0, 1)];
    let platform = [at(7, 0), at(8, 0), at(8, -1)];
    let cells = tower.into_iter().chain(platform).map(|p| (p, STONE));
    let free = Masonry::solve(cells.clone(), |p| p.z == 1).unwrap();
    assert_eq!(free.loose().len(), 3);
    let held = Masonry::solve(cells, |p| p.z == 1 || p == at(7, 0)).unwrap();
    assert!(held.loose().is_empty());
    assert_eq!(held.bearings().len(), 2);
    assert_eq!(held.bearings()[0].peak, at(8, -1));
}

#[test]
fn live_load_moves_between_bearings_and_unloading_restores_dead_weight() {
    let deck = (-3..=3).map(|x| at(x, -1));
    let mut m = solve(
        deck.chain([at(-3, 0), at(-3, 1), at(3, 0), at(3, 1)])
            .collect(),
    );
    let left = |m: &Masonry| {
        m.bearings()
            .iter()
            .find(|b| b.peak == at(-3, 0))
            .unwrap()
            .force_n
    };
    let rest = left(&m);
    assert_eq!(m.live_load_n(), 0.);
    m.set_loads([(at(-3, -1), 200.), (at(40, 0), 300.)])
        .unwrap();
    assert_eq!(m.live_load_n(), 200.);
    assert!(left(&m) > rest + 190.);
    assert!((m.bearings()[0].force_n - 7. * 9.81 - 200.).abs() < 1e-8);
    m.step(0.5).unwrap();
    let damage = m.bearings()[0].damage();
    assert!(damage > 0.);
    m.set_loads([(at(-3, -1), 200.)]).unwrap();
    assert_eq!(damage, m.bearings()[0].damage());
    assert!(m.set_loads([(at(-3, -1), f64::NAN)]).is_err());
    assert_eq!(m.live_load_n(), 200.);
    assert!(left(&m) > rest + 190.);
    m.set_loads([(at(3, -1), 200.)]).unwrap();
    assert!((left(&m) - rest).abs() < 3.);
    m.set_loads([]).unwrap();
    assert_eq!(m.live_load_n(), 0.);
    assert!((left(&m) - rest).abs() < 1e-8);
    assert!(m.bearings().iter().all(|b| b.damage() == 0.));
}

#[test]
fn live_load_ignores_foundations_and_loose_cells_and_rejects_overflow() {
    let mut m = solve(vec![at(0, 0), at(0, 1), at(4, 0)]);
    m.set_loads([
        (at(0, 0), 10.),
        (at(0, 0), 15.),
        (at(0, 1), 99.),
        (at(4, 0), 77.),
    ])
    .unwrap();
    assert_eq!(m.live_load_n(), 25.);
    let force = m.bearings()[0].force_n;
    for invalid in [-1., f64::INFINITY, f64::MAX] {
        assert!(
            m.set_loads([(at(0, 0), invalid), (at(0, 0), invalid)])
                .is_err()
        );
        assert_eq!(m.live_load_n(), 25.);
        assert_eq!(m.bearings()[0].force_n, force);
    }
    m.set_loads([(at(0, 0), 8.)]).unwrap();
    assert!((m.bearings()[0].force_n - 17.81).abs() < 1e-8);
}

#[test]
fn floor_contacts_follow_a_moving_weight_and_keep_the_same_mass_across_stories() {
    let mut m = solve(
        (-2..=1)
            .flat_map(|z| (-4..=4).map(move |x| at(x, z)))
            .collect(),
    );
    for x in [-4, 4, -4] {
        m.set_loads([(at(x, -2), 100.)]).unwrap();
        for (i, b) in m.bearings().iter().enumerate() {
            assert_eq!(b.contacts().len(), 9);
            assert_eq!(b.contacts()[0], b.peak);
            assert_eq!(b.peak.x, if b.tension { -x } else { x });
            assert!((b.force_n - (100. + 9. * 9.81 * (i + 1) as f64)).abs() < 1e-8);
        }
    }
}

#[test]
fn sparse_and_compact_masonry_preserve_disconnected_stacks_at_coordinate_limits() {
    for xs in [[-2, 2], [i32::MIN, i32::MAX]] {
        let mut m = solve(xs.into_iter().flat_map(|x| [at(x, 0), at(x, 1)]).collect());
        m.set_loads([(at(xs[0], 0), 60.)]).unwrap();
        assert_eq!(m.bearings().len(), 2);
        let b = m.bearings().iter().find(|b| b.peak.x == xs[0]).unwrap();
        assert!((b.force_n - 69.81).abs() < 1e-9);
        assert!(m.loose().is_empty());
    }
}

#[test]
fn deferred_voxel_sampling_runs_on_the_world_worker() {
    let main_thread = std::thread::current().id();
    let mut task = Masonry::prepare_with(move || {
        assert_ne!(std::thread::current().id(), main_thread);
        Ok(solve(vec![at(0, 0), at(0, 1)]))
    });
    let mut world = roxlap_physics::PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let start = std::time::Instant::now();
    loop {
        if let Some(model) = task.poll(&mut world).unwrap() {
            assert_eq!(model.bearings().len(), 1);
            break;
        }
        assert!(start.elapsed().as_secs() < 5);
        std::thread::yield_now();
    }
}

#[test]
fn weak_interior_face_can_fail_before_the_corners_of_a_square_support() {
    let center = IVec3::ZERO;
    let weak = MasonryMaterial {
        compression_n: 4.,
        ..STONE
    };
    let cells = (-2..=2).flat_map(|x| {
        (-2..=2).flat_map(move |y| {
            [0, 1].map(move |z| {
                let p = IVec3::new(x, y, z);
                (p, if p == center { weak } else { STONE })
            })
        })
    });
    let m = Masonry::solve(cells, |p| p.z == 1).unwrap();
    let b = &m.bearings()[0];
    assert_eq!(b.peak, center);
    assert_eq!(b.contacts()[0], center);
    assert!(b.utilization > 2.);
}

#[test]
fn checkpoint_keeps_partial_overload_when_the_live_load_is_gone() {
    use roxlap_physics::checkpoint::{Reader, Writer};
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("masonry");
    let geometry = || solve(vec![at(0, 0), at(0, 1), at(1, 0), at(1, 1)]);
    let mut before = geometry();
    before.set_loads([(at(1, 0), 150.)]).unwrap();
    before.step(0.5).unwrap();
    let joint = &before.bearings()[0];
    assert!(joint.damage() > 0. && joint.damage() < 1.);
    let mut out = Writer::create(&path).unwrap();
    before.save_damage(&mut out).unwrap();
    out.commit().unwrap();
    let mut after = geometry();
    let mut input = Reader::open(&path).unwrap();
    after.load_damage(&mut input).unwrap();
    input.finish().unwrap();
    assert_eq!(after.bearings()[0].damage(), joint.damage());
    assert_eq!(after.live_load_n(), 0.);
}

#[test]
fn horizontal_blow_bends_the_post_and_a_force_couple_twists_it() {
    use glam::DVec3;
    let mut m = solve(
        (-2..=1)
            .flat_map(|z| (-1..=1).map(move |x| at(x, z)))
            .collect(),
    );
    let original = m.bearings()[2].utilization;
    m.set_forces([(at(0, -2), DVec3::X * 15.)]).unwrap();
    let top = &m.bearings()[0];
    let bottom = &m.bearings()[2];
    assert_eq!(bottom.shear_n, glam::DVec2::X * 15.);
    assert!(bottom.utilization > top.utilization);
    assert!(bottom.utilization > original);
    m.set_forces([(at(1, -2), DVec3::Y * 25.), (at(-1, -2), -DVec3::Y * 25.)])
        .unwrap();
    for b in m.bearings() {
        assert_eq!(b.shear_n, glam::DVec2::ZERO);
        assert!((b.torque_n_voxels - 50.).abs() < 1e-8);
        assert!(b.utilization > 1.);
        assert_eq!(b.peak.x.abs(), 1);
        assert!(b.shear_at(b.peak).y * f64::from(b.peak.x) > 0.);
    }
    assert!(m.set_forces([(at(1, -2), DVec3::NAN)]).is_err());
    assert_eq!(m.bearings()[2].torque_n_voxels, 50.);
    m.set_loads([]).unwrap();
    assert_eq!(m.bearings()[2].utilization, original);
}

#[test]
fn arch_thrust_balances_at_both_springings_and_responds_to_the_live_load() {
    use roxlap_physics::Arch;
    let cells = (-3..=3)
        .map(|x| at(x, -1))
        .chain([-3, 3].into_iter().flat_map(|x| [at(x, 0), at(x, 1)]));
    let arch = Arch {
        crown: at(0, -1),
        span: 6.,
        rise: 3.,
    };
    let mut m =
        Masonry::solve_with_arch(cells.clone().map(|p| (p, STONE)), |p| p.z == 1, arch).unwrap();
    let verify = |m: &Masonry, w: f64| {
        let feet: Vec<_> = m.bearings().iter().filter(|b| b.peak.z == 0).collect();
        assert_eq!(feet.len(), 2);
        for b in feet {
            let thrust = w * 6. / (8. * 3.);
            assert!((b.shear_n.x - thrust * f64::from(b.peak.x.signum())).abs() < 1e-8);
            assert!(b.shear_n.y.abs() < 1e-8);
        }
    };
    verify(&m, 7. * 9.81);
    m.set_loads([(at(0, -1), 20.)]).unwrap();
    verify(&m, 7. * 9.81 + 20.);
    let broken = Masonry::solve_with_arch(
        cells.filter(|p| p.z < 0 || p.x < 0).map(|p| (p, STONE)),
        |p| p.z == 1,
        arch,
    )
    .unwrap();
    assert!(
        broken
            .bearings()
            .iter()
            .all(|b| b.shear_n == glam::DVec2::ZERO)
    );
}

#[test]
fn arch_load_excludes_the_wall_outside_the_opening() {
    let wall = (-10_i32..=10)
        .flat_map(|x| (-1..=if x.abs() < 3 { -1 } else { 1 }).map(move |z| (at(x, z), STONE)));
    let arch = roxlap_physics::Arch {
        crown: at(0, -1),
        span: 6.,
        rise: 3.,
    };
    let m = Masonry::solve_with_arch(wall, |p| p.z == 1, arch).unwrap();
    let foot = m.bearings().iter().find(|b| b.peak.z == 0).unwrap();
    assert!((foot.shear_n.x.abs() - 21. * 9.81 * 0.3 * 0.25).abs() < 1e-8);
}
