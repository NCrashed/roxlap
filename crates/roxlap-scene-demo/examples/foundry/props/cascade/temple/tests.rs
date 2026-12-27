use super::*;

fn frame(g: &Grid) -> Masonry {
    Masonry::solve(Snapshot::capture(g).expand(), foundation).unwrap()
}

fn shaft(m: &Masonry, x: i32, y: i32, z: i32) -> Option<&Bearing> {
    m.bearings()
        .iter()
        .find(|b| b.peak.z == z && (b.peak.x - x).abs() <= 3 && (b.peak.y - y).abs() <= 3)
}

#[test]
fn landing_follows_a_chip_but_never_skips_an_empty_storey() {
    let mut g = Grid::new(roxlap_scene::GridTransform::identity());
    let a = IVec3::new(-40, 0, LEVELS[1]);
    let b = a + IVec3::X;
    let c = b + IVec3::X;
    for cell in [a, b + (DEPTH - 1) * IVec3::Z, c + DEPTH * IVec3::Z] {
        g.set_voxel(cell, Some(paint(0x84_b1_ad)));
    }
    let impulses = [(a.to_array(), 2.), (b.to_array(), 3.), (c.to_array(), 7.)];
    let loads: Vec<_> = reactions(&g, impulses.into()).collect();
    assert_eq!(loads, [(a, 120.), (b + (DEPTH - 1) * IVec3::Z, 180.)]);
}

#[test]
fn colonnade_carries_the_upper_floors_and_redistributes_a_cut() {
    let mut scene = courtyard::build();
    let id = scene.grids().next().unwrap().0;
    let g = scene.grid_mut(id).unwrap();
    let m = frame(g);
    assert_eq!(columns(&m).count(), 20);
    assert!(m.loose().is_empty(), "{} loose cells", m.loose().len());
    assert!(m.bearings().iter().all(|b| b.utilization < 1.));
    let before = shaft(&m, -118, 73, 146).unwrap().force_n;
    assert!(before > shaft(&m, -118, 73, 73).unwrap().force_n);
    g.set_rect([-85, 70, 145].into(), [-79, 76, 147].into(), None);
    let cut = frame(g);
    assert_eq!(columns(&cut).count(), 19);
    assert!(columns(&cut).any(|(_, b)| b.utilization > 1.));
    assert!(shaft(&cut, -82, 73, 142).is_none());
    assert!(cut.loose().contains(&IVec3::new(-82, 73, 142)));
    assert!(shaft(&cut, -118, 73, 146).unwrap().force_n > before);
    assert!(
        (shaft(&cut, -118, -73, 146).unwrap().force_n - shaft(&m, -118, -73, 146).unwrap().force_n)
            .abs()
            < 0.01
    );
}

#[test]
fn colonnade_transmits_a_live_load_from_crossing_to_ground() {
    let scene = courtyard::build();
    let mut m = frame(scene.grids().next().unwrap().1);
    let base = |m: &Masonry| {
        [-58, -23]
            .into_iter()
            .flat_map(|x| [-51, -31, 31, 51].map(|y| (x, y)))
            .map(|(x, y)| shaft(m, x, y, 146).unwrap().force_n)
            .sum::<f64>()
    };
    let rest = base(&m);
    m.set_loads([(IVec3::new(-40, 0, 48), 1000.)]).unwrap();
    assert!((base(&m) - rest - 1000.).abs() < 0.01);
    m.set_loads([]).unwrap();
    assert!((base(&m) - rest).abs() < 0.01);
}

#[test]
fn colonnade_releases_whole_bays_bottom_first_and_removes_hanging_vines() {
    let scene = courtyard::build();
    let g = scene.grids().next().unwrap().1;
    let loose: Vec<_> = Snapshot::capture(g)
        .expand()
        .into_iter()
        .map(|(p, _)| p)
        .filter(|p| p.y >= 60)
        .collect();
    let queue = batches(&loose, g);
    assert!(queue.len() > 10);
    let mut seen = std::collections::HashMap::new();
    for (i, batch) in queue.iter().enumerate() {
        assert!(
            batch.len() < 6500,
            "{} cells around {:?}",
            batch.len(),
            batch[0].0
        );
        for &(p, action) in batch {
            if matches!(action, FractureAction::Detach(_)) {
                assert!(seen.insert(p, i).is_none());
            }
        }
    }
    assert_eq!(seen.len(), loose.len());
    let deck = seen[&IVec3::new(-101, 73, 126)];
    assert!(seen[&IVec3::new(-82, 73, 142)] < deck);
    assert!(deck < seen[&IVec3::new(-82, 73, 103)]);
    assert_eq!(deck, seen[&IVec3::new(-117, 87, 129)]);
    assert!(
        queue[deck]
            .iter()
            .any(|&(p, action)| p == IVec3::new(-101, 59, 126)
                && matches!(action, FractureAction::Crush))
    );
}

#[test]
fn colonnade_crown_and_banners_leave_with_their_anchors() {
    let scene = courtyard::build();
    let g = scene.grids().next().unwrap().1;
    let pins = [
        IVec3::new(-47, 0, 10),
        IVec3::new(-62, 51, 13),
        IVec3::new(-62, -51, 90),
    ];
    let queue = batches(&pins, g);
    for p in [
        IVec3::new(-54, 0, 10),
        IVec3::new(-65, 51, 25),
        IVec3::new(-65, -51, 103),
    ] {
        assert!(g.voxel_solid(p));
        assert!(
            queue
                .iter()
                .flatten()
                .any(|&(q, a)| q == p && matches!(a, FractureAction::Crush))
        );
    }
}

#[test]
#[ignore = "timing probe for the intact temple"]
fn benchmark_moving_loads_on_the_colonnade() {
    let scene = courtyard::build();
    let mut m = frame(scene.grids().next().unwrap().1);
    // Compare a moving contact on a shaft and a load carried through the crossing.
    for p in [IVec3::new(-82, 73, 135), IVec3::new(-40, 0, 48)] {
        let start = std::time::Instant::now();
        for step in 0..600 {
            let at = p.with_y(p.y + step % 3 - 1);
            let force = f64::from(100 + step);
            m.set_loads([(at, force)]).unwrap();
            assert_eq!(m.live_load_n(), force);
            std::hint::black_box(m.bearings());
        }
        eprintln!("600 moving loads near {p:?} took {:?}", start.elapsed());
        m.set_loads([]).unwrap();
    }
}
