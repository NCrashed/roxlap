use super::*;

#[test]
fn stones_need_a_heavier_shot_than_glass() {
    for (kind, heavy, breaks) in [
        (Kind::GLASS, false, true),
        (Kind::STONE, false, false),
        (Kind::STONE, true, true),
    ] {
        let mut play = Playground::new().unwrap();
        let mut controls = Controls::default();
        run(&mut play, &mut controls, 150);
        let bodies = play.works.bodies(kind);
        assert_eq!(bodies.len(), 1);
        let start = play.world.body(bodies[0]).unwrap().position;
        play.yaw = start.y.atan2(start.x - START.x);
        play.pitch = 0.11;
        assert_eq!(play.aimed(), Some(kind));
        play.fire(heavy).unwrap();
        let mut first = None;
        for _ in 0..30 {
            run(&mut play, &mut controls, 1);
            let mut hits = play
                .impacts
                .as_slice()
                .iter()
                .filter(|h| h.body == bodies[0]);
            if first.is_none()
                && let Some(hit) = hits.next()
            {
                assert!(
                    hits.next().is_none(),
                    "seam split the contact at {:?}",
                    play.impacts.as_slice()
                );
                first = Some(*hit);
            }
        }
        let hit = first.expect("the shot should hit the panel");
        assert!(hit.normal.y < -0.99);
        assert!((if heavy { 25.0..45.0 } else { 9.0..16.0 }).contains(&hit.impulse));
        play.works.drain_fractures(&mut play.world);
        let parts = play.works.bodies(kind);
        let sizes: Vec<_> = parts.iter().map(|&id| play.works.count(id)).collect();
        assert_eq!(parts.len() > 1, breaks, "{kind:?}, {sizes:?}");
        if !breaks {
            assert_eq!(sizes, [22 * 8 * 28]);
        }
        run(&mut play, &mut controls, 150);
        assert!(play.works.bodies(kind).len() < 40);
    }
}

#[test]
fn shot_takes_a_real_chip_out_of_the_quarry_and_the_hole_stays_open() {
    let mut p = Playground::new().unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 120);
    p.yaw = -std::f64::consts::FRAC_PI_2;
    p.pitch = 0.02;
    let before = p.works.bodies(Kind::DEBRIS).len();
    let g = p.scene.grids().next().unwrap().0;
    let section = |p: &Playground| {
        (130..148)
            .flat_map(|z| (-147..=-139).map(move |x| glam::IVec3::new(x, -53, z)))
            .filter(|&v| p.scene.grid(g).unwrap().voxel_solid(v))
            .count()
    };
    let original = section(&p);
    assert_eq!(original, 162);
    p.fire(false).unwrap();
    let mut start = None;
    let mut travel = 0_f64;
    for _ in 0..40 {
        run(&mut p, &mut c, 1);
        if let Some(&id) = p.works.bodies(Kind::DEBRIS).first() {
            let state = p.world.body(id).unwrap();
            let y = *start.get_or_insert(state.position.y);
            travel = travel.max(state.position.y - y);
        }
    }
    assert!(travel > 3., "stuck chip travelled {travel}");
    let debris = p.works.bodies(Kind::DEBRIS);
    assert!(debris.len() > before);
    assert!(p.works.count(debris[before]) >= 32);
    let after = section(&p);
    assert!(after < original);
    run(&mut p, &mut c, 90);
    assert_eq!(section(&p), after);
}

#[test]
fn demolition_drops_all_eight_supports_and_preserves_the_bell() {
    for slots in [0, 64] {
        let mut p = Playground::new().unwrap();
        p.works.set_debris_budget(slots);
        let mut c = Controls::default();
        run(&mut p, &mut c, 120);
        c.terrain.demolish = true;
        run(&mut p, &mut c, 1);
        assert!(p.works.bodies(Kind::DEBRIS).is_empty());
        let start = std::time::Instant::now();
        while p.works.fragments() == 0 {
            assert!(start.elapsed().as_secs() < 15);
            std::thread::sleep(std::time::Duration::from_millis(1));
            run(&mut p, &mut c, 1);
        }
        p.works.check_demolition_joints(&p.world);
        let grid = p.scene.grids().next().unwrap().1;
        for (x, y) in [
            (-143, -56),
            (-112, -56),
            (-80, -62),
            (-80, -26),
            (-54, -22),
            (-54, 22),
            (54, -22),
            (54, 22),
        ] {
            assert!(
                !grid.voxel_solid(glam::IVec3::new(x, y, 125)),
                "support at {x},{y}"
            );
            assert!(grid.voxel_solid(glam::IVec3::new(x, y, 155)));
        }
        let ids = p.works.bodies(Kind::DEBRIS);
        if slots == 0 {
            assert_eq!(ids.len(), 6);
        } else {
            assert!(ids.len() >= 50);
        }
        assert!(p.world.joint_attachments(p.works.bell.unwrap()).is_some());
        run(&mut p, &mut c, 90);
        assert!(
            p.world
                .body(p.works.bodies(Kind::BELL)[0])
                .unwrap()
                .position
                .z
                > 141.
        );
    }
}

#[test]
fn zero_chip_budget_still_carves_the_quarry() {
    let mut p = Playground::new().unwrap();
    p.works.set_debris_budget(0);
    let mut c = Controls::default();
    run(&mut p, &mut c, 120);
    p.yaw = -std::f64::consts::FRAC_PI_2;
    p.pitch = 0.02;
    p.fire(false).unwrap();
    run(&mut p, &mut c, 40);
    assert!(p.works.bodies(Kind::DEBRIS).is_empty());
    assert!(
        !p.scene
            .grids()
            .next()
            .unwrap()
            .1
            .voxel_solid(glam::IVec3::new(-143, -53, 136))
    );
    assert!(p.debris_summary().is_empty());
}

#[test]
fn quarry_debris_leaves_and_returns_without_restoring_the_pillar() {
    let mut p = Playground::new().unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 120);
    p.yaw = -std::f64::consts::FRAC_PI_2;
    p.pitch = 0.02;
    p.fire(false).unwrap();
    run(&mut p, &mut c, 240);
    let ids = p.works.bodies(Kind::DEBRIS);
    assert!(!ids.is_empty());
    let cells = |p: &Playground| {
        p.works
            .bodies(Kind::DEBRIS)
            .iter()
            .map(|&id| p.works.count(id))
            .sum::<u32>()
    };
    let original = cells(&p);
    let hole = |p: &Playground| {
        p.scene
            .grids()
            .next()
            .unwrap()
            .1
            .voxel_solid(glam::IVec3::new(-143, -53, 136))
    };
    assert!(!hole(&p));
    let relocate = |p: &mut Playground, pos| {
        assert!(p.world.remove(p.walker));
        p.walker = walker(&mut p.world, pos).unwrap();
    };
    // Watch a tossed flake from the opposite bank, beyond the old 115-unit radius.
    let chip = ids[0];
    let start = p.world.body(chip).unwrap().position;
    p.world.apply_impulse(chip, -DVec3::Z * 10.).unwrap();
    relocate(&mut p, DVec3::new(65., 0., 146.));
    run(&mut p, &mut c, 3);
    assert!(p.world.body(chip).expect("chip still in range").position.z < start.z);

    relocate(&mut p, DVec3::new(168., -17., 146.));
    run(&mut p, &mut c, 10);
    assert!(p.works.bodies(Kind::DEBRIS).is_empty());
    assert!(ids.iter().all(|&id| p.world.body(id).is_none()));
    assert_eq!(p.debris.archived(), ids.len());
    assert!(p.debris_summary().contains("0 live"));
    assert!(
        p.works
            .bell
            .is_some_and(|j| p.world.joint_attachments(j).is_some())
    );
    relocate(&mut p, START);
    run(&mut p, &mut c, 1);
    assert_eq!(cells(&p), original);
    assert_eq!(p.debris.archived(), 0);
    assert!(!hole(&p));
    assert!(
        p.works
            .bodies(Kind::DEBRIS)
            .iter()
            .all(|id| !ids.contains(id))
    );
}

#[test]
fn a_heavy_shot_splinters_the_near_bridge_post() {
    let mut p = Playground::new().unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 90);
    p.yaw = (-22_f64).atan2(89.);
    p.pitch = -0.18;
    let id = p.scene.grids().next().unwrap().0;
    let post = |p: &Playground| {
        (121..152)
            .flat_map(|z| (-25..=-19).map(move |y| glam::IVec3::new(-57, y, z)))
            .filter(|&v| p.scene.grid(id).unwrap().voxel_solid(v))
            .count()
    };
    let original = post(&p);
    p.fire(true).unwrap();
    run(&mut p, &mut c, 65);
    assert!(post(&p) < original);
    let debris = p.works.bodies(Kind::DEBRIS);
    assert!(
        debris
            .iter()
            .any(|&id| p.world.body(id).unwrap().position.x < -60.)
    );
}

#[test]
fn swinging_the_ram_chips_the_harder_pillar() {
    let mut p = Playground::new().unwrap();
    let mut c = Controls::default();
    run(&mut p, &mut c, 90);
    p.yaw = (-45_f64).atan2(31.);
    p.pitch = 0.06;
    assert_eq!(p.aimed().unwrap().name, "Battering ram");
    c.push = -1.;
    run(&mut p, &mut c, 175);
    assert!(!p.works.bodies(Kind::DEBRIS).is_empty());
}
