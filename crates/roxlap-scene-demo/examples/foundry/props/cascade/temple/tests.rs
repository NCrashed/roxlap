use super::*;
use crate::architecture::paint;
use roxlap_physics::TerrainMaterials;

fn frame(g: &Grid) -> Masonry {
    Masonry::solve(
        frame::Zone::ALL
            .into_iter()
            .flat_map(|zone| Snapshot::capture(g, zone).expand()),
        foundation,
    )
    .unwrap()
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
    let loads: Vec<_> = reactions(&g, &impulses.into()).collect();
    assert_eq!(loads, [(a, 120.), (b + (DEPTH - 1) * IVec3::Z, 180.)]);
}

#[test]
fn colonnade_carries_the_upper_floors_and_redistributes_a_cut() {
    let (mut scene, _) = courtyard::build();
    let id = scene.grids().next().unwrap().0;
    let g = scene.grid_mut(id).unwrap();
    let m = frame(g);
    assert_eq!(columns(&m).count(), 20);
    assert!(
        m.loose().is_empty(),
        "{} loose cells {:?}",
        m.loose().len(),
        m.loose().first()
    );
    let peak = m
        .bearings()
        .iter()
        .max_by(|a, b| a.utilization.total_cmp(&b.utilization))
        .unwrap();
    assert!(
        peak.utilization < 1.,
        "overloaded intact masonry at {:?}, ratio {}",
        peak.peak,
        peak.utilization
    );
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
    let (scene, _) = courtyard::build();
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
    let (scene, ornaments) = courtyard::build();
    let g = scene.grids().next().unwrap().1;
    let loose: Vec<_> = Snapshot::capture(g, frame::Zone::Arcade)
        .expand()
        .into_iter()
        .map(|(p, _)| p)
        .filter(|p| p.y >= 60)
        .collect();
    let mut queue = batches::spans(&loose);
    for mask in &mut queue {
        ornaments.include(g, mask);
    }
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
    // A disconnected bay should fall before its neighbours have all
    // lost their ground floors. Otherwise the roof hovers for seconds.
    for x in [-82, -46, -10, 16] {
        let foot = seen[&IVec3::new(x, 73, 142)];
        let cap = seen[&IVec3::new(x, 73, 18)];
        assert!(cap >= foot && cap - foot <= 8, "bay {x}: {foot}..{cap}");
    }
    let deck = seen[&IVec3::new(-101, 73, 126)];
    assert!(seen[&IVec3::new(-82, 73, 142)] < deck);
    assert!(deck < seen[&IVec3::new(-82, 73, 103)]);
    assert_eq!(deck, seen[&IVec3::new(-117, 87, 129)]);
    assert_eq!(deck, seen[&IVec3::new(-83, 60, 126)]);
    assert!(
        queue[deck]
            .iter()
            .any(|&(p, action)| p == IVec3::new(-101, 59, 126)
                && matches!(action, FractureAction::Crush))
    );
}

#[test]
fn colonnade_crown_and_banners_leave_with_their_anchors() {
    let (scene, ornaments) = courtyard::build();
    let g = scene.grids().next().unwrap().1;
    let pins = [
        IVec3::new(-47, 0, 10),
        IVec3::new(-62, 51, 13),
        IVec3::new(-62, -51, 90),
    ];
    let mut queue = batches::spans(&pins);
    for mask in &mut queue {
        ornaments.include(g, mask);
    }
    // The top stripe at z=16 is painted onto load-bearing stone.
    // Only the free cloth below it should follow the rail into the dust.
    for z in [13, 16] {
        assert!(
            !queue
                .iter()
                .flatten()
                .any(|&(p, _)| p == IVec3::new(-65, 51, z))
        );
    }
    for p in [
        IVec3::new(-54, 0, 10),
        IVec3::new(-65, 51, 17),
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
    let (scene, _) = courtyard::build();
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

#[test]
fn the_approach_both_stairs_and_sanctuary_carry_load_and_take_hits() {
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let (scene, chips, _, arcade) = Arcade::build_temple(&mut world).unwrap();
    let (id, g) = scene.grids().next().unwrap();
    let mut arcade = arcade;
    for cell in [
        [-150, 0, 148],
        [-99, -97, 67],
        [-99, 112, 107],
        [-148, 103, 140],
        [32, 0, 84],
        [38, 42, 123],
        [38, -42, 123],
        [36, 0, 40],
    ]
    .map(IVec3::from_array)
    {
        assert!(g.voxel_solid(cell), "expected stone at {cell}");
        assert_ne!(
            chips.materials.at(id, cell),
            0,
            "missing material at {cell}"
        );
        for patch in &mut arcade.patches {
            patch.model.set_loads([(cell, 20.)]).unwrap();
        }
        assert_eq!(arcade.live_newtons(), 20., "no bearing at {cell}");
    }
}

#[test]
fn cutting_through_a_flight_releases_its_upper_end_only() {
    let (mut scene, _) = courtyard::build();
    let id = scene.grids().next().unwrap().0;
    let g = scene.grid_mut(id).unwrap();
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let mut works = Works::default();
    // Saw from the courtyard side using the same two adjacent brush
    // strokes at each depth as the interactive terrain editor.
    for y in 90..=104 {
        for z in [70, 77] {
            let hit = roxlap_physics::VoxelHit {
                cell: IVec3::new(-101, y, z),
                normal: IVec3::NEG_Y,
                distance: 1.,
            };
            assert!(works.carve_masonry(
                &mut world,
                g,
                roxlap_physics::TerrainBrush::new(id, &TerrainMaterials::default()),
                hit,
                3
            ));
        }
    }
    let cut = frame(g);
    assert!(cut.loose().contains(&IVec3::new(-95, 97, 65)));
    assert!(
        cut.loose()
            .iter()
            .all(|p| p.y >= 88 && p.x > -98 && p.z < 85)
    );
    assert!(!cut.loose().contains(&IVec3::new(-52, 103, 48)));
}

#[test]
fn solid_gate_resists_chips_but_a_deep_undercut_overloads_the_remaining_toe() {
    let (mut scene, _) = courtyard::build();
    let id = scene.grids().next().unwrap().0;
    let g = scene.grid_mut(id).unwrap();
    g.set_rect([31, 39, 139].into(), [33, 45, 141].into(), None);
    let shallow = frame(g);
    assert!(shallow.loose().is_empty());
    assert!(shallow.bearings().iter().all(|b| b.utilization < 1.));
    g.set_rect([20, 1, 139].into(), [43, 66, 141].into(), None);
    let deep = frame(g);
    assert!(
        deep.bearings()
            .iter()
            .any(|b| b.peak.x >= 44 && b.peak.y > 0 && b.utilization > 1.)
    );
    g.set_rect([44, 1, 139].into(), [45, 66, 141].into(), None);
    let severed = frame(g);
    assert!(severed.loose().contains(&IVec3::new(38, 43, 115)));
    assert!(!severed.loose().contains(&IVec3::new(38, -43, 115)));
    assert!(!severed.loose().contains(&IVec3::new(38, 43, 147)));
    assert!(
        severed
            .bearings()
            .iter()
            .any(|b| b.peak.x >= 20 && b.peak.y < 0 && b.utilization > 1.)
    );
    let chunks = batches::stone(severed.loose());
    let mut seen = std::collections::HashSet::new();
    for mask in chunks {
        assert!(mask.len() <= 8192, "oversize piece of {} cells", mask.len());
        for (p, action) in mask {
            if matches!(action, FractureAction::Detach(_)) {
                assert!(seen.insert(p));
            }
        }
    }
    assert_eq!(seen.len(), severed.loose().len());
    assert!(severed.loose().iter().all(|p| seen.contains(p)));
}

#[test]
fn a_small_solid_flake_crosses_storey_and_centre_lines_in_one_piece() {
    let flake: Vec<_> = (45..55)
        .flat_map(|z| (-5..=5).map(move |y| IVec3::new(34, y, z)))
        .collect();
    let queue = batches::stone(&flake);
    assert_eq!(queue.len(), 1);
    assert_eq!(queue[0].len(), flake.len());
    assert!(queue[0].iter().all(|(_, action)| *action == queue[0][0].1));
}

#[test]
fn the_batch_limit_keeps_a_whole_block_and_splits_the_next_larger_one() {
    let mut stone = Vec::new();
    for x in 31..47 {
        for y in 25..57 {
            for z in 100..116 {
                stone.push(IVec3::new(x, y, z));
            }
        }
    }
    assert_eq!(stone.len(), 8192);
    assert_eq!(batches::stone(&stone).len(), 1);
    stone.push(IVec3::new(47, 25, 100));
    assert_eq!(batches::stone(&stone).len(), 2);
}

#[test]
fn the_vault_is_continuous_through_the_wall_around_the_open_passage() {
    let (scene, _) = courtyard::build();
    let g = scene.grids().next().unwrap().1;
    for x in 31..=45 {
        for z in 59..=94 {
            assert!(g.voxel_solid(IVec3::new(x, 0, z)));
        }
        assert!(!g.voxel_solid(IVec3::new(x, 0, 96)));
        for side in [-1, 1] {
            assert!(g.voxel_solid(IVec3::new(x, side * 17, 100)));
            assert!(!g.voxel_solid(IVec3::new(x, side * 12, 114)));
        }
    }
}

#[test]
fn replacing_a_pending_gate_cut_keeps_the_stair_analysis_and_drops_stale_debris() {
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let (mut scene, _, _, mut arcade) = Arcade::build_temple(&mut world).unwrap();
    let g = scene.grid_mut(arcade.grid).unwrap();
    let lo = IVec3::new(20, 14, 139);
    let hi = IVec3::new(45, 66, 141);
    g.set_rect(lo, hi, None);
    g.set_rect([-103, 90, 60].into(), [-100, 104, 85].into(), None);
    assert!(!arcade.update(&mut world, g, &[]).unwrap());
    assert_eq!(
        arcade
            .patches
            .iter()
            .filter(|p| p.analysis.is_some())
            .count(),
        2
    );
    // Refill the gate footing before the old worker result can publish.
    g.set_rect(lo, hi, Some(paint(0xb9_64_46)));
    let start = std::time::Instant::now();
    while !arcade.update(&mut world, g, &[]).unwrap() {
        assert!(start.elapsed().as_secs() < 30);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(arcade.gate_piers().count(), 2);
    let mut loose = arcade
        .patches
        .iter()
        .flat_map(|p| p.model.loose())
        .peekable();
    assert!(loose.peek().is_some());
    assert!(loose.all(|p| p.y >= 89 && p.x < 0));
}

#[test]
fn complete_demolition_leaves_no_roof_or_hanging_gardens() {
    let (mut scene, mut ornaments) = courtyard::build();
    let id = scene.grids().next().unwrap().0;
    let g = scene.grid_mut(id).unwrap();
    for zone in frame::Zone::ALL {
        let mut snap = Snapshot::capture(g, zone);
        let stone: Vec<_> = snap
            .expand()
            .into_iter()
            .map(|(p, _)| p)
            .filter(|&p| !foundation(p))
            .collect();
        for mut mask in snap.release(&stone) {
            ornaments.include(g, &mut mask);
            let cells: Vec<_> = mask.into_iter().map(|(p, _)| p).collect();
            g.carve_cells_with_colfunc(&cells, |_| paint(0));
        }
    }
    ornaments.prune(g);
    for &key in g.chunk_versions().keys() {
        let base = roxlap_scene::voxel_global(key, glam::UVec3::ZERO);
        let chunk = g.chunk(key).unwrap();
        let view = roxlap_core::GridView::from_single_vxl(chunk);
        for x in 0..roxlap_scene::CHUNK_SIZE_XY {
            for y in 0..roxlap_scene::CHUNK_SIZE_XY {
                view.for_each_run(x, y, |top, _| {
                    let p = base + IVec3::new(x as i32, y as i32, top);
                    assert!(p.z >= 160, "floating at {p}");
                });
            }
        }
    }
}

#[test]
fn garden_drops_even_when_the_pin_was_chipped_before_the_span_fell() {
    let (mut scene, mut ornaments) = courtyard::build();
    let id = scene.grids().next().unwrap().0;
    let g = scene.grid_mut(id).unwrap();
    let pin = IVec3::new(-101, 60, 126);
    let leaf = pin - IVec3::Y;
    assert!(g.voxel_solid(pin) && g.voxel_solid(leaf));
    g.set_voxel(pin, None);
    let mut snap = Snapshot::capture(g, frame::Zone::Arcade);
    let loose: Vec<_> = snap
        .expand()
        .into_iter()
        .map(|(p, _)| p)
        .filter(|p| p.y >= 60)
        .collect();
    let mask: Vec<_> = snap
        .release(&loose)
        .into_iter()
        .flatten()
        .map(|(p, _)| p)
        .collect();
    g.carve_cells_with_colfunc(&mask, |_| paint(0));
    ornaments.prune(g);
    assert!(!g.voxel_solid(leaf));
}

#[test]
fn paving_and_four_braziers_have_chippable_materials() {
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let (scene, chips, _, _) = Arcade::build_temple(&mut world).unwrap();
    let (id, g) = scene.grids().next().unwrap();
    for z in 159..=168 {
        let p = IVec3::new(-93, 0, z);
        assert_eq!(g.voxel_solid(p), (160..168).contains(&z), "paving at {p}");
    }
    for at in [
        [-203, -119, 167],
        [54, 119, 160],
        [-93, 0, 160],
        [-101, 42, 143],
        [-101, -42, 159],
        [12, 36, 151],
        [12, -36, 144],
    ]
    .map(IVec3::from_array)
    {
        assert!(g.voxel_solid(at));
        assert_ne!(chips.materials.at(id, at), 0, "missing material at {at}");
    }
}

#[test]
fn removing_the_paving_releases_only_the_undermined_brazier() {
    let (mut scene, _) = courtyard::build();
    let id = scene.grids().next().unwrap().0;
    let g = scene.grid_mut(id).unwrap();
    g.set_rect([-107, 36, 160].into(), [-95, 48, 167].into(), None);
    let m = frame(g);
    assert!(m.loose().contains(&IVec3::new(-101, 42, 143)));
    assert!(
        m.loose()
            .iter()
            .all(|p| (p.x + 101).abs() <= 6 && (p.y - 42).abs() <= 6 && (143..160).contains(&p.z))
    );
}

#[test]
fn broken_bowl_removes_only_its_flame_and_point_light() {
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let (mut scene, chips, mut works, mut arcade) = Arcade::build_temple(&mut world).unwrap();
    let active = |s: &Scene| {
        let mut buf = [roxlap_render::PointLight::default(); 11];
        let lights = crate::view::point_lights(s, true, &mut buf);
        BRAZIERS.map(|b| {
            lights
                .iter()
                .any(|l| l.position == b.as_vec3().to_array() && l.intensity > 0.)
        })
    };
    assert_eq!(active(&scene), [true; 4]);
    let flame = BRAZIERS[1] - IVec3::Z;
    let g = scene.grid_mut(arcade.grid).unwrap();
    g.set_voxel(flame, None);
    assert_eq!(active(&scene), [true, false, true, true]);
    scene
        .grid_mut(arcade.grid)
        .unwrap()
        .set_voxel(flame, Some(paint(0xff_e8_79)));
    let pin = BRAZIERS[2];
    let g = scene.grid_mut(arcade.grid).unwrap();
    g.set_voxel(pin, None);
    assert_eq!(active(&scene), [true, true, false, true]);
    arcade
        .step(&mut world, &mut scene, &mut works, &chips, &[], false)
        .unwrap();
    assert_eq!(active(&scene), [true, true, false, true]);
    let g = scene.grid(arcade.grid).unwrap();
    for x in -3..=3 {
        for y in -3..=3 {
            for z in -12..0 {
                assert!(!g.voxel_solid(pin + IVec3::new(x, y, z)));
            }
        }
    }
    assert!(g.voxel_solid(BRAZIERS[3] - IVec3::Z));
}

#[test]
fn command_in_flight_survives_an_unrelated_floor_chip() {
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let (mut scene, chips, mut works, mut arcade) = Arcade::build_temple(&mut world).unwrap();
    let column = IVec3::new(-82, 73, 146);
    arcade.request_cut(Cut::Column);
    arcade
        .step(&mut world, &mut scene, &mut works, &chips, &[], false)
        .unwrap();
    assert!(!arcade.jobs.is_empty());
    // Same VXL chunk, no change to any load-bearing cells.
    scene
        .grid_mut(arcade.grid)
        .unwrap()
        .set_voxel(IVec3::new(-93, 1, 160), None);
    let start = std::time::Instant::now();
    while arcade.pending() {
        arcade
            .step(&mut world, &mut scene, &mut works, &chips, &[], false)
            .unwrap();
        if !scene.grid(arcade.grid).unwrap().voxel_solid(column) {
            break;
        }
        assert!(start.elapsed().as_secs() < 10);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(!scene.grid(arcade.grid).unwrap().voxel_solid(column));
}

#[test]
fn one_crumbling_wing_does_not_block_loads_on_the_approach() {
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let (mut scene, chips, mut works, mut arcade) = Arcade::build_temple(&mut world).unwrap();
    let body = world.spawn(Body::ball(DVec3::ZERO, 1., 1.)).unwrap();
    let load = roxlap_physics::TerrainLoad {
        body,
        grid: arcade.grid,
        cell: IVec3::new(-180, 0, 142),
        force_n: 700.,
    };
    for dz in 0..5 {
        let p = IVec3::new(-82, 73, 145 + dz);
        scene.grid_mut(arcade.grid).unwrap().set_voxel(p, None);
        arcade
            .step(&mut world, &mut scene, &mut works, &chips, &[load], false)
            .unwrap();
        assert_eq!(arcade.live_newtons(), 700.);
    }
}

#[test]
fn each_footing_consumes_its_landing_impulse_on_its_first_ready_tick() {
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let (mut scene, _, _, mut arcade) = Arcade::build_temple(&mut world).unwrap();
    let g = scene.grid_mut(arcade.grid).unwrap();
    // An edit in a wing delays only the impact on the gallery.
    g.set_voxel(IVec3::new(-82, 73, 145), None);
    for patch in &mut arcade.patches {
        patch.shocks.insert([-180, 0, 142], 1.);
        patch.shocks.insert([-40, 0, 48], 2.);
    }
    assert!(!arcade.update(&mut world, g, &[]).unwrap());
    assert_eq!(arcade.live_newtons(), 60.);
    let start = std::time::Instant::now();
    while !arcade.update(&mut world, g, &[]).unwrap() {
        assert_eq!(arcade.live_newtons(), 0.);
        assert!(start.elapsed().as_secs() < 15);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(arcade.live_newtons(), 120.);
    assert!(arcade.update(&mut world, g, &[]).unwrap());
    assert_eq!(arcade.live_newtons(), 0.);
}

#[test]
fn a_pair_of_commands_in_the_same_tick_cuts_the_gate_and_column() {
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let (mut scene, chips, mut works, mut arcade) = Arcade::build_temple(&mut world).unwrap();
    arcade.request_cut(Cut::Column);
    arcade.request_cut(Cut::Gate);
    let start = std::time::Instant::now();
    let targets = [IVec3::new(-82, 73, 146), IVec3::new(37, 43, 139)];
    loop {
        arcade
            .step(&mut world, &mut scene, &mut works, &chips, &[], false)
            .unwrap();
        let g = scene.grid(arcade.grid).unwrap();
        if targets.iter().any(|&p| !g.voxel_solid(p)) {
            assert!(targets.iter().all(|&p| !g.voxel_solid(p)));
            break;
        }
        assert!(start.elapsed().as_secs() < 10);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[test]
fn ready_stairs_take_turns_and_never_repeat_a_released_batch() {
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    let (mut scene, chips, mut works, mut arcade) = Arcade::build_temple(&mut world).unwrap();
    let g = scene.grid_mut(arcade.grid).unwrap();
    // Discard the footings so both queues hold multiple batches.
    for side in [-1, 1] {
        let y = side * 104;
        g.set_rect([-156, y - 15, 160].into(), [-43, y + 15, 167].into(), None);
    }
    let start = std::time::Instant::now();
    while !arcade.update(&mut world, g, &[]).unwrap() {
        assert!(start.elapsed().as_secs() < 15);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let queues = |a: &Arcade| {
        a.patches.iter().filter(|p| matches!(&p.site,super::super::Site::Temple(s) if matches!(s.zone,frame::Zone::Stairs(_)))).map(|p|p.remaining.len()).collect::<Vec<_>>()
    };
    let counts = queues(&arcade);
    assert_eq!(counts.len(), 2);
    assert!(counts.iter().all(|&n| n >= 2));
    for n in 1..=4 {
        loop {
            let before = queues(&arcade);
            arcade
                .step(&mut world, &mut scene, &mut works, &chips, &[], false)
                .unwrap();
            if before != queues(&arcade) {
                break;
            }
            assert!(start.elapsed().as_secs() < 15);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let removed = [
            counts[0] - queues(&arcade)[0],
            counts[1] - queues(&arcade)[1],
        ];
        assert_eq!(removed.iter().sum::<usize>(), n);
        assert!(removed[0].abs_diff(removed[1]) <= 1);
        // An unrelated chip in one of the same chunks must not replay old masks.
        scene
            .grid_mut(arcade.grid)
            .unwrap()
            .set_voxel(IVec3::new(-95, n as i32, 160), None);
    }
    assert!(works.fragments() > 0);
}

#[test]
fn parallel_stairs_publish_both_ready_cuts_in_one_tick() {
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    world.set_destruction_workers(2).unwrap();
    world.set_destruction_commit_limit(0);
    let (mut scene, chips, mut works, mut arcade) = Arcade::build_temple(&mut world).unwrap();
    let g = scene.grid_mut(arcade.grid).unwrap();
    let mut cells = Vec::new();
    for patch in &mut arcade.patches {
        let super::super::Site::Temple(snap) = &patch.site else {
            unreachable!()
        };
        if let frame::Zone::Stairs(_) = snap.zone {
            let at = snap
                .expand()
                .into_iter()
                .map(|(p, _)| p)
                .find(|p| p.z < 155)
                .unwrap();
            assert!(g.voxel_solid(at));
            cells.push(at);
            patch.remaining.push_back(vec![(at, FractureAction::Crush)]);
        }
    }
    assert_eq!(cells.len(), 2);
    let until = std::time::Instant::now() + std::time::Duration::from_secs(8);
    while world.destruction_stats().completed < 2 {
        arcade
            .step(&mut world, &mut scene, &mut works, &chips, &[], false)
            .unwrap();
        assert!(std::time::Instant::now() < until);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert!(
        cells
            .iter()
            .all(|&p| scene.grid(arcade.grid).unwrap().voxel_solid(p))
    );
    world.set_destruction_commit_limit(2);
    arcade
        .step(&mut world, &mut scene, &mut works, &chips, &[], false)
        .unwrap();
    assert_eq!(world.destruction_stats().commits, 2);
    assert!(
        cells
            .iter()
            .all(|&p| !scene.grid(arcade.grid).unwrap().voxel_solid(p))
    );
    assert!(!arcade.pending());
}

#[test]
fn parallel_regions_sharing_a_chunk_wait_and_yield_to_the_player() {
    let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
    world.set_destruction_workers(4).unwrap();
    world.set_destruction_commit_limit(0);
    let (mut scene, chips, mut works, mut arcade) = Arcade::build_temple(&mut world).unwrap();
    let column = IVec3::new(-82, 73, 146);
    let adjacent = column + IVec3::X;
    let [first, other, ..] = &mut arcade.patches[..] else {
        unreachable!()
    };
    first
        .remaining
        .push_back(vec![(column, FractureAction::Crush)]);
    other
        .remaining
        .push_back(vec![(adjacent, FractureAction::Crush)]);
    arcade
        .step(&mut world, &mut scene, &mut works, &chips, &[], false)
        .unwrap();
    assert_eq!(arcade.cuts_in_flight(), 1);
    arcade.request_cut(Cut::Column);
    arcade
        .step(&mut world, &mut scene, &mut works, &chips, &[], false)
        .unwrap();
    assert_eq!(arcade.cuts_in_flight(), 1);
    assert_eq!(arcade.patches[0].remaining.len(), 1);
    assert_eq!(arcade.patches[1].remaining.len(), 1);
    world.set_destruction_commit_limit(1);
    let until = std::time::Instant::now() + std::time::Duration::from_secs(8);
    while !arcade.requests.is_empty() {
        arcade
            .step(&mut world, &mut scene, &mut works, &chips, &[], false)
            .unwrap();
        assert!(std::time::Instant::now() < until);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(world.destruction_stats().commits, 1);
    assert!(!scene.grid(arcade.grid).unwrap().voxel_solid(column));
}

#[test]
#[ignore = "release throughput measurement for independent structures"]
fn benchmark_parallel_colonnades() {
    use std::time::{Duration, Instant};
    let (scene, _) = courtyard::build();
    let g = scene.grids().next().unwrap().1;
    let source = Snapshot::capture(g, frame::Zone::Arcade);
    let mut reference = None;
    for width in [1, 4, 4, 1] {
        let mut world = PhysicsWorld::new(roxlap_physics::Config::default()).unwrap();
        world.set_destruction_workers(width).unwrap();
        let mut jobs: Vec<_> = (0..8)
            .map(|_| {
                let cells = source.clone();
                Masonry::prepare_with(move || Masonry::solve(cells.expand(), foundation))
            })
            .collect();
        let start = Instant::now();
        let mut finished = 0;
        while !jobs.is_empty() {
            jobs.retain_mut(|job| {
                let Some(model) = job.poll(&mut world).unwrap() else {
                    return true;
                };
                let counts = (model.bearings().len(), model.loose().len());
                assert_eq!(counts, *reference.get_or_insert(counts));
                finished += 1;
                false
            });
            assert!(start.elapsed() < Duration::from_secs(45));
            std::thread::sleep(Duration::from_micros(100));
        }
        assert_eq!(finished, 8);
        let stats = world.destruction_stats();
        eprintln!(
            "Eight colonnades, {width} workers, peak {}, elapsed {:?}",
            stats.peak_running,
            start.elapsed()
        );
    }
}
