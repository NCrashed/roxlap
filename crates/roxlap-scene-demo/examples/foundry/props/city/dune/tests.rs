use super::*;
use crate::play::{Controls, Location, Playground};
use glam::IVec3;
use roxlap_fluids::granular::FULL;

#[test]
fn the_west_wind_buries_real_streets_without_a_source() {
    let (scene, _, _) = build().unwrap();
    let g = scene.grids().next().unwrap().1;
    let mut f = Field::new(g, None).unwrap();
    let stock = f.sand.inventory();
    let t = std::time::Instant::now();
    let mut peaks = [0.; 3];
    f.storm.toggle();
    for k in 1..=sand::SEASON {
        for _ in 0..6 {
            f.advance(g);
        }
        let depths = [22, 0, -18].map(|x| (-2..=2).map(|y| f.depth(x, y)).sum::<f64>() / 5.);
        if k == 60 {
            assert!(depths[2] < 3., "early seepage {depths:?}");
        }
        for (peak, q) in peaks.iter_mut().zip(depths) {
            *peak = f64::max(*peak, q);
        }
        if k % 60 == 0 || k == sand::SEASON {
            let mut bank = [0u64; 4];
            for ([x, _, _], q) in f.sand.occupied() {
                bank[if x > 29 {
                    0
                } else if x > 4 {
                    1
                } else if x > -20 {
                    2
                } else {
                    3
                }] += u64::from(q);
            }
            eprintln!(
                "{}s depths={depths:.1?} stock={:?} storage={}KB elapsed={:?}",
                k / 10,
                bank.map(|v| v / u64::from(FULL)),
                f.sand.storage_bytes() / 1024,
                t.elapsed()
            );
            assert_eq!(f.sand.inventory(), stock);
        }
    }
    assert_eq!(f.storm.left, 0);
    assert!(
        peaks[0] > 25. && peaks[1] > 16. && peaks[2] > 8.,
        "{peaks:?}"
    );
}

#[test]
fn the_shovel_and_wind_survive_a_checkpoint() {
    let mut p = Playground::open(Location::Dune).unwrap();
    p.cut(Cut::Collapse);
    p.cut(Cut::Gate);
    let mut input = Controls::default();
    for _ in 0..54 {
        while !p.tick(&mut input).unwrap() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    let d = p.city.as_mut().unwrap().dune.as_mut().unwrap();
    let before = d.field.sand.inventory();
    let at = d.field.sand.occupied().last().unwrap().0;
    assert!(d.field.transfer(at, false));
    let carried = d.field.storm.carried;
    assert_eq!(d.field.sand.inventory() + u64::from(carried), before);
    let state: Vec<_> = d.field.sand.occupied().collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tanit.rxsave");
    p.save(&path).unwrap();
    assert!(
        !p.city
            .as_ref()
            .unwrap()
            .dune
            .as_ref()
            .unwrap()
            .surface
            .spray()
            .is_empty()
    );
    let mut restored = Playground::load(Location::Dune, &path).unwrap();
    let d = restored.city.as_mut().unwrap().dune.as_mut().unwrap();
    assert!(d.surface.spray().is_empty());
    assert_eq!(
        restored
            .scene
            .render_grids()
            .filter(|(_, g)| g.presentation_only)
            .count(),
        1
    );
    assert_eq!(d.field.storm.carried, carried);
    assert_eq!(d.field.storm.left, sand::SEASON - 9);
    assert!(d.field.sand.occupied().eq(state));
    assert!(d.field.transfer(at, true));
    assert_eq!(d.field.sand.inventory(), before);
}

#[test]
fn the_gate_holds_back_a_local_drift_then_releases_it() {
    let mut p = Playground::open(Location::Dune).unwrap();
    let town = p.city.as_mut().unwrap();
    let basin = town.dune.as_mut().unwrap();
    let at = [28, 0, -1];
    assert_eq!(basin.field.sand.sample(at), None);
    for h in 1..=4 {
        assert_eq!(basin.field.sand.pour([29, 0, -h], FULL), FULL);
    }
    let total = basin.field.sand.inventory();
    basin.cut(Cut::Gate);
    for _ in 0..24 {
        while !p.tick(&mut Controls::default()).unwrap() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    let basin = p.city.as_ref().unwrap().dune.as_ref().unwrap();
    assert!(basin.field.sand.sample(at).is_some_and(|q| q > 0));
    assert_eq!(total, basin.field.sand.inventory());
}

#[test]
fn the_street_is_calm_and_the_wind_controls_are_independent() {
    let (mut scene, _, _) = build().unwrap();
    let mut city = City::tanit(&mut scene, None).unwrap();
    let d = city.dune.as_mut().unwrap();
    for _ in 0..600 {
        city.people
            .advance_dune(&scene, city.grid, |at| d.hazard(at), &mut city.sounds);
    }
    assert_eq!(city.people.fallen(), 0);
    d.cut(Cut::Collapse);
    let g = scene.grid(city.grid).unwrap();
    for _ in 0..2 {
        d.field.advance(g);
    }
    assert_eq!(d.field.storm.pulse, 0);
    d.cut(Cut::Column);
    assert_eq!(d.field.storm.wind, 1);
    d.cut(Cut::Collapse);
    assert_eq!(d.field.storm.left, 0);
}

#[test]
fn dune_shovel_edits_the_simulated_layer_and_can_fill_a_different_street() {
    let (mut scene, _, _) = build().unwrap();
    let mut city = City::tanit(&mut scene, None).unwrap();
    let d = city.dune.as_mut().unwrap();
    let stock = d.field.sand.inventory();
    let hit = |x, y, z| VoxelHit {
        cell: IVec3::new(x, y, z),
        normal: IVec3::NEG_Z,
        distance: 0.,
    };
    assert!(d.edit(&mut scene, d.surface.id, hit(214, 56, 79), false));
    assert!(!d.edit(&mut scene, city.grid, hit(0, 0, BED), false));
    assert!(d.edit(&mut scene, city.grid, hit(0, 0, BED), true));
    assert!(d.field.depth(0, 0) > 0.);
    assert_eq!(d.field.sand.inventory(), stock);
}

#[test]
fn drifting_dust_is_bounded_and_fades_without_feeding_the_simulation() {
    let mut dust = Veil::default();
    let lifted = vec![[1., 2., 3.]; 1000];
    for clock in 0..180 {
        dust.step(clock, -1, &lifted);
    }
    let particles = dust.draw(180).collect::<Vec<_>>();
    assert!((10..=144).contains(&particles.len()));
    assert!(particles.iter().all(|(p, _, a)| p.pos[0] < 1. && *a <= 40));
    dust.step(300, 0, &lifted);
    assert_eq!(dust.draw(300).count(), 0);
}

#[test]
fn the_unedited_town_supports_its_roofs_before_the_storm() {
    let mut play = Playground::open(Location::Dune).unwrap();
    let town = play.city.as_mut().unwrap();
    for &id in &town.buildings {
        town.district.wake(id);
    }
    let mut slipped = [false; 23];
    for i in 0..600 {
        while !play.tick(&mut Controls::default()).unwrap() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let town = play.city.as_ref().unwrap();
        for (flag, &ttl) in slipped.iter_mut().zip(&town.settling) {
            *flag |= ttl != 0;
        }
        if i % 10 == 0 {
            std::thread::sleep(std::time::Duration::from_millis(3));
        }
    }
    let fallen: Vec<_> = slipped
        .iter()
        .enumerate()
        .filter_map(|(i, f)| f.then_some(i))
        .collect();
    assert!(fallen.is_empty(), "released from {fallen:?}");
}

#[test]
fn the_foundations_reach_all_voxels_in_each_building_envelope() {
    let (scene, _, _) = build().unwrap();
    let g = scene.grids().next().unwrap().1;
    let mut broken = 0;
    for (i, p) in SITES.iter().enumerate() {
        let [lo, hi] = p.bounds();
        let size = hi - lo + IVec3::ONE;
        let mut occupied = vec![false; (size.x * size.y * size.z) as usize];
        let index = |v: IVec3| (v - lo).dot(IVec3::new(1, size.x, size.x * size.y)) as usize;
        let mut queue = Vec::new();
        for x in lo.x..=hi.x {
            for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    let at = IVec3::new(x, y, z);
                    if g.voxel_solid(at) {
                        if z == hi.z {
                            queue.push(at);
                        } else {
                            occupied[index(at)] = true;
                        }
                    }
                }
            }
        }
        while let Some(at) = queue.pop() {
            for step in [
                IVec3::X,
                IVec3::Y,
                IVec3::Z,
                IVec3::NEG_X,
                IVec3::NEG_Y,
                IVec3::NEG_Z,
            ] {
                let b = at + step;
                if p.contains(b) && std::mem::take(&mut occupied[index(b)]) {
                    queue.push(b);
                }
            }
        }
        let count = occupied.iter().filter(|v| **v).count();
        if let Some(n) = occupied.iter().position(|v| *v) {
            let j = n as i32;
            let at = lo + IVec3::new(j % size.x, (j / size.x) % size.y, j / (size.x * size.y));
            eprintln!("detached at plot {i}: {count} cells e.g. {at}");
            broken += count;
        }
    }
    assert_eq!(broken, 0);
}

#[test]
fn the_same_sand_weighs_on_a_roof_and_balances_on_opposite_sides() {
    let mut d = roxlap_fluids::granular::Drift::new([-2, -2], [5, 5]);
    let at = [0, 0, -1];
    d.wall(at, true);
    d.pour([1, 0, -1], FULL);
    d.pour([1, 0, -2], FULL);
    assert!(loads::force(&d, at).x < 0.);
    d.pour([-1, 0, -1], FULL);
    d.pour([-1, 0, -2], FULL);
    assert_eq!(loads::force(&d, at), DVec3::ZERO);
    d.pour([0, -1, -1], FULL);
    d.pour([0, 1, -1], FULL / 2);
    let sideways = loads::force(&d, at);
    assert!((sideways.y - 0.18 * loads::WEIGHT).abs() < 1e-6);
    d.pour([0, 1, -1], FULL / 2);
    assert_eq!(loads::force(&d, at), DVec3::ZERO);
    d.pour([0, 0, -2], FULL);
    d.pour([0, 0, -3], FULL / 2);
    let load = loads::force(&d, at);
    assert!((load.z - 1.5 * loads::WEIGHT).abs() < 1e-6);
    assert_eq!(load.truncate(), glam::DVec2::ZERO);
    d.take([0, 0, -2], FULL);
    assert_eq!(loads::force(&d, at), DVec3::ZERO);
}

#[test]
#[ignore = "runs a full storm with asynchronous structural failures and a checkpoint in the square"]
fn tanit_peak_checkpoint_resumes_under_load() {
    fn run(p: &mut Playground, count: usize) {
        let now = std::time::Instant::now();
        for _ in 0..count {
            while !p.tick(&mut Controls::default()).unwrap() {
                assert!(now.elapsed().as_secs() < 90);
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("peak");
    let mut p = Playground::open(Location::Dune).unwrap();
    run(&mut p, 180);
    let load = |p: &Playground| {
        p.city
            .as_ref()
            .unwrap()
            .dune
            .as_ref()
            .unwrap()
            .field
            .sand
            .inventory()
    };
    let total = load(&p);
    p.cut(Cut::Collapse);
    run(&mut p, 1440);
    assert_eq!(total, load(&p));
    let city = p.city.as_ref().unwrap();
    let poses = city.people.poses();
    let grains = city
        .dune
        .as_ref()
        .unwrap()
        .field
        .sand
        .occupied()
        .collect::<Vec<_>>();
    let fallen = city.people.fallen();
    let title = city.title();
    eprintln!("saving {title}, {fallen} fallen");
    assert!(fallen > 0);
    p.save(&path).unwrap();
    drop(p);
    let mut p = Playground::load(Location::Dune, &path).unwrap();
    let city = p.city.as_ref().unwrap();
    assert_eq!(city.title(), title);
    assert!(city.dune.as_ref().unwrap().field.sand.occupied().eq(grains));
    assert_eq!(poses, city.people.poses());
    run(&mut p, 1500);
    assert_eq!(load(&p), total);
    let city = p.city.as_ref().unwrap();
    assert!(city.title().contains("calm"));
    let field = &city.dune.as_ref().unwrap().field;
    assert!(field.depth(0, 0) > 24.);
    eprintln!(
        "{} stock={} fallen={}",
        city.title(),
        total,
        city.people.fallen()
    );
}

#[test]
fn the_dust_samples_the_front_and_spreads_with_the_breeze() {
    let mut dust = Veil::default();
    let sites: Vec<_> = (0..135).map(|i| [i as f32, 2., 4.]).collect();
    dust.step(6, 1, &sites);
    let at_birth: Vec<_> = dust.draw(6).map(|(p, _, a)| (p.pos[0], a)).collect();
    assert_eq!(at_birth, [(6., 0), (51., 0), (96., 0)]);
    let (middle, _, alpha) = dust.draw(42).next().unwrap();
    let near = |a: f32, b: f32| (a - b).abs() < 0.01;
    assert!(near(middle.pos[0], 49.27) && near(middle.pos[1], 7.628) && near(middle.pos[2], -12.5));
    assert_eq!(
        (middle.right[0], middle.up[1], middle.forward[2], alpha),
        (28., 12., 12.5, 38)
    );
    dust.step(78, 0, &sites);
    assert_eq!(dust.draw(78).count(), 0);
}

#[test]
fn the_flyover_clears_the_town_and_the_lookout() {
    let (scene, _, _) = build().unwrap();
    let g = scene.grids().next().unwrap().1;
    let mut previous = None;
    for frame in 0..500 {
        let eye = DVec3::from_array(camera(frame).pos);
        let at = eye.floor().as_ivec3();
        assert!(
            eye.is_finite() && !g.voxel_solid(at) && !layout::ground(at),
            "frame {frame} at {eye}"
        );
        if let Some(from) = previous
            && !matches!(frame, 78 | 132 | 195 | 266)
        {
            assert!(eye.distance(from) < 4., "jump at frame {frame}");
        }
        previous = Some(eye);
    }
}
