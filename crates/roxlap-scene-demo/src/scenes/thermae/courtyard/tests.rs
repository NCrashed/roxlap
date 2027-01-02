use super::plot::*;
use roxlap_fluids::granular::FULL;

#[test]
fn the_room_stays_empty_until_a_breach_then_sand_spills_inside() {
    let mut w = Plot::new();
    w.wind = -1;
    let stock = w.stock();
    for _ in 0..420 {
        w.step();
        assert_eq!(w.stock(), stock);
    }
    assert_eq!(w.inside(), 0);
    assert!(w.change(Edit::Breach));
    for _ in 0..90 {
        w.step();
    }
    eprintln!("breach -> {} cells", w.inside() / u64::from(FULL));
    assert!(w.inside() > 10 * u64::from(FULL));
    assert_eq!(w.stock(), stock);
}

#[test]
fn moving_the_window_keeps_the_same_doorway_and_deposit_as_full_3d() {
    let mut a = Plot::new();
    a.change(Edit::Door);
    a.wind = -1;
    let mut b = a.clone();
    b.sand.refine(|_| true);
    let initial = a.stock();
    let mut arrival = [0, 0];
    let mut times = [std::time::Duration::ZERO; 2];
    let mut peak = 0;
    for t in 1..=480 {
        if t % 24 == 0 {
            a.focus([0, 44 - (t / 24) * 4]);
        }
        for (i, p) in [&mut a, &mut b].into_iter().enumerate() {
            let start = std::time::Instant::now();
            p.step();
            times[i] += start.elapsed();
            assert_eq!(p.stock(), initial);
            if arrival[i] == 0 && p.inside() > u64::from(FULL) {
                arrival[i] = t;
            }
        }
        peak = peak.max(a.sand.storage_bytes());
        if t % 40 == 0 {
            assert!(a.sand.occupied().eq(b.sand.occupied()));
            eprintln!(
                "{t}: inside {:.1} max {} ridge {} detail {}",
                a.inside() as f64 / f64::from(FULL),
                a.sand.occupied().map(|(p, _)| -p[2]).max().unwrap(),
                a.sand
                    .occupied()
                    .filter(|(p, _)| p[1] > 15)
                    .map(|(_, q)| u64::from(q))
                    .sum::<u64>()
                    / u64::from(FULL),
                a.sand.detail_count()
            );
        }
    }
    eprintln!(
        "arrival {arrival:?} elapsed {times:?} bytes {peak} vs {} stock {initial}",
        b.sand.storage_bytes()
    );
    assert!(arrival[0] > 0 && arrival[0] == arrival[1]);
    assert!(a.sand.storage_bytes() < b.sand.storage_bytes());
    assert!(!a.change(Edit::Door));
}

#[test]
fn dig_under_a_drift_save_during_fall_and_reload_after_a_round_trip() {
    let file = tempfile::tempdir().unwrap();
    let path = file.path().join("test.rxs");
    let mut a = Plot::new();
    let n = a.stock();
    a.wind = -1;
    for _ in 0..103 {
        a.step();
    }
    a.focus([0, 24]);
    let (x, y) = (0, 36);
    assert_eq!(a.sand.sample([x, y, -5]), Some(FULL));
    a.scoop([x, y, -1]);
    assert!(a.bag > 0);
    a.drop([0, -19, -17]);
    assert!(a.change(Edit::Roof));
    a.step();
    a.focus([200, 0]);
    a.save(&path).unwrap();
    let mut b = Plot::load(&path).unwrap();
    b.focus([0, 24]);
    for _ in 0..70 {
        a.step();
        b.step();
    }
    assert!(a.inside() > 0);
    assert_eq!(b.stock(), n);
    assert_eq!(b.bag, a.bag);
    assert!(a.sand.occupied().eq(b.sand.occupied()));
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[55] ^= 255;
    std::fs::write(&path, bytes).unwrap();
    assert!(Plot::load(&path).is_err());
}

#[test]
fn the_shovel_respects_a_wall_and_pours_only_what_it_carried() {
    let mut p = Plot::new();
    let stock = p.stock();
    p.scoop([0, 31, -4]);
    assert_eq!(p.bag, 81 * u64::from(FULL));
    p.drop([CENTRE, FRONT, -1]);
    assert_eq!(p.bag, 81 * u64::from(FULL));
    p.drop([CENTRE, FRONT + 1, -1]);
    assert_eq!(p.inside(), 0);
    let remaining = p.bag;
    assert_eq!(remaining, 49 * u64::from(FULL));
    p.drop([CENTRE, FRONT - 1, -1]);
    let placed = remaining - p.bag;
    assert!(placed > 0);
    assert_eq!(p.inside(), placed);
    p.scoop([CENTRE, FRONT + 1, -1]);
    assert_eq!(p.inside(), placed);
    assert_eq!(p.stock(), stock);
}

#[test]
fn the_shovel_places_the_last_fraction_of_a_cell() {
    let mut p = Plot::new();
    p.bag = u64::from(FULL) + 1;
    let stock = p.stock();
    p.drop([0, -19, -1]);
    assert_eq!(p.bag, 0);
    assert_eq!(p.inside(), u64::from(FULL) + 1);
    assert_eq!(p.stock(), stock);
}

#[test]
fn the_arched_opening_cut_roof_and_stairs_match_the_survey() {
    let mut p = Plot::new();
    assert_eq!((p.tick, p.wind), (0, 0));
    // The asymmetric crest is further upwind on the east side.
    assert!(p.sand.sample([12, 40, -13]).unwrap() > 0);
    assert_eq!(p.sand.sample([-12, 40, -13]), Some(0));
    assert!(p.stock().abs_diff(646_265_632) < 128);
    let sealed = |d: &Plot| house().filter(|&p| d.sand.sample(p).is_none()).count();
    let footprint = 33 * 23 + 14 * (2 * 33 + 2 * 21);
    assert_eq!(sealed(&p), footprint);
    let walls = p.sand.detail_count();
    p.focus([1, 35]);
    assert_eq!(p.sand.detail_count(), walls + 17 * 17);
    p.focus([300, 80]);
    assert_eq!(p.sand.detail_count(), walls);
    assert_eq!(walls, 33 * 23 + 7 * 29 + PALMS.len());
    for x in [14, 20] {
        for (y, rise) in [(5, 1), (4, 2), (-5, 6), (-16, 12), (-23, 15)] {
            assert_eq!(p.sand.sample([x, y, -rise]), None);
            assert_eq!(p.sand.sample([x, y, -rise - 1]), Some(0));
        }
    }
    for (x, y) in PALMS {
        assert_eq!(p.sand.sample([x, y, -19]), None);
        assert!(p.sand.sample([x, y, -20]).is_some());
    }
    p.change(Edit::Door);
    let arch = [8, 10, 11, 11, 12, 11, 11, 10, 8];
    for (x, h) in (-8..=0).zip(arch) {
        assert_eq!(p.sand.sample([x, FRONT, -h]), Some(0));
        assert_eq!(p.sand.sample([x, FRONT, -h - 1]), None);
    }
    assert_eq!(sealed(&p), footprint - arch.iter().sum::<i32>() as usize);
    assert!(p.change(Edit::Door));
    assert_eq!(sealed(&p), footprint);
    p.change(Edit::Breach);
    assert!(p.shell.breach);
    assert_eq!(sealed(&p), footprint - 51);
    assert_eq!(p.sand.sample([3, FRONT, -6]), Some(0));
    assert_eq!(p.sand.sample([3, FRONT, -7]), None);
    assert!(p.change(Edit::Roof));
    assert!(p.shell.roof_hole);
    assert_eq!(sealed(&p), footprint - 51 - 110);
    assert_eq!(p.sand.sample([-5, -23, -ROOF]), Some(0));
    assert_eq!(p.sand.sample([5, -14, -ROOF]), Some(0));
    p.sand.pour([0, -19, -ROOF], FULL);
    p.sand.pour([6, FRONT, -1], FULL);
    assert_eq!(p.inside(), 0);
    assert!(p.step());
    assert_eq!(p.tick, 1);
    assert!(p.inside() > 0);
}

#[test]
fn the_parapet_shields_only_the_roof_and_gusts_replay_after_a_save() {
    // The gust sequence is part of the checkpoint recipe. Count pickup
    // skips over 1024 gusts at the hatch, below it and past each edge.
    let skips = |p| (0..3072).step_by(3).filter(|&t| sheltered(p, t)).count();
    assert_eq!(skips([0, -19, -ROOF - 1]), 680);
    assert_eq!(skips([0, -19, -ROOF]), 18);
    assert_eq!(skips([RIGHT + 1, -19, -ROOF - 1]), 27);
    assert_eq!(skips([LEFT - 1, -19, -ROOF - 1]), 39);
    assert_eq!(skips([0, BACK - 1, -ROOF - 1]), 25);
    assert_eq!(skips([0, FRONT + 1, -ROOF - 1]), 23);
}

#[test]
fn a_buried_roof_protects_the_room_until_excavation() {
    let mut p = Plot::new();
    p.wind = -1;
    // A perfectly synchronous wind used to draw parallel bars across
    // the roof. Count long, visible runs above the hatch during gusts.
    let mut stripes = 0;
    for tick in 1..=1100 {
        p.step();
        if tick >= 1050 {
            for y in -23..=-14 {
                let mut run = 0;
                for x in -5..=5 {
                    let load = p.sand.sample([x, y, -ROOF - 1]).unwrap();
                    run = if load >= FULL / 4 { run + 1 } else { 0 };
                    stripes += usize::from(run >= 8);
                }
            }
        }
    }
    assert!(stripes < 100, "long streaks on the roof: {stripes}");
    assert_eq!(p.inside(), 0);
    let above = p
        .sand
        .occupied()
        .filter(|([x, y, z], _)| (-5..=5).contains(x) && (-23..=-14).contains(y) && *z < -ROOF)
        .map(|(_, q)| u64::from(q))
        .sum::<u64>();
    eprintln!("Sand above hatch {above}");
    assert!(above > u64::from(FULL));
    p.wind = 0;
    for _ in 0..960 {
        p.step();
    }
    assert!(!p.step());
    assert_eq!(p.sand.tick([0, 0]).active, 0);
    p.change(Edit::Roof);
    assert!(p.step());
    assert_eq!(p.inside(), 0); // first layer fills the former roof plane
    assert!(p.step());
    assert!(p.inside() > 0);
}

#[test]
fn changed_recipe_or_wrong_inventory_is_not_a_valid_resume() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("slot");
    let mut p = Plot::new();
    p.wind = 2;
    p.save(&path).unwrap();
    assert!(Plot::load(&path).is_err());
    p.wind = 1;
    p.bag = 1;
    p.save(&path).unwrap();
    assert!(Plot::load(&path).is_err());
}

#[test]
fn tool_raycast_stairs_footing_and_door_agree_with_the_visible_grid() {
    use super::*;
    use crate::scene_api::InputState;
    use roxlap_scene::point_overlaps_solid;
    let mut yard = Yard::new(Plot::new());
    let solid = |s: &Scene, pos: [f64; 3]| {
        point_overlaps_solid(s, pos.into(), roxlap_scene::Solidity::default())
    };
    let door = [-12., -26., 164.];
    let room = [-12., -43., 164.];
    assert!(solid(&yard.scene, door));
    assert!(!solid(&yard.scene, room));
    yard.change(Edit::Door);
    assert!(!solid(&yard.scene, door));
    yard.change(Edit::Door);
    assert!(solid(&yard.scene, door));
    yard.change(Edit::Breach);
    assert!(!solid(&yard.scene, [25., -23., f64::from(FLOOR - 24)]));
    let mut cam = CameraRig::from_pose(look_at([2., 134., 60.], [2., 134., 170.]));
    assert_eq!(yard.tool(&cam, true), "Dug sand");
    assert!(yard.plot.bag > 0);
    let before = yard.plot.stock();
    cam.pos = [-12., -43., 150.];
    assert_eq!(yard.tool(&cam, false), "Poured sand");
    assert!(yard.plot.inside() > 0);
    yard.advance(0.1, cam.pos);
    assert_eq!(yard.plot.stock(), before);
    let mut cam = CameraRig::from_pose(look_at([67., 46., 157.], [67., -110., 157.]));
    let mut body = walk::body(&cam);
    for _ in 0..165 {
        walk::advance(
            &mut body,
            &yard.scene,
            yard.surface.id,
            &mut cam,
            InputState {
                forward: true,
                ..Default::default()
            },
            1. / 60.,
        );
    }
    assert!(
        body.pos().y < -76. && body.pos().z <= 124.,
        "{:?}",
        body.pos()
    );
    cam.pos = [2., 144., 91.];
    let mut body = walk::body(&cam);
    for _ in 0..90 {
        walk::advance(
            &mut body,
            &yard.scene,
            yard.surface.id,
            &mut cam,
            InputState::default(),
            1. / 60.,
        );
    }
    assert!(body.on_ground());
    assert!(body.pos().z < 145.);
    let position = body.pos();
    yard.plot.scoop(cell(position + DVec3::Z));
    yard.publish();
    for _ in 0..40 {
        walk::advance(
            &mut body,
            &yard.scene,
            yard.surface.id,
            &mut cam,
            InputState::default(),
            1. / 60.,
        );
    }
    assert!(body.pos().z > position.z + 1.);
}

#[test]
fn moving_sand_does_not_redraw_the_whole_dune_each_gust() {
    use super::{FLOOR, Scene, plot, surface};
    let mut scene = Scene::new();
    let mut s = surface::Surface::new(&mut scene, plot::LO, plot::DIMS, FLOOR, PITCH);
    let mut p = Plot::new();
    p.wind = -1;
    let mut changes = 0;
    for t in 0..140 {
        p.step();
        let old = s.masks().to_vec();
        s.sync(&mut scene, &p.sand);
        if t >= 100 {
            // The yard ahead of the house, across 13 gusts.
            changes += old
                .iter()
                .zip(s.masks())
                .skip(80 * usize::from(plot::DIMS[0]) * 2)
                .filter(|(a, b)| a != b)
                .count();
        }
    }
    assert!(
        (1000..40000).contains(&changes),
        "{changes} changed columns"
    );
}

#[test]
fn courtyard_motion_tracks_the_drift_clock_even_when_frames_are_skipped() {
    let mut plot = Plot::new();
    plot.wind = -1;
    let mut reference = plot.clone();
    let mut yard = super::Yard::new(plot);
    let at = [0., 0., 80.];
    for _ in 0..3 {
        reference.step();
    }
    yard.advance(0.101, at);
    assert_eq!(yard.plot.tick, 3);
    assert!(reference.sand.occupied().eq(yard.plot.sand.occupied()));
    assert!(!yard.surface.spray().is_empty());
    assert_eq!(
        yard.scene
            .render_grids()
            .filter(|(_, g)| g.presentation_only)
            .count(),
        1
    );
    yard.advance(0., at);
    assert_eq!(yard.plot.tick, 3);
    yard.publish();
    assert!(yard.surface.spray().is_empty());
}
