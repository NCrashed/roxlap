use super::model::{Forge, Outlet};
use Outlet::{Door, Flue, Roof, Wall};
use roxlap_fluids::flow::FULL;

fn run(f: &mut Forge, n: usize) {
    for _ in 0..n {
        f.step();
        let m = f.world.inventory();
        assert_eq!(m.smoke + f.lost.smoke, f.fuel);
        assert_eq!(m.water + m.steam + f.lost.steam, f.poured);
        assert_eq!(
            f.world.total_energy() + f.lost.energy + f.tiles.energy() + f.iron.energy(),
            f.supplied
        );
    }
}

#[test]
fn the_door_feeds_the_flue_and_broken_masonry_releases_trapped_smoke() {
    let mut f = Forge::default();
    run(&mut f, 160);
    let warm = f.air(Flue);
    assert!(warm > 0.1 && f.air(Door) < -0.1);
    assert!(f.stream(Flue).smoke > 0);
    f.change(Door);
    run(&mut f, 120);
    assert_eq!(f.air(Door), 0.);
    assert!(f.air(Flue).abs() < 1e-5);
    f.change(Flue);
    run(&mut f, 60);
    let sealed = f.world.inventory().smoke;
    assert_eq!(f.air(Flue), 0.);
    run(&mut f, 30);
    assert!(f.world.inventory().smoke > sealed);
    f.change(Door);
    f.change(Roof);
    f.change(Roof);
    run(&mut f, 90);
    assert!(f.stream(Roof).smoke > 0);
    f.change(Wall);
    run(&mut f, 40);
    assert!(f.stream(Wall).smoke > 0);
}

#[test]
fn only_a_hot_workpiece_boils_the_bath_then_rain_falls_from_the_roof() {
    let mut hot = Forge::default();
    hot.change(Flue);
    run(&mut hot, 100);
    hot.fire = false;
    assert!(hot.iron.temperature_c() > 400.);
    hot.quench();
    run(&mut hot, 12);
    hot.quench(); // A second press in flight cannot restart the transfer.
    assert_eq!(hot.world.inventory().steam, 0);
    run(&mut hot, 30);
    assert!(hot.world.inventory().steam > u64::from(FULL) / 2);
    assert!(hot.iron.temperature_c() < 300.);
    run(&mut hot, 110);
    assert!(hot.condensed > 1000);
    let mut cold = Forge::default();
    cold.fire = false;
    cold.quench();
    run(&mut cold, 90);
    assert_eq!(cold.world.inventory().steam, 0);
    assert_eq!(cold.world.inventory().water, 3 * u64::from(FULL));
    for p in super::model::BATH {
        assert_eq!(cold.world.sample(p).unwrap().water, 3 * FULL / 4);
    }
}

#[test]
fn ports_match_the_cutouts_and_the_stove_and_tub_have_solid_bases() {
    use super::model::*;
    let f = Forge::default();
    for (p, n, lo, hi) in [
        (Door, 12, [4, -3, -3], [6, -3, 0]),
        (Flue, 6, [-4, -2, -13], [-2, -1, -13]),
        (Roof, 16, [0, -2, -7], [3, 1, -7]),
        (Wall, 9, [-9, -1, -6], [-9, 1, -4]),
    ] {
        let cells = p.cells().collect::<std::collections::BTreeSet<_>>();
        assert_eq!(cells.len(), n);
        for pos in cells {
            assert!(f.world.sample(pos).is_some());
            for i in 0..3 {
                assert!((lo[i]..=hi[i]).contains(&pos[i]));
            }
        }
    }
    assert_eq!(domain().count(), 19 * 7 * 8 + 6 * 6 - 18 - 4);
    for p in BATH {
        assert_eq!(f.world.sample([p[0], p[1], 0]), None);
    }
    assert_eq!(f.world.sample([-3, 0, -1]), None);
    assert!(f.world.sample([-3, 0, -2]).is_some());
}

#[test]
fn wind_drives_the_cold_forge_only_with_an_intake() {
    let mut f = Forge::default();
    f.fire = false;
    run(&mut f, 10);
    assert_eq!(f.air(Flue), 0.);
    f.gust();
    run(&mut f, 30);
    assert!(f.air(Flue) > 0.1);
    f.change(Door);
    run(&mut f, 10);
    assert!(f.air(Flue).abs() < 1e-5);
}

#[test]
fn the_damper_closes_every_flue_face_and_the_tongs_return_on_schedule() {
    use super::model::{CEILING, CYCLE};
    let mut f = Forge::default();
    for open in [true, false, true] {
        for [x, y, _] in Flue.cells() {
            assert_eq!(
                f.world.connected([x, y, -CEILING], [x, y, -CEILING - 1]),
                open
            );
        }
        f.change(Flue);
    }
    run(&mut f, 1);
    assert_eq!(f.fuel, 3 * u64::from(FULL / 28));
    assert_eq!(f.condensed, 0);
    f.quench();
    for tick in 0..CYCLE {
        assert_eq!(f.motion, Some(tick));
        run(&mut f, 1);
    }
    assert!(f.motion.is_none());
}

#[test]
fn broken_tiles_cannot_condense_steam() {
    use roxlap_fluids::flow::Species;
    for (flue, breach, missing) in [
        (true, false, 6),
        (false, false, 0),
        (false, true, 16),
        (true, true, 22),
    ] {
        let mut f = Forge::default();
        f.fire = false;
        if !flue {
            f.change(Flue);
        }
        if breach {
            f.change(Roof);
        }
        for x in -9..=9 {
            for y in -3..=3 {
                f.world.add([x, y, -7], Species::Steam, FULL / 4);
            }
        }
        f.step();
        assert_eq!(f.condensed, (19 * 7 - missing) * u64::from(FULL / 16));
        assert_eq!(f.rain.len() as u64, 19 * 7 - missing);
    }
}
