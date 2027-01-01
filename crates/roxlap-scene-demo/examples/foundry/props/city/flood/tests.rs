use super::*;
use crate::{
    play::{Controls, Location, Playground},
    props::cascade::Cut,
};

#[test]
fn kallipolis_cold_start_holds_water_and_dry_streets() {
    let mut p = Playground::open(Location::Flood).unwrap();
    run(&mut p, 120);
    let f = p.port.as_ref().unwrap();
    assert_eq!(f.water.street.volume(), 0.);
    assert_eq!(f.water.lake, LAKE);
    assert_eq!(f.water.tanks, [TANK; 2]);
    assert!(f.town.settling.iter().all(|n| *n == 0));
}

#[test]
fn actual_open_area_and_sill_control_release() {
    let (mut scene, _, _) = build().unwrap();
    let mut port = Port::new(&scene).unwrap();
    let grid = scene.grid_mut(port.town.grid).unwrap();
    let open = |g: &mut roxlap_scene::Grid, x, z| {
        g.set_rect(IVec3::new(214, 0, z), IVec3::new(x, 0, z), None);
    };
    open(grid, 234, 140);
    port.water.tick(grid);
    assert_eq!(port.water.lake, LAKE);
    open(grid, 239, 50);
    port.water.tick(grid);
    assert_eq!(port.water.lake, LAKE);
    open(grid, 239, 140);
    port.water.tick(grid);
    assert!(port.water.lake < LAKE);
    assert!(port.water.street.volume() > 0.);
    assert!((port.water.total() - INITIAL).abs() < 1e-5);
}

#[test]
fn kallipolis_charge_reaches_the_quay_with_real_structural_damage() {
    let mut p = Playground::open(Location::Flood).unwrap();
    let mut broken = 0u32;
    let mut rush = false;
    for tick in 0..900 {
        if tick == 60 {
            p.cut(Cut::Collapse);
        }
        run(&mut p, 1);
        rush |= p
            .take_sounds()
            .iter()
            .any(|cue| cue.effect == crate::sound::city::Effect::Torrent);
        let f = p.port.as_ref().unwrap();
        for (i, &ttl) in f.town.settling.iter().enumerate() {
            if ttl > 0 {
                broken |= 1 << i;
            }
        }
        assert!((f.water.total() - INITIAL).abs() < 0.001);
    }
    let f = p.port.as_ref().unwrap();
    assert!(rush);
    assert!(f.water.sea > 10_000.);
    assert!(f.water.hits.count_ones() >= 5);
    assert!((broken >> 3).count_ones() >= 4);
    assert_ne!((broken >> 5) & 15, 0, "aqueducts withstood the whole flood");
    let houses = (broken >> 9) & 0xfff;
    assert!(houses.count_ones() >= 2);
    eprintln!(
        "After 14 s: {} wetted sites, {} houses shedding masonry, {:.2} m³ at sea",
        f.water.hits.count_ones(),
        houses.count_ones(),
        f.water.sea / 4096.
    );
}

fn run(p: &mut Playground, ticks: usize) {
    let mut input = Controls::default();
    let since = std::time::Instant::now();
    for _ in 0..ticks {
        while !p.tick(&mut input).unwrap() {
            assert!(since.elapsed().as_secs() < 30);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

#[test]
fn one_tower_spills_locally_and_a_save_preserves_the_flood() {
    let mut p = Playground::open(Location::Flood).unwrap();
    p.cut(Cut::Column);
    // Structural baking runs concurrently. A headless test may execute
    // hundreds of empty simulation ticks before the first result is ready.
    for _ in 0..160 {
        run(&mut p, 12);
        if p.port.as_ref().unwrap().water.tanks[0] < TANK * 0.5 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let water = &p.port.as_ref().unwrap().water;
    assert!(water.tanks[0] < TANK * 0.5);
    assert_eq!(water.tanks[1], TANK);
    assert_eq!(water.discharge, 0.);
    assert!(water.street.volume() > 0.);
    assert!((water.total() - INITIAL).abs() < 0.001);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("flood");
    let before = (water.clock, water.street.volume(), water.tanks);
    p.save(&path).unwrap();
    let mut restored = Playground::load(Location::Flood, &path).unwrap();
    let again = &restored.port.as_ref().unwrap().water;
    assert_eq!(again.clock, before.0);
    assert_eq!(again.street.volume(), before.1);
    assert_eq!(again.tanks, before.2);
    restored.cut(Cut::Collapse);
    run(&mut restored, 80);
    let w = &restored.port.as_ref().unwrap().water;
    assert!(w.lake < LAKE * 0.99);
    assert!((w.total() - INITIAL).abs() < 0.001);
}

#[test]
fn broken_span_spills_upstream_and_partial_tank_edits_hold() {
    let (mut scene, _, _) = build().unwrap();
    let mut port = Port::new(&scene).unwrap();
    let g = scene.grid_mut(port.town.grid).unwrap();
    let w = &mut port.water;
    let drop = IVec3::new(112, BRANCH[0], 78);
    g.set_rect(drop, drop + IVec3::Z * 5, None);
    let at = IVec3::new(-17, BRANCH[1], 88);
    g.set_rect(at, at + IVec3::Z * 2, None);
    assert!(w.tick(g));
    assert_eq!(w.falls.len(), 1);
    assert_eq!(w.falls[0].0, drop);
    assert_eq!(w.channel_start(0), 112);
    assert!(w.pipes[0] < TROUGH);
    assert_eq!(w.tanks, [TANK; 2]);
    g.set_rect(at, at + IVec3::Z * 3, None);
    assert!(w.tick(g));
    assert!(w.tanks[1] < TANK);
    assert!((w.total() - INITIAL).abs() < 0.001);
    w.sea = f64::NAN;
    assert!(w.restore(g).is_err());
}

#[test]
fn a_dry_broken_inlet_stays_within_the_valley() {
    let (mut scene, _, _) = build().unwrap();
    let mut port = Port::new(&scene).unwrap();
    let g = scene.grid_mut(port.town.grid).unwrap();
    let at = IVec3::new(218, BRANCH[0], 78);
    g.set_rect(at, at + IVec3::Z, None);
    let w = &mut port.water;
    w.lake = 0.;
    w.pipes[0] = 0.;
    w.sea = LAKE + TROUGH;
    assert!(!w.tick(g));
    assert!(w.falls.is_empty());
    assert_eq!(w.total(), INITIAL);
}

#[test]
fn both_tower_charges_can_land_in_the_same_step() {
    let mut p = Playground::open(Location::Flood).unwrap();
    p.cut(Cut::Column);
    p.cut(Cut::Gate);
    run(&mut p, 1);
    let port = p.port.as_ref().unwrap();
    for y in BRANCH {
        assert!(
            !p.scene
                .grid(port.town.grid)
                .unwrap()
                .voxel_solid(IVec3::new(-2, y + 15, BED - 3))
        );
    }
    assert_eq!(port.water.lake, LAKE);
}

#[test]
fn the_eye_sees_the_water_only_inside_the_actual_pools() {
    let (scene, _, _) = build().unwrap();
    let port = Port::new(&scene).unwrap();
    let s = port.sheet();
    assert!(s.immersion([310., 0., 55.99]).is_none());
    assert_eq!(s.immersion([310., 0., 56.1]).unwrap().level, 56.);
    assert!(s.immersion([310., 0., 180.]).is_none());
    assert!(s.immersion([-17., 88., 75.]).is_some());
    assert!(s.immersion([-17., 88., 140.]).is_none());
    assert!(s.immersion([149., 0., 151.]).is_none());
}
#[test]
fn residents_walk_the_port_then_the_flow_takes_them_downstream() {
    let mut p = Playground::open(Location::Flood).unwrap();
    let poses = |p: &Playground| p.port.as_ref().unwrap().town.people.poses();
    let start = poses(&p);
    assert!(!start.is_empty() && start.iter().all(|pose| pose.pelvis().z > 155.));
    run(&mut p, 60);
    assert_ne!(poses(&p), start);
    assert_eq!(p.port.as_ref().unwrap().town.people.fallen(), 0);
    p.cut(Cut::Collapse);
    let mut carried = vec![false; start.len()];
    for _ in 0..39 {
        run(&mut p, 10);
        for ((hit, a), b) in carried.iter_mut().zip(&start).zip(poses(&p)) {
            *hit |= b.pelvis().x < a.pelvis().x - 40. && b.pelvis().z < 157.;
        }
    }
    assert!(p.port.as_ref().unwrap().town.people.fallen() >= 6);
    assert!(carried.iter().filter(|hit| **hit).count() >= 2);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("flood");
    p.save(&path).unwrap();
    let mut restored = Playground::load(Location::Flood, &path).unwrap();
    assert_eq!(poses(&p), poses(&restored));
    run(&mut restored, 4);
    assert!(poses(&restored).iter().all(|p| p.pelvis().is_finite()));
}

#[test]
fn the_v3_port_ends_before_resident_records() {
    let (scene, _, _) = build().unwrap();
    let mut p = Port::new(&scene).unwrap();
    p.water.clock = 482;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v3");
    let mut out = Writer::create(&path).unwrap();
    p.save_environment(&mut out).unwrap();
    // In v3 this is where the checkpoint resumes reading debris.
    out.write(&94u32).unwrap();
    out.commit().unwrap();
    let mut input = Reader::open(&path).unwrap();
    let old = Port::load(&scene, &mut input, 3).unwrap();
    assert_eq!(input.read::<u32>().unwrap(), 94);
    input.finish().unwrap();
    assert_eq!(old.water.clock, 482);
    assert_eq!(old.town.people.poses(), p.town.people.poses());
}

#[test]
fn intact_aqueducts_hold_their_weight_when_all_spans_wake() {
    let mut p = Playground::open(Location::Flood).unwrap();
    let town = &mut p.port.as_mut().unwrap().town;
    for &id in &town.buildings[5..9] {
        town.district.wake(id);
    }
    for n in 0..60 {
        run(&mut p, 10);
        let port = p.port.as_ref().unwrap();
        assert_eq!(
            &port.town.settling[5..9],
            &[0; 4],
            "step {} water {} pending {} resident {}",
            (n + 1) * 10,
            port.water.street.volume(),
            port.town.pending,
            port.town.resident
        );
        assert_eq!(port.water.street.volume(), 0.);
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(p.port.as_ref().unwrap().town.pending, 0);
}

#[test]
fn the_surge_enters_the_intact_temple_and_covers_the_raised_floor() {
    let (mut scene, _, _) = build().unwrap();
    let mut p = Port::new(&scene).unwrap();
    p.breach(&mut scene);
    let g = scene.grid(p.town.grid).unwrap();
    let mut inside = 0.0_f64;
    let mut front = 0.0_f64;
    let at = DVec3::new(-190., 4., 168.);
    for _ in 0..420 {
        p.water.tick(g);
        if let Some(c) = p.sample(DVec3::new(-138., 4., 168.)) {
            front = front.max(c.bed_z - c.surface_z);
        }
        if let Some(c) = p.sample(at) {
            assert_eq!(c.bed_z, f64::from(BED - 6));
            if inside < 5. && c.surface_z < 165. {
                let s = Sheet::new(&p.water);
                assert!(s.immersion(at.to_array()).is_some());
            }
            inside = inside.max(c.bed_z - c.surface_z);
        }
    }

    assert!(inside > 5., "temple {inside} front {front}");
    assert!((p.water.total() - INITIAL).abs() < 0.01);
}

#[test]
fn both_sides_of_the_temple_entrance_pass_water_but_the_piers_hold() {
    let (scene, _, _) = build().unwrap();
    let mut p = Port::new(&scene).unwrap();
    let mut passes = |x, y| p.water.street.pour(river::cell(x, y), 1., [0.; 2]);
    for sign in [1, -1] {
        assert!(passes(-154, 4 * sign), "blocked opening at y={}", 4 * sign);
        assert!(!passes(-154, 11 * sign));
        assert!(!passes(-194, 24 * sign));
    }
}

impl Port {
    pub(crate) fn lower_lake_for_test(&mut self, depth: f64) {
        self.water.lake = AREA * depth;
        self.water.sea = LAKE - self.water.lake;
        self.sheet = Arc::new(Sheet::new(&self.water));
    }
}
