use super::super::build;
use super::*;
use crate::sound::city::Effect;

impl People {
    fn advance(&mut self, ground: &Grid, wave: Option<usize>, sounds: &mut Vec<Cue>) {
        self.advance_on(ground, None, wave, None, sounds);
    }
}

#[test]
fn the_square_the_road_and_the_arena_are_occupied() {
    let (scene, _, _) = build().unwrap();
    let g = scene.grids().next().unwrap().1;
    let mut group = People::default();
    let mut audio = Vec::new();
    let start = group.poses();
    for _ in 0..180 {
        group.advance(g, None, &mut audio);
    }
    let now = group.poses();
    for i in 0..N {
        assert!(
            group.down[i].is_none(),
            "lost footing {i} {:?}",
            start[i].0[0]
        );
        assert!(start[i].0[8].distance(now[i].0[8]) > 0.02, "no gesture {i}");
    }
    assert!(start[8].0[0].distance(now[8].0[0]) > 20.);
    for sound in [Effect::Market, Effect::Steel, Effect::Cheer] {
        assert!(audio.iter().any(|cue| cue.effect == sound));
    }
}

#[test]
fn the_flow_takes_the_street_before_the_stands_and_never_resurrects_people() {
    let (scene, _, _) = build().unwrap();
    let g = scene.grids().next().unwrap().1;
    let mut group = People::default();
    let mut audio = Vec::new();
    for t in 0..700 {
        group.advance(g, Some(t), &mut audio);
    }
    assert!(group.down[0].is_some());
    assert!(group.down[12].is_none());
    let before = group.poses()[12];
    for t in 700..960 {
        group.advance(g, Some(t), &mut audio);
    }
    assert!(group.down.iter().all(Option::is_some));
    let after = group.poses()[12];
    assert!(after.0[1].distance(before.0[1]) > 12.);
    assert!(after.0[1].z > 114.);
    assert!(audio.iter().any(|c| c.effect == Effect::Cry));
    let mut silent = Vec::new();
    for _ in 0..300 {
        group.advance(g, None, &mut silent);
    }
    assert!(silent.is_empty());
    assert!(
        group
            .poses()
            .iter()
            .all(|p| p.0.iter().all(|v| v.is_finite()))
    );
}

#[test]
fn full_patrol_and_mid_fall_save_preserve_the_same_skeletons() {
    use roxlap_physics::checkpoint::{Reader, Writer};
    let (scene, _, _) = build().unwrap();
    let g = scene.grids().next().unwrap().1;
    let mut group = People::default();
    let mut audio = Vec::new();
    for _ in 0..1800 {
        group.advance(g, None, &mut audio);
    }
    assert!(group.down.iter().all(Option::is_none));
    group.advance(g, Some(690), &mut audio);
    assert!(group.down[0].is_some() && group.down[12].is_none());
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("people");
    let mut out = Writer::create(&path).unwrap();
    out.write(&group).unwrap();
    out.commit().unwrap();
    let mut input = Reader::open(path).unwrap();
    let mut loaded = input.read::<People>().unwrap().checked().unwrap();
    input.finish().unwrap();
    for t in 691..713 {
        group.advance(g, Some(t), &mut audio);
        loaded.advance(g, Some(t), &mut audio);
    }
    assert_eq!(group.poses(), loaded.poses());
}

#[test]
fn a_missing_bench_only_drops_its_occupant() {
    let (mut scene, _, _) = build().unwrap();
    let g = scene.grids_mut().next().unwrap().1;
    let at = motion::actor(16, 0, false).at.floor().as_ivec3();
    g.set_voxel(at, None);
    let mut group = People::default();
    group.advance(g, None, &mut Vec::new());
    assert!(group.down[16].is_some());
    assert_eq!(group.down.iter().flatten().count(), 1);
}

#[test]
fn the_rare_fall_voice_is_attached_to_the_victim_and_never_retriggered() {
    let (mut scene, _, _) = build().unwrap();
    let ground = scene.grids_mut().next().unwrap().1;
    let actor = motion::actor(16, 0, false);
    ground.set_voxel(actor.at.floor().as_ivec3(), None);
    let mut heard = 0;
    for clock in 0..256 {
        let mut group = People {
            clock,
            ..People::default()
        };
        let mut sounds = Vec::new();
        group.act(16, ground, None, None, &mut sounds);
        assert!(group.down[16].is_some());
        if let Some(&voice) = sounds.first() {
            assert_eq!(voice.effect, Effect::Wilhelm);
            heard += 1;
            assert_eq!(voice.at, actor.at - DVec3::Z * 18.);
            group.advance(ground, None, &mut sounds);
            assert_eq!(sounds.iter().filter(|s| s.at == voice.at).count(), 1);
        }
    }
    assert!((1..32).contains(&heard), "heard {heard} in 256 falls");
}

#[test]
fn a_moving_ball_only_trips_the_exposed_actor_once() {
    let (mut scene, _, _) = build().unwrap();
    let mut group = People::default();
    let mut audio = vec![];
    let head = group.poses()[5].0[2];
    let from = head + DVec3::Y * 7.;
    let to = head + DVec3::Y * 4.;
    group.strike(&scene, to, to, &mut audio);
    group.strike(
        &scene,
        from - DVec3::Z * 10.,
        to - DVec3::Z * 10.,
        &mut audio,
    );
    let at = (head + DVec3::Y * 2.).floor().as_ivec3();
    let id = scene.grids().next().unwrap().0;
    let side = glam::IVec3::new(8, 0, 10);
    scene.grid_mut(id).unwrap().set_rect(
        at - side,
        at + side,
        Some(super::super::paint(0xdf_e7_ee)),
    );
    group.strike(&scene, from, to, &mut audio);
    assert!(audio.is_empty() && group.down.iter().all(Option::is_none));
    scene
        .grid_mut(id)
        .unwrap()
        .set_rect(at - side, at + side, None);
    assert!(group.strike(&scene, from, to, &mut audio));
    assert!(!group.strike(&scene, from, to, &mut audio));
    assert_eq!(audio.len(), 1);
    assert_eq!(group.down.iter().flatten().count(), 1);
    assert!(group.down[5].is_some());
    group.advance(scene.grid(id).unwrap(), None, &mut audio);
    assert!(
        group.poses()[5].0[2].y < head.y - 2.6,
        "head was {head}, now {}",
        group.poses()[5].0[2]
    );
}

#[test]
fn the_sweep_counts_a_tangent_head_hit_but_not_a_near_miss() {
    let pose = Pose([DVec3::ZERO; 15]);
    let scene = roxlap_scene::Scene::new();
    let sweep = |y| pose.contact(&scene, DVec3::new(-1., y, 0.), DVec3::X * 2.);
    assert_eq!(sweep(6.), Some(DVec3::ZERO));
    assert_eq!(sweep(6.001), None);
}

#[test]
fn the_stalls_leave_room_between_phrases_and_alarms_are_staggered() {
    let (scene, _, _) = build().unwrap();
    let ground = scene.grids().next().unwrap().1;
    let mut group = People::default();
    let mut events = Vec::new();
    let mut times = |effect, alarm| {
        let mut ticks = Vec::new();
        for t in 0..900 {
            events.clear();
            group.advance(ground, if alarm { Some(t) } else { None }, &mut events);
            for cue in &events {
                if cue.effect == effect {
                    ticks.push(t);
                }
            }
        }
        ticks
    };
    let market = times(Effect::Market, false);
    assert!((5..=8).contains(&market.len()));
    assert!(market.windows(2).all(|p| p[1] - p[0] >= 90));
    let calls = times(Effect::Cry, true);
    assert!((5..=9).contains(&calls.len()));
    assert!(calls.windows(2).all(|p| p[1] - p[0] >= 60));
    assert!(calls.last().unwrap() - calls[0] > 420);
}

#[test]
fn the_last_gladiator_lowers_the_sword_and_stops_lunging() {
    let (scene, _, _) = build().unwrap();
    let ground = scene.grids().next().unwrap().1;
    for victim in [12, 13] {
        let mut group = People::default();
        let other = 25 - victim;
        let mut out = vec![];
        let head = group.pose(victim).0[2];
        group.knock(victim, head, DVec3::Y, &mut out);
        for _ in 0..60 {
            group.advance(ground, None, &mut out);
        }
        let rest = group.pose(other);
        for _ in 0..BOUT * 2 {
            group.advance(ground, None, &mut out);
            let now = group.pose(other);
            assert!(now.0[0].distance(rest.0[0]) < 0.6);
            assert!(now.0[8].z > now.0[1].z + 4.);
        }
        assert!(
            !out.iter()
                .any(|e| matches!(e.effect, Effect::Steel | Effect::Cheer))
        );
        assert!(group.down[other].is_none());
    }
}

#[test]
fn flying_masonry_can_end_a_bout_but_slow_rubble_and_gaps_are_safe() {
    use crate::{
        architecture::paint,
        edit::PIVOT,
        play::SCALE,
        props::{Kind, Works},
    };
    use roxlap_physics::{Anchor, Body, Config, PhysicsWorld};
    for (speed, gap, expected) in [(0.25, false, false), (12., true, false), (12., false, true)] {
        let mut group = People::default();
        let head = group.pose(12).0[2];
        let mut world = PhysicsWorld::new(Config {
            units_per_meter: SCALE,
            ..Config::default()
        })
        .unwrap();
        let mut works = Works::default();
        let start = head - DVec3::Z * 5.;
        let mut body = Body::cuboid(start, DVec3::splat(2.), 12.);
        body.velocity = DVec3::Z * (speed * SCALE);
        works
            .prop(&mut world, body, Kind::DEBRIS, |g| {
                let paint = Some(paint(0xca_bb_84));
                let half = glam::IVec3::splat(2);
                let edge = glam::IVec3::X * 9;
                for x in [-edge, edge] {
                    g.set_rect(PIVOT + x - half, PIVOT + x + half, paint);
                }
                if !gap {
                    g.set_rect(PIVOT - half, PIVOT + half, paint);
                }
            })
            .unwrap();
        let mut out = vec![];
        group.before_step(&works, &world);
        let step = world
            .step(
                &roxlap_scene::Scene::new(),
                &[Anchor {
                    center: head,
                    radius: 128.,
                }],
            )
            .unwrap();
        assert!(step.advanced);
        group.after_step(&works, &world, &mut out);
        assert_eq!(
            group.down[12].is_some(),
            expected,
            "speed {speed} gap {gap}"
        );
        assert!(group.down[13].is_none());
        assert_eq!(out.len(), usize::from(expected));
    }
}

#[test]
fn a_sleeping_doll_can_be_picked_by_a_hand_but_not_through_a_wall() {
    let (scene, _, _) = build().unwrap();
    let ground = scene.grids().next().unwrap().1;
    let mut group = People::default();
    let mut out = vec![];
    group.knock(5, group.pose(5).0[2], DVec3::ZERO, &mut out);
    for _ in 0..300 {
        group.advance(ground, None, &mut out);
    }
    let hand = group.pose(5).0[5];
    let eye = hand - DVec3::Z * 20.;
    assert!(group.pick(eye, DVec3::Z, 5.).is_none());
    let (grip, _) = group.pick(eye, DVec3::Z, 40.).unwrap();
    let start = grip.point(&group).unwrap();
    for _ in 0..60 {
        grip.pull(&mut group, start - DVec3::Z * 24.);
        group.advance(ground, None, &mut out);
    }
    assert!(grip.point(&group).unwrap().z < start.z - 14.);
    assert!(group.checked().is_ok());
}

#[test]
fn a_fallen_spectator_stays_on_a_detached_stand_until_it_is_removed() {
    use crate::{
        architecture::paint,
        edit::PIVOT,
        props::{Kind, Works},
    };
    use roxlap_physics::{Body, Config, PhysicsWorld};
    use roxlap_scene::GridTransform;
    let mut group = People::default();
    let ground = Grid::new(GridTransform::identity());
    let mut world = PhysicsWorld::new(Config::default()).unwrap();
    let mut works = Works::default();
    let actor = motion::actor(16, 0, false);
    let at = actor.at + DVec3::Z * 5.;
    let slab = works
        .prop(
            &mut world,
            Body::cuboid(at, DVec3::new(26., 26., 1.), 50.),
            Kind::DEBRIS,
            |g| {
                let half = glam::IVec3::new(26, 26, 1);
                g.set_rect(PIVOT - half, PIVOT + half, Some(paint(0xca_bb_84)));
            },
        )
        .unwrap();
    let mut out = vec![];
    group.knock(16, actor.at, DVec3::ZERO, &mut out);
    let mut step = |group: &mut People, world: &PhysicsWorld| {
        group.before_step(&works, world);
        group.after_step(&works, world, &mut out);
        group.advance(&ground, None, &mut out);
        out.clear();
    };
    for _ in 0..300 {
        step(&mut group, &world);
    }
    let top = at.z - 1.;
    let hip = group.pose(16).0[0];
    assert!(
        (top - 5.0..top - 1.8).contains(&hip.z),
        "seat top {top}, hip {hip}"
    );
    world.remove(slab);
    for _ in 0..40 {
        step(&mut group, &world);
    }
    assert!(group.pose(16).0[0].z > top + 8.);
}

#[test]
fn pressure_wave_shelters_a_shopkeeper_in_a_deep_shadow() {
    use super::super::pressure::Front;
    let (scene, _, _) = build().unwrap();
    let g = scene.grids().next().unwrap().1;
    let mut group = People::default();
    let mut front = Front::default();
    let tick = arrival_at(group.actor(0, 1).at);
    let mut cues = Vec::new();
    front.shade_for_test();
    group.advance_on(g, None, Some(tick), Some(&front), &mut cues);
    assert!(group.down[0].is_none());
    group.advance_on(g, None, Some(tick + 1), Some(&Front::default()), &mut cues);
    assert!(group.down[0].is_some());
}
