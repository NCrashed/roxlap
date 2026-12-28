use super::super::build;
use super::*;
use crate::sound::city::Effect;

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
        group.act(16, ground, None, &mut sounds);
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
    group.strike(&scene, from, to, &mut audio);
    group.strike(&scene, from, to, &mut audio);
    assert_eq!(audio.len(), 1);
    assert_eq!(group.down.iter().flatten().count(), 1);
    assert!(group.down[5].is_some());
    group.advance(scene.grid(id).unwrap(), None, &mut audio);
    assert!(group.poses()[5].0[2].y < head.y - 0.5);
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
