use super::*;
use glam::DVec3;
use std::collections::HashMap;

fn cube(color: VoxColor) -> Vec<(IVec3, VoxColor)> {
    let mut result = Vec::new();
    for x in -2..2 {
        for y in -2..2 {
            for z in -2..2 {
                result.push((IVec3::new(x, y, z), color));
            }
        }
    }
    result
}

#[test]
fn shared_copy_detaches_once_and_keeps_its_pose_across_rebuilds() {
    let (mut r, _) = renderer();
    let sky = centre(&mut r);
    let common = r.add_sprite_model(&Kv6::solid_cube(4, RED));
    let mut live = TiledSprites::default();
    let mut tiles = VoxelTiles::shared(IVec3::ZERO, &[]);
    let at = GridTransform::at(DVec3::new(32., 32., 20.));
    assert!(live.attach(&mut r, 1, common));
    assert!(live.attach(&mut r, 2, common));
    assert!(live.set_pose(&mut r, 1, at));
    assert_eq!(centre(&mut r), RED.0 & 0x00ff_ffff);
    for color in [GREEN, BLUE] {
        let cells = cube(color);
        tiles.changed(cells.iter().map(|(p, _)| *p));
        let change = tiles.publish(&cells[..], Backend::Cpu).unwrap();
        live.apply(&mut r, HashMap::from([(1, change)]));
        assert_eq!(centre(&mut r), color.0 & 0x00ff_ffff);
    }
    tiles.rebuild();
    let change = tiles.publish(&[][..], Backend::Cpu).unwrap();
    live.apply(&mut r, HashMap::from([(1, change)]));
    assert_eq!(centre(&mut r), sky);
    live.retain(&mut r, |id| id == 2);
    assert!(!live.set_pose(&mut r, 1, at));
    assert!(live.set_pose(&mut r, 2, at));
    assert_eq!(centre(&mut r), RED.0 & 0x00ff_ffff);
    live.clear(&mut r);
    assert_eq!(centre(&mut r), sky);
    assert!(r.remove_sprite_model(common));
    assert!(!live.attach(&mut r, 1, common));
}

#[test]
fn incremental_growth_reuses_a_slot_then_releases_all_private_instances() {
    let (mut r, _) = renderer();
    let sky = centre(&mut r);
    let mut live = TiledSprites::default();
    let mut tiles = VoxelTiles::new(IVec3::ZERO, &[]);
    let near = cube(RED);
    let far: Vec<_> = near
        .iter()
        .map(|(p, _)| (*p + IVec3::X * 32, BLUE))
        .collect();
    let first = tiles.publish(&near[..], Backend::Cpu).unwrap();
    live.apply(&mut r, HashMap::from([(1, first)]));
    let mut pose = GridTransform::at(DVec3::new(32., 32., 20.));
    live.set_pose(&mut r, 1, pose);
    assert_eq!(centre(&mut r), RED.0 & 0x00ff_ffff);
    tiles.changed([IVec3::ZERO, IVec3::X * 32]);
    let update = tiles.publish(&far[..], Backend::Cpu).unwrap();
    live.apply(&mut r, HashMap::from([(1, update)]));
    assert_eq!(centre(&mut r), sky);
    pose.origin.x -= 32.;
    live.set_pose(&mut r, 1, pose);
    assert_eq!(centre(&mut r), BLUE.0 & 0x00ff_ffff);
    tiles.changed([IVec3::X * 32]);
    let cut = tiles.publish(&[][..], Backend::Cpu).unwrap();
    live.apply(&mut r, HashMap::from([(1, cut)]));
    assert_eq!(centre(&mut r), sky);
    tiles.changed([IVec3::X * 32]);
    let add = tiles.publish(&far[..], Backend::Cpu).unwrap();
    live.apply(&mut r, HashMap::from([(1, add)]));
    assert_eq!(centre(&mut r), BLUE.0 & 0x00ff_ffff);
    live.clear(&mut r);
    assert_eq!(centre(&mut r), sky);
}
