use super::*;

#[test]
fn the_ochre_palette_tracks_the_slope_in_grid_space() {
    let palette = [
        0xff_ce75, 0xe3_9a41, 0xff_bd62, 0xe6_973f, 0xef_a446, 0xf2_ab50,
    ];
    let mut counts = [0; 6];
    for y in 0..24 {
        for x in 0..48 {
            let tint = tint(IVec3::new(x, y, 150 - (x + y) / 4));
            let i = palette
                .iter()
                .position(|&v| 0x8000_0000 | v == tint.0)
                .unwrap();
            counts[i] += 1;
        }
    }
    assert_eq!(counts, [14, 15, 140, 253, 156, 574]);
}

#[test]
fn a_receding_lip_can_lag_but_must_never_bridge_a_new_roof() {
    let old = Stack {
        top: 2.,
        limit: 8,
        ..Stack::default()
    };
    let empty = Stack::default();
    let lip = empty.ease(old);
    assert!((lip.top - 0.81).abs() < 0.001);
    assert_eq!(lip.mask(3.24, 255, false), 7);
    assert_eq!(lip.mask(3.24, 1, false), 7);
    let step = Stack {
        top: 1.,
        limit: 4,
        ..empty
    }
    .ease(old);
    assert_eq!(step.mask(7.5, 255, false), 255);
    assert_eq!(old.mask(3.6, 7, false), 7);
    assert_eq!(old.mask(3.6, 7, true), 15);
    assert_eq!(old.mask(2.4, 7, false), 7);
    assert_eq!(old.mask(2.4, 7, true), 3);
    let trace = Stack { top: 0.013, ..old };
    assert_eq!(trace.mask(0.9, 1, false), 0);
    let roof = Stack {
        floor: 1,
        top: 1.75,
        ..old
    };
    assert_eq!(roof.ease(old).mask(7., 0, false), 0b111_0000);
    assert!((roof.ease(old).top - roof.top).abs() < 0.001);
}

#[test]
fn a_shallow_lintel_and_quiet_corners_keep_their_own_masks() {
    let mut scene = Scene::new();
    let s = Surface::new(&mut scene, [0; 2], [84, 92], 180, 4);
    let mut skin = Skin::new(&s, &mut scene);
    assert_eq!(
        scene.grid(skin.id).unwrap().gpu_residency_hint,
        Some(([0; 3], [3, 3, 1]))
    );
    let mut d = Drift::new([0; 2], [84, 92]);
    d.wall([3, 5, -1], true);
    d.pour([3, 5, -2], FULL);
    skin.update(&mut scene, &d, true, false);
    assert_eq!(skin.changed.iter().filter(|v| **v).count(), 9);
    assert!(!skin.settling);
    let p = IVec3::new(13, 21, 153);
    assert!(scene.grid(skin.id).unwrap().voxel_solid(p));
    d.take([3, 5, -2], FULL);
    skin.edit(&mut scene, &d);
    assert!(!scene.grid(skin.id).unwrap().voxel_solid(p));
    assert_eq!(skin.changed.iter().filter(|v| **v).count(), 9);
}

#[test]
fn isolated_high_grains_publish_a_clipped_halo_without_seeding_the_floor() {
    use roxlap_scene::{DirtyExtent, Grid};
    let mut grid = Grid::new(GridTransform::at_scale(glam::DVec3::ZERO, 1.));
    let mut batch = batch::Batch::new(128, 128);
    let mut columns = vec![0u128; 128 * 128];
    for (x, y, lo, hi) in [
        (0, 0, IVec3::new(0, 0, 31), IVec3::new(1, 1, 33)),
        (127, 127, IVec3::new(126, 126, 31), IVec3::new(127, 127, 33)),
    ] {
        columns[x + 128 * y] = 1 << 127;
        batch.mark(x, y, 1 << 127);
        batch.flush(&mut grid, &columns);
        assert_eq!(
            grid.take_chunk_dirty(IVec3::ZERO),
            Some(DirtyExtent::Bbox(lo, hi))
        );
        let at = IVec3::new(x as i32, y as i32, 32);
        assert!(grid.voxel_solid(at));
        assert!(!grid.voxel_solid(at.with_z(BASE - 1)));
        batch.flush(&mut grid, &columns);
        assert_eq!(grid.take_chunk_dirty(IVec3::ZERO), None);
    }
}
