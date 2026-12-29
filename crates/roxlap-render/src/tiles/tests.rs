use super::*;
use crate::{Backend, VoxColor};
use glam::IVec3;

const RED: VoxColor = VoxColor(0x80_ff_00_00);
const BLUE: VoxColor = VoxColor(0x80_00_00_ff);

#[test]
fn shared_to_empty_still_retires_the_original_and_noop_frames_are_free() {
    let source = &[][..];
    let mut t = VoxelTiles::shared(IVec3::ZERO, &[]);
    assert!(t.publish(source, Backend::Cpu).is_none());
    t.changed([IVec3::ZERO]);
    let changes = t.publish(source, Backend::Cpu).unwrap();
    assert!(changes.replaces_all());
    assert_eq!(changes.keys().count(), 0);
    assert!(t.publish(source, Backend::Cpu).is_none());
}

#[test]
fn edits_after_worker_preparation_use_the_latest_pixels_and_drop_removed_tiles() {
    let p = IVec3::new(8, 3, -7);
    let far = p + IVec3::X * 32;
    let mut t = VoxelTiles::new(p, &[(BLUE.rgb_part(), 5)]);
    t.prepare(&[(p, RED), (far, RED)][..], Backend::Gpu);
    t.changed([p, far]);
    let mut source = vec![(p, BLUE)];
    let first = t.publish(&source[..], Backend::Gpu).unwrap();
    assert!(first.replaces_all());
    assert_eq!(first.keys().collect::<Vec<_>>(), [[0; 3]]);
    assert_eq!(first.model([0; 3]).unwrap().voxels[0].col, BLUE.0);
    source.push((far, RED));
    t.changed([far, far]);
    let edit = t.publish(&source[..], Backend::Cpu).unwrap();
    assert!(!edit.replaces_all());
    assert_eq!(edit.keys().collect::<Vec<_>>(), [[1, 0, 0]]);
    source.pop();
    t.changed([far]);
    assert!(
        t.publish(&source[..], Backend::Cpu)
            .unwrap()
            .model([1, 0, 0])
            .unwrap()
            .voxels
            .is_empty()
    );
    t.rebuild();
    let empty = t.publish(&[][..], Backend::Cpu).unwrap();
    assert!(empty.replaces_all() && empty.keys().next().is_none());
}

const PIVOT: IVec3 = IVec3::splat(32);

#[test]
fn shared_model_becomes_pages_once_then_only_dirty_pages_cross_threads() {
    let mut t = VoxelTiles::shared(PIVOT, &[]);
    let far = PIVOT - 64 * IVec3::X;
    let v = [(PIVOT, RED), (far, BLUE), (far + IVec3::Z, RED)];
    t.changed([]);
    assert!(t.publish(&v[..], Backend::Cpu).is_none());
    t.changed([far]);
    let first = t.publish(&v[..], Backend::Cpu).unwrap();
    assert!(first.replaces_all());
    assert_eq!(first.keys().collect::<Vec<_>>(), [[-2, 0, 0], [0; 3]]);
    t.changed([far, far + IVec3::Z]);
    let cut = t.publish(&v[..1], Backend::Cpu).unwrap();
    assert_eq!(cut.keys().collect::<Vec<_>>(), [[-2, 0, 0]]);
    assert!(cut.model([-2, 0, 0]).unwrap().voxels.is_empty());
    assert!(cut.model([0; 3]).is_none());
    assert!(t.publish(&v[..1], Backend::Cpu).is_none());
    t.rebuild();
    let rebuilt = t.publish(&v[..1], Backend::Cpu).unwrap();
    assert!(rebuilt.replaces_all() && rebuilt.keys().len() == 1);
}

#[test]
fn indexed_edits_and_late_changes_never_rescan_an_untouched_tile() {
    use std::cell::Cell;
    struct Source(Cell<u32>, Cell<u32>);
    impl VoxelSource for Source {
        fn cells(&self) -> impl Iterator<Item = (IVec3, VoxColor)> + '_ {
            self.0.set(self.0.get() + 1);
            [(PIVOT, RED), (PIVOT + IVec3::X * 32, BLUE)].into_iter()
        }
        fn cells_in_box(
            &self,
            lo: IVec3,
            hi: IVec3,
        ) -> impl Iterator<Item = (IVec3, VoxColor)> + '_ {
            self.1.set(self.1.get() + 1);
            assert_eq!(lo, IVec3::new(48, 16, 16));
            assert_eq!(hi, IVec3::new(79, 47, 47));
            std::iter::empty()
        }
    }
    let grid = Source(Cell::new(0), Cell::new(0));
    let mut tiles = VoxelTiles::new(PIVOT, &[]);
    let far = PIVOT + IVec3::X * 32;
    tiles.prepare(&grid, Backend::Cpu);
    tiles.changed([far, far]);
    tiles.prepare(&grid, Backend::Cpu);
    let delta = tiles.publish(&grid, Backend::Cpu).unwrap();
    assert_eq!(delta.keys().collect::<Vec<_>>(), [[0; 3]]);
    assert_eq!(delta.model([0; 3]).unwrap().voxels[0].col, RED.0);
    tiles.changed([far, far + IVec3::Z]);
    assert!(tiles.publish(&grid, Backend::Cpu).is_some());
    assert!(tiles.publish(&grid, Backend::Cpu).is_none());
    assert_eq!((grid.0.get(), grid.1.get()), (1, 2));
}

#[test]
fn rebuild_discards_obsolete_preparation_and_preserves_materials() {
    let map = [(BLUE.rgb_part(), 5)];
    let mut t = VoxelTiles::new(PIVOT, &map);
    t.prepare(&[(PIVOT, RED)][..], Backend::Cpu);
    t.rebuild();
    let p = PIVOT + IVec3::Y * 64;
    let cells = [(p, BLUE)];
    let update = t.publish(&cells[..], Backend::Gpu).unwrap();
    assert_eq!(update.keys().collect::<Vec<_>>(), [[0, 2, 0]]);
    assert_eq!(update.pages[&[0, 2, 0]].materials, map);
    t.changed([p]);
    let edit = t.publish(&cells[..], Backend::Gpu).unwrap();
    assert_eq!(edit.pages[&[0, 2, 0]].materials, map);
}

#[test]
fn tile_reads_do_not_wrap_at_signed_coordinate_limits() {
    let v = [(IVec3::MIN, RED), (IVec3::MAX, BLUE)];
    for (p, index) in [(IVec3::MIN, 16), (IVec3::MAX, 15)] {
        let model = tile_model(&v[..], PIVOT, tile(PIVOT, p));
        assert_eq!(model.voxels.len(), 1);
        assert_eq!(model.ylen[index][index], 1);
        assert_eq!(model.voxels[0].z as usize, index);
    }
}

#[test]
fn prepared_tiles_match_live_geometry_across_signed_page_boundaries() {
    let mut grid = Vec::new();
    for x in -2..=2 {
        for y in -2..=2 {
            for z in -2..=2 {
                let at = IVec3::new(15 + x, -16 + y, 48 + z);
                grid.push((at, VoxColor(RED.0 + (x + y + z + 6) as u32)));
            }
        }
    }
    let mut tiles = VoxelTiles::new(PIVOT, &[]);
    tiles.prepare(&grid[..], Backend::Gpu);
    let batch = tiles.publish(&grid[..], Backend::Gpu).unwrap();
    assert_eq!(batch.keys().len(), 8);
    for key in batch.keys() {
        let model = batch.model(key).unwrap();
        let reference = tile_model(&grid[..], PIVOT, key);
        assert_eq!(model.xlen, reference.xlen);
        assert_eq!(model.ylen, reference.ylen);
        assert_eq!(model.voxels, reference.voxels);
    }
}

#[test]
fn neighbouring_pages_share_a_face_after_rotation_and_scaling() {
    use glam::{DQuat, DVec3};
    let pose = roxlap_scene::GridTransform {
        origin: DVec3::new(0.75, -10., 4.),
        rotation: DQuat::from_rotation_x(0.65) * DQuat::from_rotation_y(0.3),
        voxel_world_size: 0.375,
    };
    let lower = IVec3::new(15, 48, -17);
    let upper = lower + IVec3::Z;
    let grid = [(lower, RED), (upper, BLUE)];
    assert_eq!(tile(PIVOT, lower), [-1, 1, -2]);
    assert_eq!(tile(PIVOT, upper), [-1, 1, -1]);
    let seam = pose.origin + pose.rotation * ((upper - PIVOT).as_dvec3() * pose.voxel_world_size);
    for (p, z, face) in [(lower, 31, 16.), (upper, 0, -16.)] {
        let key = tile(PIVOT, p);
        let model = tile_model(&grid[..], PIVOT, key);
        assert_eq!(model.voxels.len(), 1);
        assert_eq!(model.ylen[31][0], 1);
        assert_eq!(model.voxels[0].z, z);
        let center = instances::placement(pose, key).origin;
        let corner = center + pose.rotation * (DVec3::new(15., -16., face) * pose.voxel_world_size);
        assert!(corner.distance(seam) < 1e-8);
    }
}
