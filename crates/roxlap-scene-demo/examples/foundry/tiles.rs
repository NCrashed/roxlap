//! A renderer model has fixed dimensions. Grow in independently posed pages
//! so even a long, thin structure only pays for the regions it occupies.
use crate::{
    edit::{PIVOT, materials},
    props::pose,
};
use glam::{DVec3, I64Vec3, IVec3};
use roxlap_physics::{BodyState, VoxelVolume};
use roxlap_render::{
    Backend, DynSpriteTransform, Kv6, PreparedSpriteModel, SceneRenderer, SpriteInstanceId,
    SpriteModelId,
};
use std::collections::{BTreeMap, BTreeSet};

const SIDE: i64 = 32;
type Key = [i32; 3];

/// Start a detached block on a 16-cell collision page. Longer axes start
/// on a render tile boundary as well. Choose the pivot nearest the middle.
pub fn fragment_origin(lo: IVec3, hi: IVec3) -> IVec3 {
    let side = SIDE as i32;
    let half = IVec3::splat(side / 2);
    let extent = hi - lo;
    lo + IVec3::select(
        extent.cmplt(half),
        IVec3::ZERO,
        (extent / (2 * side)) * side + half,
    )
}

fn tile(p: IVec3) -> Key {
    (p.as_i64vec3() - PIVOT.as_i64vec3() + I64Vec3::splat(SIDE / 2))
        .div_euclid(I64Vec3::splat(SIDE))
        .as_ivec3()
        .to_array()
}

fn offset(key: Key) -> I64Vec3 {
    IVec3::from_array(key).as_i64vec3() * SIDE
}

fn tile_origin(key: Key) -> I64Vec3 {
    PIVOT.as_i64vec3() + offset(key) - I64Vec3::splat(SIDE / 2)
}

fn index([x, y, z]: [u32; 3]) -> usize {
    let side = SIDE as u32;
    ((x * side + y) * side + z) as usize
}

fn dense_model(cells: &[Option<roxlap_render::VoxColor>]) -> Kv6 {
    let side = SIDE as u32;
    Kv6::from_fn(side, side, side, |x, y, z| cells[index([x, y, z])])
}

pub fn tile_model(grid: &VoxelVolume, key: Key) -> Kv6 {
    let origin = tile_origin(key);
    // Edge tiles can straddle i32 limits. Clip the query only, keeping
    // the original tile origin for the local voxel coordinates.
    let lo = origin.max(IVec3::MIN.as_i64vec3()).as_ivec3();
    let hi = (origin + I64Vec3::splat(SIDE - 1))
        .min(IVec3::MAX.as_i64vec3())
        .as_ivec3();
    let mut dense = vec![None; SIDE.pow(3) as usize];
    for (p, color) in grid.cells_in_box(lo, hi) {
        dense[index((p.as_i64vec3() - origin).as_uvec3().to_array())] = Some(color);
    }
    dense_model(&dense)
}

fn center(body: BodyState, scale: f64, key: Key) -> DVec3 {
    body.position + body.rotation * (offset(key).as_dvec3() * scale)
}

/// The simulation tracks edited pages without owning a live instance.
#[derive(Default)]
pub struct Tiles {
    pub shared: bool,
    sent: bool,
    dirty: BTreeSet<Key>,
    prepared: BTreeMap<Key, PreparedSpriteModel>,
}

pub struct Changes {
    pub replace: bool,
    pub fresh: BTreeMap<Key, PreparedSpriteModel>,
    pub edited: Vec<(Key, Kv6)>,
}

impl Tiles {
    pub fn publish(&mut self, grid: &VoxelVolume, backend: Backend) -> Option<Changes> {
        if self.dirty.is_empty() {
            return None;
        }
        let replace = !self.sent;
        let fresh = self.take_fresh(grid, backend);
        let edited = self
            .take_changes()
            .into_iter()
            .map(|key| (key, tile_model(grid, key)))
            .collect();
        self.sent = true;
        Some(Changes {
            replace,
            fresh,
            edited,
        })
    }

    pub fn rebuild(&mut self, grid: &VoxelVolume) {
        self.prepared.clear();
        self.dirty.clear();
        self.shared = false;
        self.sent = false;
        self.dirty.extend(grid.cells().map(|(p, _)| tile(p)));
    }

    pub fn changed(&mut self, grid: &VoxelVolume, cells: impl IntoIterator<Item = IVec3>) {
        if self.shared {
            self.rebuild(grid);
        } else {
            for key in cells.into_iter().map(tile) {
                self.prepared.remove(&key);
                self.dirty.insert(key);
            }
        }
    }

    // A fresh fragment has no live instances. Scatter its populated cells
    // once, then reuse one dense tile for constant-time KV6 neighbour reads.
    pub fn prepare(&mut self, grid: &VoxelVolume, backend: Backend) {
        let mut pages = BTreeMap::<Key, Vec<_>>::new();
        for (p, color) in grid.cells() {
            let key = tile(p);
            let local = (p.as_i64vec3() - tile_origin(key)).as_uvec3().to_array();
            pages.entry(key).or_default().push((index(local), color));
        }
        let mut dense = vec![None; SIDE.pow(3) as usize];
        for (key, cells) in pages {
            dense.fill(None);
            for (i, color) in cells {
                dense[i] = Some(color);
            }
            let kv6 = dense_model(&dense);
            self.prepared
                .insert(key, PreparedSpriteModel::new(backend, kv6, &materials()));
        }
    }

    // Only new fragments can bypass the refresh path. Edits made after
    // worker preparation have already invalidated their own pages and
    // must stay dirty for publication, including newly empty ones.
    pub fn take_fresh(
        &mut self,
        grid: &VoxelVolume,
        backend: Backend,
    ) -> BTreeMap<Key, PreparedSpriteModel> {
        if self.sent || self.dirty.is_empty() {
            return BTreeMap::new();
        }
        if self.prepared.is_empty() {
            self.prepare(grid, backend);
        }
        let ready = std::mem::take(&mut self.prepared);
        for key in ready.keys() {
            self.dirty.remove(key);
        }
        ready
    }

    pub fn take_changes(&mut self) -> Vec<Key> {
        std::mem::take(&mut self.dirty).into_iter().collect()
    }
}

#[derive(Default)]
pub struct Instances {
    original: Option<SpriteInstanceId>,
    live: BTreeMap<Key, (SpriteModelId, SpriteInstanceId)>,
}

impl Instances {
    pub fn release(self, r: &mut SceneRenderer) -> usize {
        if let Some(id) = self.original {
            r.remove_sprite_instance(id);
        }
        let count = self.live.len();
        for (model, instance) in self.live.into_values() {
            r.remove_sprite_instance(instance);
            r.remove_sprite_model(model);
        }
        count
    }

    // All unedited crates can still share the compact original model.
    pub fn attach(&mut self, r: &mut SceneRenderer, model: SpriteModelId) {
        self.original = r.add_sprite_instance_posed(model, DynSpriteTransform::default());
    }

    pub fn upload(
        &mut self,
        key: Key,
        kv6: &Kv6,
        r: &mut SceneRenderer,
        pool: &mut Vec<SpriteModelId>,
    ) {
        if kv6.voxels.is_empty() {
            if let Some((model, instance)) = self.live.remove(&key) {
                r.remove_sprite_instance(instance);
                pool.push(model);
            }
            return;
        }
        let map = materials();
        if let Some(&(model, _)) = self.live.get(&key) {
            r.refresh_sprite_model_with_materials(model, kv6, &map);
            return;
        }
        let model = if let Some(model) = pool.pop() {
            r.refresh_sprite_model_with_materials(model, kv6, &map);
            model
        } else {
            r.add_sprite_model_with_materials(kv6, &map)
        };
        self.instantiate(key, model, r);
    }

    pub fn instantiate(&mut self, key: Key, model: SpriteModelId, r: &mut SceneRenderer) {
        let instance = r
            .add_sprite_instance_posed(model, DynSpriteTransform::default())
            .unwrap();
        self.live.insert(key, (model, instance));
    }

    pub fn pose(&self, body: BodyState, scale: f64, r: &mut SceneRenderer) {
        if let Some(original) = self.original {
            r.set_sprite_instance_transform(original, pose(body.position, body.rotation, scale));
        }
        for (&key, &(_, instance)) in &self.live {
            r.set_sprite_instance_transform(
                instance,
                pose(center(body, scale, key), body.rotation, scale),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architecture::{JADE, paint};
    use glam::DQuat;

    #[test]
    fn shared_model_becomes_pages_once_then_only_dirty_pages_cross_threads() {
        let mut tiles = Tiles {
            shared: true,
            ..Tiles::default()
        };
        let mut grid = VoxelVolume::default();
        grid.set_voxel(PIVOT, Some(paint(JADE)));
        assert!(tiles.publish(&grid, Backend::Cpu).is_none());
        let far = PIVOT + IVec3::X * 32;
        grid.set_voxel(far, Some(paint(JADE)));
        tiles.changed(&grid, [far]);
        let first = tiles.publish(&grid, Backend::Cpu).unwrap();
        assert!(first.replace && first.edited.is_empty());
        assert_eq!(first.fresh.len(), 2);
        assert!(tiles.publish(&grid, Backend::Cpu).is_none());

        grid.set_voxel(far, None);
        tiles.changed(&grid, [far]);
        let next = tiles.publish(&grid, Backend::Cpu).unwrap();
        assert!(!next.replace && next.fresh.is_empty());
        assert_eq!(next.edited.len(), 1);
        assert_eq!(next.edited[0].0, tile(far));
        assert!(next.edited[0].1.voxels.is_empty());
        tiles.rebuild(&grid);
        let rebuilt = tiles.publish(&grid, Backend::Cpu).unwrap();
        assert!(rebuilt.replace && rebuilt.fresh.len() == 1);
    }

    #[test]
    fn fresh_batch_consumes_ready_tiles_once_and_keeps_late_edits_dirty() {
        let mut tiles = Tiles::default();
        let mut grid = VoxelVolume::default();
        let far = PIVOT + IVec3::X * 32;
        grid.set_voxel(PIVOT, Some(paint(JADE)));
        grid.set_voxel(far, Some(paint(JADE)));
        tiles.rebuild(&grid);
        tiles.prepare(&grid, Backend::Cpu);
        grid.set_voxel(far, None);
        tiles.changed(&grid, [far]);
        let batch = tiles.take_fresh(&grid, Backend::Cpu);
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[&tile(PIVOT)].kv6().voxels.len(), 1);
        assert_eq!(tiles.take_changes(), [tile(far)]);
        assert!(tiles.take_fresh(&grid, Backend::Cpu).is_empty());
        tiles.rebuild(&grid);
        assert_eq!(tiles.take_fresh(&grid, Backend::Cpu).len(), 1);
        assert!(tiles.take_changes().is_empty());
    }

    #[test]
    fn edits_before_first_upload_invalidate_only_affected_prepared_tiles() {
        let mut tiles = Tiles::default();
        let mut grid = VoxelVolume::default();
        let far = PIVOT + IVec3::X * 32;
        grid.set_voxel(PIVOT, Some(paint(JADE)));
        grid.set_voxel(far, Some(paint(JADE)));
        tiles.rebuild(&grid);
        tiles.prepare(&grid, Backend::Cpu);
        assert_eq!(tiles.prepared.len(), 2);
        grid.set_voxel(far, None);
        tiles.changed(&grid, [far]);
        assert_eq!(tiles.prepared.len(), 1);
        assert!(!tiles.prepared.contains_key(&tile(far)));
        assert_eq!(tiles.prepared[&tile(PIVOT)].kv6().voxels.len(), 1);
        assert!(tiles.dirty.contains(&tile(far)));
        tiles.rebuild(&grid);
        assert!(tiles.prepared.is_empty());
    }

    #[test]
    fn tile_reads_do_not_wrap_at_signed_coordinate_limits() {
        let mut grid = VoxelVolume::default();
        for n in [i32::MIN + 1, i32::MAX - 1] {
            grid.set_voxel(IVec3::splat(n), Some(paint(JADE)));
        }
        for (n, index) in [(i32::MIN + 1, 17), (i32::MAX - 1, 14)] {
            let kv6 = tile_model(&grid, tile(IVec3::splat(n)));
            assert_eq!(kv6.voxels.len(), 1);
            assert_eq!(kv6.ylen[index][index], 1);
            assert_eq!(kv6.voxels[0].z as usize, index);
        }
    }

    #[test]
    fn prepared_tiles_match_live_geometry_across_signed_page_boundaries() {
        let mut grid = VoxelVolume::default();
        for x in -2..=2 {
            for y in -2..=2 {
                for z in -2..=2 {
                    let at = IVec3::new(15 + x, -16 + y, 48 + z);
                    grid.set_voxel(at, Some(paint(JADE + (x + y + z + 6) as u32)));
                }
            }
        }
        let mut tiles = Tiles::default();
        tiles.rebuild(&grid);
        tiles.prepare(&grid, Backend::Gpu);
        assert_eq!(tiles.prepared.len(), 8);
        for key in tiles.take_changes() {
            let model = tiles.prepared[&key].kv6();
            let reference = tile_model(&grid, key);
            assert_eq!(model.xlen, reference.xlen);
            assert_eq!(model.ylen, reference.ylen);
            assert_eq!(model.voxels, reference.voxels);
        }
    }

    #[test]
    fn neighbouring_pages_share_a_face_after_rotation_and_scaling() {
        let body = BodyState {
            position: DVec3::new(0.75, -10., 4.),
            rotation: DQuat::from_rotation_x(0.65) * DQuat::from_rotation_y(0.3),
            velocity: DVec3::ZERO,
            sleeping: false,
            suspended: false,
        };
        let mut v = VoxelVolume::default();
        let lower = IVec3::new(15, 48, -17);
        let upper = lower + IVec3::Z;
        assert_eq!(tile(lower), [-1, 1, -2]);
        assert_eq!(tile(upper), [-1, 1, -1]);
        v.set_voxel(lower, Some(paint(JADE)));
        v.set_voxel(upper, Some(paint(JADE)));
        let scale = 0.375;
        let seam = body.position + body.rotation * ((upper - PIVOT).as_dvec3() * scale);
        for (p, z, face) in [(lower, 31, 16.), (upper, 0, -16.)] {
            let key = tile(p);
            let model = tile_model(&v, key);
            assert_eq!(model.voxels.len(), 1);
            assert_eq!(model.ylen[31][0], 1);
            assert_eq!(model.voxels[0].z, z);
            let corner =
                center(body, scale, key) + body.rotation * (DVec3::new(15., -16., face) * scale);
            assert!(corner.distance(seam) < 1e-8);
        }
    }

    #[test]
    fn edit_invalidates_only_touched_pages_including_a_newly_empty_one() {
        let mut v = VoxelVolume::default();
        let mut tiles = Tiles::default();
        let far = PIVOT - 64 * IVec3::X;
        for p in [PIVOT, far, far + IVec3::Z] {
            v.set_voxel(p, Some(paint(JADE)));
        }
        tiles.rebuild(&v);
        assert_eq!(tiles.take_changes(), [[-2, 0, 0], [0; 3]]);
        let removed = [far, far + IVec3::Z];
        for p in removed {
            v.set_voxel(p, None);
        }
        tiles.changed(&v, removed);
        assert_eq!(tiles.take_changes(), [[-2, 0, 0]]);
        assert!(tile_model(&v, tile(far)).voxels.is_empty());
        assert!(tiles.take_changes().is_empty());
    }
}
