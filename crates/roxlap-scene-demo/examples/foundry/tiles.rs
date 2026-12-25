//! A renderer model has fixed dimensions. Grow in independently posed pages
//! so even a long, thin structure only pays for the regions it occupies.
use crate::{
    edit::{PIVOT, materials},
    props::pose,
};
use glam::{DVec3, I64Vec3, IVec3};
use roxlap_physics::{BodyState, VoxelVolume};
use roxlap_render::{DynSpriteTransform, Kv6, SceneRenderer, SpriteInstanceId, SpriteModelId};
use std::collections::{BTreeMap, BTreeSet};

const SIDE: i64 = 32;
type Key = [i32; 3];

fn tile(p: IVec3) -> Key {
    (p.as_i64vec3() - PIVOT.as_i64vec3() + I64Vec3::splat(SIDE / 2))
        .div_euclid(I64Vec3::splat(SIDE))
        .as_ivec3()
        .to_array()
}

fn offset(key: Key) -> I64Vec3 {
    IVec3::from_array(key).as_i64vec3() * SIDE
}

pub fn tile_model(grid: &VoxelVolume, key: Key) -> Kv6 {
    let origin = PIVOT.as_i64vec3() + offset(key) - I64Vec3::splat(SIDE / 2);
    Kv6::from_fn(SIDE as u32, SIDE as u32, SIDE as u32, |x, y, z| {
        let p = origin + I64Vec3::new(x.into(), y.into(), z.into());
        grid.voxel_color(IVec3::try_from(p).ok()?)
    })
}

fn center(body: BodyState, scale: f64, key: Key) -> DVec3 {
    body.position + body.rotation * (offset(key).as_dvec3() * scale)
}

#[derive(Default)]
pub struct Tiles {
    original: Option<SpriteInstanceId>,
    live: BTreeMap<Key, (SpriteModelId, SpriteInstanceId)>,
    dirty: BTreeSet<Key>,
}

impl Tiles {
    pub fn is_registered(&self) -> bool {
        self.original.is_some() || !self.live.is_empty()
    }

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

    pub fn rebuild(&mut self, grid: &VoxelVolume) {
        self.dirty.extend(self.live.keys().copied());
        self.dirty.extend(grid.cells().map(|(p, _)| tile(p)));
    }

    pub fn changed(&mut self, grid: &VoxelVolume, cells: &[IVec3]) {
        if self.original.is_some() {
            self.rebuild(grid);
        } else {
            self.dirty.extend(cells.iter().copied().map(tile));
        }
    }

    pub fn take_changes(&mut self) -> Vec<Key> {
        std::mem::take(&mut self.dirty).into_iter().collect()
    }

    fn upload(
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
        let instance = r
            .add_sprite_instance_posed(model, DynSpriteTransform::default())
            .unwrap();
        self.live.insert(key, (model, instance));
    }

    pub fn sync(
        &mut self,
        grid: &VoxelVolume,
        body: BodyState,
        scale: f64,
        r: &mut SceneRenderer,
        pool: &mut Vec<SpriteModelId>,
    ) {
        if let Some(original) = self.original {
            if self.dirty.is_empty() {
                r.set_sprite_instance_transform(
                    original,
                    pose(body.position, body.rotation, scale),
                );
                return;
            }
            r.remove_sprite_instance(original);
            self.original = None;
        }
        for key in self.take_changes() {
            self.upload(key, &tile_model(grid, key), r, pool);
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
        tiles.changed(&v, &removed);
        assert_eq!(tiles.take_changes(), [[-2, 0, 0]]);
        assert!(tile_model(&v, tile(far)).voxels.is_empty());
        assert!(tiles.take_changes().is_empty());
    }
}
