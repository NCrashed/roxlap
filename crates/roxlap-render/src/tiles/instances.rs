use super::{Key, TileDelta, offset};
use crate::{
    DynSpriteTransform, PreparedSpriteModel, SceneRenderer, SpriteInstanceId, SpriteModelId,
};
use glam::DVec3;
use roxlap_scene::GridTransform;
use std::collections::{BTreeMap, HashMap};
use std::hash::Hash;

impl From<GridTransform> for DynSpriteTransform {
    fn from(t: GridTransform) -> Self {
        let axis = |v: DVec3| (t.rotation * v * t.voxel_world_size).as_vec3().to_array();
        Self {
            pos: t.origin.as_vec3().to_array(),
            right: axis(DVec3::X),
            up: axis(DVec3::Y),
            forward: axis(DVec3::Z),
        }
    }
}

pub(super) fn placement(mut pose: GridTransform, key: Key) -> GridTransform {
    pose.origin += pose.rotation * (offset(key).as_dvec3() * pose.voxel_world_size);
    pose
}

struct Object {
    pose: GridTransform,
    shared: Option<SpriteInstanceId>,
    live: BTreeMap<Key, (SpriteModelId, SpriteInstanceId)>,
}

impl Default for Object {
    fn default() -> Self {
        Self {
            pose: GridTransform::identity(),
            shared: None,
            live: BTreeMap::new(),
        }
    }
}

impl Object {
    fn release(&mut self, r: &mut SceneRenderer) {
        if let Some(instance) = self.shared.take() {
            r.remove_sprite_instance(instance);
        }
        for (model, instance) in std::mem::take(&mut self.live).into_values() {
            r.remove_sprite_instance(instance);
            r.remove_sprite_model(model);
        }
    }

    fn instantiate(&mut self, r: &mut SceneRenderer, key: Key, model: SpriteModelId) {
        let xf = placement(self.pose, key).into();
        let instance = r
            .add_sprite_instance_posed(model, xf)
            .expect("newly registered tile");
        self.live.insert(key, (model, instance));
    }

    fn edit(
        &mut self,
        r: &mut SceneRenderer,
        key: Key,
        page: PreparedSpriteModel,
        spare: &mut Vec<SpriteModelId>,
    ) -> Option<PreparedSpriteModel> {
        if page.kv6().voxels.is_empty() {
            if let Some((model, instance)) = self.live.remove(&key) {
                r.remove_sprite_instance(instance);
                spare.push(model);
            }
        } else if let Some(&(model, _)) = self.live.get(&key) {
            r.refresh_sprite_model_with_materials(model, page.kv6(), &page.materials);
        } else if let Some(model) = spare.pop() {
            r.refresh_sprite_model_with_materials(model, page.kv6(), &page.materials);
            self.instantiate(r, key, model);
        } else {
            return Some(page);
        }
        None
    }
}

/// Render-side collection of editable objects keyed by application IDs.
/// Each object has one pose and either a borrowed model or private tiles.
/// Keep it with one renderer. Call [`Self::clear`] before discarding the
/// collection or resetting the renderer's model registry.
///
/// ```
/// use roxlap_render::{SceneRenderer, TiledSprites, TileDelta};
/// use roxlap_scene::GridTransform;
/// use std::collections::HashMap;
/// fn update(r: &mut SceneRenderer, sprites: &mut TiledSprites<u64>,
///           id: u64, change: TileDelta, pose: GridTransform) {
///     sprites.apply(r, HashMap::from([(id, change)]));
///     sprites.set_pose(r, id, pose);
/// }
/// ```
pub struct TiledSprites<K> {
    objects: HashMap<K, Object>,
}

impl<K> Default for TiledSprites<K> {
    fn default() -> Self {
        Self {
            objects: HashMap::new(),
        }
    }
}

impl<K: Copy + Eq + Hash> TiledSprites<K> {
    /// Start an object with a borrowed model. Pair with
    /// [`crate::VoxelTiles::shared`]. A stale model leaves the object intact.
    pub fn attach(&mut self, r: &mut SceneRenderer, id: K, model: SpriteModelId) -> bool {
        let pose = self
            .objects
            .get(&id)
            .map_or_else(GridTransform::identity, |o| o.pose);
        let Some(instance) = r.add_sprite_instance_posed(model, pose.into()) else {
            return false;
        };
        let object = self.objects.entry(id).or_default();
        object.release(r);
        object.shared = Some(instance);
        true
    }

    /// Apply one frame's changes, at most one delta per object. Only new
    /// tiles allocate models. They share one backend upload across objects.
    pub fn apply(&mut self, r: &mut SceneRenderer, updates: HashMap<K, TileDelta>) {
        let mut sites = Vec::new();
        let mut models = Vec::new();
        let mut spare = Vec::new();
        for (id, delta) in updates {
            let object = self.objects.entry(id).or_default();
            if delta.replace {
                object.release(r);
            }
            for (key, page) in delta.pages {
                if let Some(model) = object.edit(r, key, page, &mut spare) {
                    sites.push((id, key));
                    models.push(model);
                }
            }
        }
        for model in spare {
            r.remove_sprite_model(model);
        }
        for ((id, key), model) in sites.into_iter().zip(r.add_prepared_sprite_models(models)) {
            self.objects
                .get_mut(&id)
                .expect("object in current batch")
                .instantiate(r, key, model);
        }
    }

    /// Place the object's pivot at `pose.origin`. New tiles inherit this
    /// transform. Returns false if the ID has no registered object.
    pub fn set_pose(&mut self, r: &mut SceneRenderer, id: K, pose: GridTransform) -> bool {
        let Some(object) = self.objects.get_mut(&id) else {
            return false;
        };
        object.pose = pose;
        if let Some(instance) = object.shared {
            r.set_sprite_instance_transform(instance, pose.into());
        }
        for (&key, &(_, instance)) in &object.live {
            r.set_sprite_instance_transform(instance, placement(pose, key).into());
        }
        true
    }

    /// Remove missing objects and release their private models.
    pub fn retain(&mut self, r: &mut SceneRenderer, mut keep: impl FnMut(K) -> bool) {
        self.objects.retain(|&id, object| {
            let keep = keep(id);
            if !keep {
                object.release(r);
            }
            keep
        });
    }

    /// Release every owned instance and private model. Shared models
    /// remain registered with their original owner.
    pub fn clear(&mut self, r: &mut SceneRenderer) {
        self.retain(r, |_| false);
    }
}
