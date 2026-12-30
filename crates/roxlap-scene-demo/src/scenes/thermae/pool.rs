//! Reuse sprite instances between snapshots of a changing fluid surface.
use super::parts::model;
use roxlap_render::{
    BillboardLighting, DynSpriteTransform as Pose, Material, SceneRenderer, ShadowFlags,
    SpriteInstanceId as Part, SpriteModelId, VolumeUnits,
};

pub(super) struct Pool {
    model: SpriteModelId,
    volume: Option<u8>,
    live: Vec<Part>,
    used: usize,
}

impl Pool {
    pub(super) fn new(r: &mut SceneRenderer, size: [u32; 3], color: u32) -> Self {
        Self {
            model: r.add_sprite_model(&model(size, |_, _, _| Some(color))),
            volume: None,
            live: Vec::new(),
            used: 0,
        }
    }
    // A single scaled voxel is a filled box. It contributes exactly one
    // entry and exit, independent of the height of the water column.
    pub(super) fn medium(r: &mut SceneRenderer, color: u32, material: u8, opacity: u8) -> Self {
        r.define_material(material, Material::volumetric(opacity));
        Self {
            volume: Some(material),
            ..Self::new(r, [1; 3], color)
        }
    }

    pub(super) fn put(&mut self, r: &mut SceneRenderer, xf: Pose, alpha: u8) -> Part {
        if self.used == self.live.len() {
            let id = r.add_sprite_instance_posed(self.model, xf).unwrap();
            // Neither the interior faces nor the edges between two surface
            // patches should create hard shadows or have a side normal.
            r.set_sprite_instance_shadow_flags(
                id,
                ShadowFlags {
                    casts: false,
                    receives: false,
                },
            );
            r.set_sprite_instance_lighting(id, BillboardLighting::FullBright);
            if let Some(material) = self.volume {
                r.set_sprite_instance_material(id, material);
                r.set_sprite_instance_volume_units(id, VolumeUnits::World);
            }
            self.live.push(id);
        } else {
            r.set_sprite_instance_transform(self.live[self.used], xf);
        }
        let id = self.live[self.used];
        if self.volume.is_some() {
            r.set_sprite_instance_alpha(id, alpha);
        }
        self.used += 1;
        id
    }
    pub(super) fn finish(&mut self, r: &mut SceneRenderer) {
        for id in self.live.drain(self.used..) {
            r.remove_sprite_instance(id);
        }
        self.used = 0;
    }
}
