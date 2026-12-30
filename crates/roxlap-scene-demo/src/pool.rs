//! Reuse sprite instances between snapshots of a changing fluid surface.
use roxlap_render::{
    BillboardLighting, DynSpriteTransform as Pose, Material, SceneRenderer, ShadowFlags,
    SpriteInstanceId as Part, SpriteModelId, VolumeUnits,
};
use roxlap_scene::VoxColor;

/// Instances of a single model reused in submission order.
pub struct Pool {
    model: SpriteModelId,
    material: Option<u8>,
    live: Vec<Part>,
    used: usize,
}

impl Pool {
    /// Share a registered model while keeping a separate list of instances.
    #[must_use]
    pub fn empty_like(&self) -> Self {
        Self {
            model: self.model,
            material: self.material,
            live: Vec::new(),
            used: 0,
        }
    }
    /// Register a uniformly coloured box with dimensions in voxels.
    pub fn new(r: &mut SceneRenderer, size: [u32; 3], color: u32) -> Self {
        Self {
            model: r.add_sprite_model(&roxlap_render::Kv6::from_fn(
                size[0],
                size[1],
                size[2],
                |_, _, _| Some(VoxColor(0x8000_0000 | color)),
            )),
            material: None,
            live: Vec::new(),
            used: 0,
        }
    }
    /// Register a unit box and its material in the specified palette slot.
    pub fn layered(r: &mut SceneRenderer, color: u32, id: u8, material: Material) -> Self {
        r.define_material(id, material);
        Self {
            material: Some(id),
            ..Self::new(r, [1; 3], color)
        }
    }

    // A single scaled voxel is a filled box. It contributes exactly one
    // entry and exit, independent of the height of the water column.
    /// Register a volumetric box with opacity measured per world unit.
    pub fn medium(r: &mut SceneRenderer, color: u32, material: u8, opacity: u8) -> Self {
        Self::layered(r, color, material, Material::volumetric(opacity))
    }

    /// Pose the next instance, applying alpha when the pool uses a material.
    pub fn put(&mut self, r: &mut SceneRenderer, xf: Pose, alpha: u8) -> Part {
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
            if let Some(material) = self.material {
                r.set_sprite_instance_material(id, material);
                r.set_sprite_instance_volume_units(id, VolumeUnits::World);
            }
            self.live.push(id);
        } else {
            r.set_sprite_instance_transform(self.live[self.used], xf);
        }
        let id = self.live[self.used];
        if self.material.is_some() {
            r.set_sprite_instance_alpha(id, alpha);
        }
        self.used += 1;
        id
    }
    /// Remove any unused instances and start the next update at slot zero.
    pub fn finish(&mut self, r: &mut SceneRenderer) {
        for id in self.live.drain(self.used..) {
            r.remove_sprite_instance(id);
        }
        self.used = 0;
    }
}
