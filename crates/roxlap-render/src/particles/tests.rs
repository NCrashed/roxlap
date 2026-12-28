use glam::{DVec3, IVec3};
use roxlap_formats::VoxColor;
use roxlap_scene::{GridTransform, Scene};

use super::sync::ParticleFacade;
use super::*;
use crate::handles::SlotHandle;
use crate::{BillboardLighting, ShadowFlags, SpriteModelId};

mod carve;
mod collision;
mod emitters;
mod motion;
mod sync;

/// A model handle for tests. The sim core never dereferences it —
/// only `sync` (PS.1) resolves models — so a minted dummy is fine.
fn dummy_model() -> SpriteModelId {
    SpriteModelId::mint(0, 0)
}

fn base_def() -> ParticleEmitterDef {
    ParticleEmitterDef {
        spawn: SpawnMode::Manual,
        lifetime: 1.0..1.0,
        gravity: [0.0, 0.0, 0.0],
        fade_out_frac: 0.0,
        ..ParticleEmitterDef::new(dummy_model())
    }
}

/// A scene with a solid slab: z ∈ 10..=12 across generous xy.
fn scene_with_floor() -> Scene {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::ZERO));
    let g = scene.grid_mut(id).expect("fresh grid");
    g.set_rect(
        IVec3::new(-16, -16, 10),
        IVec3::new(16, 16, 12),
        Some(VoxColor(0x80FF_FFFF)),
    );
    scene
}

/// Records every facade call `sync` makes; mints sequential ids.
#[derive(Default)]
struct Mock {
    next_slot: u32,
    fail_spawn: bool,
    spawns: Vec<(SpriteModelId, DynSpriteTransform)>,
    despawns: Vec<SpriteInstanceId>,
    batch_sizes: Vec<usize>,
    alphas: Vec<(SpriteInstanceId, u8)>,
    tints: Vec<Rgb>,
    materials: Vec<u8>,
    lightings: Vec<BillboardLighting>,
    shadows: Vec<ShadowFlags>,
}

impl ParticleFacade for Mock {
    fn spawn(&mut self, model: SpriteModelId, xf: DynSpriteTransform) -> Option<SpriteInstanceId> {
        if self.fail_spawn {
            return None;
        }
        self.spawns.push((model, xf));
        let id = SpriteInstanceId::mint(self.next_slot, 0);
        self.next_slot += 1;
        Some(id)
    }
    fn despawn(&mut self, id: SpriteInstanceId) {
        self.despawns.push(id);
    }
    fn set_transforms(&mut self, batch: &[(SpriteInstanceId, DynSpriteTransform)]) {
        self.batch_sizes.push(batch.len());
    }
    fn set_alpha(&mut self, id: SpriteInstanceId, alpha: u8) {
        self.alphas.push((id, alpha));
    }
    fn set_tint(&mut self, _id: SpriteInstanceId, tint: Rgb) {
        self.tints.push(tint);
    }
    fn set_material(&mut self, _id: SpriteInstanceId, material: u8) {
        self.materials.push(material);
    }
    fn set_lighting(&mut self, _id: SpriteInstanceId, mode: BillboardLighting) {
        self.lightings.push(mode);
    }
    fn set_shadows(&mut self, _id: SpriteInstanceId, flags: ShadowFlags) {
        self.shadows.push(flags);
    }
}
