//! Sprites as small voxel volumes, marched like terrain with one ray per
//! pixel.
//!
//! A [`SpriteModel`] stores an occupancy bitmask per column and its colours
//! in ascending z. The shader finds a voxel's colour by counting the set
//! bits below it, so that order matters. A [`SpriteModelRegistry`] holds
//! the models with their mips on the CPU, and a [`SpriteRegistryResident`]
//! mirrors it on the GPU and culls the instances each frame.

mod allocator;
mod casters;
mod cull;
mod model;
mod occupied;
mod registry;
mod resident;
mod tile_bounds;

pub(crate) use cull::SPRITE_TILE_SIZE;
pub use cull::{SpriteCutawayClip, SpriteFog, SpriteView, ViewFrustum, VisibleSprites};
pub use model::{
    SpriteModel, build_sprite_model, build_sprite_model_with_materials,
    sprite_model_from_clip_frame, sprite_model_from_clip_frame_with_materials,
    sprite_model_from_voxel_frame, sprite_model_from_voxel_frame_with_materials,
};
pub use registry::{SpriteLod, SpriteModelRegistry};
pub use resident::{SpriteInstance, SpriteInstanceTransform, SpriteRegistryResident};
use resident::{SpriteInstanceGpu, SpriteModelMeta};

#[cfg(test)]
mod tests;
