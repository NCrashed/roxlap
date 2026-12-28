//! Share only the immutable, device-specific parts of the scene passes.
//! A loading worker never needs to own the window, surface or frame data.
#[cfg(target_arch = "wasm32")]
pub(crate) use std::rc::Rc as Shared;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) use std::sync::Arc as Shared;
use std::sync::OnceLock;

use crate::{march::MarchPipelines, post::PostPipelines, sprite_pass::SpritePass};

/// One unit of preparation. Driver compilation time varies per stage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShaderStage {
    /// Terrain with shadow traversal.
    Terrain,
    /// Terrain without shadow traversal and the sun-only specialization.
    TerrainSimple,
    /// Sprite marcher, including shadows on capable devices.
    Sprites,
    /// Separate unshadowed sprite marcher on capable devices.
    SpritesSimple,
    /// Resolve and present the scene.
    PostProcess,
}

/// A window-independent handle to the renderer’s lazy pipeline cache.
/// Clones share actual pipelines, including when a driver has no disk cache.
#[derive(Clone)]
pub struct ShaderLoader(Shared<Cache>);

struct Cache {
    device: wgpu::Device,
    format: wgpu::TextureFormat,
    sprite_shadows: bool,
    terrain: OnceLock<MarchPipelines>,
    sprites: OnceLock<Shared<MarchPipelines>>,
    post: OnceLock<PostPipelines>,
}

impl ShaderLoader {
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        sprite_shadows: bool,
    ) -> Self {
        Self(Shared::new(Cache {
            device: device.clone(),
            format,
            sprite_shadows,
            terrain: OnceLock::new(),
            sprites: OnceLock::new(),
            post: OnceLock::new(),
        }))
    }

    /// The work for this device, in execution order.
    #[must_use]
    pub fn stages(&self) -> &'static [ShaderStage] {
        use ShaderStage::{PostProcess, Sprites, SpritesSimple, Terrain, TerrainSimple};
        if self.0.sprite_shadows {
            &[Terrain, TerrainSimple, Sprites, SpritesSimple, PostProcess]
        } else {
            &[Terrain, TerrainSimple, Sprites, PostProcess]
        }
    }

    /// Synchronously prepare the opaque scene passes. Call on a worker
    /// before the first non-empty frame. Reports each stage once it is
    /// ready to use. Layered terrain and light shafts remain lazy.
    pub fn prepare(&self, mut ready: impl FnMut(ShaderStage)) {
        for &stage in self.stages() {
            match stage {
                ShaderStage::Terrain => {
                    self.terrain().opaque_variant(&self.0.device, false);
                }
                ShaderStage::TerrainSimple => {
                    self.terrain().sun_only(&self.0.device);
                }
                ShaderStage::Sprites | ShaderStage::SpritesSimple => {
                    self.sprites()
                        .opaque_variant(&self.0.device, stage == ShaderStage::SpritesSimple);
                }
                ShaderStage::PostProcess => {
                    self.post();
                }
            }
            ready(stage);
        }
    }

    pub(crate) fn terrain(&self) -> &MarchPipelines {
        self.0
            .terrain
            .get_or_init(|| MarchPipelines::scene(&self.0.device, self.0.sprite_shadows))
    }

    pub(crate) fn sprites(&self) -> &Shared<MarchPipelines> {
        self.0.sprites.get_or_init(|| {
            Shared::new(SpritePass::pipelines(&self.0.device, self.0.sprite_shadows))
        })
    }

    pub(crate) fn post(&self) -> &PostPipelines {
        self.0
            .post
            .get_or_init(|| PostPipelines::new(&self.0.device, self.0.format))
    }
}
