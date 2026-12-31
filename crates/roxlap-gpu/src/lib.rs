//! The GPU renderer of the roxlap voxel engine: wgpu compute shaders that
//! march rays through the same scenes as the CPU renderer.
//!
//! [`GpuRenderer`] draws to a window and [`HeadlessSceneRenderer`] into
//! memory. Both draw a [`GpuSceneResident`], the uploaded form of a
//! scene's grids. Each frame runs these passes:
//!
//! 1. terrain (`scene_dda.wgsl`), writing colour and depth,
//! 2. sprites (`sprite_model_dda.wgsl`), tested against that depth,
//! 3. light shafts (`volume.wgsl`), if enabled,
//! 4. supersampling and colour grading (`scene_resolve.wgsl`), if enabled,
//! 5. the upscale to the window (`scene_blit.wgsl`), then any overlays.
//!
//! # Setting up a window
//!
//! ```no_run
//! use std::sync::Arc;
//! use roxlap_gpu::{GpuRenderer, GpuRendererSettings};
//! # use winit::window::Window;
//! # fn pick(w: Arc<Window>, size: (u32, u32)) -> Option<GpuRenderer> {
//! match GpuRenderer::new_blocking(w, size, GpuRendererSettings::default()) {
//!     Ok(r) => Some(r),
//!     Err(e) => {
//!         eprintln!("GPU init failed: {e}; falling back to CPU");
//!         None
//!     }
//! }
//! # }
//! ```

#![allow(clippy::must_use_candidate, clippy::too_many_lines)]

pub mod backdrop;
pub mod camera;
pub mod decompress;
pub mod fow;
pub mod grid;
// These block on the device, which the browser can't do.
#[cfg(not(target_arch = "wasm32"))]
pub mod headless;
#[cfg(not(target_arch = "wasm32"))]
mod headless_scene;
pub mod resident;
pub mod scene;
pub mod sprite_model;

mod aerial;
mod bindings;
mod density;
mod device;
mod frame;
mod lights;
mod march;
mod materials;
mod overlay;
mod pending_pick;
mod post;
mod projected_sun;
mod readback;
mod renderer;
mod scene_pass;
mod settings;
mod shader_loader;
mod shader_src;
mod sky;
mod sprite_pass;
mod volume;

pub use aerial::AerialFog;
pub use camera::Camera;
pub use decompress::{CHUNK_Z, ChunkUpload, decompress_chunk};
pub use density::DensityField;
pub use frame::{GpuViewCutout, GridWorldTransform, SceneView};
pub use grid::{GridUpload, bounding_box_of};
#[cfg(not(target_arch = "wasm32"))]
pub use headless::HeadlessGpu;
#[cfg(not(target_arch = "wasm32"))]
pub use headless_scene::HeadlessSceneRenderer;
pub use lights::{GpuLight, MAX_POINT_LIGHTS, MAX_SHADOW_CASTERS, SceneLights};
pub use overlay::{GpuImageQuad, GpuLine, GpuLineCamera};
pub use readback::{FrameReadback, pinhole_pixel_ray};
pub use renderer::GpuRenderer;
pub use resident::GpuChunkResident;
pub use scene::{
    GpuSceneResident, GridStaticMeta, RefreshOutcome, SceneUpload, SceneUploadProgress,
};
pub use settings::{
    GpuInitError, GpuInitStage, GpuRendererSettings, PosterizeGpu, PowerPreference,
    RenderResolution,
};
pub use shader_loader::{ShaderLoader, ShaderStage};
pub use sprite_model::{
    SpriteFog, SpriteInstance, SpriteInstanceTransform, SpriteModel, SpriteModelRegistry,
    SpriteRegistryResident, build_sprite_model, build_sprite_model_with_materials,
    sprite_model_from_clip_frame, sprite_model_from_clip_frame_with_materials,
    sprite_model_from_voxel_frame, sprite_model_from_voxel_frame_with_materials,
};
pub use volume::VolumetricLight;
/// Device and queue for resident uploads, and the graphics API mask for native startup.
pub use wgpu::{Backends as GpuBackends, Device as GpuDevice, Queue as GpuQueue};

/// `p` in camera space: its `(right, down, forward)` coordinates
/// relative to `pos`.
pub(crate) fn camera_coords(
    pos: [f32; 3],
    right: [f32; 3],
    down: [f32; 3],
    forward: [f32; 3],
    p: [f32; 3],
) -> [f32; 3] {
    let d = glam::Vec3::from_array(p) - glam::Vec3::from_array(pos);
    [right, down, forward].map(|axis| glam::Vec3::from_array(axis).dot(d))
}
