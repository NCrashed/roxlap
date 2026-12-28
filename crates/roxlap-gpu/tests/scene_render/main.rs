//! Renders small scenes with the real `scene_dda.wgsl` on a headless device
//! and checks the pixels.
//!
//! Skips silently if no Vulkan/Metal/DX12 adapter is reachable.

mod common;

mod cutaway;
mod cutout;
mod fog;
mod lights;
mod march;
mod residency;
mod scale;
mod shadows;
