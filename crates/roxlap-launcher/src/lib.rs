#![doc = include_str!("../README.md")]
#![cfg(not(target_arch = "wasm32"))]

mod display;
mod menu;
mod shaders;
mod startup;
#[cfg(windows)]
pub mod windows;
pub use display::{AutoWidths, Detail, Display};
pub use menu::SettingsDialog;
pub use shaders::ShaderWarmup;
pub use startup::{GpuLabels, Startup, StartupLog};
#[cfg(test)]
mod tests;
