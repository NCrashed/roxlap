//! roxlap-web — a small voxel world in a browser canvas.
//!
//! The picture comes from WebGPU, or from the CPU renderer where there is
//! none; `roxlap-render` picks and presents. This builds the world, passes
//! on input from keyboard, mouse and touch, and asks for a new picture
//! each frame. Frame times go to the browser console.

// Elsewhere than in a browser there is nothing to run, only tests.
#[cfg(any(test, target_arch = "wasm32"))]
mod bench;
#[cfg(any(test, target_arch = "wasm32"))]
mod fly;
#[cfg(target_arch = "wasm32")]
mod page;
#[cfg(any(test, target_arch = "wasm32"))]
mod world;

// Sets up the thread pool that the page's JavaScript starts.
#[cfg(target_arch = "wasm32")]
pub use wasm_bindgen_rayon::init_thread_pool;
