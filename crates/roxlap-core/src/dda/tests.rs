//! Helpers shared by the tests below.

mod cutaway;
mod cutout;
mod fow;
mod march;
mod materials;
mod primary;
mod shade;
mod shadow;
mod sky;

use super::*;
use crate::camera_math;
use crate::sky::Sky;
use glam::{DVec3, IVec3};
use roxlap_formats::VoxColor;
use roxlap_formats::material::{Material, MaterialTable};

/// Camera at `pos` looking straight down (+z).
fn cam_down(pos: [f64; 3]) -> Camera {
    Camera {
        pos,
        right: [1.0, 0.0, 0.0],
        down: [0.0, 1.0, 0.0],
        forward: [0.0, 0.0, 1.0],
    }
}

// CPU.1 — luminance of a packed colour's low-24-bit RGB.
fn lum(p: u32) -> u32 {
    (p & 0xff) + ((p >> 8) & 0xff) + ((p >> 16) & 0xff)
}

/// Render `grid` from `camera` via the production brickmap path.
fn render_brickmap(grid: GridView<'_>, camera: &Camera, w: u32, h: u32) -> (Vec<u32>, Vec<f32>) {
    render_brickmap_env(grid, camera, w, h, &DdaEnv::default())
}

/// As [`render_brickmap`] but with an explicit [`DdaEnv`] (fog /
/// textured sky / side shades).
fn render_brickmap_env(
    grid: GridView<'_>,
    camera: &Camera,
    w: u32,
    h: u32,
    env: &DdaEnv<'_>,
) -> (Vec<u32>, Vec<f32>) {
    render_mip(grid, camera, w, h, env, 0)
}

/// As [`render_brickmap_env`] at render mip `mip`.
fn render_mip(
    grid: GridView<'_>,
    camera: &Camera,
    w: u32,
    h: u32,
    env: &DdaEnv<'_>,
    mip: u32,
) -> (Vec<u32>, Vec<f32>) {
    let n = (w as usize) * (h as usize);
    let mut fb = vec![0u32; n];
    let mut zb = vec![f32::INFINITY; n];
    let settings = OpticastSettings::for_oracle_framebuffer(w, h);
    let mut sink = RasterSink::new(&mut fb, &mut zb);
    render_dda(camera, &settings, grid, w as usize, env, mip, &mut sink);
    (fb, zb)
}

struct FixedStyler(FowVerdict);

impl FowStyler for FixedStyler {
    fn verdict(&self, _x: i32, _y: i32, _z: i32) -> FowVerdict {
        self.0
    }
}

/// Test-only per-thread traversal counters for the perf bench.
pub(super) mod prof {
    use std::cell::Cell;
    thread_local! {
        pub static CELLS: Cell<u64> = const { Cell::new(0) };
        pub static BRICKS: Cell<u64> = const { Cell::new(0) };
        pub static SURF: Cell<u64> = const { Cell::new(0) };
    }
    pub fn reset() {
        CELLS.set(0);
        BRICKS.set(0);
        SURF.set(0);
    }
    pub fn read() -> (u64, u64, u64) {
        (CELLS.get(), BRICKS.get(), SURF.get())
    }
}
