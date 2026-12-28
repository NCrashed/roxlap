//! Scenes and helpers shared by the tests below.

mod chunks;
mod compose;
mod lights;
mod lod;
mod sky;
mod transform;

use super::*;
use crate::GridTransform;
use glam::{DQuat, DVec2, IVec3};
use roxlap_core::Engine;
use roxlap_formats::color::VoxColor;

const XRES: u32 = 320;
const YRES: u32 = 200;

/// Build a single-grid scene at the given world origin with a
/// recognisable shape inside its chunk (0, 0, 0): a 16-voxel
/// box plus a 6-radius sphere. Returns `(scene, grid_id)`.
fn build_one_grid_scene(world_origin: DVec3) -> (Scene, crate::GridId) {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(world_origin));
    let grid = scene.grid_mut(id).unwrap();
    // Box covering [40..56]³ in chunk-local coords.
    grid.set_rect(
        IVec3::new(40, 40, 40),
        IVec3::new(55, 55, 55),
        Some(VoxColor(0x80_88_88_88)),
    );
    // Sphere at (80, 80, 80) radius 6.
    grid.set_sphere(IVec3::new(80, 80, 80), 6, Some(VoxColor(0x80_22_aa_22)));
    (scene, id)
}

fn camera_at(pos: [f64; 3]) -> Camera {
    // Look +y axis; voxlap z-down convention. Right-handed:
    // right × down == forward.
    Camera {
        pos,
        right: [-1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, 1.0, 0.0],
    }
}

/// Spin up an engine + framebuffers ready for one `render_scene`
/// pass. `_pool_vsid` is retained for call-site compatibility but
/// the DDA backend needs no pre-sized scratch pool.
fn render_setup(_pool_vsid: u32) -> (Engine, Vec<u32>, Vec<f32>) {
    let engine = Engine::new();
    let sky = engine.sky_color();
    let pixel_count = (XRES as usize) * (YRES as usize);
    let framebuffer = vec![sky; pixel_count];
    let zbuffer = vec![0.0f32; pixel_count];
    (engine, framebuffer, zbuffer)
}

/// Render `scene` via [`render_scene`] (single-grid no-compose
/// path) and return the resulting framebuffer.
fn render_via_scene(scene: &mut Scene, camera: &Camera) -> Vec<u32> {
    let (_engine, mut fb, mut zb) = render_setup(CHUNK_SIZE_XY);
    let settings = OpticastSettings::for_oracle_framebuffer(XRES, YRES);
    let outcome = render_scene(
        &mut fb,
        &mut zb,
        XRES as usize,
        XRES,
        YRES,
        CpuFog::default(),
        scene,
        camera,
        &settings,
        None,
    );
    assert_eq!(outcome, RenderOutcome::Rendered { grids_drawn: 1 });
    fb
}

/// Build a single-grid scene at the given transform with a
/// marker box near one corner of chunk (0, 0, 0). Returns the
/// scene and the marker colour. Picking a single chunk + small
/// box keeps the test compact while still exercising the gline
/// + grouscan path through the rotated frame.
fn build_one_grid_marker_scene(transform: GridTransform) -> (Scene, crate::GridId, u32) {
    let mut scene = Scene::new();
    let id = scene.add_grid(transform);
    let grid = scene.grid_mut(id).unwrap();
    // Bright marker box at chunk-local (40..56, 40..56, 40..56).
    grid.set_rect(
        IVec3::new(40, 40, 40),
        IVec3::new(55, 55, 55),
        Some(VoxColor(0x80_55_aa_22)), // distinctive green
    );
    (scene, id, 0x80_55_aa_22)
}

/// Build a 2-grid scene with two distinguishable boxes placed
/// side-by-side in world space along the camera's right axis.
/// Each grid holds one chunk (`(0, 0, 0)`) containing a single
/// 16-voxel box with a uniquely-coloured surface so the
/// composited framebuffer is partitionable by colour.
fn build_two_grid_side_by_side() -> (Scene, u32, u32) {
    let mut scene = Scene::new();
    // Grid 0 at world (0, 200, 0): box centred chunk-local (64, 64, 100).
    let g0 = scene.add_grid(GridTransform::at(DVec3::new(0.0, 200.0, 0.0)));
    scene.grid_mut(g0).unwrap().set_rect(
        IVec3::new(56, 56, 92),
        IVec3::new(71, 71, 107),
        Some(VoxColor(0x80_88_22_22)), // dark red
    );
    // Grid 1 at world (200, 200, 0): box centred chunk-local (64, 64, 100).
    let _g1 = scene.add_grid(GridTransform::at(DVec3::new(200.0, 200.0, 0.0)));
    // Borrow-checker dance: re-borrow grid 1 mutably.
    let g1_id = scene
        .grids()
        .filter(|(id, _)| *id != g0)
        .map(|(id, _)| id)
        .next()
        .unwrap();
    scene.grid_mut(g1_id).unwrap().set_rect(
        IVec3::new(56, 56, 92),
        IVec3::new(71, 71, 107),
        Some(VoxColor(0x80_22_22_88)), // dark blue
    );
    (scene, 0x80_88_22_22, 0x80_22_22_88)
}

const SKY: u32 = 0x8087_ceeb;

/// Render with no fog over a plain sky; returns the outcome, colours and
/// depths.
fn draw(
    scene: &mut Scene,
    camera: &Camera,
    settings: &OpticastSettings,
) -> (RenderOutcome, Vec<u32>, Vec<f32>) {
    let (width, height) = (settings.xres, settings.yres);
    let mut fb = vec![SKY; pixel_count(width, height)];
    let mut zb = vec![f32::INFINITY; pixel_count(width, height)];
    let outcome = render_scene_composed(
        &mut fb,
        &mut zb,
        width as usize,
        width,
        height,
        CpuFog::default(),
        scene,
        camera,
        settings,
        SKY,
        None,
    );
    (outcome, fb, zb)
}

fn pixel_count(width: u32, height: u32) -> usize {
    (width as usize) * (height as usize)
}
