//! Rooms and observers shared by the tests below.

mod memory;
mod sight;
mod span;
mod styling;
mod twin;

use super::*;
use crate::{CHUNK_SIZE_XY, Grid, GridId, Scene};
use glam::IVec3;
use roxlap_formats::color::VoxColor;

const FLOOR_Z: i32 = 100;

/// Test eye height: `[EYE_Z-EYE_HALF, EYE_Z+EYE_HALF]` = [92, 96],
/// the old fixed band's centre — 6 voxels above the floor.
const EYE_Z: i32 = 94;

fn band() -> DeckBand {
    DeckBand {
        z_top: 80,
        z_bottom: FLOOR_Z,
    }
}

/// Flat lit floor `[-64, 63]²` at `FLOOR_Z`, one deck.
fn open_room() -> Grid {
    let mut g = Grid::new(GridTransform::identity());
    g.set_rect(
        IVec3::new(-64, -64, FLOOR_Z),
        IVec3::new(63, 63, FLOOR_Z),
        Some(VoxColor::rgb(120, 120, 120)),
    );
    g
}

fn cfg() -> VisionConfig {
    let mut c = VisionConfig::for_decks(vec![band()]);
    c.range = 40.0;
    c.peripheral_range = 12.0;
    c
}

fn observer(cell: IVec2, facing: Vec2) -> FowObserver {
    FowObserver {
        cell,
        facing,
        deck: 0,
        eye_z: EYE_Z,
    }
}

/// A wall column blocking the eye band at `(x, y)`.
fn wall(g: &mut Grid, x: i32, y: i32) {
    g.set_rect(
        IVec3::new(x, y, 88),
        IVec3::new(x, y, FLOOR_Z),
        Some(VoxColor::rgb(200, 60, 60)),
    );
}

const SETTLE: f32 = 1000.0;

/// Register a real room grid in a fresh scene; return (scene, id).
fn scene_with_room() -> (Scene, GridId) {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let g = scene.grid_mut(id).unwrap();
    g.set_rect(
        IVec3::new(-64, -64, FLOOR_Z),
        IVec3::new(63, 63, FLOOR_Z),
        Some(VoxColor::rgb(120, 120, 120)),
    );
    (scene, id)
}

fn fow_deck() -> DeckBand {
    band()
}

fn seeing_fow() -> FogOfWar {
    let mut c = VisionConfig::for_decks(vec![fow_deck()]);
    c.range = 40.0;
    c.peripheral_range = 12.0;
    FogOfWar::new(c)
}
