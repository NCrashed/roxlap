//! The world of the demo.

use glam::{DVec3, IVec3, Vec2};
use roxlap_scene::{GridTransform, Scene, VoxColor};

const GRASS: VoxColor = VoxColor(0x80_4d_8a_3a);
const DIRT: VoxColor = VoxColor(0x80_6b_4a_28);
const STONE: VoxColor = VoxColor(0x80_7a_7a_82);

/// Side of the world.
const SIZE: i32 = 512;
/// Side of a flat piece of ground. Larger ones build faster, and startup
/// has to be quick on a phone too.
const TERRACE: i32 = 8;
/// Bottom of the ground. z points down.
const BOTTOM: i32 = 254;

/// Terraced hills with two boulders and a pillar.
pub fn build() -> Scene {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::at(DVec3::ZERO));
    let ground = scene.grid_mut(id).expect("just added");
    for y in (0..SIZE).step_by(TERRACE as usize) {
        for x in (0..SIZE).step_by(TERRACE as usize) {
            let top = height(x, y);
            let color = if top < 126 { STONE } else { GRASS };
            ground.set_rect(
                IVec3::new(x, y, top),
                IVec3::new(x + TERRACE - 1, y + TERRACE - 1, BOTTOM),
                Some(color),
            );
        }
    }
    ground.set_sphere(IVec3::new(120, 160, 150), 22, Some(STONE));
    ground.set_sphere(IVec3::new(360, 300, 140), 30, Some(DIRT));
    ground.set_rect(
        IVec3::new(250, 250, 70),
        IVec3::new(270, 270, 170),
        Some(STONE),
    );
    scene
}

/// z of the ground, from about 86 on the hills to 214 in the valleys.
#[allow(clippy::cast_possible_truncation)]
fn height(x: i32, y: i32) -> i32 {
    let at = glam::IVec2::new(x, y).as_vec2() * 0.018;
    let hills = 26.0 * (at.x.sin() + (at.y * 0.9).cos());
    let slope = 12.0 * at.dot(Vec2::new(0.5, 0.7)).sin();
    (150.0 - hills - slope).round() as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hills_and_landmarks_are_there() {
        let scene = build();
        let (_, ground) = scene.grids().next().unwrap();
        let color = |x, y, z| ground.voxel_color(IVec3::new(x, y, z));
        assert_eq!(
            [(0, 0), (80, 0), (0, 200)].map(|(x, y)| height(x, y)),
            [124, 90, 169]
        );
        for (x, y) in [(0, 0), (87, 0), (0, 256), (504, 504)] {
            let top = height(x / TERRACE * TERRACE, y / TERRACE * TERRACE);
            let expected = if top < 126 { STONE } else { GRASS };
            assert_eq!(color(x, y, top), Some(expected), "({x}, {y})");
            assert_eq!(color(x, y, top - 1), None, "({x}, {y})");
        }
        assert_eq!(color(260, 260, 70), Some(STONE));
        assert_eq!(color(260, 260, 69), None);
        assert_eq!(color(360, 300, 110), Some(DIRT));
        // Outside the world.
        assert_eq!(color(-1, 0, 200), None);
        assert_eq!(color(SIZE, 0, 200), None);
    }
}
