//! Draws a frame into memory.

use glam::Vec3;
use roxlap_core::dda::{BrickCache, DdaEnv, render_dda_parallel};
use roxlap_core::dda_sprite::draw_sprite_dda;
use roxlap_core::sky::Sky;
use roxlap_core::{Camera, CpuLights, GridView, OpticastSettings, camera_math};

use crate::sky;
use crate::sprites::Sprites;
use crate::world::World;

/// Darkens each side of a voxel a little, so that edges show.
const SIDE_SHADES: [i8; 6] = [15; 6];

pub struct View {
    pub world: World,
    sprites: Sprites,
    panorama: Sky,
    checkerboard: Sky,
    pub show_checkerboard: bool,
    depth: Vec<f32>,
    /// Stays valid when the light changes, since only colours do.
    bricks: BrickCache,
    /// Draw sprites on top of everything.
    sprites_ignore_depth: bool,
    log_sprites: bool,
}

impl View {
    pub fn new(world: World) -> Self {
        Self {
            sprites: Sprites::new(world.start.as_vec3()),
            world,
            panorama: sky::panorama(),
            checkerboard: sky::checkerboard(),
            show_checkerboard: false,
            depth: Vec::new(),
            bricks: BrickCache::new(),
            sprites_ignore_depth: std::env::var_os("ROXLAP_HOST_SPRITE_NO_Z").is_some(),
            log_sprites: std::env::var_os("ROXLAP_HOST_SPRITE_DEBUG").is_some(),
        }
    }

    /// Draw the scene as it is `seconds` after the start.
    pub fn draw(
        &mut self,
        pixels: &mut [u32],
        (width, height): (u32, u32),
        camera: &Camera,
        seconds: f32,
    ) {
        let settings = OpticastSettings::for_oracle_framebuffer(width, height);
        let row = width as usize;
        self.depth.clear();
        self.depth.resize(pixels.len(), f32::INFINITY);

        let env = DdaEnv {
            sky: Some(if self.show_checkerboard {
                &self.checkerboard
            } else {
                &self.panorama
            }),
            fog_color: 0,
            fog_max_dist: 0.0,
            side_shades: SIDE_SHADES,
            materials: None,
            terrain_materials: &[],
            lights: CpuLights::default(),
            world_shadow: None,
            projected_sun: None,
            z_clip: None,
            cutout: None,
            fow: None,
        };
        let grid = GridView::from_single_vxl(&self.world.vxl);
        self.bricks.ensure([0; 3], 0, 0, &grid);
        render_dda_parallel(
            camera,
            &settings,
            grid,
            pixels,
            &mut self.depth,
            row,
            &env,
            &self.bricks,
            0,
        );

        self.sprites.animate(seconds);
        if self.sprites_ignore_depth {
            self.depth.fill(f32::INFINITY);
        }
        let camera =
            camera_math::derive(camera, width, height, settings.hx, settings.hy, settings.hz);
        for (i, sprite) in self.sprites.iter().enumerate() {
            let written = draw_sprite_dda(
                pixels,
                &mut self.depth,
                row,
                width,
                height,
                &camera,
                &settings,
                sprite,
            );
            if self.log_sprites {
                let at = Vec3::from(sprite.p);
                eprintln!("sprite {i} at {at:.1}: {written} pixels");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: (u32, u32) = (64, 48);

    fn draw(view: &mut View, yaw: f64, pitch: f64) -> Vec<u32> {
        let camera = Camera::from_yaw_pitch(view.world.start.to_array(), yaw, pitch);
        // Not black, to notice pixels that aren't drawn.
        let mut pixels = vec![0x1234_5678; (SIZE.0 * SIZE.1) as usize];
        view.draw(&mut pixels, SIZE, &camera, 0.0);
        assert!(!pixels.contains(&0x1234_5678));
        pixels
    }

    #[test]
    fn every_frame_starts_afresh() {
        let mut view = View::new(World::test_scene());
        let ahead = draw(&mut view, 0.0, 0.0);
        // The platform is close, and must not hide what comes after it.
        let down = draw(&mut view, 0.0, 1.5);
        assert_ne!(ahead, down);
        assert_eq!(draw(&mut view, 0.0, 0.0), ahead);
    }

    #[test]
    fn the_checkerboard_replaces_the_panorama() {
        let mut view = View::new(World::test_scene());
        let quarters = [0xe0_4040, 0x40_e040, 0x40_40e0, 0xe0_d040];
        let mut checkered = |on| {
            view.show_checkerboard = on;
            let up = draw(&mut view, 2.0, -0.8);
            let count = |c| up.iter().filter(|&&p| p & 0xff_ffff == c).count();
            quarters.map(count).iter().sum::<usize>()
        };
        assert_eq!(checkered(false), 0);
        assert!(checkered(true) > 500);
    }
}
