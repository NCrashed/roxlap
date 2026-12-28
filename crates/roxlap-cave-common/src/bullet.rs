//! Plasma bullets.

use glam::{DVec3, IVec3};
use roxlap_formats::kv6::Kv6;
use roxlap_render::DynSpriteTransform;
use roxlap_scene::{Grid, VoxColor};

use crate::world::{DEPTH, SIDE, is_water};

/// Voxels per second: about two seconds across the cave.
const SPEED: f64 = 60.0;
/// A bullet disappears after flying this far.
const RANGE: f64 = 96.0;
/// Longest move between two collision checks, in voxels.
const MAX_STEP: f64 = 0.5;

const RADIUS: u32 = 3;
/// Bright pink, which stands out in both caves.
const COLOR: VoxColor = VoxColor(0x80FF_4080);

#[derive(Debug, Clone, Copy)]
pub(crate) struct Bullet {
    pub(crate) pos: DVec3,
    direction: DVec3,
    travelled: f64,
}

/// What became of a bullet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Flight {
    Flying,
    Hit(IVec3),
    /// Out of range or out of the cave.
    Gone,
}

impl Bullet {
    /// `direction` has unit length.
    pub(crate) fn new(eye: DVec3, direction: DVec3) -> Self {
        Self {
            // A little ahead, clear of a wall the player touches.
            pos: eye + direction * 0.5,
            direction,
            travelled: 0.0,
        }
    }

    /// Fly on for `dt` seconds. Water doesn't stop a bullet.
    pub(crate) fn advance(&mut self, grid: &Grid, dt: f64) -> Flight {
        let distance = SPEED * dt;
        let steps = (distance / MAX_STEP).ceil().max(1.0);
        let step = distance / steps;
        for _ in 0..steps as u32 {
            self.pos += self.direction * step;
            self.travelled += step;
            let voxel = self.pos.floor().as_ivec3();
            let inside =
                voxel.cmpge(IVec3::ZERO).all() && voxel.cmplt(IVec3::new(SIDE, SIDE, DEPTH)).all();
            if !inside || self.travelled >= RANGE {
                return Flight::Gone;
            }
            if grid.voxel_solid(voxel) && !grid.voxel_color(voxel).is_some_and(is_water) {
                return Flight::Hit(voxel);
            }
        }
        Flight::Flying
    }

    pub(crate) fn pose(&self) -> DynSpriteTransform {
        DynSpriteTransform {
            pos: self.pos.as_vec3().to_array(),
            ..DynSpriteTransform::default()
        }
    }
}

/// The ball every bullet is drawn as.
pub(crate) fn model() -> Kv6 {
    let size = RADIUS * 2 + 1;
    Kv6::from_fn_shaded(size, size, size, |x, y, z| {
        let offset = IVec3::new(x as i32, y as i32, z as i32) - IVec3::splat(RADIUS as i32);
        let reach = RADIUS as f32 + 0.5;
        (offset.as_vec3().length_squared() <= reach * reach).then_some(COLOR)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::world::WATER_COLOR;
    use roxlap_scene::GridTransform;

    const ROCK: VoxColor = VoxColor(0x8080_8080);

    fn wall(x: i32, color: VoxColor) -> Grid {
        let mut grid = Grid::new(GridTransform::identity());
        let (lo, hi) = (IVec3::new(x, 0, 0), IVec3::new(x, SIDE - 1, DEPTH - 1));
        grid.set_rect(lo, hi, Some(color));
        grid
    }

    /// Fly from x = 10 along +x until something happens.
    fn shoot(grid: &Grid, dt: f64) -> (Flight, f64) {
        let mut bullet = Bullet::new(DVec3::new(10.0, 60.5, 60.5), DVec3::X);
        for _ in 0..10_000 {
            let flight = bullet.advance(grid, dt);
            if flight != Flight::Flying {
                return (flight, bullet.pos.x);
            }
        }
        panic!("the bullet never lands");
    }

    /// Also when a slow frame moves the bullet several voxels at once.
    #[test]
    fn a_thin_wall_stops_a_bullet_at_any_frame_rate() {
        for x in 30..40 {
            for dt in [0.001, 1.0 / 60.0, 0.05, 0.1] {
                let (flight, _) = shoot(&wall(x, ROCK), dt);
                assert_eq!(flight, Flight::Hit(IVec3::new(x, 60, 60)), "dt {dt}");
            }
        }
    }

    #[test]
    fn water_doesn_t_stop_a_bullet() {
        let mut grid = wall(30, WATER_COLOR);
        let (lo, hi) = (IVec3::new(40, 0, 0), IVec3::new(40, SIDE - 1, DEPTH - 1));
        grid.set_rect(lo, hi, Some(ROCK));
        let (flight, _) = shoot(&grid, 1.0 / 60.0);
        assert_eq!(flight, Flight::Hit(IVec3::new(40, 60, 60)));
    }

    #[test]
    fn a_bullet_disappears_out_of_range_or_outside() {
        let air = Grid::new(GridTransform::identity());
        let (flight, x) = shoot(&air, 1.0 / 60.0);
        assert_eq!(flight, Flight::Gone);
        assert!((x - 10.5 - RANGE).abs() <= MAX_STEP, "{x}");

        let mut bullet = Bullet::new(DVec3::new(10.0, 60.5, 60.5), DVec3::NEG_X);
        assert_eq!(bullet.advance(&air, 0.1), Flight::Flying);
        assert_eq!(bullet.advance(&air, 0.1), Flight::Gone);
    }

    #[test]
    fn the_model_is_a_centred_ball() {
        let ball = model();
        assert_eq!((ball.xsiz, ball.ysiz, ball.zsiz), (7, 7, 7));
        assert_eq!((ball.xpiv, ball.ypiv, ball.zpiv), (3.5, 3.5, 3.5));
    }
}
