//! The voxel world: loading or building it, flying through it and baking
//! its light.

use std::io::Read;

use flate2::read::GzDecoder;
use glam::{DVec3, IVec3};
use roxlap_core::world_query::{Cube, getcube};
use roxlap_formats::VoxColor;
use roxlap_formats::vxl::{self, Vxl};

const ORACLE_VXL_GZ: &[u8] = include_bytes!("../../../assets/oracle.vxl.gz");

/// World height. z points down: 0 is the top.
const HEIGHT: i32 = 256;

/// The camera keeps this far from solid voxels.
const CAMERA_RADIUS: f64 = 0.3;
/// Longest move between two collision checks. A wall is at least one voxel
/// thick, so nothing is skipped.
const MAX_STEP: f64 = 0.5;

/// Light is baked this far around the start, in x and y.
const BAKE_RADIUS: i32 = 512;
/// Shade every voxel by its surface normal, as if lit by the sun.
const DIRECTIONAL_LIGHT: u32 = 1;

pub struct World {
    pub vxl: Vxl,
    /// Where the camera starts.
    pub start: DVec3,
    /// `vxl.data` without and with baked light.
    unlit: Box<[u8]>,
    lit: Option<Box<[u8]>>,
}

impl World {
    fn new(vxl: Vxl) -> Self {
        Self {
            start: vxl.ipo.into(),
            unlit: vxl.data.clone(),
            lit: None,
            vxl,
        }
    }

    /// The 2048×2048 cave world from the assets.
    pub fn oracle() -> Self {
        let mut bytes = Vec::with_capacity(40 << 20);
        GzDecoder::new(ORACLE_VXL_GZ)
            .read_to_end(&mut bytes)
            .expect("oracle.vxl.gz unpacks");
        Self::new(vxl::parse(&bytes).expect("oracle.vxl parses"))
    }

    /// A small open scene that can be flown out of and seen from outside:
    /// a floor one voxel thick with a platform and three shapes on it.
    pub fn test_scene() -> Self {
        let mut vxl = Vxl::from_dense(256, test_voxel);
        // Just above the platform, facing the red cube.
        vxl.ipo = [128.0, 128.0, 190.0];
        Self::new(vxl)
    }

    /// Move the camera by `step`, sliding along whatever is in the way.
    pub fn fly(&self, mut at: DVec3, step: DVec3) -> DVec3 {
        let parts = (step.length() / MAX_STEP).ceil().max(1.0);
        let part = step / parts;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        for _ in 0..parts as u32 {
            // Something solid may have ended up around the camera. Let it
            // out.
            let stuck = self.blocked(at);
            for axis in 0..3 {
                let mut next = at;
                next[axis] += part[axis];
                if stuck || !self.blocked(next) {
                    at = next;
                }
            }
        }
        at
    }

    /// Whether the camera at `at` would touch a solid voxel. Everything
    /// outside the world is air.
    #[allow(clippy::cast_possible_wrap)]
    fn blocked(&self, at: DVec3) -> bool {
        let size = self.vxl.vsid as i32;
        let low = (at - CAMERA_RADIUS).floor().as_ivec3().max(IVec3::ZERO);
        let high = (at + CAMERA_RADIUS).floor().as_ivec3();
        let high = high.min(IVec3::new(size, size, HEIGHT) - 1);
        let Vxl {
            data,
            column_offset,
            vsid,
            ..
        } = &self.vxl;
        (low.z..=high.z).any(|z| {
            (low.y..=high.y).any(|y| {
                (low.x..=high.x)
                    .any(|x| !matches!(getcube(data, column_offset, *vsid, x, y, z), Cube::Air))
            })
        })
    }

    /// Switch the baked light on or off. The first time on takes a few
    /// seconds in the big world.
    pub fn set_lit(&mut self, on: bool) {
        self.vxl.data.copy_from_slice(&self.unlit);
        if !on {
            return;
        }
        if let Some(lit) = &self.lit {
            self.vxl.data.copy_from_slice(lit);
            return;
        }
        #[allow(clippy::cast_possible_wrap)]
        let size = self.vxl.vsid as i32;
        let start = self.start.as_ivec3();
        let low = (start - BAKE_RADIUS).max(IVec3::ZERO);
        let high = (start + BAKE_RADIUS).min(IVec3::splat(size));
        roxlap_core::update_lighting(
            &mut self.vxl.data,
            &self.vxl.column_offset,
            self.vxl.vsid,
            low.x,
            low.y,
            0,
            high.x,
            high.y,
            HEIGHT,
            DIRECTIONAL_LIGHT,
            &[],
        );
        self.lit = Some(self.vxl.data.clone());
    }
}

/// The test scene. Its middle is (128, 128).
fn test_voxel(x: u32, y: u32, z: u32) -> Option<VoxColor> {
    const FLOOR: u32 = 200;
    let ball = IVec3::new(96, 128, 188);
    // The floor has nothing below it, so from underneath it is just as thin.
    let color = if ball.distance_squared(glam::UVec3::new(x, y, z).as_ivec3()) <= 12 * 12 {
        0x80_30_60_e0 // blue ball
    } else if z == FLOOR {
        0x80_3a_8a_3a // green floor
    } else if z > FLOOR {
        return None;
    } else if (120..136).contains(&x) && (120..136).contains(&y) && z >= FLOOR - 8 {
        0x80_b0_b0_b8 // grey platform
    } else if (160..184).contains(&x) && (116..140).contains(&y) && z >= FLOOR - 24 {
        0x80_e0_30_30 // red cube
    } else if (124..132).contains(&x) && (160..168).contains(&y) && z >= FLOOR - 64 {
        0x80_e0_d0_30 // yellow tower
    } else {
        return None;
    };
    Some(VoxColor(color))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_flight_stops_at_a_thin_floor() {
        let world = World::test_scene();
        let above = DVec3::new(40.5, 40.5, 180.2);
        // One slow frame at full speed.
        let landed = world.fly(above, DVec3::new(0.0, 0.0, 25.6));
        assert!((199.0..199.7).contains(&landed.z), "{landed}");
        assert_eq!((landed.x, landed.y), (above.x, above.y));
        // From below as well.
        let under = world.fly(DVec3::new(40.5, 40.5, 220.0), DVec3::new(0.0, 0.0, -25.6));
        assert!((201.2..202.0).contains(&under.z), "{under}");
    }

    #[test]
    fn flight_slides_along_a_wall() {
        // Diagonally into the red cube, whose near face is at x = 160.
        let world = World::test_scene();
        let end = world.fly(DVec3::new(158.0, 128.0, 185.0), DVec3::new(4.0, 4.0, 0.0));
        assert!((159.0..=159.7).contains(&end.x), "{end}");
        assert!((end.y - 132.0).abs() < 1e-9, "{end}");
    }

    #[test]
    fn a_stuck_camera_gets_out_and_the_outside_is_air() {
        let world = World::test_scene();
        let inside = DVec3::new(170.0, 128.0, 190.0);
        let out = world.fly(inside, DVec3::new(0.0, 0.0, -30.0));
        assert!((out.z - 160.0).abs() < 1e-9, "{out}");
        for (at, step) in [
            (DVec3::new(1.0, 1.0, 10.0), DVec3::new(-50.0, -50.0, -50.0)),
            (
                DVec3::new(255.0, 255.0, 250.0),
                DVec3::new(50.0, 50.0, 50.0),
            ),
        ] {
            assert!(world.fly(at, step).distance(at + step) < 1e-9);
        }
    }

    #[test]
    fn light_can_be_switched_off_again() {
        let mut world = World::test_scene();
        let unlit = world.vxl.data.clone();
        world.set_lit(true);
        let lit = world.vxl.data.clone();
        assert_ne!(lit, unlit);
        world.set_lit(false);
        assert_eq!(world.vxl.data, unlit);
        world.set_lit(true);
        assert_eq!(world.vxl.data, lit);
    }

    #[test]
    fn the_big_world_loads() {
        let world = World::oracle();
        assert_eq!(world.vxl.vsid, 2048);
        assert!(!world.blocked(world.start));
    }
}
