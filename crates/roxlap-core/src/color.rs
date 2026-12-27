//! Math on packed `0xBB_RR_GG_BB` colours. The high byte is a voxel's baked
//! brightness, not alpha; see [`roxlap_formats::VoxColor`].

use glam::{UVec3, Vec3};
use roxlap_formats::Rgb;

/// Brightness byte that shows a colour as authored.
pub(crate) const NEUTRAL: u32 = 0x80;

#[inline]
pub(crate) fn brightness(color: u32) -> u32 {
    color >> 24
}

/// Red, green and blue, each `0..=255`.
#[inline]
pub(crate) fn channels(color: u32) -> UVec3 {
    UVec3::new(color >> 16, color >> 8, color) & 0xff
}

/// Inverse of [`brightness`] and [`channels`]; every value must fit a byte.
#[inline]
pub(crate) fn pack(brightness: u32, rgb: UVec3) -> u32 {
    (brightness << 24) | (rgb.x << 16) | (rgb.y << 8) | rgb.z
}

/// `color` with neutral brightness.
#[inline]
pub(crate) fn full_bright(color: u32) -> u32 {
    (NEUTRAL << 24) | (color & Rgb::WHITE.0)
}

/// Unpack to `0..1` channels; the high byte is dropped.
#[inline]
pub(crate) fn rgb_to_f32(color: u32) -> Vec3 {
    channels(color).as_vec3() / 255.0
}

/// Repack `0..1` channels (clamped), with neutral brightness.
#[inline]
pub(crate) fn f32_to_rgb(c: Vec3) -> u32 {
    let rounded = c.clamp(Vec3::ZERO, Vec3::ONE) * 255.0 + 0.5;
    pack(NEUTRAL, rounded.as_uvec3())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_survive_the_round_trip() {
        for v in 0..=255u32 {
            let c = 0x8000_0000 | (v << 16) | ((255 - v) << 8) | (v / 2);
            assert_eq!(f32_to_rgb(rgb_to_f32(c)), c);
            assert_eq!(f32_to_rgb(rgb_to_f32(c & 0x00FF_FFFF)), c);
        }
        let out_of_range = Vec3::new(-1.0, 2.0, 0.0);
        assert_eq!(f32_to_rgb(out_of_range), 0x80_00_FF_00);
    }
}
