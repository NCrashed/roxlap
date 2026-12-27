//! Directional terrain shadows. Bake immutable depth maps off the render
//! thread, then blend their visibility at the same world point.
use glam::{Vec3, Vec4};
use std::sync::Arc;

/// Orthographic depth in light space. Zero is empty, greater is closer to the sun.
pub struct SunMap {
    rows: [Vec4; 3],
    side: u16,
    pixels: Arc<[u16]>,
}

impl SunMap {
    /// Project surface voxel centres into a cube of width `span` in world units.
    /// The caller can reuse the same point set for the whole day.
    #[must_use]
    pub fn bake(points: &[Vec3], center: Vec3, span: f32, side: u16, to_sun: Vec3) -> Self {
        assert!(side >= 4 && span.is_finite() && span > 0.);
        let sun = to_sun.normalize();
        assert!(sun.is_finite());
        let right = Vec3::Z.cross(sun).try_normalize().unwrap_or(Vec3::X);
        let width = f32::from(side);
        let row = |axis: Vec3, size: f32| {
            let axis = axis * (size / span);
            axis.extend(size * 0.5 - center.dot(axis))
        };
        let rows = [
            row(right, width),
            row(sun.cross(right), width),
            row(sun, 65534.),
        ];
        let stride = usize::from(side);
        let mut pixels: Arc<[u16]> = std::iter::repeat_n(0, stride * stride).collect();
        let out = Arc::get_mut(&mut pixels).unwrap();
        for p in points {
            let xyz = p.extend(1.);
            let x = rows[0].dot(xyz);
            let y = rows[1].dot(xyz);
            let z = rows[2].dot(xyz);
            if !(0. ..width - 1.).contains(&x)
                || !(0. ..width - 1.).contains(&y)
                || !(1. ..65535.).contains(&z)
            {
                continue;
            }
            // Cover the voxel footprint even on diagonal silhouettes.
            let i = y as usize * stride + x as usize;
            for k in [i, i + 1, i + stride, i + stride + 1] {
                out[k] = out[k].max(z as u16);
            }
        }
        Self { rows, side, pixels }
    }

    /// Identity of this allocation doubles as the renderer's upload cache key.
    #[must_use]
    pub fn pixels(&self) -> &Arc<[u16]> {
        &self.pixels
    }

    fn visibility_loss(&self, world: Vec3) -> f32 {
        let [x, y, z] = self.rows.map(|row| row.dot(world.extend(1.)));
        let edge = f32::from(self.side) - 1.;
        if !(1. ..edge).contains(&x) || !(1. ..edge).contains(&y) || !(1. ..65535.).contains(&z) {
            return 0.;
        }
        let stride = usize::from(self.side);
        let base = y as usize * stride + x as usize;
        let scale = f32::from(self.side) / 65534.;
        let compare = |i: usize| {
            let d = f32::from(self.pixels[base + i]) - z;
            ((d * scale - 1.5) * 0.25).clamp(0., 1.)
        };
        let row = |i: usize| compare(i) * (1. - x.fract()) + compare(i + 1) * x.fract();
        row(0) * (1. - y.fract()) + row(stride) * y.fract()
    }
}

/// Packed projection rows, resolution and two immutable depth images.
pub type SolarFrame<'a> = ([[f32; 4]; 9], u16, [&'a Arc<[u16]>; 2]);

/// A pair of successive daylight samples, bounded to an outdoor receiver region.
#[derive(Clone, Copy)]
pub struct ProjectedSun<'a> {
    maps: [&'a SunMap; 2],
    min: Vec3,
    max: Vec3,
    blend: f32,
    strength: f32,
}

impl<'a> ProjectedSun<'a> {
    /// Both maps must have equal resolution. Blend and strength are unit fractions.
    #[must_use]
    pub fn new(
        a: &'a SunMap,
        b: &'a SunMap,
        min: Vec3,
        max: Vec3,
        blend: f32,
        strength: f32,
    ) -> Self {
        assert_eq!(a.side, b.side);
        Self {
            maps: [a, b],
            min,
            max,
            blend: blend.clamp(0., 1.),
            strength: strength.clamp(0., 1.),
        }
    }

    const TINT: Vec3 = Vec3::new(0.36, 0.26, 0.13);

    /// Apply to a shaded packed RGB voxel before fog. Preserve the high byte.
    #[must_use]
    pub fn shade(&self, color: u32, world: Vec3) -> u32 {
        if world.cmplt(self.min).any() || world.cmpge(self.max).any() {
            return color;
        }
        let [a, b] = self.maps.map(|m| m.visibility_loss(world));
        let tint = Vec3::ONE - Self::TINT * ((a + (b - a) * self.blend) * self.strength);
        let [hi, r, g, b] = color.to_be_bytes();
        let rgb = Vec3::new(f32::from(r), f32::from(g), f32::from(b)) * tint;
        let [r, g, b] = rgb.round().to_array().map(|x| x as u8);
        u32::from_be_bytes([hi, r, g, b])
    }

    /// Two projection matrices, receiver bounds and shadow colour for terrain shaders.
    #[must_use]
    pub fn gpu_params(&self) -> SolarFrame<'a> {
        let mut params = [[0.; 4]; 9];
        for (rows, map) in params.chunks_mut(3).zip(self.maps) {
            rows.copy_from_slice(&map.rows.map(|v| v.to_array()));
        }
        params[6] = self.min.extend(self.strength).to_array();
        params[7] = self.max.extend(self.blend).to_array();
        params[8] = Self::TINT
            .extend(f32::from(self.maps[0].side) / 65534.)
            .to_array();
        (params, self.maps[0].side, self.maps.map(SunMap::pixels))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_occluded_receivers_dim_and_visibility_crossfades() {
        let field: Vec<_> = (-5..=5)
            .flat_map(|x| (-5..=5).map(move |y| Vec3::new(x as f32, y as f32, -14.)))
            .collect();
        let a = SunMap::bake(&field, Vec3::ZERO, 64., 64, Vec3::NEG_Z);
        let b = SunMap::bake(&field, Vec3::ZERO, 64., 64, Vec3::X);
        let mut sun = ProjectedSun::new(&a, &b, Vec3::splat(-20.), Vec3::splat(20.), 0., 1.);
        let white = 0x80c8_c8c8;
        let dark = sun.shade(white, Vec3::ZERO);
        assert!(dark < white);
        assert_eq!(dark >> 24, 128);
        assert_eq!(sun.shade(white, Vec3::Z * 21.), white);
        assert_eq!(sun.shade(white, Vec3::NEG_Z * 14.), white);
        assert_eq!(sun.shade(white, Vec3::X * 12.), white);
        sun.blend = 0.5;
        let half = sun.shade(white, Vec3::ZERO);
        assert_eq!(((half >> 16) & 255), u32::midpoint(200, (dark >> 16) & 255));
        sun.blend = 1.;
        assert_eq!(sun.shade(white, Vec3::ZERO), white);
        sun.blend = 0.;
        sun.strength = 0.;
        assert_eq!(sun.shade(white, Vec3::ZERO), white);
    }

    #[test]
    fn projection_keeps_nearest_depth_and_packs_each_world_transform() {
        let c = Vec3::new(-19., 38., -7.);
        let near = c + 12. * Vec3::X;
        let view = SunMap::bake(&[near, c, c + Vec3::X * 90.], c, 64., 64, Vec3::X);
        let other = SunMap::bake(&[near], c, 64., 64, Vec3::NEG_X);
        let sun = ProjectedSun::new(
            &view,
            &other,
            c - Vec3::splat(35.),
            c + Vec3::splat(35.),
            0.25,
            0.75,
        );
        let (params, size, pixels) = sun.gpu_params();
        assert_eq!(size, 64);
        assert!(Arc::ptr_eq(pixels[0], view.pixels()));
        assert!(Arc::ptr_eq(pixels[1], other.pixels()));
        assert_eq!(params[6][3], 0.75);
        assert_eq!(params[7][3], 0.25);
        assert_eq!(Vec4::from_array(params[0]).dot(c.extend(1.)), 32.);
        assert_eq!(Vec4::from_array(params[1]).dot(c.extend(1.)), 32.);
        assert!(params[2][0] > 0. && params[5][0] < 0.);
        assert_eq!(view.visibility_loss(c), 1.);
        assert_eq!(view.visibility_loss(near), 0.);
        assert_eq!(view.visibility_loss(c - Vec3::X * 33.), 0.);
        assert_eq!(view.visibility_loss(c + Vec3::Y * 34.), 0.);
        assert_eq!(view.visibility_loss(c - Vec3::Z * 34.), 0.);
        assert_eq!(view.visibility_loss(c + Vec3::Y * 1.5), 0.5);
        assert_eq!(other.visibility_loss(c), 0.);
    }
}
