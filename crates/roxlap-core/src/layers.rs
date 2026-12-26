//! Front-to-back compositing of translucent voxels along one ray, shared by
//! terrain and sprites, plus the colour packing it needs.

use glam::Vec3;
use roxlap_formats::material::{BlendMode, Material};

/// Unpack `0x__RRGGBB` to `0..1` channels; the high byte is dropped.
#[inline]
pub(crate) fn rgb_to_f32(c: u32) -> Vec3 {
    let ch = |shift: u32| ((c >> shift) & 0xff) as f32;
    Vec3::new(ch(16), ch(8), ch(0)) / 255.0
}

/// Repack `0..1` channels (clamped) into `0x80RRGGBB`.
#[inline]
pub(crate) fn f32_to_rgb(c: Vec3) -> u32 {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
    0x8000_0000 | (q(c.x) << 16) | (q(c.y) << 8) | q(c.z)
}

/// The translucent layers one ray has gone through so far.
pub(crate) struct Layers {
    /// Premultiplied colour, and how much light still gets through.
    pub rgb: Vec3,
    pub trans: f32,
    /// Whether any layer was added.
    pub touched: bool,
    /// Whether the previous cell was solid; the ray loop keeps this current.
    pub in_solid: bool,
    /// Material of the last layer added.
    last_mat: u8,
}

impl Layers {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            rgb: Vec3::ZERO,
            trans: 1.0,
            touched: false,
            in_solid: false,
            last_mat: 0,
        }
    }

    /// Opacity a translucent voxel adds, or `None` if it adds nothing.
    /// `path_len` is the ray's length inside the voxel, in voxel units.
    ///
    /// - `Volumetric`: Beer–Lambert, weighted by `path_len`, so a sliver adds
    ///   about nothing and a filled volume thickens smoothly with depth.
    /// - Otherwise: one layer per run of solid voxels, or per material change
    ///   inside it. One per voxel would draw the voxel grid as thin strips
    ///   where a ray clips the edge between two surface voxels.
    #[inline]
    pub(crate) fn opacity(
        &self,
        material: Material,
        mat_id: u8,
        alpha: f32,
        path_len: impl FnOnce() -> f32,
    ) -> Option<f32> {
        match material.mode {
            BlendMode::Volumetric => Some(1.0 - (1.0 - alpha).powf(path_len())),
            _ if self.in_solid && mat_id == self.last_mat => None, // same layer
            _ => Some(alpha),
        }
    }

    /// Add a layer behind the ones so far. `true` once they hide everything
    /// further along the ray.
    #[inline]
    pub(crate) fn add(&mut self, material: Material, mat_id: u8, opacity: f32, lit: u32) -> bool {
        self.rgb += self.trans * opacity * rgb_to_f32(lit);
        if material.mode != BlendMode::Additive {
            self.trans *= 1.0 - opacity; // A glow does not occlude.
        }
        self.touched = true;
        self.last_mat = mat_id;
        self.trans < 1.0 / 256.0
    }

    /// The layers over an opaque background colour.
    #[inline]
    pub(crate) fn over(&self, background: u32) -> u32 {
        f32_to_rgb(self.rgb + self.trans * rgb_to_f32(background))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: u32 = 0x80_FF_00_00;
    const BLUE: u32 = 0x80_00_00_FF;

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

    #[test]
    fn layers_blend_front_to_back() {
        let glass = Material::alpha_blend(255);
        let mut layers = Layers::new();
        assert_eq!(layers.over(BLUE), BLUE);
        assert!(!layers.touched);
        assert!(!layers.add(glass, 1, 0.5, RED));
        assert!(layers.touched);
        assert_eq!(layers.over(BLUE), 0x80_80_00_80);
        // The second layer only gets the half the first one lets through.
        assert!(!layers.add(glass, 1, 0.5, 0x80_00_FF_00));
        assert_eq!(layers.over(BLUE), 0x80_80_40_40);
        assert!(layers.add(glass, 1, 1.0, RED), "nothing behind shows");
    }

    #[test]
    fn additive_layers_hide_nothing() {
        let mut layers = Layers::new();
        assert!(!layers.add(Material::additive(255), 1, 1.0, RED));
        assert_eq!(layers.over(BLUE), 0x80_FF_00_FF);
    }

    #[test]
    fn a_run_of_one_material_is_one_layer() {
        let glass = Material::alpha_blend(128);
        let mut layers = Layers::new();
        let opacity = |l: &Layers, id| l.opacity(glass, id, 0.5, || unreachable!());
        assert_eq!(opacity(&layers, 1), Some(0.5));
        layers.add(glass, 1, 0.5, RED);
        layers.in_solid = true;
        assert_eq!(opacity(&layers, 1), None, "same run");
        assert_eq!(opacity(&layers, 2), Some(0.5), "another material");
        layers.in_solid = false;
        assert_eq!(opacity(&layers, 1), Some(0.5), "after a gap");
    }

    /// Two half voxels of smoke hide as much as a whole one.
    #[test]
    fn volumetric_opacity_adds_up_by_length() {
        let layers = Layers::new();
        let smoke = Material::volumetric(128);
        let opacity = |length| layers.opacity(smoke, 1, 0.6, || length).unwrap();
        assert_eq!(opacity(0.0), 0.0);
        assert!((opacity(1.0) - 0.6).abs() < 1e-6);
        let two_halves = 1.0 - (1.0 - opacity(0.5)).powi(2);
        assert!((two_halves - 0.6).abs() < 1e-6);
    }
}
