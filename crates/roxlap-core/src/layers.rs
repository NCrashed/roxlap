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
        if material.mode == BlendMode::Volumetric {
            Some(1.0 - (1.0 - alpha).powf(path_len()))
        } else {
            (!self.in_solid || mat_id != self.last_mat).then_some(alpha)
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
