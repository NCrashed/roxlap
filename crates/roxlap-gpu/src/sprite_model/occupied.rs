//! Conservative half-open box of the occupied cells in a single mip.
//! Keep the original column strides, pivot and allocations for in-place edits.
use super::{SpriteInstanceGpu, SpriteModel, SpriteModelMeta};
use bytemuck::{Pod, Zeroable};
use glam::{DMat3, DVec3, DVec4, UVec3};

// Two std430 vec3s. The shader embeds them at the end of ModelMeta.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub(super) struct Occupied {
    pub min: [u32; 3],
    _pad0: u32,
    pub max: [u32; 3],
    _pad1: u32,
}

impl Occupied {
    pub fn from_model(m: &SpriteModel) -> Self {
        let mut min = UVec3::from(m.dims);
        let mut max = UVec3::ZERO;
        // Only scan on upload or refresh. Each nonempty word contributes
        // its first and last set bit, even on models taller than 32 cells.
        for (i, &word) in m.occupancy.iter().enumerate() {
            if word == 0 {
                continue;
            }
            let col = i as u32 / m.occ_words_per_col;
            let x = col % m.dims[0];
            let y = col / m.dims[0];
            let z = (i as u32 % m.occ_words_per_col) * 32;
            min = min.min(UVec3::new(x, y, z + word.trailing_zeros()));
            max = max.max(UVec3::new(x + 1, y + 1, z + (32 - word.leading_zeros())));
        }
        // Keep empty frames visible to the registry, with their original
        // valid ray interval. They still have no solid voxels to hit.
        if max == UVec3::ZERO {
            min = UVec3::ZERO;
            max = UVec3::from(m.dims);
        }
        Self {
            min: min.to_array(),
            max: max.to_array(),
            ..Self::zeroed()
        }
    }
}

/// Invert the shader's ray transform. Taking the absolute value of the
/// matrix before multiplying the half-extents encloses all eight corners,
/// including for mirrored poses, non-uniform scale and off-centre pivots.
pub(super) fn transformed_box(
    instance: &SpriteInstanceGpu,
    model: &SpriteModelMeta,
    origin: [f32; 3],
    basis: DMat3,
) -> Option<(DVec3, DVec3)> {
    let v = |p: [f32; 3]| DVec3::from(p.map(f64::from));
    let col = |c: [f32; 4]| DVec4::from(c.map(f64::from)).truncate();
    let inv = DMat3::from_cols(
        col(instance.inv_rot0),
        col(instance.inv_rot1),
        col(instance.inv_rot2),
    );
    let to_model = inv * basis;
    if to_model.determinant() == 0.0 {
        return None;
    }
    let to_view = to_model.inverse();
    let lo = DVec3::from(model.occupied.min.map(f64::from));
    let hi = DVec3::from(model.occupied.max.map(f64::from));
    let half = (hi - lo) * 0.5;
    let scale = f64::from(model.voxel_world_size);
    let offset = v(origin) - v(instance.pos);
    let center = to_view * ((lo + half - v(model.pivot)) * scale - inv * offset);
    // Expand for the f32 ray origin calculation, especially near the eye
    // plane where even a tiny error can move a projected edge many tiles.
    let extent = half * scale;
    let error = (inv.abs() * offset.abs() + (v(model.pivot).abs() + hi) * scale + DVec3::ONE)
        * (16.0 * f64::from(f32::EPSILON));
    let radius = to_view.abs() * (extent + error);
    (center.is_finite() && radius.is_finite()).then_some((center, radius))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build_sprite_model;
    use roxlap_formats::{VoxColor, kv6::Kv6};

    #[test]
    fn bounds_include_the_last_voxel_of_every_occupied_word() {
        let mut m = build_sprite_model(&Kv6::from_fn(11, 6, 70, |x, y, z| {
            matches!((x, y, z), (9, 2, 31) | (4, 1, 32) | (7, 3, 68))
                .then_some(VoxColor(0x80_ff_80_40))
        }));
        let bounds = Occupied::from_model(&m);
        assert_eq!(bounds.min, [4, 1, 31]);
        assert_eq!(bounds.max, [10, 4, 69]);
        m.occupancy.fill(0);
        let empty = Occupied::from_model(&m);
        assert_eq!(empty.min, [0; 3]);
        assert_eq!(empty.max, m.dims);
        assert_eq!(
            Occupied::from_model(&SpriteModel::empty()),
            Occupied::zeroed()
        );
    }
}
