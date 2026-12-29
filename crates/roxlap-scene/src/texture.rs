use crate::VoxColor;
use glam::{IVec3, UVec3};
use std::sync::Arc;

/// A colour field in integer voxel space. Clones share the sampler and tile data.
/// Use grid-local positions for continuous strata, or subtract a prop's origin
/// to make the pattern follow that object.
///
/// ```
/// use glam::{IVec3, UVec3};
/// use roxlap_scene::{Texture3D, VoxColor};
/// let layers = Texture3D::tiled(UVec3::new(1, 1, 2),
///     [VoxColor::rgb(110, 82, 60), VoxColor::rgb(95, 74, 56)]).unwrap();
/// assert_eq!(layers.sample(IVec3::NEG_Z), layers.sample(IVec3::Z));
/// ```
#[derive(Clone)]
pub struct Texture3D(Arc<dyn Fn(IVec3) -> VoxColor + Send + Sync>);

impl Texture3D {
    /// The function can be called from multiple workers in any order.
    /// Use a deterministic sampler so repeated cuts match across chunks and saves.
    pub fn from_fn(sample: impl Fn(IVec3) -> VoxColor + Send + Sync + 'static) -> Self {
        Self(Arc::new(sample))
    }

    /// Repeat a dense tile in all directions, including negative coordinates.
    /// Store X fastest, then Y, then Z. Each extent must fit a positive i32
    /// and the data must contain exactly one colour for every cell.
    #[must_use]
    pub fn tiled(size: UVec3, data: impl Into<Arc<[VoxColor]>>) -> Option<Self> {
        let data = data.into();
        let size = size.as_ivec3();
        let count = size
            .to_array()
            .into_iter()
            .try_fold(1usize, |n, d| n.checked_mul(d as usize))?;
        if size.min_element() <= 0 || count != data.len() {
            return None;
        }
        let [w, h, _] = size.to_array().map(|n| n as usize);
        Some(Self::from_fn(move |p| {
            let [x, y, z] = p.rem_euclid(size).to_array().map(|n| n as usize);
            data[x + w * (y + h * z)]
        }))
    }

    /// Sample one cell. The colour includes the VXL intensity byte.
    #[must_use]
    pub fn sample(&self, at: IVec3) -> VoxColor {
        (self.0)(at)
    }
}

impl From<VoxColor> for Texture3D {
    fn from(color: VoxColor) -> Self {
        Self::from_fn(move |_| color)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_wraps_signed_coordinates_with_x_fastest() {
        let thin = Texture3D::tiled(UVec3::new(1, 1, 2), [VoxColor(3), VoxColor(5)]).unwrap();
        assert_eq!(thin.sample(IVec3::NEG_Z), VoxColor(5));
        let data = (0..24).map(VoxColor).collect::<Vec<_>>();
        let t = Texture3D::tiled(UVec3::new(2, 3, 4), data).unwrap();
        assert_eq!(t.sample(IVec3::new(1, 2, 3)), VoxColor(23));
        assert_eq!(t.sample(IVec3::splat(-1)), VoxColor(23));
        assert_eq!(t.clone().sample(IVec3::new(-2, 4, -3)), VoxColor(8));
        assert_eq!(t.sample(IVec3::new(i32::MIN, 0, 0)), VoxColor(0));
    }

    #[test]
    fn reject_empty_overflowing_and_mismatched_tiles() {
        for size in [
            UVec3::ZERO,
            UVec3::MAX,
            UVec3::splat(i32::MAX as u32),
            UVec3::ONE,
        ] {
            assert!(Texture3D::tiled(size, vec![]).is_none());
        }
        assert!(Texture3D::tiled(UVec3::ONE, vec![VoxColor(9); 2]).is_none());
    }
}
