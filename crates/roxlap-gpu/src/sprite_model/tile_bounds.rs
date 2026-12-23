//! A long, flat sprite can have a screen-sized bounding sphere. Intersect
//! its tile range with a conservative camera-space box of the selected mip.
//! Keep even an empty intersection in the visible list for shadow casting.

use glam::{DMat3, DVec3, DVec4};

use super::{SpriteInstanceGpu, SpriteModelMeta, ViewFrustum};

/// Invert the shader's ray transform. Taking the absolute value of the
/// matrix before multiplying the half-extents encloses all eight corners,
/// including for mirrored poses, non-uniform scale and off-centre pivots.
fn camera_box(
    instance: &SpriteInstanceGpu,
    model: &SpriteModelMeta,
    view: &ViewFrustum,
) -> Option<(DVec3, DVec3)> {
    let v = |p: [f32; 3]| DVec3::from(p.map(f64::from));
    let col = |c: [f32; 4]| DVec4::from(c.map(f64::from)).truncate();
    let inv = DMat3::from_cols(
        col(instance.inv_rot0),
        col(instance.inv_rot1),
        col(instance.inv_rot2),
    );
    let basis = DMat3::from_cols(v(view.right), v(view.down), v(view.forward));
    let to_model = inv * basis;
    if to_model.determinant() == 0.0 {
        return None;
    }
    let to_view = to_model.inverse();
    let half = DVec3::from(model.dims.map(f64::from)) * 0.5;
    let scale = f64::from(model.voxel_world_size);
    let offset = v(view.pos) - v(instance.pos);
    let center = to_view * ((half - v(model.pivot)) * scale - inv * offset);
    // Expand for the f32 ray origin calculation, especially near the eye
    // plane where even a tiny error can move a projected edge many tiles.
    let extent = half * scale;
    let error = (inv.abs() * offset.abs() + v(model.pivot).abs() * scale + extent)
        * (16.0 * f64::from(f32::EPSILON));
    let radius = to_view.abs() * (extent + error);
    (center.is_finite() && radius.is_finite()).then_some((center, radius))
}

/// Minimum of x/z over the visible part of a box. A negative x is
/// unbounded when near == 0. A face on the optical axis stays at zero
/// even then, so divide by the positive far depth to avoid 0/0.
fn lower_slope(x: f64, near: f64, far: f64) -> f64 {
    x / if x < 0.0 { near } else { far }
}

pub(super) fn tighten(
    original: [i32; 4],
    instance: &SpriteInstanceGpu,
    model: &SpriteModelMeta,
    view: &ViewFrustum,
    [cx, cy]: [f32; 2],
    focal: f32,
    tile_size: f32,
) -> [i32; 4] {
    let [left, right, top, bottom] = original;
    // Keep the cheap sphere path for small sprites and particles.
    if (right - left + 1) * (bottom - top + 1) <= 6 {
        return original;
    }
    let Some((c, r)) = camera_box(instance, model, view) else {
        return original;
    };
    let near = (c.z - r.z).max(0.0);
    let far = c.z + r.z;
    if far <= 0.0 {
        return original;
    }
    let axis = |min: f64, max: f64, mid: f32| {
        // One pixel of slack for the shader's ray direction rounding.
        let tile = |slope: f64, pad: f64| {
            let pixel = f64::from(mid) + f64::from(focal) * slope + pad;
            (pixel / f64::from(tile_size)).floor() as i32
        };
        // Reflect the lower-bound calculation for the upper edge.
        (
            tile(lower_slope(min, near, far), -1.0),
            tile(-lower_slope(-max, near, far), 1.0),
        )
    };
    let (x0, x1) = axis(c.x - r.x, c.x + r.x, cx);
    let (y0, y1) = axis(c.y - r.y, c.y + r.y, cy);
    [left.max(x0), right.min(x1), top.max(y0), bottom.min(y1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_bounds_at_the_eye_plane_keep_the_optical_axis_finite() {
        assert_eq!(lower_slope(-1.0, 0.0, 2.0), f64::NEG_INFINITY);
        assert_eq!(lower_slope(0.0, 0.0, 2.0), 0.0);
        assert_eq!(lower_slope(1.0, 0.0, 2.0), 0.5);
    }
}
