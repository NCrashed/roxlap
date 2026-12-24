//! TRS bone transform + quaternion, for rich skeletal animation.
//!
//! A [`BoneXform`] is the per-bone, per-keyframe **local** transform the KFA
//! solver applies through a hinge: a translation, a quaternion rotation, and a
//! (non-uniform) scale. The legacy single-axis hinge angle is the special case
//! [`BoneXform::from_hinge_angle`] (translation 0, scale 1, rotation about the
//! hinge axis) — see `roxlap_core::kfa_draw::setlimb`.

pub use glam::Quat;
use glam::Vec3;

/// A bone's local transform for one keyframe: translation, rotation, scale.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoneXform {
    /// Translation, added to the hinge's child-side anchor (velcro-frame local).
    pub t: [f32; 3],
    /// Rotation of the bone about its joint. Must be unit length.
    pub r: Quat,
    /// Non-uniform scale along the bone's local axes (x, y, z).
    pub s: [f32; 3],
}

impl BoneXform {
    /// No translation, no rotation, unit scale.
    pub const IDENTITY: BoneXform = BoneXform {
        t: [0.0, 0.0, 0.0],
        r: Quat::IDENTITY,
        s: [1.0, 1.0, 1.0],
    };

    /// The legacy single-axis hinge pose: rotate about `axis` by the Q15 angle
    /// `val` (full circle = 65536), no translation, unit scale. The sign
    /// reproduces voxlap's `setlimb` (which rotates the velcro frame by the
    /// `[[cos,-sin],[sin,cos]]` matrix — a `-θ` rotation about the axis in
    /// quaternion terms).
    #[must_use]
    pub fn from_hinge_angle(axis: [f32; 3], val: i16) -> BoneXform {
        let rad = f32::from(val) * (core::f32::consts::PI * 2.0 / 65536.0);
        // Not `Quat::from_axis_angle`, which needs a unit axis: hinge
        // axes come from files.
        let axis = Vec3::from(axis);
        let len = axis.length();
        // An axis too long to square gives an infinite length.
        let r = if len < 1e-12 || !len.is_finite() {
            Quat::IDENTITY
        } else {
            let (sin, cos) = (-rad * 0.5).sin_cos();
            let v = axis * (sin / len);
            Quat::from_xyzw(v.x, v.y, v.z, cos)
        };
        BoneXform {
            t: [0.0, 0.0, 0.0],
            r,
            s: [1.0, 1.0, 1.0],
        }
    }

    /// Recover the legacy Q15 hinge angle about `axis` — the inverse of
    /// [`Self::from_hinge_angle`]. Projects the rotation onto `axis`, so it's
    /// exact for a rotation-only xform about that axis and an approximation for
    /// a free rotation (used to bridge to the i16 storage that doesn't yet hold
    /// translation / scale / off-axis rotation).
    #[must_use]
    pub fn hinge_angle(self, axis: [f32; 3]) -> i16 {
        let axis = Vec3::from(axis);
        let len = axis.length();
        if len < 1e-12 {
            return 0;
        }
        let s = Vec3::new(self.r.x, self.r.y, self.r.z).dot(axis) / len;
        let phi = 2.0 * s.atan2(self.r.w); // signed rotation about `axis`
        let val = -phi * (65536.0 / (core::f32::consts::PI * 2.0));
        // Wrap into i16 range the same way voxlap's `short` assignment does.
        val.round() as i32 as i16
    }

    /// Blend toward `b` by `t ∈ [0, 1]`: lerp translation / scale, nlerp
    /// rotation. Used to interpolate keyframes during playback.
    #[must_use]
    pub fn blend(self, b: BoneXform, t: f32) -> BoneXform {
        // Not `Vec3::lerp`, which computes `x * (1 - t) + y * t` and can
        // move a value that is equal in both keys.
        let lerp3 = |x: [f32; 3], y: [f32; 3]| {
            let x = Vec3::from(x);
            (x + (Vec3::from(y) - x) * t).to_array()
        };
        BoneXform {
            t: lerp3(self.t, b.t),
            r: nlerp(self.r, b.r, t),
            s: lerp3(self.s, b.s),
        }
    }
}

/// Normalised lerp along the shortest arc. Not `Quat::lerp`: it takes the
/// dot product in SIMD order, and for keys half a turn apart, where it is
/// zero but for rounding, that can pick the other arc.
fn nlerp(a: Quat, b: Quat, t: f32) -> Quat {
    let dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    let b = if dot < 0.0 { -b } else { b };
    (a + (b - a) * t).normalize()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hinge_angle_inverts_from_hinge_angle() {
        let axis = [0.0, 0.0, 1.0];
        for val in [0i16, 1000, 16384, -16384, 30000, -30000] {
            let got = BoneXform::from_hinge_angle(axis, val).hinge_angle(axis);
            assert!(
                (i32::from(got) - i32::from(val)).abs() <= 1,
                "{val} -> {got}"
            );
        }
    }

    #[test]
    fn unusable_hinge_axis_is_the_identity() {
        for x in [0.0, 1e20, f32::INFINITY, f32::NAN] {
            let r = BoneXform::from_hinge_angle([x, 0.0, 0.0], 12000).r;
            assert_eq!(r, Quat::IDENTITY, "axis {x}");
        }
    }

    #[test]
    fn half_turn_blend_keeps_its_arc() {
        let axis = [0.6, 0.8, 0.0];
        let a = BoneXform::from_hinge_angle(axis, 7424);
        let b = BoneXform::from_hinge_angle(axis, -25344);
        assert_eq!(a.blend(b, 0.5).hinge_angle(axis), -8960);
    }
}
