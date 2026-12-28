//! Random numbers for particles, the same for every run with one seed.

use std::ops::Range;

use glam::Vec3;

use super::VelocityDef;

/// PCG32 (Melissa O'Neill's `pcg32_oneseq`): 64-bit state, 32-bit
/// output. Deterministic and tiny — same seed + same `dt` sequence ⇒
/// bit-identical simulation, so effects are golden-testable. Not
/// cryptographic, deliberately.
pub(super) struct Pcg32 {
    pub(super) state: u64,
}

impl Pcg32 {
    const MULT: u64 = 6_364_136_223_846_793_005;
    const INC: u64 = 1_442_695_040_888_963_407;

    pub(super) fn new(seed: u64) -> Self {
        let mut rng = Self {
            state: seed.wrapping_add(Self::INC),
        };
        rng.next_u32();
        rng
    }

    fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(Self::MULT).wrapping_add(Self::INC);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        xorshifted.rotate_right((old >> 59) as u32)
    }

    /// Uniform in `[0, 1)` with 24 bits of mantissa.
    pub(super) fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / (1u32 << 24) as f32)
    }

    /// Uniform in `[start, end)`; a degenerate range yields `start`.
    pub(super) fn range_f32(&mut self, r: &Range<f32>) -> f32 {
        if r.end <= r.start {
            return r.start;
        }
        r.start + (r.end - r.start) * self.next_f32()
    }

    /// Uniform direction on the unit sphere (cube-rejection — no
    /// trig, deterministic step count per accepted sample stream).
    pub(super) fn unit_vec(&mut self) -> Vec3 {
        loop {
            let v = Vec3::new(
                self.next_f32() * 2.0 - 1.0,
                self.next_f32() * 2.0 - 1.0,
                self.next_f32() * 2.0 - 1.0,
            );
            let len2 = v.length_squared();
            if len2 > 1e-4 && len2 <= 1.0 {
                return v.normalize();
            }
        }
    }
}

/// Sample one initial velocity from a [`VelocityDef`]: base +
/// isotropic spread + cone, by addition.
pub(super) fn sample_velocity(rng: &mut Pcg32, v: &VelocityDef) -> [f32; 3] {
    let mut vel = Vec3::from_array(v.base);
    if v.spread > 0.0 {
        let dir = rng.unit_vec();
        let speed = rng.next_f32() * v.spread;
        vel += dir * speed;
    }
    if let Some(cone) = &v.cone {
        let dir = cone_dir(rng, cone.axis, cone.half_angle_deg);
        let speed = rng.range_f32(&cone.speed);
        vel += dir * speed;
    }
    vel.to_array()
}

/// Uniform random direction within `half_angle_deg` of `axis` —
/// uniform over the spherical cap, so a wide cone doesn't bunch at the
/// rim. A degenerate axis falls back to straight up (`[0, 0, -1]`).
pub(super) fn cone_dir(rng: &mut Pcg32, axis: [f32; 3], half_angle_deg: f32) -> Vec3 {
    let axis = Vec3::from_array(axis);
    let w = if axis.length_squared() > 1e-12 {
        axis.normalize()
    } else {
        Vec3::NEG_Z
    };
    // cos θ uniform on [cos half, 1] ⇒ uniform area on the cap.
    let cos_half = half_angle_deg.clamp(0.0, 180.0).to_radians().cos();
    let cz = 1.0 - rng.next_f32() * (1.0 - cos_half);
    let sz = (1.0 - cz * cz).max(0.0).sqrt();
    let phi = rng.next_f32() * std::f32::consts::TAU;
    // Any orthonormal frame around `w`: cross with the axis `w` leans
    // on least.
    let t = if w.x.abs() < 0.5 { Vec3::X } else { Vec3::Y };
    let u = w.cross(t).normalize();
    let v = w.cross(u);
    let (cp, sp) = (phi.cos() * sz, phi.sin() * sz);
    w * cz + u * cp + v * sp
}
