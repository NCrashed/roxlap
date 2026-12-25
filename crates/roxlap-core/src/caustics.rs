//! Focused light from a moving water surface. Mirror in GPU common.wgsl.
use glam::{Vec2, Vec3};

/// A horizontal sheet of water projecting animated caustics onto submerged surfaces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Caustics {
    /// Water level in world units (+Z down).
    pub surface_z: f32,
    /// Typical spacing between bright folds, in world units.
    pub spacing: f32,
    /// Animation time in seconds.
    pub time: f32,
    /// Depth in world units where the energy falls to half.
    pub half_depth: f32,
    /// Additive incident light, RGB.
    pub color: [f32; 3],
}

impl Caustics {
    /// Packed projection and irradiance for the GPU scene and sprite uniforms.
    #[must_use]
    pub fn uniforms(self) -> [[f32; 4]; 2] {
        let [r, g, b] = self.color;
        [
            [
                self.surface_z,
                self.spacing.max(0.001).recip(),
                self.time,
                self.half_depth.max(0.001).recip(),
            ],
            [r, g, b, 1.0],
        ]
    }

    pub(crate) fn light(self, world: Vec3, normal_z: f32, albedo: Vec3) -> Vec3 {
        let incident = Vec3::from_array(self.color) * self.focus(world, normal_z);
        incident * (albedo * 0.75 + Vec3::splat(0.2))
    }

    fn focus(self, world: Vec3, normal_z: f32) -> f32 {
        let [level, scale, t, extinction] = self.uniforms()[0];
        let depth = world.z - level;
        let facing = (0.54 - 0.54 * normal_z).clamp(0.0, 1.0);
        if depth <= 0.0 || facing <= 0.0 {
            return 0.0;
        }
        // Oblique projection carries the folds down pillars. Two crossing
        // swells bend each strand before the shorter ripples pass through.
        let p = (world.truncate() + Vec2::new(0.32, -0.24) * depth) * scale;
        let ripple = (5.3 * p.x + 3.1 * p.y - 1.29 * t).sin();
        let q = p + Vec2::new(
            0.18 * (3.4 * p.y + 0.83 * t).sin() + 0.08 * ripple,
            0.18 * (3.7 * p.x - 0.71 * t).sin() + 0.08 * (4.9 * p.y - 3.7 * p.x + 1.87 * t).sin(),
        );
        let energy = facing * (depth * scale).min(1.0) / (1.0 + depth * extinction);
        energy * folds(q, t) * (0.74 + 0.26 * ripple)
    }
}

// Light concentrates where the two closest moving wave fronts meet.
// A narrow hot core sits inside a softer fringe, without a hard threshold.
fn folds(q: Vec2, t: f32) -> f32 {
    let base = q.floor();
    let mut near = 8.0_f32;
    let mut next = 8.0_f32;
    for y in [-1.0, 0.0, 1.0] {
        for x in [-1.0, 0.0, 1.0] {
            let cell = base + Vec2::new(x, y);
            let phase = cell.dot(Vec2::new(17.37, 43.11));
            let jitter = Vec2::new((phase * 1.337 + 0.57 * t).sin(), (phase - 0.46 * t).sin());
            let d = (cell + Vec2::splat(0.5) + 0.26 * jitter - q).length_squared();
            next = next.min(near.max(d));
            near = near.min(d);
        }
    }
    let gap = next.sqrt() - near.sqrt();
    let fringe = (1.0 - 3.6 * gap).max(0.0);
    let core = (1.0 - 9.0 * gap).max(0.0);
    0.25 * fringe * fringe + 0.75 * core * core
}

#[cfg(test)]
mod tests {
    use super::*;
    const SEA: Caustics = Caustics {
        surface_z: 40.0,
        spacing: 30.0,
        time: 12.0,
        half_depth: 100.0,
        color: [1.0; 3],
    };

    #[test]
    fn folds_are_sparse_and_flow_continuously() {
        let mut bright = 0;
        let mut change = [0.0; 2];
        for i in 0..4096 {
            let p = Vec3::new(f32::from(i % 64_i16), f32::from(i / 64_i16), 60.0);
            let f = SEA.focus(p, -1.0);
            assert!((0.0..=1.0).contains(&f));
            bright += i32::from(f > 0.3);
            for (dst, dt) in change.iter_mut().zip([0.01, 1.0]) {
                let later = Caustics {
                    time: SEA.time + dt,
                    ..SEA
                };
                *dst += (later.focus(p, -1.0) - f).abs();
            }
        }
        assert!((100..950).contains(&bright), "{bright}");
        assert!(
            change[1] > 160.0 && change[0] < change[1] * 0.1,
            "{change:?}"
        );
    }

    #[test]
    fn depth_is_relative_to_the_waterline() {
        let shifted = Caustics {
            surface_z: SEA.surface_z - 150.0,
            ..SEA
        };
        for x in 0_i16..64 {
            let p = Vec3::new(f32::from(x), 2.0, 60.0);
            assert_eq!(SEA.focus(p, -1.0), shifted.focus(p - Vec3::Z * 150.0, -1.0));
            assert_eq!(SEA.focus(p.with_z(39.0), -1.0), 0.0);
        }
    }

    #[test]
    fn only_submerged_receivers_facing_the_surface_catch_light() {
        let p = (0_i16..64)
            .map(|x| Vec3::new(f32::from(x), 2.0, 60.0))
            .find(|&p| SEA.focus(p, -1.0) > 0.1)
            .unwrap();
        let top = SEA.focus(p, -1.0);
        let side = SEA.focus(p, 0.0);
        assert!(top > side && side > 0.0);
        assert_eq!(SEA.focus(p, 1.0), 0.0);
        let deep = Caustics {
            half_depth: 5.0,
            ..SEA
        };
        assert!(deep.focus(p, -1.0) < top * 0.3);
    }
}
