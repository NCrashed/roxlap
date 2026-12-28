//! The moving things in front of the start: two sprites and an animated
//! figure of two bones.

use glam::Vec3;
use roxlap_core::kfa_draw::solve_kfa_limbs;
use roxlap_formats::kfa::{Hinge, KfaSprite, Point3};
use roxlap_formats::kv6;
use roxlap_formats::sprite::Sprite;
use roxlap_formats::xform::BoneXform;

const COCO_KV6: &[u8] = include_bytes!("../../../assets/coco.kv6");
const MELTSPHERE_KV6: &[u8] =
    include_bytes!("../../roxlap-core/tests/fixtures/sprite_meltsphere.kv6");

const ORIGIN: Point3 = Point3 {
    x: 0.0,
    y: 0.0,
    z: 0.0,
};
const Z_AXIS: Point3 = Point3 { z: 1.0, ..ORIGIN };

pub struct Sprites {
    still: Sprite,
    spinning: Sprite,
    figure: KfaSprite,
}

impl Sprites {
    /// Place everything in front of a camera at `start` that looks along
    /// +x.
    pub fn new(start: Vec3) -> Self {
        let ball = kv6::parse(MELTSPHERE_KV6).expect("meltsphere parses");
        let coco = kv6::parse(COCO_KV6).expect("coco.kv6 parses");
        let sprite =
            |model: &kv6::Kv6, at: Vec3| Sprite::axis_aligned(model.clone(), at.to_array());

        // A ball with an arm that turns around z, 15 voxels to its right.
        let hinge = Hinge {
            parent: -1,
            p: [ORIGIN; 2],
            v: [Z_AXIS; 2],
            vmin: 0,
            vmax: 0,
            htype: 0,
            filler: [0; 7],
        };
        let arm_hinge = Hinge {
            parent: 0,
            p: [ORIGIN, Point3 { x: 15.0, ..ORIGIN }],
            vmin: i16::MIN,
            vmax: i16::MAX,
            ..hinge
        };
        let root = start + Vec3::new(30.0, 0.0, -20.0);
        Self {
            still: sprite(&ball, start + Vec3::new(24.0, -12.0, 0.0)),
            spinning: sprite(&coco, start + Vec3::new(24.0, 12.0, 0.0)),
            figure: KfaSprite::new(
                vec![sprite(&ball, root), sprite(&coco, root)],
                vec![hinge, arm_hinge],
                root.to_array(),
            ),
        }
    }

    /// Pose everything for `seconds` after the start.
    pub fn animate(&mut self, seconds: f32) {
        // Half a radian per second.
        let (sin, cos) = (seconds * 0.5).sin_cos();
        self.spinning.s = [cos, sin, 0.0];
        self.spinning.h = [-sin, cos, 0.0];

        // A quarter turn per second. A full turn is 65536, so the angle
        // may wrap.
        #[allow(clippy::cast_possible_truncation)]
        let angle = (seconds * 16384.0) as i64 as i16;
        self.figure.kfaval[1] = BoneXform::from_hinge_angle([0.0, 0.0, 1.0], angle);
        solve_kfa_limbs(&mut self.figure);
    }

    /// In drawing order.
    pub fn iter(&self) -> impl Iterator<Item = &Sprite> {
        [&self.still, &self.spinning]
            .into_iter()
            .chain(&self.figure.limbs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sprite_and_the_arm_turn() {
        let mut sprites = Sprites::new(Vec3::ZERO);
        // The logo turns by half a radian per second.
        sprites.animate(std::f32::consts::PI);
        let [x, y] = [sprites.spinning.s, sprites.spinning.h].map(Vec3::from);
        assert!(x.distance(Vec3::Y) < 1e-6, "{x}");
        assert!(y.distance(Vec3::NEG_X) < 1e-6, "{y}");

        // The arm makes a quarter turn per second.
        let mut arm = |seconds| {
            sprites.animate(seconds);
            Vec3::from(sprites.figure.limbs[1].s)
        };
        let start = arm(0.0);
        assert!(arm(1.0).dot(start).abs() < 1e-3);
        assert!(arm(2.0).distance(-start) < 1e-3);
        assert!(arm(4.0).distance(start) < 1e-3);
    }
}
