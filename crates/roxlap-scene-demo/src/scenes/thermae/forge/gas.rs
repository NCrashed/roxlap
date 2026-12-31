//! Map the solver's fixed domain to world Z (positive down). Cells outside
//! the room stay transparent. Every air cell, including vacuum, is rewritten.
use super::{
    super::hall::FLOOR,
    model::{BASE, PITCH, TOP},
};
use roxlap_fluids::flow::Pos;
use roxlap_render::DensityField;

const WIDTH: i32 = 19;
const DEPTH: i32 = 7;
const HEIGHT: i32 = TOP + 1;
pub(super) const SMOKE: u32 = 0x39_30_40;
pub(super) const MIST: u32 = 0xe3_f6_ff;
pub(super) const SOOT_ALPHA: u8 = 50;
pub(super) const MIST_ALPHA: u8 = 96;

pub(super) struct Gas(Vec<[u8; 4]>);

fn index([x, y, z]: Pos) -> usize {
    (x + WIDTH / 2 + WIDTH * (y + DEPTH / 2 + DEPTH * (TOP + z))) as usize
}

impl Gas {
    pub(super) fn new() -> Self {
        Self(vec![[0; 4]; (WIDTH * DEPTH * HEIGHT) as usize])
    }

    pub(super) fn write(&mut self, p: Pos, smoke: f32, steam: f32) {
        self.0[index(p)] = mixture(smoke, steam);
    }

    pub(super) fn field(&self) -> DensityField<'_> {
        DensityField {
            origin: [
                -(WIDTH * PITCH) as f32 * 0.5,
                -(DEPTH * PITCH) as f32 * 0.5,
                (FLOOR - BASE - HEIGHT * PITCH) as f32,
            ],
            dimensions: [WIDTH as u32, DEPTH as u32, HEIGHT as u32],
            cell_size: PITCH as f32,
            voxels: &self.0,
        }
    }
}

pub(super) fn strength(smoke: f32, steam: f32) -> [f32; 2] {
    [(smoke * 825.).min(255.), (steam.powf(0.7) * 590.).min(255.)]
}

fn mixture(smoke: f32, steam: f32) -> [u8; 4] {
    let [soot, mist] = strength(smoke, steam);
    let depth = |fill: f32, alpha: u8| -(1. - fill * f32::from(alpha) / (255. * 255.)).ln();
    let a = depth(soot, SOOT_ALPHA);
    let b = depth(mist, MIST_ALPHA);
    let total = a + b;
    if total == 0. {
        return [0; 4];
    }
    // Preserve the optical path of the overlapping 7 × 6.5 × 7 sprite
    // boxes per six-unit cell. Mix colours by extinction, then premultiply.
    let path = 7. * 6.5 * 7. / (PITCH * PITCH) as f32;
    let opacity = 1. - (-total * path).exp();
    let channel = |shift: u32| {
        let c = |rgb: u32| ((rgb >> shift) & 255) as f32;
        (opacity * (a * c(SMOKE) + b * c(MIST)) / total).round() as u8
    };
    [
        channel(16),
        channel(8),
        channel(0),
        (255. * opacity).round() as u8,
    ]
}
#[cfg(test)]
mod tests {
    use super::super::model::domain;
    use super::*;

    #[test]
    fn places_every_sample_at_its_sprite_centre_and_clears_vacuum() {
        let mut gas = Gas::new();
        let mut occupied = std::collections::HashSet::new();
        for p in domain() {
            let i = index(p);
            assert!(occupied.insert(i));
            gas.write(p, 0.1, 0.);
            let field = gas.field();
            assert!(field.voxels[i][3] > 0);
            let [w, h, _] = field.dimensions.map(|n| n as usize);
            let centre = [i % w, i / w % h, i / (w * h)];
            let [x, y, z] = p.map(|v| v * PITCH);
            let world = [x, y, FLOOR - BASE + z - PITCH / 2];
            for axis in 0..3 {
                assert_eq!(
                    field.origin[axis] + (centre[axis] as f32 + 0.5) * field.cell_size,
                    world[axis] as f32
                );
            }
            gas.write(p, 0., 0.);
        }
        assert!(gas.field().voxels.iter().all(|p| *p == [0; 4]));
    }

    #[test]
    fn steam_is_brighter_and_optical_depths_add() {
        let smoke = mixture(0.1, 0.);
        let mist = mixture(0., 0.05);
        let both = mixture(0.1, 0.05);
        assert_eq!(smoke, [25, 21, 28, 112]);
        assert_eq!(mist, [144, 156, 161, 161]);
        assert_eq!(both, [131, 138, 147, 203]);
        assert_eq!(mixture(1., 1.), [173, 183, 194, 254]);
        assert!(smoke[0] < both[0] && both[0] < mist[0]);
        assert!(both[3] > smoke[3] && both[3] > mist[3]);
        assert!(both[..3].iter().all(|v| *v <= both[3]));
    }
}
