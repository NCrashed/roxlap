//! Solid textures used by the foundry and the island. Coordinates are always
//! those of the source grid, before a cut recentres or rotates the fragment.
use super::{
    Kind,
    stonework::{GRANITE, SANDSTONE, TIMBER},
};
use crate::architecture::{IRON, paint};
use glam::IVec3;
use roxlap_physics::TerrainMaterials;
use roxlap_scene::{Texture3D, VoxColor};

fn grain(p: IVec3) -> u32 {
    let a = (p.x as u32).wrapping_mul(0x9e37_79b9)
        ^ (p.y as u32).wrapping_mul(0x85eb_ca77)
        ^ (p.z as u32).wrapping_mul(0x27d4_eb2d);
    (a ^ (a >> 16)).wrapping_mul(0xc2b2_ae3d) >> 24
}

// Variation in whole blocks, then finer bedding within each block.
fn sandstone(base: u32) -> Texture3D {
    Texture3D::from_fn(move |p| {
        let row = p.z.div_euclid(9);
        let x = p.x + 8 * (row & 1);
        let y = p.y + 6 * (row & 1);
        let block = IVec3::new(x.div_euclid(18), y.div_euclid(14), row);
        let band = (p.z * 5 + (p.x + p.y).div_euclid(4)).rem_euclid(11);
        let shade = grain(block) % 17 + grain(p) % 10 + (band as u32 / 3) * 3;
        let joint = p.z.rem_euclid(9) == 0 || (x.rem_euclid(18) == 0 && y.rem_euclid(14) != 0);
        let loss = if joint { 39 } else { 23 };
        paint(base - loss * 0x01_01_01 + shade * 0x01_01_01)
    })
}

fn granite(base: u32) -> Texture3D {
    Texture3D::from_fn(move |p| {
        let vein = (p.x + 2 * p.z - p.y.div_euclid(3)
            + (grain(p.div_euclid(IVec3::splat(5))) % 3) as i32)
            .rem_euclid(27);
        let fleck = match grain(p) {
            0..=17 => 0,
            240.. => 48,
            n => 14 + n % 17,
        };
        let light = if vein < 2 { 49 } else { fleck };
        paint(base - 0x1b_1b_1b + light * 0x01_01_01)
    })
}

pub(super) fn configure(map: &mut TerrainMaterials, sand: u32, rock: u32) {
    map.set_interior(SANDSTONE, sandstone(sand));
    map.set_interior(GRANITE, granite(rock));
    map.set_interior(TIMBER, Texture3D::from_fn(wood));
}

pub(super) fn soil(p: IVec3) -> VoxColor {
    let layer = (p.z + (p.x - p.y).div_euclid(11)).rem_euclid(17);
    let base = match layer {
        0..=2 => 0x76_48_37,
        3..=9 => 0x96_60_3e,
        _ => 0xad_78_50,
    };
    paint(base + (grain(p) % 24) * 0x01_01_01)
}

// Cross-cut rings in the XY plane. The slow change of radius along Z turns
// into streaks on a longitudinal cut. Rotate coordinates for sawn boards.
pub(super) fn wood(p: IVec3) -> VoxColor {
    let r = (p.x * p.x + p.y * p.y) as f32;
    let ring = (r.sqrt() * 2.6 + (p.z as f32 * 0.18).sin() * 0.7).floor() as i32;
    let base =
        [0x9a_52_2b, 0xc3_74_3e, 0xdb_95_54, 0xd4_8a_48, 0xb7_69_35][ring.rem_euclid(5) as usize];
    paint(base + (grain(p) % 10) * 0x01_01_01)
}

pub(super) fn prop(kind: Kind) -> Option<Texture3D> {
    Some(match kind {
        Kind::DECK => Texture3D::from_fn(|p| {
            if matches!(p.y, 15..=17 | 46..=48) {
                paint(IRON)
            } else {
                wood(IVec3::new(p.x - 31, p.z - 34, p.y))
            }
        }),
        Kind::GATE => Texture3D::from_fn(|p| wood(IVec3::new(p.x - 34, p.y % 4, p.z))),
        Kind::CARGO | Kind::BALANCE => {
            Texture3D::from_fn(|p| wood(IVec3::new(p.z - 34, p.x - 31, p.y)))
        }
        Kind::STONE => sandstone(0xef_af_74),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn granite_vein_crosses_two_cells_then_returns_to_flecked_stone() {
        let rock = granite(0xda_c6_a5);
        let mineral = paint(0xf0_dc_bb);
        assert_eq!(rock.sample(IVec3::ZERO), mineral);
        assert_eq!(rock.sample(IVec3::X), mineral);
        assert_ne!(rock.sample(IVec3::X * 2), mineral);
        let mut shades = std::collections::BTreeSet::new();
        for x in -64..64 {
            for y in -4..4 {
                shades.insert(rock.sample(IVec3::new(x, y, 0)).0);
            }
        }
        assert!(shades.len() >= 16);
    }
}
