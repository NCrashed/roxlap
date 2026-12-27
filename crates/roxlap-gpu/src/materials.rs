//! Voxel materials as the shaders see them.

use bytemuck::{Pod, Zeroable};
use roxlap_formats::Rgb;
use roxlap_formats::material::MaterialTable;

/// Most colours one terrain map can hold. The shader's buffer is fixed.
const TERRAIN_MAP_ROWS: usize = 256;

/// Mirrors `Mat` in `scene_dda.wgsl` and `sprite_model_dda.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub(crate) struct MaterialGpu {
    /// Opacity / additive intensity, `0..=1`.
    alpha: f32,
    /// [`roxlap_formats::material::BlendMode`] discriminant.
    mode: u32,
    /// Emissive multiplier `(128 + (e >> 1)) / 128`, the CPU renderer's
    /// fixed-point ladder. `0.0` marks a material that doesn't glow.
    emissive: f32,
    _pad: u32,
}

/// The 256-entry palette, with flags that let a shader skip whole paths.
pub(crate) struct Palette {
    pub(crate) rows: Box<[MaterialGpu; 256]>,
    pub(crate) translucent: bool,
    pub(crate) emissive: bool,
}

impl From<&MaterialTable> for Palette {
    fn from(table: &MaterialTable) -> Self {
        let mut palette = Self {
            rows: Box::new([MaterialGpu::zeroed(); 256]),
            translucent: false,
            emissive: false,
        };
        for (id, row) in (0..=u8::MAX).zip(palette.rows.iter_mut()) {
            let m = table.get(id);
            *row = MaterialGpu {
                alpha: f32::from(m.alpha) / 255.0,
                mode: u32::from(m.mode.as_u8()),
                emissive: match m.emissive {
                    0 => 0.0,
                    e => f32::from(128 + u16::from(e >> 1)) / 128.0,
                },
                _pad: 0,
            };
            palette.translucent |= !m.is_opaque();
            palette.emissive |= m.emissive > 0;
        }
        palette
    }
}

impl Default for Palette {
    fn default() -> Self {
        Self::from(&MaterialTable::new())
    }
}

/// Materials for terrain voxels, picked by colour.
#[derive(Default)]
pub(crate) struct TerrainMaterials {
    pub(crate) palette: Palette,
    /// `[rgb, material id]` per mapped colour.
    map: Vec<[u32; 2]>,
    /// Whether any mapped colour needs compositing. A glowing voxel still
    /// ends its ray at the first occupied cell.
    pub(crate) translucent: bool,
}

impl TerrainMaterials {
    pub(crate) fn new(table: &MaterialTable, map: &[(Rgb, u8)]) -> Self {
        let used = &map[..map.len().min(TERRAIN_MAP_ROWS)];
        Self {
            palette: Palette::from(table),
            map: used
                .iter()
                .map(|&(c, m)| [c.0 & 0x00ff_ffff, u32::from(m)])
                .collect(),
            translucent: used.iter().any(|&(_, m)| !table.get(m).is_opaque()),
        }
    }

    pub(crate) fn mapped_colours(&self) -> u32 {
        self.map.len() as u32
    }

    /// The map padded to the size of its buffer.
    pub(crate) fn map_rows(&self) -> [[u32; 2]; TERRAIN_MAP_ROWS] {
        let mut rows = [[0; 2]; TERRAIN_MAP_ROWS];
        rows[..self.map.len()].copy_from_slice(&self.map);
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_formats::material::Material;

    #[test]
    fn only_uploaded_blend_modes_need_the_layered_march() {
        let mut table = MaterialTable::new();
        table.set(1, Material::glow(175));
        table.set(2, Material::alpha_blend(120));
        let mut map = vec![(Rgb(0xab12_3456), 1); 256];
        map.push((Rgb(0), 2));
        let packed = TerrainMaterials::new(&table, &map);
        assert_eq!(packed.map_rows(), [[0x12_3456, 1]; 256]);
        assert_eq!(packed.mapped_colours(), 256);
        assert!(!packed.translucent);
        map.swap(255, 256);
        assert!(TerrainMaterials::new(&table, &map).translucent);
        let empty = TerrainMaterials::new(&table, &[]);
        assert_eq!((empty.mapped_colours(), empty.translucent), (0, false));
    }

    #[test]
    fn palette_flags_follow_the_table() {
        let opaque = Palette::default();
        assert_eq!((opaque.translucent, opaque.emissive), (false, false));
        assert_eq!(opaque.rows[0].alpha, 1.0);
        let mut table = MaterialTable::new();
        table.set(7, Material::glow(255));
        let glow = Palette::from(&table);
        assert_eq!((glow.translucent, glow.emissive), (false, true));
        assert_eq!(glow.rows[7].emissive, 255.0 / 128.0);
        table.set(8, Material::alpha_blend(51));
        let glass = Palette::from(&table);
        assert!(glass.translucent);
        assert_eq!(glass.rows[8].alpha, 0.2);
    }
}
