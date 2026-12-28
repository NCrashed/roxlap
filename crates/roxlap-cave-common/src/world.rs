//! The cave: one chunk of rock with a spawn bubble, glowing crystals and a
//! flooded lower third.

use glam::IVec3;
use roxlap_cavegen::{BlueCaveGenerator, MagCaveGenerator};
use roxlap_formats::edit::{Vspan, set_spans};
use roxlap_formats::vxl::Vxl;
use roxlap_scene::cavegen::{CaveChunkGenerator, CrystalParams, plant_crystals};
use roxlap_scene::{
    BakeMode, CHUNK_SIZE_XY, CHUNK_SIZE_Z, ChunkGenerator, Grid, GridId, GridTransform, Rgb, Scene,
    SpanOp, VoxColor,
};

/// Width of the cave in voxels.
pub(crate) const SIDE: i32 = CHUNK_SIZE_XY as i32;
/// Height of the cave in voxels. z points down.
pub(crate) const DEPTH: i32 = CHUNK_SIZE_Z as i32;
/// The middle of the cave, where the player starts.
pub(crate) const SPAWN: IVec3 = IVec3::new(SIDE / 2, SIDE / 2, DEPTH / 2);

/// Generated caves leave the centre randomly air or rock, so a bubble is
/// carved there.
const SPAWN_BUBBLE_RADIUS: u32 = 6;
const SPAWN_BUBBLE_COLOR: VoxColor = VoxColor(0x8060_6068);

const CRYSTAL_COUNT: usize = 16;
/// Large enough that a crystal breaking into three plates still shows it.
const CRYSTAL_RADIUS: u32 = 3;
const CRYSTAL_LIGHT_RADIUS: f32 = 32.0;
/// Saturates the wall a crystal sits on and fades out by about 20 voxels.
const CRYSTAL_LIGHT_STRENGTH: f32 = 6000.0;

/// The water surface. Everything from here down is flooded, including
/// some of the crystals.
pub(crate) const WATERLINE_Z: i32 = 170;
pub(crate) const WATER_COLOR: VoxColor = VoxColor(0x8018_4A78);

/// Material of both crystal colours.
pub(crate) const CRYSTAL_MATERIAL: u8 = 1;
/// Material of the water surface.
pub(crate) const WATER_MATERIAL: u8 = 2;

/// Mip levels kept in the chunk, the same number the GPU backend uses. An
/// upload of a chunk that has them all is much cheaper.
pub(crate) const MIP_LEVELS: u32 = 6;

/// Room for runtime carves in the chunk's voxel pool.
const EDIT_HEADROOM_BYTES: usize = 4 * 1024 * 1024;

/// The colour of a cave and its crystals.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    /// Blue rock with cyan crystals.
    Blue,
    /// Magenta rock with amber crystals.
    Mag,
}

impl Preset {
    /// The other preset.
    #[must_use]
    pub fn next(self) -> Self {
        match self {
            Self::Blue => Self::Mag,
            Self::Mag => Self::Blue,
        }
    }

    /// The seed of the first cave.
    #[must_use]
    pub fn default_seed(self) -> u64 {
        match self {
            Self::Blue => BlueCaveGenerator::default_params().seed,
            Self::Mag => MagCaveGenerator::default_params().seed,
        }
    }

    // The generated palettes never contain these exact colours, so nothing
    // else picks up the crystal material.
    const fn crystal_color(self) -> VoxColor {
        match self {
            Self::Blue => VoxColor(0x8040_E8FF),
            Self::Mag => VoxColor(0x80FF_B040),
        }
    }

    fn generate(self, seed: u64) -> Vxl {
        match self {
            Self::Blue => {
                let mut params = BlueCaveGenerator::default_params();
                params.seed = seed;
                CaveChunkGenerator::new(BlueCaveGenerator, params).generate(IVec3::ZERO)
            }
            Self::Mag => {
                let mut params = MagCaveGenerator::default_params();
                params.seed = seed;
                CaveChunkGenerator::new(MagCaveGenerator, params).generate(IVec3::ZERO)
            }
        }
    }
}

/// The colour to material map. The renderer, falling debris and sound all
/// use this one.
pub(crate) fn material_map() -> [(Rgb, u8); 3] {
    [
        (Preset::Blue.crystal_color().rgb_part(), CRYSTAL_MATERIAL),
        (Preset::Mag.crystal_color().rgb_part(), CRYSTAL_MATERIAL),
        (WATER_COLOR.rgb_part(), WATER_MATERIAL),
    ]
}

/// Whether bodies, bullets and debris pass through a voxel of this colour.
/// Only the water surface lets them through.
pub(crate) fn is_water(color: VoxColor) -> bool {
    color.rgb_part() == WATER_COLOR.rgb_part()
}

/// Build a scene with one cave in it. Its grid is not moved or rotated, so
/// world and voxel coordinates are the same.
pub(crate) fn build_scene(preset: Preset, seed: u64) -> (Scene, GridId) {
    let mut scene = Scene::new();
    let id = scene.add_grid(GridTransform::identity());
    let grid = scene.grid_mut(id).expect("the grid was just added");
    install_cave(grid, preset, seed);
    (scene, id)
}

/// Replace the grid's only chunk with a new cave.
pub(crate) fn install_cave(grid: &mut Grid, preset: Preset, seed: u64) {
    let chunk = grid.ensure_chunk(IVec3::ZERO);
    *chunk = preset.generate(seed);
    chunk.reserve_edit_capacity(EDIT_HEADROOM_BYTES);
    grid.set_sphere_with_colfunc(SPAWN, SPAWN_BUBBLE_RADIUS, SpanOp::Carve, |_, _, _| {
        SPAWN_BUBBLE_COLOR
    });

    // ANCHOR: crystal_bake
    // The crystals bring their lights, so they come before the bake.
    plant_crystals(
        grid,
        seed,
        &CrystalParams {
            color: preset.crystal_color(),
            count: CRYSTAL_COUNT,
            crystal_radius: CRYSTAL_RADIUS,
            light_radius: CRYSTAL_LIGHT_RADIUS,
            light_strength: CRYSTAL_LIGHT_STRENGTH,
            // One grows in the spawn bubble, so the player never starts in
            // the dark.
            guaranteed: Some(SPAWN),
            salt: match preset {
                Preset::Blue => 0xB1,
                Preset::Mag => 0x4A,
            },
        },
    );
    // After the crystals, which would otherwise grow on the water.
    flood(grid);
    // A dim base, plus a pool of light around every crystal.
    grid.bake(BakeMode::PointLights);
    // ANCHOR_END: crystal_bake

    if let Some(chunk) = grid.chunk_mut(IVec3::ZERO) {
        chunk.generate_mips(MIP_LEVELS);
    }
    grid.bump_chunk_version(IVec3::ZERO);
}

/// Flood everything below [`WATERLINE_Z`].
///
/// One water volume covers the whole band for swimming. What you see is
/// only a surface of water voxels, one or two thick. Filling the cavities
/// would merge the water with the rock, and the format drops the colours of
/// voxels inside a solid run, so submerged walls would turn black.
///
/// The volume never changes: a crater carved below the waterline looks dry
/// but still swims.
fn flood(grid: &mut Grid) {
    grid.water_volumes.clear();
    grid.add_water_volume(
        IVec3::new(0, 0, WATERLINE_Z),
        IVec3::new(SIDE - 1, SIDE - 1, DEPTH - 1),
    );

    let mut spans = Vec::new();
    // `set_spans` needs them sorted by y, then x.
    for y in 0..SIDE {
        for x in 0..SIDE {
            let air = |dz| !grid.voxel_solid(IVec3::new(x, y, WATERLINE_Z + dz));
            if !air(0) {
                continue;
            }
            // A second layer resting on rock would lose its colour, and
            // nothing could tell it from rock.
            let layers = 1 + i32::from(air(1) && air(2));
            spans.push(Vspan {
                x: x as u32,
                y: y as u32,
                z0: WATERLINE_Z as u8,
                z1: (WATERLINE_Z + layers - 1) as u8,
            });
        }
    }
    if let Some(chunk) = grid.chunk_mut(IVec3::ZERO) {
        set_spans(chunk, &spans, Some(WATER_COLOR));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FNV-1a over what every column holds, at every mip level.
    fn hash(chunk: &Vxl) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325;
        for mip in 0..MIP_LEVELS {
            let side = (CHUNK_SIZE_XY >> mip) as usize;
            for column in 0..side * side {
                for &byte in chunk.column_data_for_mip(mip, column) {
                    hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
        hash
    }

    /// The same seed always grows the same cave, crystals and light, on the
    /// desktop and in the browser.
    #[test]
    fn caves_never_change() {
        for (preset, seed, expected) in [
            (Preset::Blue, 1234, 0x0495_fe3e_3007_9339),
            (Preset::Mag, 1234, 0x642a_aece_0e0a_fb5d),
        ] {
            let (scene, id) = build_scene(preset, seed);
            let grid = scene.grid(id).unwrap();
            assert_eq!(
                hash(grid.chunk(IVec3::ZERO).unwrap()),
                expected,
                "{preset:?}"
            );
        }
    }

    #[test]
    fn the_player_starts_in_open_air_above_the_water() {
        for preset in [Preset::Blue, Preset::Mag] {
            let (scene, id) = build_scene(preset, 1234);
            let grid = scene.grid(id).unwrap();
            for offset in [
                IVec3::ZERO,
                IVec3::X * 4,
                IVec3::NEG_Y * 4,
                IVec3::NEG_Z * 4,
            ] {
                assert!(!grid.voxel_solid(SPAWN + offset), "{preset:?} {offset}");
            }
            assert!(!scene.in_water(SPAWN.as_dvec3()));
        }
    }

    #[test]
    fn every_light_sits_next_to_a_crystal() {
        for preset in [Preset::Blue, Preset::Mag] {
            let (scene, id) = build_scene(preset, 1234);
            let grid = scene.grid(id).unwrap();
            assert_eq!(grid.bake_lights.len(), CRYSTAL_COUNT);
            for light in &grid.bake_lights {
                let centre = light.pos.as_ivec3();
                let near = (-6..=6).flat_map(|x| {
                    (-6..=6).flat_map(move |y| (-6..=6).map(move |z| IVec3::new(x, y, z)))
                });
                let lit = |offset: IVec3| {
                    grid.voxel_color(centre + offset)
                        .is_some_and(|c| c.rgb_part() == preset.crystal_color().rgb_part())
                };
                assert!(near.into_iter().any(lit), "{preset:?} {centre}");
            }
        }
    }

    /// Every opening at the waterline has a surface that bodies can tell
    /// from rock, and everything below it is water.
    #[test]
    fn the_cave_is_flooded_below_the_waterline() {
        let (scene, id) = build_scene(Preset::Blue, 1234);
        let grid = scene.grid(id).unwrap();
        let mut dry = Grid::new(GridTransform::identity());
        *dry.ensure_chunk(IVec3::ZERO) = Preset::Blue.generate(1234);

        let mut surface = 0;
        for y in 0..SIDE {
            for x in 0..SIDE {
                let top = IVec3::new(x, y, WATERLINE_Z);
                if grid.voxel_color(top).is_some_and(is_water) {
                    surface += 1;
                    assert!(!dry.voxel_solid(top), "{top} replaced rock");
                } else {
                    assert!(grid.voxel_solid(top), "{top} has no surface");
                }
                for z in WATERLINE_Z..DEPTH {
                    let voxel = IVec3::new(x, y, z);
                    let below = z > WATERLINE_Z + 1;
                    assert!(!(below && grid.voxel_color(voxel).is_some_and(is_water)));
                    // Water touching rock must not hide its colour.
                    if grid.voxel_solid(voxel) && !grid.voxel_solid(voxel - IVec3::Z) {
                        assert!(grid.voxel_color(voxel).is_some(), "{voxel} is black");
                    }
                }
            }
        }
        assert!(surface > 100, "{surface}");
        let depth = |z: i32| scene.in_water(IVec3::new(20, 20, z).as_dvec3());
        assert!(!depth(WATERLINE_Z - 1) && depth(WATERLINE_Z + 1) && depth(DEPTH - 1));
    }

    #[test]
    fn a_new_cave_replaces_the_old_one() {
        let (mut scene, id) = build_scene(Preset::Blue, 7);
        let grid = scene.grid_mut(id).unwrap();
        let version = grid.chunk_version(IVec3::ZERO);
        install_cave(grid, Preset::Mag, 99);
        assert!(grid.chunk_version(IVec3::ZERO) > version);
        assert_eq!(grid.water_volumes.len(), 1);

        let (fresh, id) = build_scene(Preset::Mag, 99);
        let fresh = fresh.grid(id).unwrap();
        assert_eq!(grid.bake_lights, fresh.bake_lights);
        let chunk = |grid: &Grid| hash(grid.chunk(IVec3::ZERO).unwrap());
        assert_eq!(chunk(grid), chunk(fresh));
    }
}
