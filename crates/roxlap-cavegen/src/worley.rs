//! Worley cave-shape classification.
//!
//! Algorithm (Tom Dobrowolski's `CaveGen`, simplified):
//!
//! 1. Place `seed_count` random seeds uniformly in the voxel
//!    volume. The first `air_ratio × seed_count` are tagged "air";
//!    the rest are tagged "solid".
//! 2. For each voxel `p`:
//!    - `d_a` = distance to the nearest **air** seed
//!    - `d_s` = distance to the nearest **solid** seed
//!    - The voxel is air iff `d_a + overlay < d_s`, else solid.
//!
//! The Perlin overlay breaks up the clean Worley facets.
//!
//! `anisotropy` scales the z component of the distance: `> 1.0`
//! produces caves that are wider than tall (mineshaft-style); `< 1.0`
//! gives tall narrow caves; `1.0` is isotropic.
//!
//! The same params give the same grid on every platform.

use crate::pack::{Column, HEIGHT};
use crate::perlin::PerlinNoise3D;
use crate::rng::SplitMix64;
use crate::{CaveParams, MAXZDIM};

/// Wavelength of the Perlin overlay's lowest octave, in voxels.
/// Tuned so a `seed_count = 128` cave at `vsid = 256` shows
/// recognisable surface roughness without dissolving the Worley
/// cell structure.
const PERLIN_LOWEST_FREQUENCY: f32 = 1.0 / 16.0;

/// Perlin overlay's effect in voxel-distance units when
/// `perlin_amplitude = 1.0` and the noise sample is at its peak.
/// The full overlay is `perlin_amplitude * fbm * VOXEL_SCALE` —
/// `VOXEL_SCALE = 8` means an `amplitude = 0.15` overlay shifts
/// the air/solid boundary by up to ±1.2 voxels.
const PERLIN_VOXEL_SCALE: f32 = 8.0;

/// Safe bound for the noise, which peaks at about ±1.036. A voxel whose
/// two distances are further apart than the largest overlay needs none.
const NOISE_LIMIT: f32 = 1.05;

/// One Worley seed point.
#[derive(Debug, Clone, Copy)]
pub struct Seed {
    /// World coordinates `(x, y, z)`.
    pub pos: [f32; 3],
    /// `true` for air-tagged seeds, `false` for solid-tagged.
    pub is_air: bool,
}

/// Place `params.seed_count` deterministic random seeds across the
/// `vsid × vsid × MAXZDIM` volume. The first `params.air_ratio ×
/// params.seed_count` (rounded) are tagged air; the rest solid.
#[must_use]
pub fn place_seeds(params: &CaveParams, vsid: u32) -> Vec<Seed> {
    let mut rng = SplitMix64::new(params.seed);
    // The cast stops at 0, and a ratio above 1 just tags every seed.
    let n_air = (params.seed_count as f32 * params.air_ratio).round() as usize;
    let size = [vsid as f32, vsid as f32, MAXZDIM as f32];
    (0..params.seed_count)
        .map(|i| Seed {
            pos: size.map(|side| rng.next_f32_unit() * side),
            is_air: i < n_air,
        })
        .collect()
}

/// Classify a single voxel as solid (`true`) or air (`false`)
/// against the seed set. The voxel position `(x, y, z)` is in
/// integer voxel coordinates.
#[must_use]
pub fn classify_voxel(seeds: &[Seed], x: u32, y: u32, z: i32, anisotropy: f32) -> bool {
    let [air, solid] = nearest_sq(seeds, [x as f32, y as f32, z as f32], anisotropy);
    // Squared distances compare like the distances themselves.
    air >= solid
}

/// Like [`classify_voxel`] but adds a Perlin-noise overlay to the
/// distance-to-air-seed term. Voxel is air iff
/// `d_air + overlay < d_solid`, where
/// `overlay = perlin_amplitude × fbm(x, y, z, octaves) × PERLIN_VOXEL_SCALE`.
///
/// `perlin_octaves = 0` or `perlin_amplitude = 0.0` is equivalent to
/// [`classify_voxel`] (overlay short-circuits to 0).
#[must_use]
pub fn classify_voxel_with_perlin(
    seeds: &[Seed],
    perlin: &PerlinNoise3D,
    x: u32,
    y: u32,
    z: i32,
    anisotropy: f32,
    perlin_octaves: u32,
    perlin_amplitude: f32,
) -> bool {
    if perlin_octaves == 0 || perlin_amplitude == 0.0 {
        return classify_voxel(seeds, x, y, z, anisotropy);
    }
    let p = [x as f32, y as f32, z as f32];
    let [air, solid] = nearest_sq(seeds, p, anisotropy).map(f32::sqrt);
    air + overlay(perlin, p, perlin_octaves, perlin_amplitude) >= solid
}

/// Build the dense `(VSID × VSID × MAXZDIM)` solidness grid by
/// classifying every voxel against the seed set. Output: 1 byte
/// per voxel; non-zero = solid.
#[must_use]
pub fn worley_classify_grid(params: &CaveParams, vsid: u32) -> Vec<u8> {
    classify_grid(params, vsid, &place_seeds(params, vsid))
}

/// [`worley_classify_grid`] for seeds that are already placed.
pub(crate) fn classify_grid(params: &CaveParams, vsid: u32, seeds: &[Seed]) -> Vec<u8> {
    let &CaveParams {
        perlin_octaves: octaves,
        perlin_amplitude: amplitude,
        ..
    } = params;
    // Different sub-seed for Perlin so its permutation table is
    // decorrelated from the seed-placement RNG stream.
    let perlin = (octaves > 0 && amplitude > 0.0)
        .then(|| PerlinNoise3D::new(params.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
    let reach = NOISE_LIMIT * amplitude * PERLIN_VOXEL_SCALE;

    let side = vsid as usize;
    let mut grid = vec![0; side * side * HEIGHT];
    let mut nearest = ColumnDistances::new(seeds, params.anisotropy);
    for (i, column) in grid.as_chunks_mut::<HEIGHT>().0.iter_mut().enumerate() {
        let (x, y) = ((i % side) as f32, (i / side) as f32);
        let [air, solid] = nearest.column(x, y);
        let Some(perlin) = &perlin else {
            for (z, voxel) in column.iter_mut().enumerate() {
                *voxel = u8::from(air[z] >= solid[z]);
            }
            continue;
        };
        for (z, voxel) in column.iter_mut().enumerate() {
            let (air, solid) = (air[z].sqrt(), solid[z].sqrt());
            // The second term covers rounding in the sum below.
            let settled = (air - solid).abs() > reach + solid * (4.0 * f32::EPSILON);
            *voxel = u8::from(if settled {
                air >= solid
            } else {
                air + overlay(perlin, [x, y, z as f32], octaves, amplitude) >= solid
            });
        }
    }
    grid
}

fn overlay(perlin: &PerlinNoise3D, [x, y, z]: [f32; 3], octaves: u32, amplitude: f32) -> f32 {
    perlin.fbm(x, y, z, octaves, PERLIN_LOWEST_FREQUENCY) * amplitude * PERLIN_VOXEL_SCALE
}

/// Squared distances to the nearest `[air, solid]` seed.
fn nearest_sq(seeds: &[Seed], p: [f32; 3], anisotropy: f32) -> [f32; 2] {
    let mut nearest = [f32::INFINITY; 2];
    for seed in seeds {
        let slot = &mut nearest[usize::from(!seed.is_air)];
        *slot = slot.min(horizontal_sq(seed, p[0], p[1]) + vertical_sq(seed, p[2], anisotropy));
    }
    nearest
}

fn horizontal_sq(seed: &Seed, x: f32, y: f32) -> f32 {
    let (dx, dy) = (x - seed.pos[0], y - seed.pos[1]);
    dx * dx + dy * dy
}

fn vertical_sq(seed: &Seed, z: f32, anisotropy: f32) -> f32 {
    let dz = (z - seed.pos[2]) * anisotropy;
    dz * dz
}

/// Voxels of a column that share one choice of candidate seeds.
const BLOCK: usize = 32;

/// Finds the nearest seeds for whole columns, which is far cheaper than
/// asking for each voxel on its own.
pub(crate) struct ColumnDistances {
    /// Air seeds, then solid ones.
    seeds: [Vec<BoundedSeed>; 2],
    anisotropy: f32,
    /// The current column and its squared distances.
    at: Option<[f32; 2]>,
    nearest: [Column<f32>; 2],
}

struct BoundedSeed {
    seed: Seed,
    /// Horizontal part of the distance to the current column.
    horizontal: f32,
    /// Smallest and largest vertical part within each block.
    vertical: [(f32, f32); HEIGHT / BLOCK],
}

impl ColumnDistances {
    pub(crate) fn new(seeds: &[Seed], anisotropy: f32) -> Self {
        let tagged = |is_air| {
            let seeds = seeds.iter().filter(|seed| seed.is_air == is_air);
            seeds.map(|&seed| bound_seed(seed, anisotropy)).collect()
        };
        Self {
            seeds: [tagged(true), tagged(false)],
            anisotropy,
            at: None,
            nearest: [[f32::INFINITY; HEIGHT]; 2],
        }
    }

    /// Squared distances to the nearest `[air, solid]` seed at each z.
    pub(crate) fn column(&mut self, x: f32, y: f32) -> &[Column<f32>; 2] {
        if self.at != Some([x, y]) {
            self.at = Some([x, y]);
            for (seeds, nearest) in self.seeds.iter_mut().zip(&mut self.nearest) {
                fill_column(seeds, nearest, [x, y], self.anisotropy);
            }
        }
        &self.nearest
    }
}

fn bound_seed(seed: Seed, anisotropy: f32) -> BoundedSeed {
    let vertical = std::array::from_fn(|block| {
        let (top, bottom) = ((block * BLOCK) as f32, ((block + 1) * BLOCK - 1) as f32);
        let ends = [top, bottom].map(|z| vertical_sq(&seed, z, anisotropy));
        let inside = (top..=bottom).contains(&seed.pos[2]);
        let near = if inside { 0.0 } else { ends[0].min(ends[1]) };
        (near, ends[0].max(ends[1]))
    });
    BoundedSeed {
        seed,
        horizontal: 0.0,
        vertical,
    }
}

fn fill_column(
    seeds: &mut [BoundedSeed],
    nearest: &mut Column<f32>,
    [x, y]: [f32; 2],
    anisotropy: f32,
) {
    for s in &mut *seeds {
        s.horizontal = horizontal_sq(&s.seed, x, y);
    }
    *nearest = [f32::INFINITY; HEIGHT];
    for (block, distances) in nearest.as_chunks_mut::<BLOCK>().0.iter_mut().enumerate() {
        // Some seed is at least this near everywhere in the block, so
        // seeds that never get nearer can be skipped.
        let enough = seeds.iter().fold(f32::INFINITY, |least, s| {
            least.min(s.horizontal + s.vertical[block].1)
        });
        for s in &*seeds {
            if s.horizontal + s.vertical[block].0 > enough {
                continue;
            }
            for (z, d) in distances.iter_mut().enumerate() {
                let z = (block * BLOCK + z) as f32;
                let candidate = s.horizontal + vertical_sq(&s.seed, z, anisotropy);
                // Unlike `f32::min`, this is a single instruction.
                *d = if candidate < *d { candidate } else { *d };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_params(seed: u64, seed_count: usize, air_ratio: f32) -> CaveParams {
        CaveParams {
            seed,
            seed_count,
            air_ratio,
            anisotropy: 1.0,
            perlin_octaves: 0,
            perlin_amplitude: 0.0,
        }
    }

    #[test]
    fn place_seeds_deterministic_in_seed() {
        let p = test_params(42, 16, 0.5);
        let a = place_seeds(&p, 64);
        let b = place_seeds(&p, 64);
        assert_eq!(a.len(), b.len());
        for (sa, sb) in a.iter().zip(b.iter()) {
            assert_eq!(sa.pos[0].to_bits(), sb.pos[0].to_bits(), "x");
            assert_eq!(sa.pos[1].to_bits(), sb.pos[1].to_bits(), "y");
            assert_eq!(sa.pos[2].to_bits(), sb.pos[2].to_bits(), "z");
            assert_eq!(sa.is_air, sb.is_air);
        }
    }

    #[test]
    fn place_seeds_different_seed_yields_different_seeds() {
        let a = place_seeds(&test_params(1, 16, 0.5), 64);
        let b = place_seeds(&test_params(2, 16, 0.5), 64);
        // Should differ on every position; allow at most a quarter
        // of accidental coincidences.
        let same = a
            .iter()
            .zip(b.iter())
            .filter(|(x, y)| x.pos[0].to_bits() == y.pos[0].to_bits())
            .count();
        assert!(same * 4 < a.len(), "too many coincident x positions");
    }

    #[test]
    fn place_seeds_air_ratio_split() {
        let p = test_params(7, 100, 0.4);
        let seeds = place_seeds(&p, 64);
        let n_air = seeds.iter().filter(|s| s.is_air).count();
        assert_eq!(n_air, 40, "40% of 100 seeds tagged air");
    }

    #[test]
    fn place_seeds_within_volume_bounds() {
        let p = test_params(7, 256, 0.5);
        let seeds = place_seeds(&p, 64);
        for s in &seeds {
            assert!((0.0..64.0).contains(&s.pos[0]), "x in bounds");
            assert!((0.0..64.0).contains(&s.pos[1]), "y in bounds");
            assert!((0.0..MAXZDIM as f32).contains(&s.pos[2]), "z in bounds");
        }
    }

    #[test]
    fn classify_at_air_seed_returns_air() {
        // One air seed at (10, 20, 30); one solid seed far away. Voxel
        // at (10, 20, 30) should be air.
        let seeds = vec![
            Seed {
                pos: [10.0, 20.0, 30.0],
                is_air: true,
            },
            Seed {
                pos: [100.0, 100.0, 100.0],
                is_air: false,
            },
        ];
        assert!(!classify_voxel(&seeds, 10, 20, 30, 1.0), "should be air");
    }

    #[test]
    fn classify_at_solid_seed_returns_solid() {
        let seeds = vec![
            Seed {
                pos: [100.0, 100.0, 100.0],
                is_air: true,
            },
            Seed {
                pos: [10.0, 20.0, 30.0],
                is_air: false,
            },
        ];
        assert!(classify_voxel(&seeds, 10, 20, 30, 1.0), "should be solid");
    }

    #[test]
    fn anisotropy_scales_vertical_distances() {
        // The air seed is 10 above the voxel, the solid one 12 to the side.
        let seeds = [([10.0, 20.0, 30.0], true), ([22.0, 20.0, 40.0], false)]
            .map(|(pos, is_air)| Seed { pos, is_air });
        assert!(!classify_voxel(&seeds, 10, 20, 40, 1.0), "air is nearer");
        assert!(classify_voxel(&seeds, 10, 20, 40, 1.5), "air is 15 away");
    }

    #[test]
    fn ties_are_solid() {
        let seeds = [([4.0, 0.0, 0.0], true), ([0.0, 0.0, 4.0], false)]
            .map(|(pos, is_air)| Seed { pos, is_air });
        assert!(classify_voxel(&seeds, 0, 0, 0, 1.0));
        let no_seeds = worley_classify_grid(&test_params(1, 0, 0.5), 2);
        assert!(no_seeds.iter().all(|&voxel| voxel == 1));
    }

    #[test]
    fn whole_grids_match_single_voxels() {
        let vsid = 6;
        for (seed_count, air_ratio, anisotropy, perlin_octaves, perlin_amplitude) in [
            (0, 0.5, 1.0, 3, 0.15),
            (1, 0.5, 1.0, 3, 0.15),
            (3, 0.0, 1.0, 0, 0.0),
            (40, 0.5, 1.5, 4, 0.25),
            (40, 0.4, 0.0, 3, 1.0),
            (200, 0.5, -3.0, 2, 5.0),
            (200, 0.6, 0.3, 0, 0.0),
        ] {
            let params = CaveParams {
                seed: 9,
                seed_count,
                air_ratio,
                anisotropy,
                perlin_octaves,
                perlin_amplitude,
            };
            let seeds = place_seeds(&params, vsid);
            let perlin = PerlinNoise3D::new(params.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let grid = worley_classify_grid(&params, vsid);
            for (i, &voxel) in grid.iter().enumerate() {
                let column = (i / HEIGHT) as u32;
                let expected = classify_voxel_with_perlin(
                    &seeds,
                    &perlin,
                    column % vsid,
                    column / vsid,
                    (i % HEIGHT) as i32,
                    anisotropy,
                    perlin_octaves,
                    perlin_amplitude,
                );
                assert_eq!(voxel, u8::from(expected), "voxel {i} of {params:?}");
            }
        }
    }

    #[test]
    #[allow(clippy::naive_bytecount)]
    fn worley_classify_grid_air_ratio_roughly_matches() {
        // Small world, count solid vs air. With air_ratio=0.5 we
        // expect ~50% air.
        let p = test_params(7, 32, 0.5);
        let vsid = 16u32;
        let grid = worley_classify_grid(&p, vsid);
        let n_air = grid.iter().filter(|&&b| b == 0).count();
        let total = grid.len();
        let ratio = n_air as f32 / total as f32;
        assert!(
            (0.30..=0.70).contains(&ratio),
            "expected ~50% air, got {:.2}",
            ratio * 100.0
        );
    }

    #[test]
    fn worley_classify_grid_deterministic_in_seed() {
        let p = test_params(1234, 32, 0.5);
        let g1 = worley_classify_grid(&p, 16);
        let g2 = worley_classify_grid(&p, 16);
        assert_eq!(g1, g2, "same seed → byte-stable grid");
    }

    #[test]
    fn perlin_overlay_perturbs_classification() {
        // Same Worley seeds; with vs without Perlin overlay should
        // disagree on at least *some* voxels (boundary shifts).
        let no_perlin = test_params(99, 32, 0.5);
        let with_perlin = CaveParams {
            perlin_octaves: 3,
            perlin_amplitude: 0.4, // amplified to guarantee divergence
            ..no_perlin
        };
        let g1 = worley_classify_grid(&no_perlin, 16);
        let g2 = worley_classify_grid(&with_perlin, 16);
        let diffs = g1.iter().zip(g2.iter()).filter(|(a, b)| a != b).count();
        assert!(
            diffs > 0,
            "Perlin overlay should perturb the air/solid boundary"
        );
        // But not so many — Perlin should shift the boundary, not
        // randomise it. Expect <30% of voxels to flip.
        let total = g1.len();
        assert!(
            diffs * 100 / total < 30,
            "Perlin shifts boundary, doesn't randomise: {diffs} of {total} flipped"
        );
    }

    #[test]
    fn perlin_overlay_byte_stable() {
        // Same seed + perlin params → byte-stable grid.
        let p = CaveParams {
            seed: 7,
            seed_count: 32,
            air_ratio: 0.5,
            anisotropy: 1.0,
            perlin_octaves: 3,
            perlin_amplitude: 0.15,
        };
        let g1 = worley_classify_grid(&p, 16);
        let g2 = worley_classify_grid(&p, 16);
        assert_eq!(g1, g2);
    }

    #[test]
    fn perlin_disabled_when_amplitude_zero() {
        // amplitude = 0 should match the no-Perlin path exactly.
        let no_perlin = test_params(11, 32, 0.5);
        let zero_amplitude = CaveParams {
            perlin_octaves: 3,
            perlin_amplitude: 0.0,
            ..no_perlin
        };
        let g1 = worley_classify_grid(&no_perlin, 16);
        let g2 = worley_classify_grid(&zero_amplitude, 16);
        assert_eq!(g1, g2, "amplitude=0 should disable overlay");
    }
}
