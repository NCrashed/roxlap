//! Dense-grid → voxlap-slab packing.
//!
//! The cave-shape algorithm in [`crate::Generator::generate`] (CD.5.2)
//! produces a dense `(VSID × VSID × MAXZDIM)` voxel mask + colour
//! grid. [`pack_dense_grid_to_vxl`] folds that grid into voxlap's
//! slab-RLE column format.
//!
//! Implementation strategy: seed
//! an all-solid Vxl matching voxlap's `loadnul` shape, then carve
//! the air voxels via [`set_spans_with_colfunc`]. The colfunc closure
//! supplies the dense grid's colour for any newly-exposed voxel
//! `compilerle` queries — this is the same buried-voxel-aware
//! encoding the edit pipeline uses, so cave-gen output composes with
//! later runtime edits without surprises.
//!
//! [`set_spans_with_colfunc`]: roxlap_formats::edit::set_spans_with_colfunc

use roxlap_formats::VoxColor;
use roxlap_formats::edit::{SpanOp, Vspan, set_spans_with_colfunc};
use roxlap_formats::vxl::{Vxl, slng};

/// Voxlap's `MAXZDIM` — world height, one byte per z value → 256 voxels.
pub const MAXZDIM: i32 = 256;

pub(crate) const HEIGHT: usize = MAXZDIM as usize;

/// One value per voxel of a world column.
pub(crate) type Column<T> = [T; HEIGHT];

/// Build a [`Vxl`] from a dense voxel-mask + colour grid.
///
/// `grid` and `color` are sized `VSID × VSID × MAXZDIM` in `(y, x,
/// z)` order — i.e., `grid[(y * vsid + x) * MAXZDIM + z]`. A non-
/// zero `grid` byte marks the voxel as solid; the corresponding
/// `color[..]` u32 is the BGRA colour stored when that voxel becomes
/// exposed (top of solid run, or skip-forward landing inside a run).
/// Air voxels (`grid == 0`) ignore `color`.
///
/// **Implementation**: seeds an all-solid Vxl (one floor colour per
/// column at z=0), then carves the air voxels via [`set_spans`]'
/// colfunc-flavoured variant. The carve walks in `(y, x)` ascending
/// order so it satisfies voxlap's setspans sort contract.
///
/// # Panics
///
/// Panics if `grid.len() != vsid² × MAXZDIM` (or `color`).
///
/// [`set_spans`]: roxlap_formats::edit::set_spans
#[must_use]
pub fn pack_dense_grid_to_vxl(grid: &[u8], color: &[u32], vsid: u32) -> Vxl {
    assert_eq!(color.len(), grid.len(), "color size");
    let side = vsid as usize;
    pack_with(grid, vsid, |[x, y, z]| {
        VoxColor(color[(y as usize * side + x as usize) * HEIGHT + z as usize])
    })
}

/// [`pack_dense_grid_to_vxl`] with colours made on demand. Only solid
/// voxels that touch air, or lie at the very top, are asked for.
pub(crate) fn pack_with(
    grid: &[u8],
    vsid: u32,
    mut color: impl FnMut([u32; 3]) -> VoxColor,
) -> Vxl {
    let side = vsid as usize;
    let n_cols = side * side;
    assert_eq!(grid.len(), n_cols * HEIGHT, "grid size");
    let columns = || {
        let position = move |i| ((i % side) as u32, (i / side) as u32);
        let columns = grid.as_chunks::<HEIGHT>().0.iter().enumerate();
        columns.map(move |(i, column)| (position(i), column))
    };

    // 1. Seed Vxl: every column = single-voxel slab at z=0. Voxlap's
    //    slab convention treats this as "solid extending implicitly to
    //    MAXZDIM" until delslab pokes holes. Air at z=0 gets carved away
    //    below, so its colour doesn't matter.
    let data = columns().flat_map(|((x, y), column)| {
        let top = if column[0] == 0 {
            0
        } else {
            color([x, y, 0]).0
        };
        // Header [nextptr=0, z1=0, z1c=0, z0=0] and one floor colour.
        [0, top].map(u32::to_le_bytes)
    });
    let data: Vec<[u8; 4]> = data.collect();
    let end = u32::try_from(n_cols * 8).expect("offset fits in u32");

    let mut vxl = Vxl {
        vsid,
        ipo: [0.0; 3],
        ist: [1.0, 0.0, 0.0],
        ihe: [0.0, 0.0, 1.0],
        ifo: [0.0, 1.0, 0.0],
        data: data.into_flattened().into_boxed_slice(),
        column_offset: (0..=end).step_by(8).collect(),
        mip_base_offsets: Box::new([0, n_cols + 1]),
        vbit: Box::new([]),
        vbiti: 0,
    };

    // 2. Reserve edit capacity.
    vxl.reserve_edit_capacity(headroom(n_cols, packed_size_bound(grid, side)));

    // 3. Carve the air runs, sorted by (y, x) and then z.
    let mut air: Vec<Vspan> = Vec::new();
    for ((x, y), column) in columns() {
        let mut z = 0;
        for run in column.chunk_by(|a, b| (*a == 0) == (*b == 0)) {
            let next = z + run.len();
            if run[0] == 0 {
                air.push(Vspan {
                    x,
                    y,
                    z0: z as u8,
                    z1: (next - 1) as u8, // inclusive
                });
            }
            z = next;
        }
    }
    set_spans_with_colfunc(&mut vxl, &air, SpanOp::Carve, |x, y, z| {
        color([x as u32, y as u32, z as u32])
    });
    shrink_pool(&mut vxl, n_cols * (8 + EDIT_BYTES_PER_COLUMN));
    vxl
}

/// Move the columns together and cut the pool to `target` bytes, or to the
/// columns alone if they need more. Mips go behind the pool, so a huge world
/// would have no `u32` offsets left for them.
fn shrink_pool(vxl: &mut Vxl, target: usize) {
    if vxl.data.len() <= target {
        return;
    }
    let mut data = std::mem::take(&mut vxl.data).into_vec();
    let n_cols = vxl.column_offset.len() - 1;
    let mut order: Vec<u32> = (0..n_cols as u32).collect();
    order.sort_unstable_by_key(|&column| vxl.column_offset[column as usize]);
    let mut end = 0;
    for column in order {
        let offset = &mut vxl.column_offset[column as usize];
        let start = *offset as usize;
        let len = slng(&data[start..]);
        // Never past `start`, because the columns come in pool order.
        data.copy_within(start..start + len, end);
        *offset = end as u32;
        end += len;
    }
    let len = end.max(target);
    data.truncate(len);
    data[end..].fill(0);
    vxl.data = data.into_boxed_slice();
    vxl.column_offset[n_cols] = len as u32;
    // Mark the columns' new places as used.
    vxl.reserve_edit_capacity(0);
}

/// Cave columns average ~50-150 bytes, so this leaves room for later edits.
const EDIT_BYTES_PER_COLUMN: usize = 512;

/// Bytes to add to the seed columns for `packed` bytes of finished ones.
///
/// Grids that need more than [`EDIT_BYTES_PER_COLUMN`] get twice their size,
/// which covers gaps in the pool. Offsets into the pool are `u32`, so huge
/// worlds get less.
fn headroom(n_cols: usize, packed: usize) -> usize {
    const MAX_POOL: usize = u32::MAX as usize & !3;
    let wanted = n_cols
        .saturating_mul(EDIT_BYTES_PER_COLUMN)
        .max(packed.saturating_mul(2));
    wanted.min(MAX_POOL.saturating_sub(n_cols * 8))
}

/// Upper bound for the packed columns in bytes: one word per solid voxel
/// that touches air and one header per stretch of them.
fn packed_size_bound(grid: &[u8], vsid: usize) -> usize {
    /// Header and colour of an unexposed top voxel, the closing air slab,
    /// the split of a slab too long for its length byte, and the
    /// one-voxel slab that closes a ceiling at the world bottom.
    const EXTRA_WORDS: usize = 5;
    let columns = grid.as_chunks::<HEIGHT>().0;
    // Voxels outside the world count as solid, like in the carve.
    let solid = [1; HEIGHT];
    let mut words = 0;
    for (i, column) in columns.iter().enumerate() {
        let (x, y) = (i % vsid, i / vsid);
        let sides = [
            if x > 0 { &columns[i - 1] } else { &solid },
            if x + 1 < vsid {
                &columns[i + 1]
            } else {
                &solid
            },
            if y > 0 { &columns[i - vsid] } else { &solid },
            columns.get(i + vsid).unwrap_or(&solid),
        ];
        let mut inside = false;
        for z in 0..HEIGHT {
            let above = z > 0 && column[z - 1] == 0;
            let below = z + 1 < HEIGHT && column[z + 1] == 0;
            let exposed =
                column[z] != 0 && (above || below || sides.iter().any(|side| side[z] == 0));
            words += usize::from(exposed) + usize::from(exposed && !inside);
            inside = exposed;
        }
        words += EXTRA_WORDS;
    }
    words * 4
}

#[cfg(test)]
mod tests {
    use super::*;
    use roxlap_formats::edit::expandrle;

    /// Build a small (vsid × vsid × MAXZDIM) grid with a known cave
    /// pattern. Returns `(grid, color)`. Grid is non-zero where the
    /// voxel is solid; air elsewhere.
    fn build_test_grid(
        vsid: u32,
        solid_predicate: impl Fn(u32, u32, i32) -> bool,
        colour_fn: impl Fn(u32, u32, i32) -> u32,
    ) -> (Vec<u8>, Vec<u32>) {
        let vsid_u = vsid as usize;
        let maxzdim_u = MAXZDIM as usize;
        let n = vsid_u * vsid_u * maxzdim_u;
        let mut grid = vec![0u8; n];
        let mut color = vec![0u32; n];
        for y in 0..vsid {
            for x in 0..vsid {
                for z in 0..MAXZDIM {
                    let idx = (y as usize * vsid_u + x as usize) * maxzdim_u + z as usize;
                    if solid_predicate(x, y, z) {
                        grid[idx] = 1;
                        color[idx] = colour_fn(x, y, z);
                    }
                }
            }
        }
        (grid, color)
    }

    #[test]
    fn pack_all_solid_grid_yields_minimal_columns() {
        // Every voxel solid — no air to carve. Each column should
        // remain at its seed encoding (1 colour at z=0).
        let (grid, color) = build_test_grid(2, |_, _, _| true, |_, _, _| 0x80aa_bbcc);
        let vxl = pack_dense_grid_to_vxl(&grid, &color, 2);
        assert_eq!(vxl.vsid, 2);
        for idx in 0..4 {
            let mut b2 = vec![0i32; 256];
            expandrle(vxl.column_data(idx), &mut b2);
            // Solid run [0, MAXZDIM).
            assert_eq!(b2[0], 0, "col {idx} run top");
            assert_eq!(b2[1], MAXZDIM, "col {idx} run bot");
        }
    }

    #[test]
    fn pack_top_carve_yields_z_offset_solid() {
        // 2x2 world; carve [0, 50) on every column → solid runs
        // start at z=50.
        let (grid, color) =
            build_test_grid(2, |_, _, z| z >= 50, |_, _, z| 0x8000_0000 | (z as u32));
        let vxl = pack_dense_grid_to_vxl(&grid, &color, 2);
        for idx in 0..4 {
            let mut b2 = vec![0i32; 256];
            expandrle(vxl.column_data(idx), &mut b2);
            assert_eq!(b2[0], 50, "col {idx} run top");
            assert_eq!(b2[1], MAXZDIM, "col {idx} run bot");
        }
    }

    #[test]
    fn pack_cave_in_middle_yields_two_runs() {
        // 2x2 world; carve [50, 100) on every column → two solid
        // runs: [0, 50) and [100, MAXZDIM).
        let (grid, color) = build_test_grid(
            2,
            |_, _, z| !(50..100).contains(&z),
            |_, _, z| 0x8000_0000 | (z as u32),
        );
        let vxl = pack_dense_grid_to_vxl(&grid, &color, 2);
        for idx in 0..4 {
            let mut b2 = vec![0i32; 256];
            expandrle(vxl.column_data(idx), &mut b2);
            assert_eq!(b2[0], 0, "col {idx}");
            assert_eq!(b2[1], 50, "col {idx}");
            assert_eq!(b2[2], 100, "col {idx}");
            assert_eq!(b2[3], MAXZDIM, "col {idx}");
        }
    }

    #[test]
    fn pack_top_solid_voxel_uses_grid_color() {
        // Single column world (vsid=1 isn't supported — neighbors must
        // be valid). Use vsid=2 and test column (0, 0).
        // Solid only at z=64..70; check that top voxel (z=64) has the
        // colour from the grid.
        let (grid, color) = build_test_grid(
            2,
            |_, _, z| (64..70).contains(&z),
            |_, _, z| 0x8011_2233 | (z as u32),
        );
        let vxl = pack_dense_grid_to_vxl(&grid, &color, 2);
        let column = vxl.column_data(0);
        // Walk to the slab with z1=64 (top of solid run).
        let mut v = 0usize;
        let mut top_color = None;
        loop {
            let nextptr = column[v];
            let z1 = column[v + 1];
            if z1 == 64 {
                let off = v + 4;
                top_color = Some(u32::from_le_bytes([
                    column[off],
                    column[off + 1],
                    column[off + 2],
                    column[off + 3],
                ]));
                break;
            }
            if nextptr == 0 {
                break;
            }
            v += usize::from(nextptr) * 4;
        }
        assert_eq!(
            top_color,
            Some(0x8011_2233 | 64),
            "exposed top voxel at z=64 should use grid colour"
        );
    }

    #[test]
    fn pack_round_trip_through_worley_grid() {
        // worley_classify_grid → pack_dense_grid_to_vxl yields a Vxl
        // whose every column is parseable. Tests the integration
        // between cave shape generation and slab packing.
        use crate::{CaveParams, worley_classify_grid};
        let params = CaveParams {
            seed: 42,
            seed_count: 16,
            air_ratio: 0.5,
            anisotropy: 1.0,
            perlin_octaves: 0,
            perlin_amplitude: 0.0,
        };
        let vsid = 8u32;
        let grid = worley_classify_grid(&params, vsid);
        // Build a colour grid: each solid voxel gets z-as-low-byte.
        let vsid_u = vsid as usize;
        let maxzdim_u = MAXZDIM as usize;
        let mut color = vec![0u32; vsid_u * vsid_u * maxzdim_u];
        for (i, &g) in grid.iter().enumerate() {
            if g != 0 {
                let z = (i % maxzdim_u) as u32;
                color[i] = 0x8060_4020 | z;
            }
        }
        let vxl = pack_dense_grid_to_vxl(&grid, &color, vsid);
        // Sanity: every column should be expandrle-decodable into a
        // valid b2 buffer (sentinel-terminated).
        for idx in 0..(vsid_u * vsid_u) {
            let mut b2 = vec![0i32; 256];
            expandrle(vxl.column_data(idx), &mut b2);
            // Walk to sentinel; runs must satisfy top < bot.
            let mut i = 0;
            while b2[i + 1] < MAXZDIM {
                assert!(
                    b2[i] < b2[i + 1],
                    "col {idx} run {i}: top={} bot={}",
                    b2[i],
                    b2[i + 1]
                );
                i += 2;
            }
        }
    }

    #[test]
    fn detailed_grids_fit_in_the_pool() {
        let mut state = 1u32;
        let mut noise = vec![0u8; 1 << 16];
        for v in &mut noise {
            state = state.wrapping_mul(0x915f_77f5).wrapping_add(1);
            *v = (state >> 24) as u8;
        }
        let vsid = 16;
        let at = |x: u32, y: u32, z: i32| noise[((y * vsid + x) * 256 + z as u32) as usize];
        let patterns: [&dyn Fn(u32, u32, i32) -> bool; 5] = [
            &|_, _, z| z % 2 == 0,
            &|x, y, z| (x + y + z as u32).is_multiple_of(2),
            &|x, y, _| (x + y).is_multiple_of(2),
            &|x, y, z| at(x, y, z) < 128,
            &|x, y, z| at(x, y, z) < 230,
        ];
        for (n, solid) in patterns.into_iter().enumerate() {
            let colour = |x: u32, y: u32, z: i32| 0x8001_0000 | (y << 12) | (x << 8) | z as u32;
            let (grid, color) = build_test_grid(vsid, solid, colour);
            let vxl = pack_dense_grid_to_vxl(&grid, &color, vsid);
            let mut packed = 0;
            for (i, column) in grid.as_chunks::<256>().0.iter().enumerate() {
                packed += vxl.column_data(i).len();
                let mut runs = [0; 260];
                expandrle(vxl.column_data(i), &mut runs);
                let mut decoded = [0; 256];
                for &[top, end] in runs.as_chunks::<2>().0 {
                    if top >= MAXZDIM {
                        break;
                    }
                    decoded[top as usize..end as usize].fill(1);
                    if end >= MAXZDIM {
                        break;
                    }
                }
                assert_eq!(&decoded, column, "pattern {n}, column {i}");
            }
            assert!(packed <= packed_size_bound(&grid, 16), "pattern {n}");
        }
    }

    #[test]
    fn the_pool_of_a_huge_world_fits_u32_offsets() {
        assert_eq!(headroom(16, 100), 16 * 512);
        assert_eq!(headroom(16, 10_000), 20_000);
        // 2048 x 2048 columns that pack into 2 GB, and quiet but larger worlds.
        for (vsid, packed) in [(2048, 2_164_260_864), (4096, 100), (16_384, 100)] {
            let n_cols = vsid * vsid;
            let room = headroom(n_cols, packed);
            assert!(room >= packed, "{vsid}");
            assert!(u32::try_from(n_cols * 8 + room.next_multiple_of(4)).is_ok());
        }
    }

    /// Mips go behind the pool, so it must not keep the packing headroom.
    #[test]
    fn a_detailed_world_leaves_room_for_mips_and_edits() {
        let solid = |_, _, z: i32| z >= 122 || z % 2 == 0;
        let (grid, color) = build_test_grid(16, solid, |_, _, z| 0x8000_0000 | z as u32);
        let mut vxl = pack_dense_grid_to_vxl(&grid, &color, 16);
        assert!(vxl.data.len() <= 256 * (8 + EDIT_BYTES_PER_COLUMN));
        let columns =
            |vxl: &Vxl| -> Vec<Vec<u8>> { (0..256).map(|i| vxl.column_data(i).to_vec()).collect() };
        let packed = columns(&vxl);
        vxl.generate_mips(2);
        assert_eq!(columns(&vxl), packed);
        // An edit must not land on another column.
        roxlap_formats::edit::set_cube(&mut vxl, 3, 5, 0, None);
        for (i, (now, before)) in columns(&vxl).iter().zip(&packed).enumerate() {
            assert_eq!(now != before, i == 5 * 16 + 3, "column {i}");
        }
    }

    #[test]
    fn pack_grid_size_assert() {
        // Wrong-sized grid panics.
        let result = std::panic::catch_unwind(|| {
            let grid = vec![0u8; 4];
            let color = vec![0u32; 4];
            let _ = pack_dense_grid_to_vxl(&grid, &color, 2);
        });
        assert!(result.is_err(), "wrong grid size should panic");
    }
}
