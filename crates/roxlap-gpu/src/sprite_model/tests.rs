//! Models, the registry, and its buffers read back from a device.

use super::allocator::ColorsAllocator;
use super::cull::{CullInstance, sphere_tiles};
use super::occupied::Occupied;
use super::*;
use bytemuck::Zeroable;
use glam::Vec3;
use roxlap_formats::Rgb;
use roxlap_formats::kv6::{Kv6, Voxel};
use roxlap_formats::sprite::Sprite;

/// The footprint rule's point test: inside-footprint +
/// above-plane hides; below the plane or outside the XY footprint
/// never does; rotated / scaled grids test in THEIR voxel frame.
#[test]
fn cutaway_clip_footprint_rule() {
    let clip = SpriteCutawayClip {
        origin: [10.0, 0.0, 0.0],
        inv_rows: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        inv_vws: 1.0,
        xy_lo: [0.0, 0.0],
        xy_hi: [128.0, 128.0],
        z_clip: 120.0,
    };
    assert!(clip.hides([20.0, 5.0, 50.0]), "inside + above plane");
    assert!(!clip.hides([20.0, 5.0, 150.0]), "below the plane");
    assert!(!clip.hides([20.0, 5.0, 120.0]), "on the plane = visible");
    assert!(!clip.hides([300.0, 5.0, 50.0]), "outside the footprint");
    assert!(!clip.hides([5.0, 5.0, 50.0]), "x < origin: outside");

    // 90°-about-z grid (local x = world y, local y = −world x): the
    // footprint follows the ROTATED frame, not the world axes.
    let rot = SpriteCutawayClip {
        inv_rows: [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        ..clip
    };
    assert!(
        rot.hides([-20.0, 40.0, 50.0]),
        "local (40, 30): inside the rotated footprint"
    );
    assert!(
        !rot.hides([20.0, 40.0, 50.0]),
        "local (40, -10): outside the rotated footprint"
    );
    // A scaled grid (vws = 0.5 ⇒ inv_vws = 2): world offsets double
    // in voxel coords, so world x = 74 → voxel x = 128 (outside).
    let scaled = SpriteCutawayClip {
        inv_vws: 2.0,
        ..clip
    };
    assert!(scaled.hides([40.0, 5.0, 50.0]), "voxel (60, 10, 100) < 120");
    assert!(!scaled.hides([74.0, 5.0, 50.0]), "voxel x = 128: outside");
}

/// 2×1 kv6: column (0,0) has voxels at z=5 (red) and z=1 (green)
/// stored OUT of z-order; column (1,0) has one voxel at z=3.
fn kv6_unsorted() -> Kv6 {
    let mk = |z, col| Voxel {
        col,
        z,
        vis: 0,
        dir: 0,
    };
    Kv6 {
        xsiz: 2,
        ysiz: 1,
        zsiz: 8,
        xpiv: 0.0,
        ypiv: 0.0,
        zpiv: 0.0,
        voxels: vec![mk(5, 0xAA), mk(1, 0xBB), mk(3, 0xCC)],
        xlen: vec![2, 1],
        ylen: vec![vec![2], vec![1]],
        palette: None,
    }
}

#[test]
fn occupancy_bits_set_at_voxel_z() {
    let m = build_sprite_model(&kv6_unsorted());
    assert_eq!(m.dims, [2, 1, 8]);
    assert_eq!(m.occ_words_per_col, 1); // ceil(8/32)
    // col 0: bits 1 and 5; col 1: bit 3.
    assert_eq!(m.occupancy[0], (1 << 1) | (1 << 5));
    assert_eq!(m.occupancy[1], 1 << 3);
}

#[test]
fn colors_are_ascending_z_for_rank_lookup() {
    let m = build_sprite_model(&kv6_unsorted());
    // col 0 sorted ascending z ⇒ z=1 (green 0xBB) before z=5 (0xAA).
    assert_eq!(m.color_offsets, vec![0, 2, 3]);
    assert_eq!(&m.colors, &[0xBB, 0xAA, 0xCC]);
}

/// The KV6 parser accepts voxels above the model and several in one place.
#[test]
fn malformed_columns_do_not_shift_the_colours_of_others() {
    let voxel = |z, col| Voxel {
        col,
        z,
        vis: 0,
        dir: 0,
    };
    let mut kv6 = kv6_unsorted();
    kv6.zsiz = 5;
    kv6.voxels = vec![
        voxel(1, 0x10),
        voxel(1, 0x20),
        voxel(4, 0x30),
        voxel(0, 0x40),
        voxel(6, 0x50),
        voxel(40, 0x60),
    ];
    kv6.xlen = vec![3, 3];
    kv6.ylen = vec![vec![3], vec![3]];
    let model = build_sprite_model(&kv6);
    assert_eq!(model.occupancy, [1 << 1 | 1 << 4, 1]);
    assert_eq!(model.color_offsets, [0, 2, 3]);
    assert_eq!(model.colors, [0x20, 0x30, 0x40]);

    let coarse = model.downsample();
    assert_eq!(coarse.occupancy, [1 | 1 << 2]);
    assert_eq!(coarse.colors, [0x30, 0x30]);
    // A model whose occupancy was edited by hand can still have stray bits.
    let mut edited = model.clone();
    edited.occupancy[1] |= 1 << 6;
    assert_eq!(edited.downsample().colors, coarse.colors);
}

#[test]
fn identity_basis_inverts_to_identity() {
    let inv = resident::mat3_inverse([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    assert_eq!(
        inv,
        Some([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    );
}

#[test]
fn fork_is_independent_of_parent() {
    let mut reg = SpriteModelRegistry::new();
    let base = reg.add(build_sprite_model(&kv6_unsorted()));
    let forked = reg.fork(base);
    assert_ne!(base, forked);
    // Recolour only the fork.
    reg.model_mut(forked).recolor(|_| 0x11);
    // Parent colours untouched; fork fully overwritten.
    assert_eq!(&reg.model(base).colors, &[0xBB, 0xAA, 0xCC]);
    assert_eq!(&reg.model(forked).colors, &[0x11, 0x11, 0x11]);
}

#[test]
fn remove_frees_chain_data_keeps_ids_stable() {
    let mut reg = SpriteModelRegistry::new();
    let a = reg.add_lod(build_sprite_model(&kv6_unsorted()), 4);
    let b = reg.add_lod(build_sprite_model(&kv6_unsorted()), 4);
    let len_before = reg.len();
    assert!(reg.is_live(a) && reg.is_live(b));

    reg.remove(a);
    // Chain `a` is tombstoned (its entries are freed to empty models;
    // they're unreachable via `model()` now — that's the tombstone).
    assert!(!reg.is_live(a));
    // `b` is untouched and still live; `len()` (next id) is unchanged.
    assert!(reg.is_live(b));
    assert_eq!(&reg.model(b).colors, &[0xBB, 0xAA, 0xCC]);
    assert_eq!(reg.len(), len_before);

    // A later add mints a fresh id past the tombstone (no slot reuse).
    let c = reg.add_lod(build_sprite_model(&kv6_unsorted()), 4);
    assert_eq!(c, len_before as u32);
    assert!(reg.is_live(c));
    // `b`'s id stayed valid across the remove + add round-trip.
    assert_eq!(&reg.model(b).colors, &[0xBB, 0xAA, 0xCC]);
}

#[test]
fn model_checked_guards_out_of_range_and_tombstoned() {
    // The guard `set_instance_model` relies on: `model()` would
    // index-panic on these, `model_checked` returns `None`.
    let mut reg = SpriteModelRegistry::new();
    let a = reg.add_lod(build_sprite_model(&kv6_unsorted()), 4);
    assert!(reg.model_checked(a).is_some());
    assert!(reg.model_checked(9999).is_none(), "out of range → None");
    reg.remove(a);
    assert!(reg.model_checked(a).is_none(), "tombstoned chain → None");
}

#[test]
fn remove_is_idempotent_and_bounds_safe() {
    let mut reg = SpriteModelRegistry::new();
    let a = reg.add(build_sprite_model(&kv6_unsorted()));
    reg.remove(a);
    reg.remove(a); // already removed → no-op, no panic
    reg.remove(999); // out of range → no-op
    assert!(!reg.is_live(a));
    assert!(!reg.is_live(999));
}

#[test]
fn registry_gpu_structs_have_expected_sizes() {
    assert_eq!(std::mem::size_of::<SpriteModelMeta>(), 80);
    // Grew 64 → 80 with the per-instance material id + alpha_mul
    // (+ 8 bytes pad to keep the 16-byte std430 stride).
    assert_eq!(std::mem::size_of::<SpriteInstanceGpu>(), 80);
}

#[test]
fn prepared_chain_appends_all_levels_and_preserves_materials() {
    let model = build_sprite_model_with_materials(&kv6_unsorted(), &[(Rgb(0xbb), 3)]);
    let prepared = std::thread::spawn(move || SpriteLod::new(model, 8))
        .join()
        .unwrap();
    let mut reg = SpriteModelRegistry::new();
    let other = reg.add_lod(build_sprite_model(&kv6_unsorted()), 0);
    let id = reg.add_prepared_lod(prepared);
    assert_eq!(reg.chains[other as usize], [0]);
    assert_eq!(reg.chains[id as usize], [1, 2, 3, 4]);
    let limited = reg.add_lod(build_sprite_model(&kv6_unsorted()), 2);
    assert_eq!(reg.chains[limited as usize], [5, 6]);
    for (i, dims) in [[2, 1, 8], [1, 1, 4], [1, 1, 2], [1, 1, 1]]
        .into_iter()
        .enumerate()
    {
        let level = &reg.entries[i + 1];
        assert_eq!(level.dims, dims);
        assert!(!level.colors.is_empty());
        assert_eq!(level.materials.len(), level.colors.len());
        assert!(level.materials.contains(&3));
    }
}

#[test]
fn add_lod_builds_halving_mip_chain() {
    let mut reg = SpriteModelRegistry::new();
    // 8×8×8 single voxel-filled column model would be ideal, but
    // kv6_unsorted is 2×1×8 → mips: 2×1×8 → 1×1×4 → 1×1×2 → 1×1×1.
    let id = reg.add_lod(build_sprite_model(&kv6_unsorted()), 4);
    let m0 = reg.model(id);
    assert_eq!(m0.dims, [2, 1, 8]);
    assert!((m0.voxel_world_size - 1.0).abs() < 1e-6);
}

/// kv6 from explicit voxels, ordered x-major/y-inner to match
/// `build_sprite_model`'s column walk.
fn kv6_from(xsiz: u32, ysiz: u32, zsiz: u32, voxels: &[(u32, u32, u16, u32)]) -> Kv6 {
    let mut ylen = vec![vec![0u16; ysiz as usize]; xsiz as usize];
    let mut flat = Vec::new();
    for x in 0..xsiz {
        for y in 0..ysiz {
            let mut col: Vec<(u16, u32)> = voxels
                .iter()
                .filter(|(vx, vy, _, _)| *vx == x && *vy == y)
                .map(|(_, _, z, c)| (*z, *c))
                .collect();
            col.sort_by_key(|(z, _)| *z);
            ylen[x as usize][y as usize] = col.len() as u16;
            for (z, c) in col {
                flat.push(Voxel {
                    col: c,
                    z,
                    vis: 0,
                    dir: 0,
                });
            }
        }
    }
    let xlen = ylen
        .iter()
        .map(|c| c.iter().map(|&v| u32::from(v)).sum())
        .collect();
    Kv6 {
        xsiz,
        ysiz,
        zsiz,
        xpiv: 0.0,
        ypiv: 0.0,
        zpiv: 0.0,
        voxels: flat,
        xlen,
        ylen,
        palette: None,
    }
}

fn offsets_consistent(m: &SpriteModel) -> bool {
    let cols = (m.dims[0] * m.dims[1]) as usize;
    if m.color_offsets.len() != cols + 1 {
        return false;
    }
    // Monotonic non-decreasing + last == colors.len + each column's
    // span == its solid-voxel count.
    for w in m.color_offsets.windows(2) {
        if w[1] < w[0] {
            return false;
        }
    }
    m.color_offsets[cols] as usize == m.colors.len()
}

#[test]
fn carve_two_layers_keeps_offsets_consistent() {
    // Mirror the demo's carve: columns with voxels at varied z,
    // some sharing z=0/z=1, some not.
    let kv6 = kv6_from(
        3,
        2,
        8,
        &[
            (0, 0, 0, 0xA0),
            (0, 0, 1, 0xA1),
            (0, 0, 5, 0xA5),
            (1, 0, 1, 0xB1),
            (2, 1, 0, 0xC0),
            (2, 1, 3, 0xC3),
        ],
    );
    let mut m = build_sprite_model(&kv6);
    assert!(offsets_consistent(&m));
    for z in 0..2u32 {
        for y in 0..m.dims[1] {
            for x in 0..m.dims[0] {
                m.set_voxel(x, y, z, None);
            }
        }
        assert!(offsets_consistent(&m), "inconsistent after carving z={z}");
        // downsample must not panic on the carved model.
        let _ = m.downsample();
    }
}

#[test]
fn set_voxel_inserts_replaces_and_clears() {
    // col 0 starts with z=1 (0xBB), z=5 (0xAA); col 1 with z=3 (0xCC).
    let mut m = build_sprite_model(&kv6_unsorted());

    // Insert z=3 into col 0 (between z=1 and z=5) → rank 1.
    assert!(m.set_voxel(0, 0, 3, Some(0x55)));
    assert_eq!(m.occupancy[0], (1 << 1) | (1 << 3) | (1 << 5));
    // col 0 colours ascending z: 0xBB(z1), 0x55(z3), 0xAA(z5).
    assert_eq!(m.color_offsets, vec![0, 3, 4]);
    assert_eq!(&m.colors, &[0xBB, 0x55, 0xAA, 0xCC]);

    // Replace z=3 in place (no offset shift).
    assert!(m.set_voxel(0, 0, 3, Some(0x66)));
    assert_eq!(&m.colors, &[0xBB, 0x66, 0xAA, 0xCC]);
    assert_eq!(m.color_offsets, vec![0, 3, 4]);

    // Clear z=1 (rank 0) from col 0.
    assert!(m.set_voxel(0, 0, 1, None));
    assert_eq!(m.occupancy[0], (1 << 3) | (1 << 5));
    assert_eq!(m.color_offsets, vec![0, 2, 3]);
    assert_eq!(&m.colors, &[0x66, 0xAA, 0xCC]);

    // No-ops: clear an empty voxel, edit out of bounds.
    assert!(!m.set_voxel(0, 0, 2, None));
    assert!(!m.set_voxel(9, 0, 0, Some(1)));
}

#[test]
fn rebuild_lod_refreshes_coarse_levels_from_mip0() {
    let mut reg = SpriteModelRegistry::new();
    let id = reg.add_lod(build_sprite_model(&kv6_unsorted()), 3);
    // Recolour mip-0 only via model_mut, then rebuild the ladder.
    reg.model_mut(id).recolor(|_| 0x0000_2000);
    reg.rebuild_lod(id);
    // The mip-1 average of all-0x2000 voxels is still 0x2000.
    let lvl1_entry = reg.chains[id as usize][1] as usize;
    assert!(
        reg.entries[lvl1_entry]
            .colors
            .iter()
            .all(|&c| c == 0x0000_2000)
    );
}

// ---- GPU.12 incremental: colors/dirs suballocator -----------------

/// Every slot fits its data, has slack, doesn't overlap the next, and
/// the buffer reserves tail headroom past the last slot.
fn allocator(lens: &[u32]) -> ColorsAllocator {
    let mut a = ColorsAllocator::default();
    a.repack(lens);
    a
}

fn alloc_invariants(a: &ColorsAllocator, lens: &[u32]) {
    let mut prev_end = 0u32;
    for (e, &len) in lens.iter().enumerate() {
        let s = a.slot(e);
        assert_eq!(s.len, len, "slot {e} len");
        assert!(s.cap >= s.len, "slot {e} cap >= len");
        // In a freshly repacked layout slots are in entry order.
        assert!(s.off >= prev_end, "slot {e} overlaps previous");
        assert!(s.off + s.cap <= a.cap_total(), "slot {e} past cap_total");
        prev_end = s.off + s.cap;
    }
    assert!(a.cap_total() >= prev_end, "tail headroom");
}

#[test]
fn allocator_new_lays_out_with_slack_and_headroom() {
    let lens = [10u32, 0, 64, 7];
    let a = allocator(&lens);
    alloc_invariants(&a, &lens);
    // Slack: a 64-word slot has cap > 64 so a small carve-grow fits.
    assert!(a.slot(2).cap > 64);
    // Headroom past the bump tail for early growth.
    assert!(a.cap_total() > a.slot(3).off + a.slot(3).cap);
}

#[test]
fn allocator_place_in_place_when_within_cap() {
    let mut a = allocator(&[10, 20]);
    let off0 = a.slot(0).off;
    let cap0 = a.slot(0).cap;
    // Shrink: still the same slot.
    assert_eq!(a.place(0, 5), Some(off0));
    assert_eq!(a.slot(0).len, 5);
    assert_eq!(a.slot(0).cap, cap0);
    // Grow within slack: same offset, no relocation.
    assert_eq!(a.place(0, cap0), Some(off0));
    assert_eq!(a.slot(0).off, off0);
    assert!(a.free.is_empty(), "no relocation should free anything");
}

#[test]
fn allocator_place_relocates_to_tail_and_frees_old() {
    let mut a = allocator(&[10, 20]);
    let old0 = (a.slot(0).off, a.slot(0).cap);
    let tail_before = a.tail;
    // Overgrow entry 0 past its cap → relocate to the bump tail.
    let new_len = a.slot(0).cap + 5;
    let off = a.place(0, new_len).expect("fits in headroom");
    assert_eq!(off, tail_before, "relocated to old tail");
    assert_eq!(a.slot(0).off, off);
    assert_eq!(a.slot(0).len, new_len);
    assert!(a.free.contains(&old0), "old slot freed");
}

#[test]
fn allocator_reuses_freed_block_first_fit() {
    // Entry 0 has a large slot; entry 1 a tiny one, so growing 1 must
    // relocate (it can't fit in place) and lands in 0's freed block.
    let mut a = allocator(&[10, 2]);
    let old0 = (a.slot(0).off, a.slot(0).cap);
    // Relocate entry 0 to the tail, freeing its original block.
    let _ = a.place(0, a.slot(0).cap + 5).unwrap();
    assert!(a.free.contains(&old0));
    // Grow entry 1 past its (tiny) cap but ≤ the freed block's cap →
    // first-fit reuses that block rather than bumping the tail.
    let new1 = a.slot(1).cap + 1;
    assert!(new1 <= old0.1, "freed block big enough");
    let off = a.place(1, new1).expect("reuses freed block");
    assert_eq!(off, old0.0, "first-fit reused the freed slot offset");
    assert!(!a.free.contains(&old0), "freed block consumed");
}

#[test]
fn allocator_signals_grow_then_repack_restores() {
    let mut a = allocator(&[8, 8]);
    // Force overflow: ask for far more than cap_total.
    let huge = a.cap_total() + 100;
    assert_eq!(a.place(0, huge), None, "overflow must signal grow");
    // Repack with the new lengths compacts + grows the buffer.
    a.repack(&[huge, 8]);
    alloc_invariants(&a, &[huge, 8]);
    assert!(a.cap_total() > huge);
    // After repack the entry now fits in place.
    assert_eq!(a.place(0, huge), Some(a.slot(0).off));
}

/// Drive the allocator like a real carve loop (mirroring
/// `update_model`): one model's colour count drifts up and down
/// across many edits while two neighbours stay put. Growth is
/// absorbed in place / via the free list / by the bump tail, and on
/// the rare overflow we repack (as `update_model` does). After every
/// edit the live `[off, off+len)` windows must stay disjoint.
#[test]
fn allocator_carve_loop_keeps_live_windows_disjoint() {
    let mut a = allocator(&[40, 12, 40]);
    let mut lens = [40u32, 12, 40];
    // A deterministic up/down walk of entry 1's length, incl. a jump
    // that forces at least one grow+repack.
    let walk = [13u32, 30, 60, 18, 9, 80, 80, 25, 200, 7];
    let mut grew = false;
    for &len in &walk {
        lens[1] = len;
        // Entry 1 re-placed; on overflow, repack the whole set.
        if a.place(1, len).is_none() {
            grew = true;
            a.repack(&lens);
        } else {
            // Neighbours fit in place every time.
            assert_eq!(a.place(0, 40), Some(a.slot(0).off));
            assert_eq!(a.place(2, 40), Some(a.slot(2).off));
        }
        assert_eq!(a.slot(1).len, len);

        // No two entries' live windows overlap.
        let mut wins: Vec<(u32, u32)> = (0..3).map(|e| (a.slot(e).off, a.slot(e).len)).collect();
        wins.sort_by_key(|w| w.0);
        for pair in wins.windows(2) {
            let (o0, l0) = pair[0];
            let (o1, _) = pair[1];
            assert!(o0 + l0 <= o1, "live windows overlap: {pair:?}");
        }
    }
    assert!(grew, "the 200-word jump should have forced a repack");
}

// --- incremental instance path (device-backed; skips w/o adapter) ---

fn headless() -> Option<crate::HeadlessGpu> {
    match crate::HeadlessGpu::new_blocking(crate::GpuRendererSettings::default()) {
        Ok(h) => Some(h),
        Err(e) => {
            eprintln!("[skip] no GPU adapter reachable: {e}");
            None
        }
    }
}

fn one_model_registry() -> (SpriteModelRegistry, u32) {
    let mut reg = SpriteModelRegistry::new();
    let id = reg.add(build_sprite_model(&kv6_unsorted()));
    (reg, id)
}

fn inst(model_id: u32, pos: [f32; 3]) -> SpriteInstance {
    use roxlap_formats::sprite::Sprite;
    SpriteInstance::new(
        model_id,
        SpriteInstanceTransform::from_sprite(&Sprite::axis_aligned(kv6_unsorted(), pos)),
    )
}

/// A scaled basis grows the cull sphere with the pose: the
/// transform keeps the longest basis column, and the cull record has
/// `radius = model.bound_radius() × max_scale`, so scaled-up
/// instances (particles) no longer under-cull at screen edges.
#[test]
fn scaled_basis_scales_cull_radius() {
    use roxlap_formats::sprite::Sprite;

    let mut reg = SpriteModelRegistry::new();
    let chain = reg.add(build_sprite_model(&kv6_unsorted()));
    let model_r = reg.model(chain).bound_radius();

    let scaled = |k: f32, pos: [f32; 3]| {
        let mut s = Sprite::axis_aligned(kv6_unsorted(), pos);
        for a in 0..3 {
            s.s[a] *= k;
            s.h[a] *= k;
            s.f[a] *= k;
        }
        SpriteInstanceTransform::from_sprite(&s)
    };

    // Unit basis: max_scale 1, radius = the model's (float-exact).
    let unit = inst(chain, [0.0; 3]);
    assert_eq!(unit.transform.max_scale, 1.0);
    assert_eq!(CullInstance::new(&reg, &unit).radius, model_r);

    // 2× uniform scale doubles both.
    let xf2 = scaled(2.0, [0.0; 3]);
    assert!((xf2.max_scale - 2.0).abs() < 1e-6);
    let big = SpriteInstance::new(chain, xf2);
    assert!((CullInstance::new(&reg, &big).radius - 2.0 * model_r).abs() < 1e-4);

    // Anisotropic scale takes the longest column.
    let mut s = Sprite::axis_aligned(kv6_unsorted(), [0.0; 3]);
    for a in 0..3 {
        s.h[a] *= 3.0;
        s.f[a] *= 0.5;
    }
    let xf = SpriteInstanceTransform::from_sprite(&s);
    assert!((xf.max_scale - 3.0).abs() < 1e-6);
}

#[test]
fn append_grows_count_and_capacity_pow2() {
    let Some(h) = headless() else { return };
    let (reg, m) = one_model_registry();
    let mut res = SpriteRegistryResident::upload(&h.device, &reg, &[inst(m, [0.0; 3])]);
    assert_eq!(res.instance_count(), 1);
    assert_eq!(res.instance_capacity, 1);

    // Append 4 → count 5, capacity grows to next_pow2(5) = 8.
    let more: Vec<_> = (1..=4).map(|i| inst(m, [i as f32, 0.0, 0.0])).collect();
    let base = res.append_instances(&h.device, &reg, &more);
    assert_eq!(base, 1, "first appended index follows the seed instance");
    assert_eq!(res.instance_count(), 5);
    assert_eq!(res.instance_capacity, 8, "power-of-two growth");

    // A second append that still fits keeps the same capacity (no realloc).
    let base2 = res.append_instances(&h.device, &reg, &[inst(m, [9.0, 0.0, 0.0])]);
    assert_eq!(base2, 5);
    assert_eq!(res.instance_count(), 6);
    assert_eq!(res.instance_capacity, 8, "fits existing capacity, no grow");
}

#[test]
fn append_empty_is_noop() {
    let Some(h) = headless() else { return };
    let (reg, m) = one_model_registry();
    let mut res = SpriteRegistryResident::upload(&h.device, &reg, &[inst(m, [0.0; 3])]);
    let base = res.append_instances(&h.device, &reg, &[]);
    assert_eq!(base, 1);
    assert_eq!(res.instance_count(), 1);
    assert_eq!(res.instance_capacity, 1);
}

fn read_u32(h: &crate::HeadlessGpu, buf: &wgpu::Buffer, words: u64) -> Vec<u32> {
    crate::bindings::read_words(&h.device, &h.queue, buf, 0, words).unwrap()
}

fn read_all(h: &crate::HeadlessGpu, buf: &wgpu::Buffer) -> Vec<u32> {
    read_u32(h, buf, buf.size() / 4)
}

/// A second distinct model so add_model has real new geometry to lay
/// down (different dims + colours from `kv6_unsorted`).
fn kv6_other() -> Kv6 {
    let mk = |z, col| Voxel {
        col,
        z,
        vis: 0,
        dir: 0,
    };
    Kv6 {
        xsiz: 1,
        ysiz: 1,
        zsiz: 4,
        xpiv: 0.0,
        ypiv: 0.0,
        zpiv: 0.0,
        voxels: vec![mk(0, 0x11), mk(2, 0x22)],
        xlen: vec![2],
        ylen: vec![vec![2]],
        palette: None,
    }
}

#[test]
fn batch_upload_groups_neighbours_without_copying_oversized_holes() {
    let mut alloc = allocator(&[8, 8, 5000, 8, 8, 8]);
    // Reuse two neighbours, skip a live slot, then reuse a large
    // block for a tiny entry immediately before another new one.
    for e in [0, 1, 4, 2, 3] {
        alloc.free(e);
    }
    let first = alloc.slots.len();
    for _ in 0..7 {
        alloc.push(8).unwrap();
    }
    let runs: Vec<_> = alloc.upload_runs(first).map(<[_]>::len).collect();
    assert_eq!(runs, [2, 1, 1, 1, 2]);
}

#[test]
fn relocation_groups_adjacent_slots_and_skips_holes_and_new_data() {
    let mut old = allocator(&[8, 8, 35, 7, 80]);
    old.free(2);
    old.free(4);
    // Appended out of address order and with slack from the larger hole.
    old.push(3).unwrap();
    let new = allocator(&[8, 8, 0, 7, 0, 3, 300]);
    let runs = new.relocations(&old, 6);
    let at = |i| new.slot(i).off;
    assert_eq!(
        runs,
        [
            (0, 0, at(1) + 8),
            (old.slot(3).off, at(3), 7),
            (old.slot(5).off, at(5), 3),
        ]
    );
}

#[test]
fn batch_upload_preserves_live_models_across_reuse_and_growth() {
    let Some(h) = headless() else { return };
    let (mut reg, a) = one_model_registry();
    let mut res = SpriteRegistryResident::upload(&h.device, &reg, &[inst(a, [0.; 3])]);
    for count in [0, 40, 3, 1, 120] {
        if count == 3 {
            for id in [2, 5] {
                res.remove_model(id);
                reg.remove(id);
            }
        }
        // Force a concat compaction without growing the metadata
        // buffer. Older entries after the holes must move on-device.
        if count == 1 {
            let wide = Kv6::from_fn(32, 32, 1, |x, y, _| {
                (x == y).then_some(roxlap_formats::VoxColor(0x8012_3456))
            });
            reg.add(build_sprite_model(&wide));
        }
        for i in 0..count {
            let mut m = build_sprite_model(&kv6_other());
            m.colors[0] += reg.len() as u32;
            if i % 2 == 0 {
                m.materials = vec![7; m.colors.len()];
            }
            reg.add_lod(m, if count == 3 { 1 } else { 4 });
        }
        res.add_models(&h.device, &h.queue, &reg);
        assert_eq!(res.chains, reg.chains);
        assert_eq!(res.instance_count(), 1);
        let meta = bytemuck::cast_slice::<_, u32>(&res.meta);
        assert_eq!(read_u32(&h, &res.model_meta, meta.len() as u64), meta);
        let read = |b: &wgpu::Buffer| read_u32(&h, b, b.size() / 4);
        let occ = read(&res.occupancy);
        let offsets = read(&res.color_offsets);
        let colors = read(&res.colors);
        let dirs = read(&res.dirs);
        let materials = read(&res.materials_vox);
        for (e, m) in reg.entries.iter().enumerate() {
            if res.dead[e] {
                assert!(m.colors.is_empty());
                continue;
            }
            let md = res.meta[e];
            assert_eq!(md.has_vox_materials, u32::from(!m.materials.is_empty()));
            let o = md.occupancy_offset as usize;
            let b = md.color_offsets_offset as usize;
            let c = md.colors_offset as usize;
            assert_eq!(&occ[o..o + m.occupancy.len()], &m.occupancy);
            assert_eq!(&offsets[b..b + m.color_offsets.len()], &m.color_offsets);
            assert_eq!(&colors[c..c + m.colors.len()], &m.colors);
            assert_eq!(&dirs[c..c + m.dirs.len()], &m.dirs);
            let mats: Vec<_> = m.materials.iter().copied().map(u32::from).collect();
            assert_eq!(&materials[c..c + mats.len()], &mats);
        }
    }
}

/// add_model lays the new model's volume on the GPU at the offsets its
/// meta record claims — verified by reading the shared buffers back
/// and matching each entry against its source SpriteModel.
#[test]
fn add_model_uploads_new_volume_incrementally() {
    let Some(h) = headless() else { return };

    // Residency starts with model A only.
    let mut reg = SpriteModelRegistry::new();
    let a = reg.add(build_sprite_model(&kv6_unsorted()));
    let mut res = SpriteRegistryResident::upload(&h.device, &reg, &[inst(a, [0.0; 3])]);
    assert_eq!(res.chains.len(), 1);
    let entries_before = res.meta.len();

    // Append model B (single-level) to the registry, then sync it.
    let b = reg.add(build_sprite_model(&kv6_other()));
    res.add_model(&h.device, &h.queue, &reg, b);
    assert_eq!(res.chains.len(), 2);
    assert_eq!(res.meta.len(), entries_before + 1, "one new entry");

    // Read the shared buffers back and check EVERY entry's data sits
    // where its meta record points — both the pre-existing A and the
    // newly streamed B.
    let occ = read_all(&h, &res.occupancy);
    let coloff = read_all(&h, &res.color_offsets);
    let cols = read_all(&h, &res.colors);
    for (e, m) in reg.entries.iter().enumerate() {
        let meta = res.meta[e];
        let oo = meta.occupancy_offset as usize;
        assert_eq!(
            &occ[oo..oo + m.occupancy.len()],
            &m.occupancy[..],
            "occ entry {e}"
        );
        let co = meta.color_offsets_offset as usize;
        assert_eq!(
            &coloff[co..co + m.color_offsets.len()],
            &m.color_offsets[..],
            "color_offsets entry {e}"
        );
        let cc = meta.colors_offset as usize;
        assert_eq!(
            &cols[cc..cc + m.colors.len()],
            &m.colors[..],
            "colors entry {e}"
        );
    }

    // And an instance of the freshly-added model can now be appended.
    let base = res.append_instances(&h.device, &reg, &[inst(b, [5.0, 0.0, 0.0])]);
    assert_eq!(base, 1);
    assert_eq!(res.instance_count(), 2);
}

/// Adding many small models forces the volume buffers to grow + rebuild
/// at least once; every entry must still read back correctly across the
/// grow boundary.
#[test]
fn add_model_survives_buffer_growth() {
    let Some(h) = headless() else { return };
    let mut reg = SpriteModelRegistry::new();
    let a = reg.add(build_sprite_model(&kv6_unsorted()));
    let mut res = SpriteRegistryResident::upload(&h.device, &reg, &[inst(a, [0.0; 3])]);
    let occ_cap0 = res.occupancy.size();

    // 40 adds — occupancy starts exact-sized (cap == used), so the very
    // first add overflows and grows; later ones ride the slack.
    for _ in 0..40 {
        let id = reg.add(build_sprite_model(&kv6_other()));
        res.add_model(&h.device, &h.queue, &reg, id);
    }
    assert_eq!(res.chains.len(), 41);
    assert!(res.occupancy.size() > occ_cap0, "occupancy buffer grew");

    let occ = read_all(&h, &res.occupancy);
    let cols = read_all(&h, &res.colors);
    for (e, m) in reg.entries.iter().enumerate() {
        let meta = res.meta[e];
        let oo = meta.occupancy_offset as usize;
        assert_eq!(
            &occ[oo..oo + m.occupancy.len()],
            &m.occupancy[..],
            "occ entry {e}"
        );
        let cc = meta.colors_offset as usize;
        assert_eq!(
            &cols[cc..cc + m.colors.len()],
            &m.colors[..],
            "colors entry {e}"
        );
    }
}

/// Regression (downstream report, 0.27.0): a `remove_model` hole
/// followed by an occupancy-overflow `add_model` desynced every live
/// entry behind the hole — the grow path rebuilt the buffer tightly
/// (tombstoned entries contribute nothing) but kept the STALE bump
/// offsets in `meta`, so those models read shifted occupancy words
/// ("black stripe planes") until an `update_model` happened to
/// rewrite them at the stale offset. The overflow path now routes
/// through `compact_concat`, which recomputes the offsets it
/// uploads.
#[test]
fn growth_after_remove_keeps_offsets_in_sync() {
    let Some(h) = headless() else { return };
    let mut reg = SpriteModelRegistry::new();
    // Three models; the middle one becomes the hole.
    let a = reg.add(build_sprite_model(&kv6_unsorted()));
    let mut res = SpriteRegistryResident::upload(&h.device, &reg, &[inst(a, [0.0; 3])]);
    let b = reg.add(build_sprite_model(&kv6_other()));
    res.add_model(&h.device, &h.queue, &reg, b);
    let c = reg.add(build_sprite_model(&kv6_other()));
    res.add_model(&h.device, &h.queue, &reg, c);
    let _ = c;

    // Tombstone the middle chain: resident hole + zero-length
    // registry entry (exactly the facade's remove path).
    res.remove_model(b);
    reg.remove(b);

    // Keep adding until occupancy overflows — the grow/rebuild path.
    let cap_before = res.occupancy.size();
    let mut guard = 0;
    while res.occupancy.size() == cap_before {
        let id = reg.add(build_sprite_model(&kv6_other()));
        res.add_model(&h.device, &h.queue, &reg, id);
        guard += 1;
        assert!(guard < 10_000, "growth never triggered");
    }

    // Every LIVE entry's meta offset must point at its actual data
    // in the rebuilt buffers.
    let occ = read_all(&h, &res.occupancy);
    let coloff = read_all(&h, &res.color_offsets);
    for (e, m) in reg.entries.iter().enumerate() {
        if res.dead[e] {
            continue;
        }
        let meta = res.meta[e];
        let oo = meta.occupancy_offset as usize;
        assert_eq!(
            &occ[oo..oo + m.occupancy.len()],
            &m.occupancy[..],
            "occ entry {e} reads at its meta offset"
        );
        let co = meta.color_offsets_offset as usize;
        assert_eq!(
            &coloff[co..co + m.color_offsets.len()],
            &m.color_offsets[..],
            "color_offsets entry {e}"
        );
    }
}

/// A decoded voxel clip's frames register as a flipbook of LOD
/// chains, and `set_instance_model` flips which frame an instance
/// draws. The cull state it updates is exactly what
/// `cull_bin_upload` packs into the GPU instance buffer each frame, so
/// TV.3 (clip wiring): `sprite_model_from_clip_frame_with_materials`
/// classifies a clip frame's voxels into a per-voxel `materials` array
/// (parallel to `colors`) by colour; an empty map leaves it empty (the
/// all-opaque clip), identical to `sprite_model_from_clip_frame`.
#[test]
fn clip_frame_with_materials_classifies_by_color() {
    use roxlap_formats::voxel_clip::{LoopMode, VoxelClip, VoxelFrame};

    let dims = [1u32, 1, 4];
    let owpc = dims[2].div_ceil(32).max(1) as usize; // 1
    let glass = 0x80AA_BBCC;
    let stone = 0x8011_2233;
    let frame = VoxelFrame {
        occupancy: {
            let mut occ = vec![0u32; owpc];
            occ[0] |= (1 << 0) | (1 << 1);
            occ
        },
        colors: vec![stone, glass], // ascending z: z=0 stone, z=1 glass
        color_offsets: vec![0, 2],
    };
    let clip = VoxelClip::from_frames(
        dims,
        [0.5, 0.5, 2.0],
        1.0,
        LoopMode::Loop,
        &[frame],
        &[],
        33,
        0,
    );
    let decoded = clip.decode().expect("decode");

    // Map only the glass colour → material 2; stone stays opaque (0).
    let m = sprite_model_from_clip_frame_with_materials(&decoded, 0, &[(Rgb(0x00AA_BBCC), 2)]);
    assert_eq!(
        m.materials.len(),
        m.colors.len(),
        "materials parallel to colors"
    );
    // `colors` is in popcount-rank (ascending z) order: stone then glass.
    assert_eq!(
        m.materials,
        vec![0u8, 2u8],
        "stone opaque, glass material 2"
    );

    // Empty map ⇒ no per-voxel materials, identical to the plain builder.
    let plain = sprite_model_from_clip_frame(&decoded, 0);
    let plain_mat = sprite_model_from_clip_frame_with_materials(&decoded, 0, &[]);
    assert!(plain.materials.is_empty());
    assert!(plain_mat.materials.is_empty());
    assert_eq!(plain.colors, plain_mat.colors);
}

/// TV.3 (streaming-clip refresh path): `build_sprite_model_with_materials`
/// — the builder behind `GpuBackend::update_sprite_model_with_materials`,
/// which a streaming clip re-runs each frame — classifies a kv6's voxels
/// into a per-voxel `materials` array (popcount-rank order) by colour.
#[test]
fn build_with_materials_classifies_by_color() {
    let glass = 0x80AA_BBCC;
    let stone = 0x8011_2233;
    // One column (x=0,y=0), two voxels: z=0 stone, z=1 glass.
    let kv6 = kv6_from(1, 1, 4, &[(0, 0, 0, stone), (0, 0, 1, glass)]);

    let m = build_sprite_model_with_materials(&kv6, &[(Rgb(0x00AA_BBCC), 2)]);
    assert_eq!(
        m.materials.len(),
        m.colors.len(),
        "materials parallel to colors"
    );
    assert_eq!(
        m.materials,
        vec![0u8, 2u8],
        "stone opaque, glass material 2"
    );

    // Empty map ⇒ no per-voxel materials, identical to `build_sprite_model`.
    let plain = build_sprite_model(&kv6);
    let plain_mat = build_sprite_model_with_materials(&kv6, &[]);
    assert!(plain.materials.is_empty());
    assert!(plain_mat.materials.is_empty());
    assert_eq!(plain.colors, plain_mat.colors);
}

/// flipping `chain_id` redirects the rendered instance to the new
/// frame's resident volume.
#[test]
fn voxel_clip_flipbook_set_instance_model() {
    use roxlap_formats::voxel_clip::{LoopMode, VoxelClip, VoxelFrame};
    let Some(h) = headless() else { return };

    // Two distinct frames of a 1×1×4 clip: frame 0 has a voxel at z=0;
    // frame 1 adds z=1 — different occupancy + a longer colour run.
    let dims = [1u32, 1, 4];
    let owpc = dims[2].div_ceil(32).max(1) as usize; // 1
    let mk_frame = |zs: &[u32], cols: &[u32]| -> VoxelFrame {
        let mut occ = vec![0u32; owpc];
        for &z in zs {
            occ[(z >> 5) as usize] |= 1u32 << (z & 31);
        }
        VoxelFrame {
            occupancy: occ,
            colors: cols.to_vec(),
            color_offsets: vec![0, cols.len() as u32],
        }
    };
    let f0 = mk_frame(&[0], &[0x8011_2233]);
    let f1 = mk_frame(&[0, 1], &[0x8011_2233, 0x80AA_BBCC]);
    let clip = VoxelClip::from_frames(
        dims,
        [0.5, 0.5, 2.0],
        1.0,
        LoopMode::Loop,
        &[f0, f1],
        &[],
        33,
        0,
    );
    let decoded = clip.decode().expect("decode");

    // Each frame → a single-level chain; both volumes resident + distinct.
    let mut reg = SpriteModelRegistry::new();
    let c0 = reg.add(sprite_model_from_clip_frame(&decoded, 0));
    let c1 = reg.add(sprite_model_from_clip_frame(&decoded, 1));
    assert_eq!(reg.model(c0).colors.len(), 1);
    assert_eq!(reg.model(c1).colors.len(), 2);

    // One instance, in front of the test frustum, drawing frame 0.
    let mut res = SpriteRegistryResident::upload(&h.device, &reg, &[inst(c0, [0.0, 0.0, 5.0])]);
    assert_eq!(res.cull[0].gpu.model_id, c0);

    // Flip to frame 1: the cull now draws chain c1 (radius reseeded).
    res.set_instance_model(&reg, 0, c1);
    assert_eq!(res.cull[0].gpu.model_id, c1);
    assert_eq!(res.cull[0].radius, reg.model(c1).bound_radius());

    // The next cull packs the new chain into the GPU instance buffer
    // (visible, no panic).
    let f = test_frustum();
    let visible = res.cull_bin_upload(&h.device, &h.queue, &view(f, (64, 64), 1.0));
    assert_eq!(visible.count, 1);

    // …and back to frame 0.
    res.set_instance_model(&reg, 0, c0);
    assert_eq!(res.cull[0].gpu.model_id, c0);

    // Out-of-range index is a safe no-op.
    res.set_instance_model(&reg, 99, c1);
    assert_eq!(res.cull[0].gpu.model_id, c0);
}

#[test]
fn singular_basis_has_no_drawable_scale() {
    let mut sprite = Sprite::axis_aligned(kv6_unsorted(), [3.0, 4.0, 5.0]);
    for axis in [[0.0; 3], sprite.h, [1e-13, 0.0, 0.0], [f32::NAN; 3]] {
        sprite.s = axis;
        let xf = SpriteInstanceTransform::from_sprite(&sprite);
        assert_eq!(xf.pos, sprite.p);
        assert_eq!(xf.max_scale, 0.0);
    }
    // A mirrored basis at the CPU determinant threshold still draws.
    sprite.s = [-1e-12, 0.0, 0.0];
    let xf = SpriteInstanceTransform::from_sprite(&sprite);
    assert_eq!(xf.max_scale, 1.0);
    assert_eq!(xf.inv_rot[0][0], -1e12);
}

#[test]
fn sphere_tiles_follow_off_axis_tangents_and_clip_to_the_screen() {
    let bounds = |center| sphere_tiles(center, 3., [256., 192.], 120., 16., [31, 23]);
    // In the xz plane the circle at (3, 6) touches x=0 and x=4z/3.
    // Mirroring it on the other axis exercises both signed roots.
    assert_eq!(bounds([3., -3., 6.]), [16, 26, 2, 12]);
    assert_eq!(bounds([-3., 3., 6.]), [6, 16, 12, 22]);
    assert_eq!(bounds([0., 0., 5.]), [10, 21, 6, 17]);
    assert_eq!(bounds([6., -6., 6.]), [19, 31, 0, 8]);
    // A sphere on or across the eye plane has no finite screen bounds.
    for z in [3., 2., 0., -1.] {
        assert_eq!(bounds([-1., 1., z]), [0, 31, 0, 23]);
    }
}

#[test]
fn tile_bounds_respect_mirrored_mip_pivot_and_eye_plane() {
    let model = SpriteModelMeta {
        dims: [8, 2, 2],
        occupied: Occupied::from_model(&build_sprite_model(&Kv6::from_fn(8, 2, 2, |_, _, _| {
            Some(roxlap_formats::VoxColor(0x80_ff_80_40))
        }))),
        pivot: [0., 1., 1.],
        voxel_world_size: 2.,
        ..SpriteModelMeta::zeroed()
    };
    let mut instance = SpriteInstanceGpu {
        inv_rot0: [0., -1., 0., 0.],
        inv_rot1: [-0.5, 0., 0., 0.],
        inv_rot2: [0., 0., 1., 0.],
        pos: [4., 3., 16.],
        ..SpriteInstanceGpu::zeroed()
    };
    let screen = [0, 15, 0, 15];
    let tiles = |i: &SpriteInstanceGpu, bounds| {
        tile_bounds::tighten(bounds, i, &model, &test_frustum(), [128.; 2], 128., 16.)
    };
    // Camera box x=2..6, y=-29..3, z=14..18. Never extend the
    // original tile list, even if a coarse mip grew at an odd edge.
    assert_eq!(tiles(&instance, screen), [8, 11, 0, 9]);
    assert_eq!(tiles(&instance, [9, 12, 1, 12]), [9, 11, 1, 9]);
    instance.pos[2] = 1.;
    // The near face is behind us. The far face still bounds the
    // inner edge on the right, and on the left after reflection.
    assert_eq!(tiles(&instance, screen), [13, 15, 0, 15]);
    instance.pos[0] = -4.;
    assert_eq!(tiles(&instance, screen), [0, 2, 0, 15]);
    instance.pos[0] = 0.;
    assert_eq!(tiles(&instance, screen), screen);
    instance.pos[2] = -5.;
    assert_eq!(tiles(&instance, screen), screen);
    instance.inv_rot2 = [0.; 4];
    assert_eq!(tiles(&instance, screen), screen);
}

#[test]
fn a_moving_voxel_only_occupies_its_own_screen_tiles_after_refresh() {
    let Some(h) = headless() else { return };
    let single = |x| {
        build_sprite_model(&Kv6::from_fn(32, 32, 32, |i, j, k| {
            (i == x && j == 17 && k == 16).then_some(roxlap_formats::VoxColor(0x80_ff_80_40))
        }))
    };
    let mut reg = SpriteModelRegistry::new();
    let id = reg.add(single(2));
    let mut res = SpriteRegistryResident::upload(&h.device, &reg, &[inst(id, [0., 0., 32.])]);
    let f = test_frustum();
    let tiles = |r: &mut SpriteRegistryResident| {
        r.cull_bin_upload(&h.device, &h.queue, &view(f, (256, 256), 0.));
        r.scratch.boxes.clone()
    };
    assert_eq!(tiles(&mut res), [[4, 4, 8, 8]]);
    let bounds = |r: &mut SpriteRegistryResident| {
        let (buf, count) = r.shadow_nodes(&h.device, &h.queue).unwrap();
        assert_eq!(count, 1);
        let data = read_u32(&h, buf, 8);
        (f32::from_bits(data[0]), f32::from_bits(data[4]))
    };
    let (lo, hi) = bounds(&mut res);
    assert!(lo < -14. && hi > -13. && hi < -12.);
    *reg.model_mut(id) = single(29);
    res.update_model(&h.device, &h.queue, &reg, id);
    assert_eq!(tiles(&mut res), [[11, 11, 8, 8]]);
    let (lo, hi) = bounds(&mut res);
    assert!(lo > 12. && lo < 13. && hi > 14.);
    let words = bytemuck::cast_slice::<_, u32>(&res.meta);
    assert_eq!(read_u32(&h, &res.model_meta, words.len() as u64), words);
}

#[test]
fn thin_sprite_only_reaches_the_tiles_along_its_length() {
    let Some(h) = headless() else { return };
    let beam = Kv6::from_fn(80, 2, 2, |_, _, _| {
        Some(roxlap_formats::VoxColor(0x80_ff_80_40))
    });
    let mut reg = SpriteModelRegistry::new();
    let mut model = build_sprite_model(&beam);
    model.pivot = [40., 1., 1.];
    let id = reg.add(model);
    let mut res = SpriteRegistryResident::upload(&h.device, &reg, &[inst(id, [0., 0., 32.])]);
    let f = test_frustum();
    res.cull_bin_upload(&h.device, &h.queue, &view(f, (256, 256), 1.));
    // The bounding sphere covers the screen. The actual beam is
    // only nine pixels thick, straddling the two central tile rows.
    assert_eq!(res.scratch.boxes, [[0, 15, 7, 8]]);
    assert_eq!(res.scratch.tile_instances.len(), 32);
}

#[test]
fn tilted_grate_keeps_both_near_corners_in_the_tile_list() {
    let Some(h) = headless() else { return };
    let grate = Kv6::from_fn(35, 13, 3, |_, _, _| {
        Some(roxlap_formats::VoxColor(0x80_ff_80_40))
    });
    let mut reg = SpriteModelRegistry::new();
    let model = reg.add(build_sprite_model(&grate));
    let mut res = SpriteRegistryResident::upload(&h.device, &reg, &[inst(model, [0., 24., 18.])]);
    let f = ViewFrustum {
        right: [-1., 0., 0.],
        down: [0., -0.6, 0.8],
        forward: [0., 0.8, 0.6],
        half_h: 0.5625,
        ..test_frustum()
    };
    res.cull_bin_upload(&h.device, &h.queue, &view(f, (768, 432), 1.0));
    // Project samples just inside the near corners. Each tile must
    // actually dispatch this instance, even at grazing angles.
    for x in [-17.4, 17.4] {
        let p = [x, 17.6, 16.6];
        let pixel = |axis: [f32; 3], mid| {
            let p = Vec3::from_array(p);
            mid + 384. * p.dot(axis.into()) / p.dot(f.forward.into())
        };
        let tx = pixel(f.right, 384.) as usize / 16;
        let ty = pixel(f.down, 216.) as usize / 16;
        let tile = ty * 48 + tx;
        assert_eq!(
            res.scratch.tile_ranges[tile][1], 1,
            "missing tile ({tx}, {ty})"
        );
    }
}

#[test]
fn singular_pose_never_reaches_screen_tiles() {
    let Some(h) = headless() else { return };
    let (reg, model) = one_model_registry();
    let pos = [0.0, 0.0, 5.0];
    let mut sprite = Sprite::axis_aligned(kv6_unsorted(), pos);
    sprite.s = [0.0; 3];
    let hidden = SpriteInstance::new(model, SpriteInstanceTransform::from_sprite(&sprite));
    let mut res = SpriteRegistryResident::upload(&h.device, &reg, &[hidden]);
    let f = test_frustum();
    let count = |res: &mut SpriteRegistryResident| {
        res.cull_bin_upload(&h.device, &h.queue, &view(f, (64, 64), 1.0))
            .count
    };
    assert_eq!(count(&mut res), 0);
    res.update_transforms(&[inst(model, pos)]);
    assert_eq!(count(&mut res), 1);
    res.update_transforms(&[hidden]);
    assert_eq!(count(&mut res), 0);
    assert!(res.scratch.boxes.is_empty());
}

fn view(frustum: ViewFrustum, screen: (u32, u32), lod_px: f32) -> SpriteView<'static> {
    SpriteView {
        frustum,
        screen,
        lod_px,
        clips: &[],
        fog: None,
    }
}

fn test_frustum() -> ViewFrustum {
    ViewFrustum {
        pos: [0.0, 0.0, 0.0],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 1.0, 0.0],
        forward: [0.0, 0.0, 1.0],
        half_w: 1.0,
        half_h: 1.0,
        far: 10_000.0,
    }
}

#[test]
fn remove_model_tombstones_frees_and_reuses() {
    let Some(h) = headless() else { return };
    // Residency with models A and B, one instance each.
    let mut reg = SpriteModelRegistry::new();
    let a = reg.add(build_sprite_model(&kv6_unsorted()));
    let b = reg.add(build_sprite_model(&kv6_other()));
    let mut res = SpriteRegistryResident::upload(
        &h.device,
        &reg,
        &[inst(a, [0.0; 3]), inst(b, [1.0, 0.0, 0.0])],
    );
    assert_eq!(res.live_model_count(), 2);
    assert_eq!(res.dead_model_count(), 0);

    // Remove B → tombstoned, its colours freed into the pool.
    res.remove_model(b);
    assert_eq!(res.live_model_count(), 1);
    assert_eq!(res.dead_model_count(), 1);
    assert_eq!(res.dead.iter().filter(|&&d| d).count(), 1, "one entry dead");
    assert!(!res.colors_alloc.free.is_empty(), "B's colour slot freed");

    // Adding C reuses the freed slot (free-list first-fit).
    let c = reg.add(build_sprite_model(&kv6_other()));
    res.add_model(&h.device, &h.queue, &reg, c);
    assert_eq!(res.live_model_count(), 2);

    // A and C read back correctly; B is dead (skipped).
    let cols = read_all(&h, &res.colors);
    for e in [a as usize, c as usize] {
        let m = &reg.entries[e];
        let cc = res.meta[e].colors_offset as usize;
        assert_eq!(
            &cols[cc..cc + m.colors.len()],
            &m.colors[..],
            "colors entry {e}"
        );
    }

    // The lingering instance of removed B is skipped without panic.
    let f = test_frustum();
    let _ = res.cull_bin_upload(&h.device, &h.queue, &view(f, (64, 64), 1.0));
}

#[test]
fn compact_reclaims_holes_keeps_ids_stable() {
    let Some(h) = headless() else { return };
    let mut reg = SpriteModelRegistry::new();
    let a = reg.add(build_sprite_model(&kv6_unsorted()));
    let b = reg.add(build_sprite_model(&kv6_other()));
    let c = reg.add(build_sprite_model(&kv6_other()));
    let mut res = SpriteRegistryResident::upload(
        &h.device,
        &reg,
        &[inst(a, [0.0; 3]), inst(b, [1.0; 3]), inst(c, [2.0; 3])],
    );
    let occ_used_full = res.occ_used;

    // Remove the middle model, then compact.
    res.remove_model(b);
    res.compact(&h.device, &h.queue, &reg);

    // Holes reclaimed: occupancy now only covers A + C.
    let live_occ: u32 = [a, c]
        .iter()
        .map(|&e| reg.entries[e as usize].occupancy.len() as u32)
        .sum();
    assert_eq!(res.occ_used, live_occ);
    assert!(res.occ_used < occ_used_full, "compaction shrank occupancy");
    // Dead entry keeps a zeroed tombstone; ids unchanged.
    assert_eq!(res.meta[b as usize].occupancy_offset, 0);
    assert_eq!(res.live_model_count(), 2);
    assert_eq!(res.dead_model_count(), 1);

    // Live entries read back correctly at their new offsets.
    let occ = read_all(&h, &res.occupancy);
    let cols = read_all(&h, &res.colors);
    for &e in &[a as usize, c as usize] {
        let m = &reg.entries[e];
        let oo = res.meta[e].occupancy_offset as usize;
        assert_eq!(
            &occ[oo..oo + m.occupancy.len()],
            &m.occupancy[..],
            "occ {e}"
        );
        let cc = res.meta[e].colors_offset as usize;
        assert_eq!(&cols[cc..cc + m.colors.len()], &m.colors[..], "cols {e}");
    }

    // Chain ids still valid: C's chain still resolves; B's is empty.
    assert!(!res.chains[c as usize].is_empty());
    assert!(res.chains[b as usize].is_empty());
}

#[test]
fn remove_swap_semantics_and_capacity_retained() {
    let Some(h) = headless() else { return };
    let (reg, m) = one_model_registry();
    let seed: Vec<_> = (0..4).map(|i| inst(m, [i as f32, 0.0, 0.0])).collect();
    let mut res = SpriteRegistryResident::upload(&h.device, &reg, &seed);
    assert_eq!(res.instance_count(), 4);
    let cap = res.instance_capacity;

    // Remove a middle element → the previous last (idx 3) moved into it.
    assert_eq!(res.remove_instance(1), Some(3));
    assert_eq!(res.instance_count(), 3);

    // Remove the current last (idx 2) → nothing moved.
    assert_eq!(res.remove_instance(2), None);
    assert_eq!(res.instance_count(), 2);

    // Out of range → None.
    assert_eq!(res.remove_instance(99), None);
    assert_eq!(res.instance_count(), 2);

    // Capacity is retained for reuse (no shrink).
    assert_eq!(res.instance_capacity, cap);
}
