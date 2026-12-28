// Marching through the chunks of a grid: the buffer layouts, the lookups
// and the shadow march. Terrain and sprites share it, so both are shadowed
// by the same voxels. The shader that includes it declares the bindings
// (`occ_page0..3`, `all_chunk_occupancy`, `all_slot_chunk_idx`,
// `grid_static_meta`, `grid_cameras`, `fog_mask`) and, in its uniform `u`,
// the occupancy pages, step limits, `grid_count` and `mip_scan_dist`.

// Opaque terrain with only sun shadows, no fog-of-war mask or cutout.
// Sprite and volume passes always use the general lookup.
override SUN_ONLY: bool = false;

const CHUNK_Z: u32 = 256u;
const MAX_GPU_MIPS: u32 = 6u; // GPU.11 — must match scene::MAX_GPU_MIPS

struct PerGridCamera {
    pos: vec3<f32>,
    _pad0: f32,
    right: vec3<f32>,
    _pad1: f32,
    down: vec3<f32>,
    _pad2: f32,
    forward: vec3<f32>,
    // CA.0 — the grid's cutaway clip riding the old `_pad3` lane:
    // grid-local absolute voxel z, a REAL i32 lane (an f32 bit-carrier
    // would be a subnormal for any clip in 1..=0x7fffff, which the
    // WGSL spec permits implementations to flush to zero on load).
    // i32::MIN = disabled. Hide cells with `z < z_clip`.
    z_clip: i32,
    // DL — unit direction TO the sun in this grid's local frame (xyz; w
    // unused). Packed here instead of a separate per-grid storage buffer
    // (the 16 storage-buffer limit is already saturated). Zero ⇒ no sun
    // (the uniform's `sun_flags` gates whether it's used).
    sun_dir: vec4<f32>,
    // XS.3 — this grid's world transform, for cross-grid shadows: a shadow
    // ray (grid-local in the grid being shaded) is lifted to world space and
    // tested against every grid. `world_origin.xyz` is the grid origin;
    // `rot0/1/2.xyz` are the local→world rotation columns (world images of
    // grid-local axes x/y/z). Packed here for the same buffer-limit reason.
    // OC.0 — `rot0.w` carries the view cutout's focus-plane z in this
    // grid's local frame (an exact integer-valued f32, NOT a
    // bit-carrier; grid-local absolute voxel z, z-down; `i32::MIN` =
    // no cutout — the hit branch's first-gate sentinel).
    world_origin: vec4<f32>,
    rot0: vec4<f32>,
    rot1: vec4<f32>,
    rot2: vec4<f32>,
    // OC — the view cutout's focus in THIS grid's frame (xyz,
    // march/world units; w spare), converted host-side in f64 by the
    // same shared helper the CPU path uses — the kernel does no
    // world→grid conversion of its own (review finding: the shader
    // copy of the formula was a per-ray cost AND a second language to
    // keep in lockstep). Zero while the cutout is off.
    cutout_focus_local: vec4<f32>,
};

struct GridStaticMeta {
    occupancy_offset: u32,
    color_offsets_offset: u32,
    colors_offset: u32,
    chunk_colors_base_offset: u32,
    chunk_occupancy_offset: u32,
    slot_chunk_idx_offset: u32,
    vsid: u32,
    total_slots: u32,
    pool_dims: vec3<u32>,
    detail_colors: u32,
    // GPU.11 — per-slot strides spanning the whole mip ladder, plus
    // per-mip within-slot relative offsets. mip_*_rel[0] == 0 so
    // mip-0 reads index exactly as the pre-mip layout did.
    occ_words_per_slot: u32,
    offsets_words_per_slot: u32,
    mip_count: u32,
    detail_stride: u32,
    mip_occ_rel: array<u32, MAX_GPU_MIPS>,
    mip_coff_rel: array<u32, MAX_GPU_MIPS>,
    // GPU.13.0 — occupied chunk-AABB (inclusive) in chunk-index space.
    // `@size(16)` is REQUIRED, not cosmetic: a bare `vec3<i32>` is 12
    // bytes and WGSL places the next member at its own alignment (4
    // for the u32 array below) — offset 140, while the host's
    // explicit `[i32;3] + pad` pairs put it at 144: every tail field
    // after the first bare vec3 read 4 bytes early (the GPU.13.1
    // pyramid silently read `mip_off[3]` as its level count — 0 in
    // small pools, i.e. the pyramid never fired). 112→144 padded.
    @size(16) aabb_min: vec3<i32>,
    @size(16) aabb_max: vec3<i32>,
    // GPU.13.1 — chunk-occupancy pyramid: word offsets of levels 1..=4
    // in `all_chunk_occupancy` (entry l-1 = level l) + the level count
    // above L0. Mirrors the host's [u32;4] + u32 + [u32;3] pad
    // (144→176).
    chunk_occ_mip_off: array<u32, 4>,
    chunk_occ_levels: u32,
    // CA perf — grid-local SOLID voxel z-extent (inclusive): clamps
    // the marchers' entry fast-forward box + ray caps to the real
    // content slice of the chunk stack. Inverted sentinel when empty.
    vox_z_lo: i32,
    vox_z_hi: i32,
    _pad4: u32,
};

const FOG_ENABLED: u32 = 0u;    // flags word; 0 = off
const FOG_FLAG_UNSEEN_OCCLUDES: u32 = 2u; // bit 1: unseen renders opaque black
const FOG_SPAN_SHIFT: u32 = 8u; // bits 8-12: log2 of columns per mask cell
const FOG_GRID: u32 = 1u;       // scene-grid index the mask applies to
const FOG_DECKS_N: u32 = 2u;    // number of decks
const FOG_ORIGIN_X: u32 = 3u;   // grid-local cell of buffer (0,0), i32
const FOG_ORIGIN_Y: u32 = 4u;
const FOG_WIDTH: u32 = 5u;      // cells
const FOG_HEIGHT: u32 = 6u;
const FOG_MEM_DIM: u32 = 7u;    // f32 bits
const FOG_MEM_DESAT: u32 = 8u;  // f32 bits
const FOG_DECK_BASE: u32 = 9u;  // (z_top, z_bottom) i32 pairs per deck
const FOG_MAX_DECKS: u32 = 4u;
const FOG_ACTIVE_DECK: u32 = 17u; // observer's deck (voxel classified vs it)
const FOG_CELLS_BASE: u32 = 18u; // = FOG_ACTIVE_DECK + 1

// FW.3 — the per-cell verdict, mirroring `roxlap_scene::FowRender`.
// `hidden` ⇒ treat the cell as air (marcher/shadow continues);
// otherwise `dim`/`desat` style the surface and `dynamic` gates the
// light rig (0 = memory, baked only). `LIVE` default = shown, full.
struct FowV { hidden: bool, dim: f32, desat: f32, dynamic: bool };

// Look up the verdict for a hit in grid `g` at mip-cell `(cxm, cym,
// czm)` (grid-local; `czm` is the absolute mip-z). Returns LIVE when
// the fog is off or `g` is not the fog grid (caller need not pre-check).
fn fow_lookup(g: u32, cxm: i32, cym: i32, czm: i32, mip: u32) -> FowV {
    var v = FowV(false, 1.0, 0.0, true);
    if (SUN_ONLY) { return v; }
    if (fog_mask[FOG_ENABLED] == 0u || g != fog_mask[FOG_GRID]) {
        return v;
    }
    // mip-cell → mip-0 grid-local voxel at the coarse cell's CENTRE
    // (review #2 — low-corner sampling leaked / popped at mip ≥ 1).
    let half = (i32(1) << mip) >> 1u;
    let m0x = (cxm << mip) + half;
    let m0y = (cym << mip) + half;
    let m0z = (czm << mip) + half;
    // Visual-pass round 9 (#1): classify each voxel by its OWN deck
    // (deck_for_z), then gate by that deck's state. A deck BELOW the
    // observer occludes OPAQUE-DARK when unseen (returns an opaque black
    // hit, dim 0), so you can't see down through your floor into an
    // unexplored basement; a deck at or ABOVE the active one stays
    // transparent (v.hidden) so a deck you're under still shows through
    // (the swim). Round 6's window (claiming the whole next deck) let the
    // lower deck render live.
    let active_deck_i = i32(fog_mask[FOG_ACTIVE_DECK]);
    let dc = i32(fog_mask[FOG_DECKS_N]);
    let a_floor = bitcast<i32>(fog_mask[FOG_DECK_BASE + u32(active_deck_i) * 2u + 1u]);
    var deck: i32 = -1;
    for (var d: i32 = 0; d < dc; d = d + 1) {
        let zt = bitcast<i32>(fog_mask[FOG_DECK_BASE + u32(d) * 2u]);
        let zb = bitcast<i32>(fog_mask[FOG_DECK_BASE + u32(d) * 2u + 1u]);
        if (m0z >= zt && m0z <= zb) { deck = d; break; }
    }
    if (deck < 0) {
        // z in a gap between bands. Below the active floor = a sub-floor
        // shaft → occlude dark; above = transparent.
        if (m0z > a_floor) {
            return FowV(false, 0.0, 0.0, false);
        }
        v.hidden = true;
        return v;
    }
    let ox = bitcast<i32>(fog_mask[FOG_ORIGIN_X]);
    let oy = bitcast<i32>(fog_mask[FOG_ORIGIN_Y]);
    let w = i32(fog_mask[FOG_WIDTH]);
    let h = i32(fog_mask[FOG_HEIGHT]);
    // The mask may be coarser than the grid: a cell spans
    // `1 << span` columns per axis, and the buffer is indexed in cells.
    // An arithmetic shift is floor division, so a column left of the
    // grid origin lands in the block it is inside.
    let span = (fog_mask[FOG_ENABLED] >> FOG_SPAN_SHIFT) & 31u;
    let lx = (m0x >> span) - ox;
    let ly = (m0y >> span) - oy;
    if (lx < 0 || lx >= w || ly < 0 || ly >= h) { v.hidden = true; return v; }
    let idx = u32(deck) * u32(w) * u32(h) + u32(ly) * u32(w) + u32(lx);
    let word = fog_mask[FOG_CELLS_BASE + (idx >> 2u)];
    let mbyte = (word >> ((idx & 3u) * 8u)) & 0xffu;
    let state = mbyte >> 6u;
    if (state == 0u) { // Unseen
        // Below the observer's deck → occlude opaque-dark; else
        // transparent, unless the map asked for unexplored ground to be
        // opaque everywhere (outdoors, transparent shows the SKY through
        // the ground and reads as missing terrain, not unknown terrain).
        if (deck > active_deck_i
            || (fog_mask[FOG_ENABLED] & FOG_FLAG_UNSEEN_OCCLUDES) != 0u) {
            return FowV(false, 0.0, 0.0, false);
        }
        v.hidden = true;
        return v;
    }
    let inten = f32(mbyte & 63u) * (1.0 / 63.0);
    let mdim = bitcast<f32>(fog_mask[FOG_MEM_DIM]);
    let mdesat = bitcast<f32>(fog_mask[FOG_MEM_DESAT]);
    v.dynamic = (state == 2u); // Visible
    // Visual-pass round 6 (#3): a Visible cell is UNSTYLED (full
    // brightness + colour) so the cone rim / peripheral ring no longer
    // read as dim/desaturated smudges. The intensity taper shapes only
    // Memory/Heard; the Visible→Memory handoff still lands continuous
    // (a freshly-demoted t≈1 cell is dim≈1 / desat≈0).
    if (v.dynamic) {
        v.dim = 1.0;
        v.desat = 0.0;
    } else {
        v.dim = mdim + (1.0 - mdim) * inten;
        v.desat = mdesat * (1.0 - inten);
    }
    return v;
}

// Read one occupancy word by global index, selecting its page.
// Single-page scenes (multi-GiB GPUs) skip the division — the
// branch is uniform across the workgroup, so it's effectively free.
fn occ_word(i: u32) -> u32 {
    if (u.occ_num_pages <= 1u) {
        return occ_page0[i];
    }
    let page = i / u.occ_page_words;
    let local = i % u.occ_page_words;
    if (page == 0u) { return occ_page0[local]; }
    if (page == 1u) { return occ_page1[local]; }
    if (page == 2u) { return occ_page2[local]; }
    return occ_page3[local];
}

// GPU.11.1 — occupancy words per column at `mip`
// (`(CHUNK_Z >> mip) / 32`, min 1). Mirrors
// `decompress::occ_words_per_column_for_mip`.
fn occ_words_per_col_for_mip(mip: u32) -> u32 {
    return max(1u, (CHUNK_Z >> mip) / 32u);
}

// GPU.11.1 — word base of column `(p_voxel.x, p_voxel.y)`'s occupancy
// at `mip` within slot `meta_id`. Indexes `grid_static_meta`
// **directly** (storage address space): WGSL forbids dynamic
// indexing of an array member once the struct is copied into a value
// `let`. `mip_occ_rel[mip]` is the within-slot start of that mip's
// sub-block (0 for mip-0).
// slot.w holds a permanent backdrop id and a one-based shared detail page.
// A missing page raises the finest permitted level for both ray types.
fn available_mip(g: u32, payload: u32, wanted: u32) -> u32 {
    let cold = grid_static_meta[g].detail_stride != 0u && (payload >> 20u) == 0u;
    return max(wanted, u32(cold));
}

fn mask_base(g: u32, payload: u32, mip: u32) -> u32 {
    if (mip == 0u && grid_static_meta[g].detail_stride != 0u) {
        let side = grid_static_meta[g].vsid;
        return grid_static_meta[g].mip_occ_rel[0] + ((payload >> 20u) - 1u) * side * side * 16u;
    }
    return grid_static_meta[g].occupancy_offset
        + (payload & 0xfffffu) * grid_static_meta[g].occ_words_per_slot
        + grid_static_meta[g].mip_occ_rel[mip];
}

// GPU.7 modular slot lookup. `pool_dims` are powers of 2 (asserted
// on the host), so `chunk_idx & (pool_dims - 1)` is the slot index
// per axis. Slot identity must be verified against
// `all_slot_chunk_idx` — multiple chunk_idx values can map to the
// same slot under the pool's collision invariant. PF.1: takes the
// caller-hoisted `pool_dims` instead of `g` — `grid_static_meta[g]`
// here made naga materialise the full 144-byte struct (both mip
// arrays included) once per outer DDA step.
fn slot_idx_of(pool_dims: vec3<u32>, chunk_idx: vec3<i32>) -> u32 {
    let mask = vec3<i32>(pool_dims) - vec3<i32>(1, 1, 1);
    let s = chunk_idx & mask;
    return u32(s.x)
        + u32(s.y) * pool_dims.x
        + u32(s.z) * pool_dims.x * pool_dims.y;
}

// GPU.13.0 — has the outer DDA left the grid's occupied chunk-AABB
// for good? A 3D-DDA ray is inside the box only while all three axes
// are within `[aabb_min, aabb_max]`; once it crosses the far slab on
// any axis (in its travel direction) it can never re-enter, so no
// resident chunk lies ahead. An axis the ray is parallel to (`step ==
// 0`) and already outside the box means the ray misses the grid
// entirely. Either way the caller returns `out` (sky / no closer hit).
// The empty-grid sentinel (min = i32::MAX, max = i32::MIN) makes every
// branch fire immediately, so an empty grid contributes nothing.
// PF.1: `mn`/`mx` are caller-hoisted (they're loop-invariant; reading
// them from storage per outer step was pure waste).
fn aabb_passed(mn: vec3<i32>, mx: vec3<i32>, p: vec3<i32>, step: vec3<i32>) -> bool {
    if (step.x > 0 && p.x > mx.x) { return true; }
    if (step.x < 0 && p.x < mn.x) { return true; }
    if (step.x == 0 && (p.x < mn.x || p.x > mx.x)) { return true; }
    if (step.y > 0 && p.y > mx.y) { return true; }
    if (step.y < 0 && p.y < mn.y) { return true; }
    if (step.y == 0 && (p.y < mn.y || p.y > mx.y)) { return true; }
    if (step.z > 0 && p.z > mx.z) { return true; }
    if (step.z < 0 && p.z < mn.z) { return true; }
    if (step.z == 0 && (p.z < mn.z || p.z > mx.z)) { return true; }
    return false;
}

// PF.1: `slot_base` = the caller-hoisted `slot_chunk_idx_offset / 4`
// (vec4<i32> entries use 16-byte stride, hence the /4), `chunk_occ_off`
// = the hoisted `chunk_occupancy_offset` — both loop-invariant.
// The pyramid and identity use logical slots. Only present chunks
// dereference the physical payload index stored alongside xyz.
fn chunk_payload(slot_base: u32, chunk_occ_off: u32, slot_idx: u32, chunk_idx: vec3<i32>) -> i32 {
    let stored = all_slot_chunk_idx[slot_base + slot_idx];
    if (any(stored.xyz != chunk_idx)) { return -1; }
    let bit = all_chunk_occupancy[chunk_occ_off + (slot_idx >> 5u)] & (1u << (slot_idx & 31u));
    return select(-1, stored.w, bit != 0u);
}

// GPU.13.1 — is the level-`lvl` chunk-occupancy pyramid cell that
// chunk `c` maps into EMPTY? The pyramid lives in slot space (the
// modular pool), so the cell's bit is the OR of every resident slot
// in the 2^lvl slot-block — a clear bit proves every chunk block
// aliasing it (including the ray's) holds no resident voxels, and
// the outer DDA may cross the whole block without touching memory
// again. A set bit may be an aliased false positive; the caller just
// descends (conservative, like `chunk_payload`'s identity check).
fn chunk_block_empty(g: u32, pool_dims: vec3<u32>, lvl: u32, c: vec3<i32>) -> bool {
    let d = max(pool_dims >> vec3<u32>(lvl), vec3<u32>(1u));
    // Arithmetic >> floors negative chunk indices onto their block;
    // the pow2 mask is the same modular trick as `slot_idx_of`.
    let cell = (c >> vec3<u32>(lvl)) & (vec3<i32>(d) - vec3<i32>(1));
    let idx = u32(cell.x) + u32(cell.y) * d.x + u32(cell.z) * d.x * d.y;
    let off = grid_static_meta[g].chunk_occ_mip_off[lvl - 1u];
    return (all_chunk_occupancy[off + (idx >> 5u)] & (1u << (idx & 31u))) == 0u;
}

// GPU.11.1 — choose the mip a chunk is marched at, from the world-t
// at which the ray enters it. mip-0 inside `mip_scan_dist`, then one
// coarser level per distance-octave, clamped to the grid's ladder.
fn pick_mip(t: f32, mip_count: u32) -> u32 {
    if (u.mip_scan_dist <= 0.0 || mip_count <= 1u) {
        return 0u;
    }
    let ratio = max(t, u.mip_scan_dist) / u.mip_scan_dist;
    let lvl = u32(floor(log2(ratio)));
    return min(lvl, mip_count - 1u);
}

// XS.3 — world → grid h local: `local = Rᵀ·(world − origin)` (Rᵀ rows = rot0/1/2).
fn world_to_grid_local(g: u32, w: vec3<f32>) -> vec3<f32> {
    let c = grid_cameras[g];
    let v = w - c.world_origin.xyz;
    return vec3<f32>(dot(c.rot0.xyz, v), dot(c.rot1.xyz, v), dot(c.rot2.xyz, v));
}

// XS.3 — world → grid h local for a direction (rotation only).
fn world_dir_to_grid_local(g: u32, d: vec3<f32>) -> vec3<f32> {
    let c = grid_cameras[g];
    return vec3<f32>(dot(c.rot0.xyz, d), dot(c.rot1.xyz, d), dot(c.rot2.xyz, d));
}

// Chunk steps a unit ray may take through one grid. The host's `budget`
// covers its scan distance along x or y at one world unit per voxel. A
// diagonal ray crosses more chunks over the same distance, and so does
// any ray through a finer grid.
fn chunk_steps(budget: u32, dir: vec3<f32>, vws: f32) -> u32 {
    let scale = dot(abs(dir), vec3<f32>(1.0, 1.0, 0.5)) / vws;
    return max(budget, u32(min(ceil(f32(budget) * scale), 65536.0)));
}

// A coarse mip of a chunk's solid voxels, used to skip empty blocks. A clear
// bit proves all the finer voxels below it empty (the
// `solid_mips_are_child_supersets` test).
struct BlockMap {
    gap: u32, // levels above the marched mip, 0 = no such map
    side: u32,
    words: u32, // per column
    base: u32,
};

// The maps for marching a chunk at `mip`: 32 and 8 voxels a side at mip 0,
// like the CPU's pair.
struct BlockMaps { coarse: BlockMap, fine: BlockMap };

fn block_map(g: u32, slot: u32, mip: u32, level: u32) -> BlockMap {
    let side = grid_static_meta[g].vsid >> level;
    let words = occ_words_per_col_for_mip(level);
    let base = grid_static_meta[g].occupancy_offset
        + slot * grid_static_meta[g].occ_words_per_slot
        + grid_static_meta[g].mip_occ_rel[level]
        + side * side * words; // the solid block follows the textured one
    return BlockMap(level - mip, side, words, base);
}

fn block_maps(g: u32, slot: u32, mip: u32, mip_count: u32) -> BlockMaps {
    var maps: BlockMaps;
    if (mip + 2u < mip_count) {
        let level = min(mip + 3u, mip_count - 1u);
        maps.fine = block_map(g, slot, mip, level);
        if (mip_count - 1u > level) {
            maps.coarse = block_map(g, slot, mip, mip_count - 1u);
        }
    }
    return maps;
}

fn block_empty(map: BlockMap, voxel: vec3<i32>) -> bool {
    if (map.gap == 0u) { return false; }
    let b = vec3<u32>(voxel) >> vec3<u32>(map.gap);
    let word = occ_word(map.base + (b.x + b.y * map.side) * map.words + (b.z >> 5u));
    return (word & (1u << (b.z & 31u))) == 0u;
}

// Levels of the largest empty block around `voxel`, 0 if none is.
fn empty_gap(maps: BlockMaps, voxel: vec3<i32>) -> u32 {
    if (block_empty(maps.coarse, voxel)) { return maps.coarse.gap; }
    if (block_empty(maps.fine, voxel)) { return maps.fine.gap; }
    return 0u;
}

// Where a ray leaves an empty block.
struct Jump {
    t: f32,
    axis: i32,
    steps: vec3<i32>, // crossings on each axis, including the last one
};

// Where boundaries meet, the march steps along z first, then y, then x. Leave
// through the same cell as those single steps would. Crossing two axes at
// once would slip between voxels that only share an edge.
fn leave_block(gap: u32, voxel: vec3<i32>, step: vec3<i32>,
               t_max: vec3<f32>, t_delta: vec3<f32>) -> Jump {
    let mask = vec3<i32>(i32((1u << gap) - 1u));
    let to_edge = select(voxel & mask, mask - (voxel & mask), step > vec3<i32>(0));
    let still = step == vec3<i32>(0);
    let t_exit = select(t_max + vec3<f32>(to_edge) * t_delta, vec3<f32>(T_INF), still);

    var axis = 2;
    var ties = vec3<bool>(false); // axes that step before `axis` when they meet
    if (t_exit.x < t_exit.y && t_exit.x < t_exit.z) {
        axis = 0;
        ties = vec3<bool>(false, true, true);
    } else if (t_exit.y < t_exit.z) {
        axis = 1;
        ties = vec3<bool>(false, false, true);
    }
    let t = min(t_exit.x, min(t_exit.y, t_exit.z));

    // Count the crossings before `t`. Only the one nearest to `t` is in
    // doubt, so compare its time, computed like `t_exit`, instead of
    // trusting the rounding of a division.
    let near = floor(max(vec3<f32>(t) - t_max, vec3<f32>(0.0)) / t_delta + 0.5);
    let t_near = t_max + near * t_delta;
    let before = (t_near < vec3<f32>(t)) | (ties & (t_near == vec3<f32>(t)));
    let count = vec3<i32>(near) + select(vec3<i32>(0), vec3<i32>(1), before);
    var steps = select(count, vec3<i32>(0), still);
    if (axis == 0) { steps.x = to_edge.x + 1; }
    else if (axis == 1) { steps.y = to_edge.y + 1; }
    else { steps.z = to_edge.z + 1; }
    return Jump(t, axis, steps);
}

// The boundaries after `steps` crossings. Parallel axes stay at infinity.
fn advance_t_max(t_max: vec3<f32>, t_delta: vec3<f32>, steps: vec3<i32>) -> vec3<f32> {
    return select(t_max + vec3<f32>(steps) * t_delta, t_max, steps == vec3<i32>(0));
}

// DL.3 — stylized hard shadow test. Is the segment from `origin` along unit
// `dir` blocked by a solid voxel within grid `g` before `max_t`? Intra-grid
// only (locked decision): outer chunk DDA skips empty chunks, inner voxel
// DDA hit-tests the solid bitmap. Bounded by `u.max_outer_steps` chunks and
// `u.shadow_max_steps` total voxel steps, so it always terminates. Returns
// `true` on the first occluder.
//
// PF.2 — the march follows the primary ray's LOD policy: each chunk is
// marched at `pick_mip(t_base + t_enter)`, where `t_base` is the shaded
// pixel's own world-t. Near shadows (inside `mip_scan_dist`) stay
// mip-0-exact; far shadows step coarser cells (2-8× fewer steps).
// `mip_scan_dist == 0` (LOD off) keeps the pre-PF.2 all-mip-0 march.
fn shadow_occluded(g: u32, origin: vec3<f32>, dir: vec3<f32>, max_t: f32, t_base: f32) -> bool {
    // PF.1 — hoist every loop-invariant meta field ONCE per march. Field
    // reads (not `let m = grid_static_meta[g]`): the whole-struct copy
    // makes naga materialise both 6-word mip arrays.
    let vsid = grid_static_meta[g].vsid;
    let mip_count = grid_static_meta[g].mip_count;
    let pool_dims = grid_static_meta[g].pool_dims;
    let slot_base = grid_static_meta[g].slot_chunk_idx_offset / 4u;
    let chunk_occ_off = grid_static_meta[g].chunk_occupancy_offset;
    let aabb_mn = grid_static_meta[g].aabb_min;
    let aabb_mx = grid_static_meta[g].aabb_max;
    let occ_levels = grid_static_meta[g].chunk_occ_levels;
    // SC.4 — world-local march (chunk/voxel dims × vws); the world shadow ray
    // `origin`/`dir` and `max_t` are already world, so a scaled grid occludes
    // at its true world footprint and `shadow_max_dist` stays world-uniform.
    let vws = grid_cameras[g].world_origin.w;
    let chunk_dim = vec3<f32>(f32(vsid), f32(vsid), f32(CHUNK_Z)) * vws;
    // CA.3 — cutaway: hidden cells occlude nothing ("world as if
    // removed"), each grid applying its OWN clip — mirrors the CPU
    // SceneOccluder. Sentinel i32::MIN survives the `>> mip` below
    // any real cell, so no enable flag.
    let z_clip = grid_cameras[g].z_clip;

    // CA follow-up — fast-forward to the content box (see march_grid;
    // voxel-granular in Z, cutaway-clipped): a cross-grid shadow ray
    // from another grid's surface skips the approach void in one slab
    // test; a ray that never reaches this grid's box within `max_t`
    // rejects without loading anything else; and the ray CAP tightens
    // to the box exit — nothing past it can occlude, so up-rays stop
    // at the hull top instead of marching to the chunk-stack edge.
    var t_ff: f32 = 0.0;
    var t_cap = max_t;
    {
        let box_lo = vec3<f32>(
            f32(aabb_mn.x) * chunk_dim.x,
            f32(aabb_mn.y) * chunk_dim.y,
            f32(max(grid_static_meta[g].vox_z_lo, z_clip)) * vws,
        );
        let box_hi = vec3<f32>(
            f32(aabb_mx.x + 1) * chunk_dim.x,
            f32(aabb_mx.y + 1) * chunk_dim.y,
            f32(grid_static_meta[g].vox_z_hi + 1) * vws,
        );
        let t_a = (box_lo - origin) / dir;
        let t_b = (box_hi - origin) / dir;
        let t_lo = min(t_a, t_b);
        let t_hi = max(t_a, t_b);
        let t_in = max(max(t_lo.x, t_lo.y), t_lo.z);
        let t_out = min(min(t_hi.x, t_hi.y), t_hi.z);
        if (t_out < max(t_in, 0.0) || t_in > max_t) {
            return false;
        }
        if (t_out < 1e29) {
            t_cap = min(max_t, t_out + 1.0);
        }
        let ff = t_in - 1.0;
        if (ff > 1.0 && ff < 1e30) {
            t_ff = ff;
        }
    }

    var p_chunk = vec3<i32>(floor((origin + dir * t_ff) / chunk_dim));
    let step_chunk = vec3<i32>(sign(dir));
    let t_delta_chunk = abs(chunk_dim / dir);
    let next_boundary_chunk = vec3<f32>(
        select(f32(p_chunk.x), f32(p_chunk.x + 1), step_chunk.x > 0) * chunk_dim.x,
        select(f32(p_chunk.y), f32(p_chunk.y + 1), step_chunk.y > 0) * chunk_dim.y,
        select(f32(p_chunk.z), f32(p_chunk.z + 1), step_chunk.z > 0) * chunk_dim.z,
    );
    var t_max_chunk = shield_parallel((next_boundary_chunk - origin) / dir, dir);
    var t_enter: f32 = t_ff;
    var steps: u32 = 0u;

    let max_chunks = chunk_steps(u.max_outer_steps, dir, vws);
    for (var oc: u32 = 0u; oc < max_chunks; oc = oc + 1u) {
        if (t_enter > t_cap) { return false; }
        // Left the occupied chunk-AABB along the ray ⇒ nothing ahead.
        if (aabb_passed(aabb_mn, aabb_mx, p_chunk, step_chunk)) { return false; }
        let logical = slot_idx_of(pool_dims, p_chunk);
        let payload = chunk_payload(slot_base, chunk_occ_off, logical, p_chunk);
        if (payload >= 0) {
            let slot_id = u32(payload) & 0xfffffu;
            // PF.2 — mip for this chunk from the receiver's screen distance
            // plus the travel along the shadow ray (mirrors march_grid).
            let mip = available_mip(g, u32(payload), pick_mip(t_base + t_enter, mip_count));
            let vsize = f32(1u << mip) * vws; // SC.4 — world-unit voxel size
            let vsid_mip_u = vsid >> mip;
            let vsid_mip = i32(vsid_mip_u);
            let cz_mip = i32(CHUNK_Z >> mip);
            // CA.3 — same ceil formula as march_grid / the CPU sampler:
            // ceil(z_clip / 2^mip). Round UP so a coarse cell straddling
            // the plane is HIDDEN, not leaked (GPU_ZCLIP_MIP_BUG).
            let z_clip_mip = (z_clip + ((1 << mip) - 1)) >> mip;
            // Skipping empty blocks keeps long shadow rays affordable at fine
            // mips.
            let maps = block_maps(g, slot_id, mip, mip_count);
            // PF.1 — solid word base for this (slot, mip), hoisted out of
            // the inner loop, plus a last-word cache.
            let wpc = occ_words_per_col_for_mip(mip);
            let solid_col_base = mask_base(g, u32(payload), mip)
                + vsid_mip_u * vsid_mip_u * wpc;
            var occ_idx_cached: u32 = 0xffffffffu;
            var occ_word_cached: u32 = 0u;
            let entry_world = origin + t_enter * dir;
            let chunk_origin_world = vec3<f32>(p_chunk) * chunk_dim;
            let entry_in_chunk = entry_world - chunk_origin_world;
            var p_voxel = clamp(
                vec3<i32>(floor(entry_in_chunk / vsize)),
                vec3<i32>(0),
                vec3<i32>(vsid_mip - 1, vsid_mip - 1, cz_mip - 1),
            );
            let next_voxel_world = vec3<f32>(
                select(f32(p_voxel.x), f32(p_voxel.x + 1), step_chunk.x > 0) * vsize
                    + chunk_origin_world.x,
                select(f32(p_voxel.y), f32(p_voxel.y + 1), step_chunk.y > 0) * vsize
                    + chunk_origin_world.y,
                select(f32(p_voxel.z), f32(p_voxel.z + 1), step_chunk.z > 0) * vsize
                    + chunk_origin_world.z,
            );
            var t_max_voxel = shield_parallel((next_voxel_world - origin) / dir, dir);
            let t_delta_voxel = abs(vsize / dir);
            // SC — coarse-mip self-shadow acne: at mip>0 the ray's ORIGIN cell
            // is a big coarse block that also contains the shading surface, so
            // the ray would immediately self-hit it (the thin "shell" on
            // distant / scaled terrain). Skip that first cell — but only when
            // the ray originates in this chunk (`t_enter == 0`), so a real
            // cross-grid occluder (entered at `t_enter > 0`) is never skipped,
            // there's no overshoot, and mip 0 stays byte-identical.
            var skip_origin_cell = (t_enter == 0.0) && (mip > 0u);
            loop {
                let gap = empty_gap(maps, p_voxel);
                if (gap > 0u) {
                    skip_origin_cell = false; // it was air
                    let jump = leave_block(gap, p_voxel, step_chunk, t_max_voxel, t_delta_voxel);
                    if (jump.t > t_cap) { return false; }
                    p_voxel = p_voxel + jump.steps * step_chunk;
                    t_max_voxel = advance_t_max(t_max_voxel, t_delta_voxel, jump.steps);
                    steps = steps + 1u;
                    if (steps >= u.shadow_max_steps) { return false; }
                    if (any(p_voxel < vec3<i32>(0))
                        || any(p_voxel >= vec3<i32>(vsid_mip, vsid_mip, cz_mip))) { break; }
                    continue;
                }
                // Solid-bit test with a last-word cache: consecutive
                // z-steps land in the same 32-voxel word up to 32 times.
                let z_u = u32(p_voxel.z);
                let widx = solid_col_base
                    + (u32(p_voxel.x) + u32(p_voxel.y) * vsid_mip_u) * wpc
                    + (z_u >> 5u);
                if (widx != occ_idx_cached) {
                    occ_idx_cached = widx;
                    occ_word_cached = occ_word(widx);
                }
                // CA.3 — clipped-away cells (abs mip-z above the cut,
                // i.e. < z_clip_mip) never occlude.
                // FW.3 review #1 — nor does a fog-Hidden cell: an unseen
                // wall must cast no shadow, or its silhouette leaks onto
                // visible floor (the CPU `SceneOccluder` fix, on GPU).
                if (!skip_origin_cell
                    && (p_chunk.z * cz_mip + p_voxel.z >= z_clip_mip)
                    && (occ_word_cached & (1u << (z_u & 31u))) != 0u
                    && !fow_lookup(
                        g,
                        p_chunk.x * i32(vsid_mip_u) + p_voxel.x,
                        p_chunk.y * i32(vsid_mip_u) + p_voxel.y,
                        p_chunk.z * cz_mip + p_voxel.z,
                        mip,
                    ).hidden) { return true; }
                skip_origin_cell = false;
                steps = steps + 1u;
                if (steps >= u.shadow_max_steps) { return false; }
                if (t_max_voxel.x < t_max_voxel.y && t_max_voxel.x < t_max_voxel.z) {
                    if (t_max_voxel.x > t_cap) { return false; }
                    p_voxel.x = p_voxel.x + step_chunk.x;
                    t_max_voxel.x = t_max_voxel.x + t_delta_voxel.x;
                    if (p_voxel.x < 0 || p_voxel.x >= vsid_mip) { break; }
                } else if (t_max_voxel.y < t_max_voxel.z) {
                    if (t_max_voxel.y > t_cap) { return false; }
                    p_voxel.y = p_voxel.y + step_chunk.y;
                    t_max_voxel.y = t_max_voxel.y + t_delta_voxel.y;
                    if (p_voxel.y < 0 || p_voxel.y >= vsid_mip) { break; }
                } else {
                    if (t_max_voxel.z > t_cap) { return false; }
                    p_voxel.z = p_voxel.z + step_chunk.z;
                    t_max_voxel.z = t_max_voxel.z + t_delta_voxel.z;
                    if (p_voxel.z < 0 || p_voxel.z >= cz_mip) { break; }
                }
            }
        }
        // GPU.13.1 — same read-free empty-block skip as march_grid
        // (see there): shadow rays cross the same empty chunks.
        var skip_lvl: u32 = 0u;
        if (payload < 0 && occ_levels > 0u) {
            loop {
                if (skip_lvl >= occ_levels) { break; }
                if (!chunk_block_empty(g, pool_dims, skip_lvl + 1u, p_chunk)) { break; }
                skip_lvl = skip_lvl + 1u;
            }
        }
        let block_id = p_chunk >> vec3<u32>(skip_lvl);
        for (var sstep: u32 = 0u; sstep < 64u; sstep = sstep + 1u) {
            if (t_max_chunk.x < t_max_chunk.y && t_max_chunk.x < t_max_chunk.z) {
                t_enter = t_max_chunk.x;
                p_chunk.x = p_chunk.x + step_chunk.x;
                t_max_chunk.x = t_max_chunk.x + t_delta_chunk.x;
            } else if (t_max_chunk.y < t_max_chunk.z) {
                t_enter = t_max_chunk.y;
                p_chunk.y = p_chunk.y + step_chunk.y;
                t_max_chunk.y = t_max_chunk.y + t_delta_chunk.y;
            } else {
                t_enter = t_max_chunk.z;
                p_chunk.z = p_chunk.z + step_chunk.z;
                t_max_chunk.z = t_max_chunk.z + t_delta_chunk.z;
            }
            if (skip_lvl == 0u) { break; }
            if (any((p_chunk >> vec3<u32>(skip_lvl)) != block_id)) { break; }
            if (t_enter > t_cap) { break; }
        }
    }
    return false;
}
