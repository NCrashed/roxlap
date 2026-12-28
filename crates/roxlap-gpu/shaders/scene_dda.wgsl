// GPU.5 — multi-grid scene marcher.
//
// For each grid in 0..grid_count:
//   build the grid-local ray from per_grid_camera[i]
//   outer DDA over chunks (skip via chunk_occupancy)
//   inner DDA over voxels (bounded to current chunk)
//   keep the nearest solid cell
// If that cell is translucent, march again for the layers of all grids
// and the nearest opaque cell. Shade that cell, or the sky if there is
// none, and blend the layers over it.
//
// All grids' chunks share one set of storage buffers; per-grid
// offsets live in `grid_static_meta`. Per-grid camera state lives
// in the `per_grid_camera` uniform array (computed CPU-side each
// frame via inverse `GridTransform`).
//
// `t` is in WORLD units. Comparing best_t across grids works
// because each grid's per-grid camera is the WORLD camera
// transformed into grid-local — the `t` along the local ray equals
// the world-space `t` (rigid transforms preserve distance).

const MAX_INNER_STEPS: u32 = 768u;
const NO_COLUMN: u32 = 0xffffffffu;
// Grids whose translucent cells one pixel blends in depth order.
const MAX_LAYERED_GRIDS: u32 = 4u;

struct Uniforms {
    fov_y_rad: f32,
    grid_count: u32,
    max_outer_steps: u32,
    _pad0: u32,
    screen_size: vec2<u32>,
    _pad1: vec2<u32>,
    // GPU.8 fog. `fog_color.rgb` is the colour we blend toward at
    // far distances. `fog_color.w` is `fog_near`, packed with the
    // colour to keep std140 alignment simple.
    fog_color: vec4<f32>,
    fog_far: f32,
    // 1: write `depth_buffer`, for the passes and lookups after this one.
    write_depth: u32,
    // Occupancy paging: words per storage page, and the number of
    // real pages. `occ_num_pages == 1` (multi-GiB GPUs) takes a
    // branch-free single-page read.
    occ_page_words: u32,
    occ_num_pages: u32,
    // GPU.11.1 — scene-grid LOD. A chunk entered at world-t `t` is
    // marched at mip level `floor(log2(max(t, msd) / msd))`, clamped
    // to the grid's `mip_count`. `0` disables LOD (always mip-0).
    // Tunable for the axis-aligned-mip-beams mitigation (11.2).
    mip_scan_dist: f32,
    _pad_material: u32,
    // TV.6 — number of (rgb, material_id) entries in `terrain_map`.
    terrain_map_count: u32,
    _pad4: u32,
    // World camera used purely to derive the per-pixel sky direction.
    // Always valid (even with grid_count == 0, where no grid ray
    // exists), so a grid-less scene still paints a proper sky instead
    // of a degenerate (0,0,1) → atan2(0,0) → black sample.
    sky_cam: PerGridCamera,
    // Per-face directional shading (voxlap setsideshades), as the
    // alpha-brightness reduction applied at a voxel hit. Each value is
    // the u8 shade intensity (0..255) subtracted from the voxel's
    // brightness byte before the /128 divide — matching the CPU
    // `grouscan_shade`. side_shades0 = (top, bot, left, right),
    // side_shades1 = (up, down, _, _). All-zero = no shading.
    side_shades0: vec4<i32>,
    side_shades1: vec4<i32>,
    // ── DL — dynamic lighting (appended; all-zero ⇒ pre-DL render) ──
    // rgb = sun colour, w = sun intensity.
    sun_color: vec4<f32>,
    // rgb = ambient multiplier on the baked byte, w = shadow strength.
    ambient_color: vec4<f32>,
    // bit0 = sun enabled, bit1 = sun casts shadow.
    sun_flags: u32,
    point_light_count: u32,
    shadow_max_steps: u32,
    volume_steps: u32,
    shadow_bias: f32,
    shadow_max_dist: f32,
    volume_density: f32,
    volume_distance: f32,
    // DL.6 — stylized lighting: cel banding + gradient-map ramp.
    shadow_tint: vec4<f32>, // rgb = cool unlit end of the sun ramp
    style_bands: u32,       // 0 = smooth; ≥1 = quantize to bands+1 levels
    // XS.4.3 — BVH node count for the sprite-cast shadow march.
    sprite_cast_count: u32,
    // Two scalar pads (NOT vec2<u32> — keep the Rust `[u32; 2]` layout).
    _pad7b: u32,
    _pad7c: u32,
    // OC.0 — view cutout ("keyhole"):
    // `cutout_a = (margin, tan_outer, tan_inner, enable)` — how far
    // short of the character column the reveal stops (world units) +
    // the view-cone half-angle tangents (resolution-invariant) +
    // 1.0 while a cutout is set;
    // `cutout_b` = spare (the focus rides per grid in
    // `PerGridCamera.cutout_focus_local`, pre-converted host-side).
    cutout_a: vec4<f32>,
    cutout_b: vec4<f32>,
    water: vec4<f32>,
    caustic_color: vec4<f32>,
    aerial: array<vec4<f32>, 6>,
    projected_sun: array<vec4<f32>, 9>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
// Occupancy is split across up to MAX_OCC_PAGES (=4) storage
// bindings so no single binding exceeds the device limit. Page 0 is
// binding 1; pages 1..3 are bindings 12..14. `occ_word()` maps a
// global word index to its page. See scene::split_occupancy_pages.
@group(0) @binding(1) var<storage, read> occ_page0: array<u32>;
@group(0) @binding(2) var<storage, read> all_color_offsets: array<u32>;
@group(0) @binding(3) var<storage, read> all_colors: array<u32>;
@group(0) @binding(4) var<storage, read> all_chunk_colors_base: array<u32>;
@group(0) @binding(5) var<storage, read> all_chunk_occupancy: array<u32>;
@group(0) @binding(6) var<storage, read> grid_static_meta: array<GridStaticMeta>;
// GPU.7: per-slot chunk_idx, vec4<i32> with payload index in w.
@group(0) @binding(7) var<storage, read> all_slot_chunk_idx: array<vec4<i32>>;
// Framebuffer as a storage BUFFER (packed `rgba8unorm` per pixel),
// not a storage texture: Chrome's Dawn lays out write storage
// textures with GPU-optimal tiling that the sampled read-back
// disagrees with, producing a 128×256-tiled image. A linear buffer
// + an explicit `screen_size.x` stride is layout-unambiguous on every
// backend (the depth buffer already uses this).
@group(0) @binding(8) var<storage, read_write> output: array<u32>;
// GPU.8: panoramic sky.
@group(0) @binding(9) var sky_texture: texture_2d<f32>;
@group(0) @binding(10) var sky_sampler: sampler;
// World distance per pixel, as f32 bits.
@group(0) @binding(11) var<storage, read_write> depth_buffer: array<u32>;
// Occupancy pages 1..3 (page 0 is binding 1). Unused pages bind a
// 1-word dummy and are never indexed.
@group(0) @binding(12) var<storage, read> occ_page1: array<u32>;
@group(0) @binding(13) var<storage, read> occ_page2: array<u32>;
@group(0) @binding(14) var<storage, read> occ_page3: array<u32>;
// One camera per grid, in the grid's frame.
@group(0) @binding(15) var<storage, read> grid_cameras: array<PerGridCamera>;
// The material palette, 256 entries.
@group(0) @binding(16) var<storage, read> materials_pal: array<Mat>;
// TV.6 — terrain colour→material map: `.x` = rgb (0xRRGGBB), `.y` =
// material id. A hit voxel's colour is matched here to find its material.
@group(0) @binding(17) var<storage, read> terrain_map: array<vec2<u32>>;
// All lights in the frame of grid 0, then of grid 1, and so on. The sun is in
// `grid_cameras`.
@group(0) @binding(18) var<storage, read> grid_point_lights: array<PointLight>;

// FW.3 — fog-of-war mask. A single self-describing storage buffer: a
// small header (word offsets below), then the deck-major, row-major
// mask bytes packed 4 cells / u32. Word 0 == 0 disables the whole thing
// (a 1-word dummy is bound when no fog grid is active), so a scene with
// no fog reads one word and skips — byte-identical to pre-FW. Mirrors
// `roxlap_scene::GpuFowMask`; the header layout must stay in lockstep
// with `roxlap-render`'s packer.
@group(0) @binding(22) var<storage, read> fog_mask: array<u32>;
@group(0) @binding(24) var solar_depth: texture_2d_array<u32>;

// FW.3 — apply a verdict's dim + desaturate to a linear-RGB surface
// colour (matches the CPU `fow_style`; identity at dim=1, desat=0).
fn fow_apply_style(c: vec3<f32>, dim: f32, desat: f32) -> vec3<f32> {
    let luma = dot(c, vec3<f32>(0.299, 0.587, 0.114));
    return (c + (luma - c) * desat) * dim;
}

// TV.6 — material id for a terrain voxel colour (linear scan of the small
// map); 0 (opaque) when unmapped or the map is empty.
fn terrain_material_id(packed: u32) -> u32 {
    let rgb = packed & 0x00ffffffu;
    for (var i: u32 = 0u; i < u.terrain_map_count; i = i + 1u) {
        if ((terrain_map[i].x & 0x00ffffffu) == rgb) {
            return terrain_map[i].y;
        }
    }
    return 0u;
}

fn col_word_base_mip(g: u32, meta_id: u32, mip: u32, p_voxel: vec3<i32>) -> u32 {
    let vsid_mip = grid_static_meta[g].vsid >> mip;
    let col_idx = u32(p_voxel.x) + u32(p_voxel.y) * vsid_mip;
    let occ_base = mask_base(g, meta_id, mip);
    return occ_base + col_idx * occ_words_per_col_for_mip(mip);
}

// GPU — hit-tests read the SOLID bitmap (textured surfaces + bedrock
// interior) so vertical wall/cliff faces are opaque. Within a slot each
// mip stores the textured block first (used by `voxel_packed_in` for the
// colour rank), then the same-size SOLID block
// (`vsid_mip² · occ_words_per_col`) immediately after it. PF.1: both
// marchers compute the solid word base once per (chunk, mip) and test
// bits inline with a last-word cache, instead of re-deriving the whole
// address chain from `grid_static_meta` on every DDA step.

// Per-face side-shade intensity for a voxel hit, mirroring the CPU's
// gcsub-lane selection: z-faces → top/bot (ceiling/floor), x-faces →
// left/right, y-faces → up/down, with the pair chosen by the ray's
// direction sign along that axis (= voxlap's gixy-sign select).
// `axis`: 0=x, 1=y, 2=z.
fn side_shade_for(axis: i32, ray_dir: vec3<f32>) -> f32 {
    if (axis == 2) {
        // ray going +z (down, voxlap z-down) hits a floor → bot, else ceiling → top
        return f32(select(u.side_shades0.x, u.side_shades0.y, ray_dir.z >= 0.0));
    } else if (axis == 0) {
        return f32(select(u.side_shades0.z, u.side_shades0.w, ray_dir.x >= 0.0));
    }
    return f32(select(u.side_shades1.x, u.side_shades1.y, ray_dir.y >= 0.0));
}

// The raw packed `0x__RRGGBB` colour of a voxel (the value `voxel_color_in`
// shades). TV.6 uses it for the terrain colour→material lookup.
fn voxel_packed_in(g: u32, meta_id: u32, mip: u32, p_voxel: vec3<i32>) -> u32 {
    let vsid_mip = grid_static_meta[g].vsid >> mip;
    let col_idx = u32(p_voxel.x) + u32(p_voxel.y) * vsid_mip;
    let col_word_base = col_word_base_mip(g, meta_id, mip, p_voxel);
    let z_word = u32(p_voxel.z) >> 5u;
    let z_bit = u32(p_voxel.z) & 31u;
    var rank: u32 = 0u;
    for (var w: u32 = 0u; w < z_word; w = w + 1u) {
        rank = rank + countOneBits(occ_word(col_word_base + w));
    }
    var mask: u32 = 0u;
    if (z_bit > 0u) {
        mask = (1u << z_bit) - 1u;
    }
    let z_word_bits = occ_word(col_word_base + z_word);
    rank = rank + countOneBits(z_word_bits & mask);
    let is_textured = (z_word_bits & (1u << z_bit)) != 0u;
    var color_index = rank;
    if (!is_textured && rank > 0u) {
        color_index = rank - 1u;
    }
    if (mip == 0u && grid_static_meta[g].detail_stride != 0u) {
        let page = (meta_id >> 20u) - 1u;
        let offsets = grid_static_meta[g].mip_coff_rel[0] + page * (vsid_mip * vsid_mip + 1u);
        let colors = grid_static_meta[g].detail_colors + page * grid_static_meta[g].detail_stride;
        return all_colors[colors + all_color_offsets[offsets + col_idx] + color_index];
    }
    let offsets_base = grid_static_meta[g].color_offsets_offset
        + (meta_id & 0xfffffu) * grid_static_meta[g].offsets_words_per_slot
        + grid_static_meta[g].mip_coff_rel[mip];
    let chunk_local_offset = all_color_offsets[offsets_base + col_idx];
    let chunk_colors_base =
        all_chunk_colors_base[grid_static_meta[g].chunk_colors_base_offset + (meta_id & 0xfffffu)];
    return all_colors[grid_static_meta[g].colors_offset + chunk_colors_base
        + chunk_local_offset + color_index];
}

// PF.3 — takes the pre-fetched packed voxel colour: the hit site fetches it
// exactly once (`voxel_packed_in` is a popcount rank scan of up to 8 occ
// words + 3 dependent loads) and shares it with the material lookup.
fn voxel_color_in(packed: u32, face_shade: f32) -> vec3<f32> {
    let a = f32((packed >> 24u) & 0xffu);
    let brightness = max(0.0, a - face_shade) * (1.0 / 128.0);
    return channels(packed) * (brightness / 255.0);
}

// DL — face normal in grid-local space: it points back along the ray on
// the crossed axis (toward the incoming ray). `axis` ∈ {0,1,2} is the
// DDA's last-stepped axis (the same value side-shading uses).
fn face_normal(axis: i32, ray_dir: vec3<f32>) -> vec3<f32> {
    if (axis == 0) { return vec3<f32>(-sign(ray_dir.x), 0.0, 0.0); }
    if (axis == 1) { return vec3<f32>(0.0, -sign(ray_dir.y), 0.0); }
    return vec3<f32>(0.0, 0.0, -sign(ray_dir.z));
}

// Voxlap-convention sky sample. The bundled `assets/sky.png` is
// `width = elevation` (horizon → zenith), `height = azimuth`
// (wraps 360°) — the OPPOSITE axes of a standard equirectangular
// panorama. We sample `(elevation, azimuth)` in `(u, v)` to match
// the CPU rasterizer's orientation. The sampler wraps azimuth and
// clamps elevation, so the poles don't mix.
fn sky_color(dir: vec3<f32>) -> vec3<f32> {
    let pi = 3.1415926535897932;
    // The argument order matches the CPU's `sample_sky`.
    let azimuth = atan2(dir.y, dir.x) * (0.5 / pi) + 0.5;
    let elevation = clamp(acos(-dir.z) * (1.0 / pi), 0.0, 1.0);
    return textureSampleLevel(
        sky_texture,
        sky_sampler,
        vec2<f32>(elevation, azimuth),
        0.0,
    ).rgb;
}

// XS.3 — grid g local → world: `world = origin + R·local` (R columns = rot0/1/2).
fn grid_local_to_world(g: u32, p: vec3<f32>) -> vec3<f32> {
    let c = grid_cameras[g];
    return c.world_origin.xyz + c.rot0.xyz * p.x + c.rot1.xyz * p.y + c.rot2.xyz * p.z;
}
// XS.3 — grid g local → world for a direction (rotation only).
fn grid_dir_to_world(g: u32, d: vec3<f32>) -> vec3<f32> {
    let c = grid_cameras[g];
    return c.rot0.xyz * d.x + c.rot1.xyz * d.y + c.rot2.xyz * d.z;
}

// Match SunMap::visibility_loss. Compare each depth before filtering.
// The depth ramp suppresses self-shadow on faces nearly parallel to a ray.
fn sun_loss(p: vec4<f32>, layer: i32) -> f32 {
    let i = 3 * layer;
    let xy = vec2<f32>(dot(u.projected_sun[i], p), dot(u.projected_sun[i+1], p));
    let z = dot(u.projected_sun[i+2], p);
    let edge = vec2<f32>(textureDimensions(solar_depth)) - 1.0;
    if (any(xy < vec2<f32>(1.0)) || any(xy >= edge) || z < 1.0 || z >= 65535.0) {
        return 0.0;
    }
    let base = vec2<i32>(xy);
    let f = fract(xy);
    let depth = vec4<f32>(
        f32(textureLoad(solar_depth, base, layer, 0).x),
        f32(textureLoad(solar_depth, base + vec2<i32>(1,0), layer, 0).x),
        f32(textureLoad(solar_depth, base + vec2<i32>(0,1), layer, 0).x),
        f32(textureLoad(solar_depth, base + vec2<i32>(1,1), layer, 0).x));
    let coverage = saturate(((depth - z) * u.projected_sun[8].w - 1.5) * 0.25);
    let rows = mix(coverage.xz, coverage.yw, f.x);
    return mix(rows.x, rows.y, f.y);
}

fn solar_light(world: vec3<f32>) -> vec3<f32> {
    let lo = u.projected_sun[6];
    let hi = u.projected_sun[7];
    if (any(world < lo.xyz) || any(world >= hi.xyz)) { return vec3<f32>(1.0); }
    let p = vec4<f32>(world, 1.0);
    let blocked = mix(sun_loss(p, 0), sun_loss(p, 1), hi.w);
    return vec3<f32>(1.0) - u.projected_sun[8].rgb * (blocked * lo.w);
}

// XS.3 — cross-grid hard shadow: a world-space shadow ray tested against EVERY
// grid (transformed into each grid's local frame), so a caster in one grid
// shadows surfaces in another. Returns `true` on the first occluder. The grid
// the ray came from is included (its self-shadow is the old intra-grid test).
//
// `sprites_occlude` adds the sprites. On devices with enough storage buffers
// `scene_sprite_shadow.wgsl` replaces the stub below.
//XS4C_STUB_BEGIN
fn sprites_occlude(origin_w: vec3<f32>, dir_w: vec3<f32>, max_t: f32) -> bool {
    return false;
}
//XS4C_STUB_END
// PF.2 — `t_base` = the shaded pixel's own world-t, driving the shadow
// march's mip pick (sprite volumes have no mips; `sprites_occlude` ignores it).
fn shadow_occluded_world(origin_w: vec3<f32>, dir_w: vec3<f32>, max_t: f32, t_base: f32) -> bool {
    if (sprites_occlude(origin_w, dir_w, max_t)) {
        return true;
    }
    for (var g: u32 = 0u; g < u.grid_count; g = g + 1u) {
        let o = world_to_grid_local(g, origin_w);
        let d = world_dir_to_grid_local(g, dir_w);
        if (shadow_occluded(g, o, d, max_t, t_base)) {
            return true;
        }
    }
    return false;
}

// DL — dynamic-lighting surface shade (pre-fog), same 0..~2 scale as
// `voxel_color_in`. The baked brightness byte is the ambient/AO term; the
// sun + point lights add N·L diffuse. Two looks: **smooth** (`style_bands
// == 0`, physically-ish) and **stylized** (DL.6, `style_bands ≥ 1`): the
// sun key + each point factor quantize to bands (cel), and the banded sun
// key gradient-maps `shadow_tint` (cool) → sun colour (warm) — retro
// hue-shifted terracing instead of generic Phong. Only taken when dynamic
// lighting is active (`sun_flags` bit 2); else `voxel_color_in` verbatim.
fn shade_lit(
    g: u32,
    packed: u32, // PF.3 — pre-fetched by the hit site (single voxel fetch)
    face_shade: f32,
    hit_axis: i32,
    ray_dir: vec3<f32>,
    hit_pos: vec3<f32>,
    vox_center: vec3<f32>,
    vsize: f32, // world size of the hit voxel at its mip
    t_hit: f32,
) -> vec3<f32> {
    let a = f32((packed >> 24u) & 0xffu);
    let albedo = channels(packed) * (1.0 / 255.0);
    // Baked brightness byte (with the per-face side-shade) = the ambient/AO
    // scalar, matching `voxel_color_in`'s brightness.
    let ao = max(0.0, a - face_shade) * (1.0 / 128.0);
    let styled = u.style_bands > 0u;
    // Surface normal (grid-local) — shared by the sun + point lights.
    let n = face_normal(hit_axis, ray_dir);
    // DL.6 — stylized lighting samples at the VOXEL CENTRE (flat per voxel:
    // the whole face gets one shade → blocky pools + blocky shadow edges,
    // the retro look), smooth samples at the per-pixel hit (gradients).
    let sample = select(hit_pos, vox_center, styled);
    // Shadow-ray origin: bias off the surface along the normal to avoid
    // self-shadow acne. Shared by every caster. XS.3 — also its world-space
    // form, so the shadow ray can be tested against every grid (cross-grid).
    // PF.2 (G6) — the world-space lift (4 vec4 reads of grid_cameras[g] +
    // 9 fma) is computed lazily, only when a caster actually fires a ray.
    // SC.4 — `shadow_bias` is in VOXELS, but the shadow marches in a
    // world-scale frame, so scale it by the grid's voxel_world_size. On a
    // big-voxel (vws > 1) grid a fixed world bias is far too small — e.g. the
    // vws=4 planet biased only 1.5/4 = 0.375 voxels → self-shadow acne. `×
    // vws` restores the intended 1.5-voxel offset without overshooting a
    // nearby occluder (scaling by the coarse-mip factor too would push the
    // origin metres off a big grid and skip past a low-hovering caster).
    let vws = grid_cameras[g].world_origin.w;
    // Stylized rays start at the voxel centre, which at a coarse mip is
    // further below the face: add that extra depth, or they start in solid.
    let extra_depth = select(0.0, 0.5 * (vsize - vws), styled);
    let shadow_origin = sample + n * (u.shadow_bias * vws + extra_depth);
    var shadow_origin_w = vec3<f32>(0.0);
    var sow_ready = false;
    // Light remaining in shadow (the strength floor); 1.0 ⇒ unshadowed.
    let in_shadow = 1.0 - u.ambient_color.w;

    // Sun key (0..1): N·L × shadow factor.
    var sun_key = 0.0;
    if ((u.sun_flags & 1u) != 0u) {
        let l = grid_cameras[g].sun_dir.xyz; // unit, TO the sun, grid-local
        let ndl = max(0.0, dot(n, l));
        if (ndl > 0.0) {
            var sh = 1.0;
            if (!SIMPLE_MARCH && (u.sun_flags & 2u) != 0u) {
                if (!sow_ready) {
                    shadow_origin_w = grid_local_to_world(g, shadow_origin);
                    sow_ready = true;
                }
                if (shadow_occluded_world(shadow_origin_w, grid_dir_to_world(g, l), u.shadow_max_dist, t_hit)) {
                    sh = in_shadow;
                }
            }
            sun_key = ndl * sh;
        }
    }

    // Base term: ambient + sun. Smooth = additive; stylized = gradient map.
    var lit: vec3<f32>;
    if (styled) {
        let key = cel_band(sun_key, u.style_bands);
        let warm = u.sun_color.rgb * u.sun_color.w;
        lit = albedo * mix(u.shadow_tint.rgb, warm, key) * ao;
    } else {
        lit = albedo * u.ambient_color.rgb * ao
            + albedo * u.sun_color.rgb * u.sun_color.w * sun_key;
    }

    if (u.caustic_color.w > 0.0) {
        lit += caustic_light(grid_local_to_world(g, sample), grid_dir_to_world(g, n).z,
                              albedo, u.water, u.caustic_color.rgb);
    }

    // Point lights: per-grid, grid-major rows at [g*count .. (g+1)*count].
    // N·L × distance falloff, hard-cut at the light's radius; shadow rays
    // march to the light (intra-grid). Stylized ⇒ the factor is celled too.
    let count = u.point_light_count;
    let base = g * count;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        // PF.3 (G5) — cheap radius reject first: read only pos+radius (16 B,
        // not the whole 64-B light) and compare SQUARED distances (no sqrt
        // for the common out-of-range light).
        let lpos = grid_point_lights[base + i].pos;
        let lrad = grid_point_lights[base + i].radius;
        let d3 = lpos - sample;
        let d2 = dot(d3, d3);
        if (d2 < lrad * lrad && d2 > 1e-8) {
            let pl = grid_point_lights[base + i];
            let dist = sqrt(d2);
            let l = d3 / dist;
            let ndl = max(0.0, dot(n, l));
            // SL — spot cone mask (1.0 for a pure point light). Computed
            // before the shadow march so a spot skips it entirely off-cone.
            let cone = spot_cone(l, pl.spot_dir, pl.cos_inner, pl.cos_outer);
            if (ndl > 0.0 && cone > 0.0) {
                let atten = point_falloff(dist, lrad);
                var sh = 1.0;
                if (!SUN_ONLY && !SIMPLE_MARCH && pl.casts_shadow != 0u) {
                    // PF.3 — the ray origin is biased off the surface, but the
                    // parameterisation `origin + t·(to_light/dist)` still lands
                    // exactly on the light at `t == dist`, so `dist` replaces
                    // the old `length(to_light)` (one sqrt saved per caster).
                    let to_light = lpos - shadow_origin;
                    if (!sow_ready) {
                        shadow_origin_w = grid_local_to_world(g, shadow_origin);
                        sow_ready = true;
                    }
                    if (shadow_occluded_world(shadow_origin_w, grid_dir_to_world(g, to_light / dist), dist, t_hit)) {
                        sh = in_shadow;
                    }
                }
                var f = ndl * atten * cone * sh;
                if (styled) { f = cel_band(f, u.style_bands); }
                lit = lit + albedo * pl.color * pl.intensity * f;
            }
        }
    }
    return lit;
}

// Only live across the march in opaque pipelines. Keep the integer address
// of the exact winning cell: reconstructing it from t can round across a face.
struct Surface {
    axis: i32,
    voxel: vec3<i32>,
    chunk_origin: vec3<f32>,
    size: f32,
    payload: u32,
    mip: u32,
    fow: FowV,
};

fn surface_color(
    g: u32, ray_origin: vec3<f32>, ray_dir: vec3<f32>, world_dir: vec3<f32>,
    t_hit: f32, surface: Surface, packed: u32, mm: Mat,
) -> vec3<f32> {
    let hit_axis = surface.axis;
    let fow = surface.fow;
    let vsize = surface.size;
    let center = surface.chunk_origin + (vec3<f32>(surface.voxel) + 0.5) * vsize;
    let shade = side_shade_for(hit_axis, ray_dir);
    // DL — lit path (ambient + sun + point lights) when
    // dynamic lighting is active (sun_flags bit 2); else the
    // baked-only path, byte-identical to pre-DL. The hit
    // position (grid-local) feeds point-light distance/dir.
    // EV.2 — an emissive material outranks both: over-bright
    // albedo, no face shade, no baked byte, no rig.
    var base_color: vec3<f32>;
    if (mm.emissive > 0.0) {
        // FW.3 review #6 — emissive is intrinsic and wins
        // even in memory (a remembered glowing crystal
        // stays lit, dimmed below), never dark rock.
        let albedo = channels(packed) * (1.0 / 255.0);
        base_color = min(albedo * mm.emissive, vec3<f32>(1.0));
    } else if ((u.sun_flags & 4u) != 0u && fow.dynamic) {
        // FW.3 — memory (`dynamic == false`) suppresses the
        // dynamic rig: a live light never relights a
        // remembered room.
        let hit_pos = ray_origin + t_hit * ray_dir;
        base_color = shade_lit(g, packed, shade, hit_axis, ray_dir, hit_pos, center, vsize, t_hit);
    } else {
        base_color = voxel_color_in(packed, shade);
    }
    if (u.projected_sun[6].w > 0.0 && mm.emissive == 0.0 && fow.dynamic) {
        base_color *= solar_light(grid_local_to_world(g, center));
    }
    // FW.3 — the memory / FOV-edge taper on the surface,
    // before distance fog (identity for a full-visible cell).
    base_color = fow_apply_style(base_color, fow.dim, fow.desat);
    return apply_fog(base_color, t_hit, world_dir, u.sky_cam.pos.z);
}

// Behind layers that let less light through, nothing is visible.
const MIN_TRANS: f32 = 1.0 / 256.0;

// One march through one grid, up to the nearest solid cell. With `layers` it
// blends translucent cells on the way and stops at the nearest opaque one. It
// returns the cell's address, so the lanes can fetch and light it together.
struct GridHit {
    surface: Surface,
    hit: bool,
    // Of the hit, or where the layers got too dense to see through.
    t: f32,
    // Where the layers start, T_INF without any, and end.
    layer_t: f32,
    layer_end: f32,
    // The start of the last layer that dims what is behind it.
    dim_t: f32,
    // Colour of the layers, and how much light still gets through them.
    rgb: vec3<f32>,
    trans: f32,
};

fn march_grid(
    g: u32,
    ray_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    best_t: f32,
    world_dir: vec3<f32>,
    layers: bool,
    // Stop where the layers let less light than this through.
    min_trans: f32,
) -> GridHit {
    var out: GridHit;
    out.t = T_INF;
    out.layer_t = T_INF;
    out.trans = 1.0;
    // PF.1 — hoist loop-invariant meta fields once per march; a whole-struct
    // `let m = grid_static_meta[g]` would make naga materialise both 6-word
    // mip arrays (mip_occ_rel is instead read per chunk entry, where `mip`
    // is known — WGSL forbids dynamically indexing an array member of a
    // value copy anyway).
    let vsid = grid_static_meta[g].vsid;
    let mip_count = grid_static_meta[g].mip_count;
    let pool_dims = grid_static_meta[g].pool_dims;
    let slot_base = grid_static_meta[g].slot_chunk_idx_offset / 4u;
    let chunk_occ_off = grid_static_meta[g].chunk_occupancy_offset;
    let aabb_mn = grid_static_meta[g].aabb_min;
    let aabb_mx = grid_static_meta[g].aabb_max;
    let occ_levels = grid_static_meta[g].chunk_occ_levels;
    // SC.4 — per-grid voxel_world_size (world units per voxel). Scaling the
    // chunk + voxel cell dims by it makes the WHOLE march run in world-local
    // units: `t` (unit ray_dir) stays world, so `best_t` compares across
    // grids, voxel indexing (entry_in_chunk / vsize) stays correct, and the
    // volumetric seg_len (t_span / vsize) stays a voxel count. 1.0 ⇒ identity.
    let vws = grid_cameras[g].world_origin.w;
    let chunk_dim = vec3<f32>(f32(vsid), f32(vsid), f32(CHUNK_Z)) * vws;
    // CA.3 — per-grid cutaway clip (grid-local absolute voxel z; cells
    // with `z < z_clip` read as air). The disabled sentinel (i32::MIN)
    // stays below any real cell even after the per-chunk `>> mip`, so
    // no separate enable flag is needed.
    let z_clip = grid_cameras[g].z_clip;
    // OC.2 — the keyhole cone (CPU `CpuCutout` mirror, per-CELL
    // classification): the focus-plane z rides the per-grid camera
    // (integer-valued f32 lane, `i32::MIN` sentinel = off — the
    // FIRST, one-compare gate in the hit branch); the grid-local
    // focus arrives PRE-CONVERTED in `cutout_focus_local` (host-side
    // f64, shared with the CPU path), and the cone axis is
    // eye→focus. Everything here is march-frame world units.
    let cut_focus_z = i32(grid_cameras[g].rot0.w);
    let cut_focus_local = grid_cameras[g].cutout_focus_local.xyz;
    var cut_axis = vec3<f32>(0.0);
    if (u.cutout_a.w > 0.5) {
        let a = cut_focus_local - ray_origin;
        let al = length(a);
        if (al > 1e-6) {
            cut_axis = a / al;
        }
    }

    // CA follow-up — fast-forward to the grid's chunk AABB: a distant
    // eye (the tele-iso deck camera sits ~1000+ world units out)
    // otherwise walks EVERY pixel's ray chunk-by-chunk through the
    // void just to reach the scene, per grid. One slab test either
    // rejects the ray outright (sky) or advances it to ~1 world unit
    // before the box (the backoff swallows the f32 cancellation noise
    // of a large-t position reconstruction, so the DDA still enters
    // through a true outside chunk). The empty-grid AABB sentinel
    // (min > max) rejects here too. NaN lanes (origin exactly on a
    // face of a parallel axis) fail the compares → conservative
    // fall-through to the plain from-origin march.
    var t_ff: f32 = 0.0;
    // Ray t past which nothing of this grid can be hit (the box exit,
    // +1 world unit of the same backoff slack) — checked in the outer
    // loop so up-rays leave a tall-but-thin grid at its content top
    // instead of chunk-stepping to the chunk-AABB edge.
    var t_gone: f32 = 1e30;
    {
        // Voxel-granular in Z (vox_z_lo/hi: the grid's real solid
        // slice — a chz-spanning ship is ~70 voxels of hull inside a
        // 512-voxel chunk stack), chunk-granular in XY. The cutaway
        // clip narrows the top for free (`z < z_clip` renders as air;
        // the i32::MIN sentinel never wins the max).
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
        let t_a = (box_lo - ray_origin) / ray_dir;
        let t_b = (box_hi - ray_origin) / ray_dir;
        let t_lo = min(t_a, t_b);
        let t_hi = max(t_a, t_b);
        let t_in = max(max(t_lo.x, t_lo.y), t_lo.z);
        let t_out = min(min(t_hi.x, t_hi.y), t_hi.z);
        if (t_out < max(t_in, 0.0)) {
            return out; // nothing of this grid on the ray
        }
        if (t_out < 1e29) {
            t_gone = t_out + 1.0;
        }
        let ff = t_in - 1.0;
        if (ff > 1.0 && ff < 1e30) {
            t_ff = ff;
        }
    }

    var p_chunk = vec3<i32>(floor((ray_origin + ray_dir * t_ff) / chunk_dim));
    let step_chunk = vec3<i32>(sign(ray_dir));
    let t_delta_chunk = abs(chunk_dim / ray_dir);
    let next_boundary_chunk = vec3<f32>(
        select(f32(p_chunk.x), f32(p_chunk.x + 1), step_chunk.x > 0) * chunk_dim.x,
        select(f32(p_chunk.y), f32(p_chunk.y + 1), step_chunk.y > 0) * chunk_dim.y,
        select(f32(p_chunk.z), f32(p_chunk.z + 1), step_chunk.z > 0) * chunk_dim.z,
    );
    var t_max_chunk = shield_parallel(
        (next_boundary_chunk - ray_origin) / ray_dir,
        ray_dir,
    );

    var t_enter: f32 = t_ff;
    // Axis crossed to enter the current chunk (= the face normal of a
    // voxel that is already solid at the chunk-entry point). Seeds
    // `hit_axis` for the `iv==0` case so a surface flush with the chunk
    // boundary gets its real face axis, not a hardcoded z. Defaults to z
    // only for the first chunk (t_enter==0, ray starts inside it).
    var entry_axis: i32 = 2;

    // For `layers` only. A solid run continues across chunk borders.
    var prev_solid = false;
    var prev_mat = 0u;
    // The last cell's colour and material. Voxels without a colour of their
    // own share that of the one above, so the next one down has the same.
    var packed = 0u;
    var mat_id = 0u;
    var buried_column = NO_COLUMN; // of the last cell, if it had no colour

    let max_chunks = chunk_steps(u.max_outer_steps, ray_dir, vws);
    for (var step: u32 = 0u; step < max_chunks; step = step + 1u) {
        if (t_enter > best_t || t_enter > t_gone) {
            return out;
        }
        // GPU.13.0 — once the ray has left the occupied chunk-AABB
        // along its travel direction, no resident chunk lies ahead:
        // stop instead of stepping empty space to max_outer_steps.
        if (aabb_passed(aabb_mn, aabb_mx, p_chunk, step_chunk)) {
            return out;
        }
        let logical = slot_idx_of(pool_dims, p_chunk);
        let payload = chunk_payload(slot_base, chunk_occ_off, logical, p_chunk);
        if (payload >= 0) {
            let slot_id = u32(payload) & 0xfffffu;
            // GPU.11.1 — pick the mip for this chunk by entry distance.
            // Voxels are `vsize` world units; the chunk holds
            // `vsid>>mip` × `vsid>>mip` × `CHUNK_Z>>mip` of them.
            // SC — projected-size LOD: a voxel of world size `vws` at distance
            // `t` projects like a vws=1 voxel at `t/vws`, so a fine grid
            // (vws<1) coarsens sooner and a coarse grid (vws>1) stays fine
            // longer — matched screen detail. Shadows keep the unscaled
            // distance (coarsening a fine occluder could drop its shadow).
            // vws == 1 ⇒ identity.
            let mip = available_mip(g, u32(payload), pick_mip(t_enter / vws, mip_count));
            let vsize = f32(1u << mip) * vws; // SC.4 — world-unit voxel size
            let vsid_mip_u = vsid >> mip;
            let vsid_mip = i32(vsid_mip_u);
            let cz_mip = i32(CHUNK_Z >> mip);
            // CA.3 — clip plane in mip-cells, ceil(z_clip / 2^mip):
            // `(z_clip + (2^mip - 1)) >> mip`. Round UP so a coarse cell
            // straddling the plane is HIDDEN, not leaked as a ring past
            // the mip-0 radius (GPU_ZCLIP_MIP_BUG). IDENTICAL to the CPU
            // sampler's formula (the CA.3 parity gate pins the pair).
            let z_clip_mip = (z_clip + ((1 << mip) - 1)) >> mip;
            // OC.2 — focus plane in mip-cells, the same floor formula
            // as the CPU's `focus_z >> sampler.mip` (OC.2 parity gate).
            let cut_z_mip = cut_focus_z >> mip;
            // Skipping empty blocks can't change a hit.
            let maps = block_maps(g, slot_id, mip, mip_count);
            // PF.1 — solid-occupancy word base for this (slot, mip), hoisted
            // out of the inner loop (textured block first, solid after it),
            // plus a last-word cache: consecutive z-steps land in the same
            // 32-voxel occupancy word up to 32 times.
            let wpc = occ_words_per_col_for_mip(mip);
            let solid_col_base = mask_base(g, u32(payload), mip)
                + vsid_mip_u * vsid_mip_u * wpc;
            var occ_idx_cached: u32 = 0xffffffffu;
            var occ_word_cached: u32 = 0u;

            let entry_world = ray_origin + t_enter * ray_dir;
            let chunk_origin_world = vec3<f32>(p_chunk) * chunk_dim;
            let entry_in_chunk = entry_world - chunk_origin_world;
            var p_voxel = vec3<i32>(floor(entry_in_chunk / vsize));
            p_voxel = clamp(
                p_voxel,
                vec3<i32>(0),
                vec3<i32>(vsid_mip - 1, vsid_mip - 1, cz_mip - 1),
            );

            // Voxel boundaries are at integer-mip-coord * vsize.
            let next_voxel_world = vec3<f32>(
                select(f32(p_voxel.x), f32(p_voxel.x + 1), step_chunk.x > 0) * vsize
                    + chunk_origin_world.x,
                select(f32(p_voxel.y), f32(p_voxel.y + 1), step_chunk.y > 0) * vsize
                    + chunk_origin_world.y,
                select(f32(p_voxel.z), f32(p_voxel.z + 1), step_chunk.z > 0) * vsize
                    + chunk_origin_world.z,
            );
            var t_max_voxel = shield_parallel(
                (next_voxel_world - ray_origin) / ray_dir,
                ray_dir,
            );
            let t_delta_voxel = abs(vsize / ray_dir);
            var t_hit: f32 = t_enter;
            // Axis of the last voxel step = the hit face normal (for
            // side-shading). An iv==0 hit (solid at the chunk-entry point)
            // takes no inner step, so seed with the chunk-entry axis — the
            // face the ray crossed to enter this chunk. Surfaces hit after
            // any inner travel overwrite this with the real stepped axis.
            var hit_axis: i32 = entry_axis;

            for (var iv: u32 = 0u; iv < MAX_INNER_STEPS; iv = iv + 1u) {
                let gap = empty_gap(maps, p_voxel);
                if (gap > 0u) {
                    let jump = leave_block(gap, p_voxel, step_chunk, t_max_voxel, t_delta_voxel);
                    if (jump.t >= best_t) { return out; }
                    p_voxel = p_voxel + jump.steps * step_chunk;
                    t_max_voxel = advance_t_max(t_max_voxel, t_delta_voxel, jump.steps);
                    t_hit = jump.t;
                    hit_axis = jump.axis;
                    prev_solid = false;
                    if (any(p_voxel < vec3<i32>(0))
                        || any(p_voxel >= vec3<i32>(vsid_mip, vsid_mip, cz_mip))) { break; }
                    continue;
                }
                let z_u = u32(p_voxel.z);
                let widx = solid_col_base
                    + (u32(p_voxel.x) + u32(p_voxel.y) * vsid_mip_u) * wpc
                    + (z_u >> 5u);
                if (widx != occ_idx_cached) {
                    occ_idx_cached = widx;
                    occ_word_cached = occ_word(widx);
                }
                // CA.3 — cells above the cutaway plane (grid-local
                // absolute mip-z < z_clip_mip) read as air, resetting
                // `prev_solid` like real air so translucent runs
                // restart at the cut exactly as on the CPU.
                // OC.2 — keyhole hide rule (view cutout), decided per
                // CELL by its centre (whole cubes in or out — the CPU
                // rule verbatim): a cell above the focus plane whose
                // centre lies inside the tapered eye→focus cone
                // closer than the reveal distance reads as air too —
                // PRIMARY rays only; the shadow marches never take
                // this branch. The z compare is first and never-true
                // when the cutout is off (`i32::MIN` sentinel), so
                // the cone math stays off the disabled path.
                let cell_z_abs = p_chunk.z * cz_mip + p_voxel.z;
                let cell_occupied = (occ_word_cached & (1u << (z_u & 31u))) != 0u;
                var cut_hidden = false;
                // The occupancy bit gates the cone math (two sqrt) so
                // only actual solid cells pay it — never the far more
                // numerous marched air cells above the plane.
                if (!SUN_ONLY && cell_occupied && cell_z_abs < cut_z_mip) {
                    let pc = chunk_origin_world
                        + (vec3<f32>(p_voxel) + vec3<f32>(0.5)) * vsize;
                    let dv = pc - ray_origin;
                    let along = dot(dv, cut_axis);
                    if (along > 0.0) {
                        let d2 = dot(dv, dv);
                        let tan_c = sqrt(max(d2 - along * along, 0.0)) / along;
                        // Radial taper: full reveal inside the inner
                        // cone, linear to zero at the outer (hard edge
                        // when they coincide; the subnormal-free max
                        // keeps the degenerate division finite).
                        let s = clamp(
                            (u.cutout_a.y - tan_c)
                                / max(u.cutout_a.y - u.cutout_a.z, 1.17549435e-38),
                            0.0,
                            1.0,
                        );
                        // Column-hugging reveal (the CPU rule
                        // verbatim): reference = the nearest
                        // character-column point at the cell's own
                        // height — the plane z (feet, mip-0 voxels →
                        // world via vws) mirrored around the focus
                        // gives the column top (head).
                        let plane = f32(cut_focus_z) * vws;
                        let top = 2.0 * cut_focus_local.z - plane;
                        let rz = clamp(pc.z, min(top, plane), max(top, plane));
                        let dr = vec3<f32>(
                            cut_focus_local.x,
                            cut_focus_local.y,
                            rz,
                        ) - ray_origin;
                        let ref_dist = length(dr);
                        cut_hidden = sqrt(d2)
                            < max(ref_dist - u.cutout_a.x, 0.0) * s;
                    }
                }
                // FW.3 — fog-of-war verdict, priced only AFTER the cheap
                // clip/cutout gates (review perf #2): a cell the cutaway
                // or keyhole already discards never pays the deck scan +
                // mask reads. `Hide` cells read as air, so the marcher
                // continues past unseen geometry (same as a clipped cell);
                // `Show` carries dim/desaturate/dynamic into the shade.
                var fow = FowV(false, 1.0, 0.0, true);
                if (cell_occupied && cell_z_abs >= z_clip_mip && !cut_hidden) {
                    let cell_x_mip = p_chunk.x * i32(vsid_mip_u) + p_voxel.x;
                    let cell_y_mip = p_chunk.y * i32(vsid_mip_u) + p_voxel.y;
                    fow = fow_lookup(g, cell_x_mip, cell_y_mip, cell_z_abs, mip);
                }
                if (cell_z_abs >= z_clip_mip
                    && cell_occupied
                    && !cut_hidden
                    && !fow.hidden) {
                    if (t_hit >= best_t) {
                        return out;
                    }
                    let surface = Surface(hit_axis, p_voxel, chunk_origin_world, vsize, u32(payload), mip, fow);
                    var mm = Mat(1.0, 0u, 0.0, 0u);
                    if (layers) {
                        let column = widx - (z_u >> 5u);
                        let textured_word = occ_word(widx - vsid_mip_u * vsid_mip_u * wpc);
                        let textured = (textured_word & (1u << (z_u & 31u))) != 0u;
                        if (textured || !prev_solid || column != buried_column) {
                            packed = voxel_packed_in(g, u32(payload), mip, p_voxel);
                            mat_id = terrain_material_id(packed);
                        }
                        buried_column = select(column, NO_COLUMN, textured);
                        mm = materials_pal[mat_id];
                    }
                    if (mm.mode == 0u) {
                        out.hit = true;
                        out.t = t_hit;
                        out.surface = surface;
                        return out;
                    }
                    out.layer_t = min(out.layer_t, t_hit);
                    // Volumetric (Beer–Lambert): every cell adds opacity by the
                    // ray's path length inside it, in voxels. The others add
                    // one layer per run of solid cells or change of material.
                    if (mm.mode == 3u || !prev_solid || mat_id != prev_mat) {
                        var a = mm.alpha;
                        // A surface at the same distance hides the layer.
                        out.layer_end = t_hit * 1.000001 + 1e-30; // above 0 at 0
                        if (mm.mode == 3u) {
                            let t_exit = min(t_max_voxel.x, min(t_max_voxel.y, t_max_voxel.z));
                            out.layer_end = t_exit;
                            let path = max(min(t_exit, best_t) - t_hit, 0.0) / vsize;
                            a = 1.0 - pow(1.0 - a, path);
                        }
                        let lit = surface_color(g, ray_origin, ray_dir, world_dir, t_hit, surface, packed, mm);
                        out.rgb += out.trans * a * lit;
                        if (mm.mode != 2u) { // a glow hides nothing
                            out.trans *= 1.0 - a;
                            out.dim_t = t_hit;
                        }
                        prev_mat = mat_id;
                        if (out.trans < min_trans) {
                            out.t = t_hit;
                            return out;
                        }
                    }
                    prev_solid = true;
                } else {
                    prev_solid = false;
                }
                if (t_max_voxel.x < t_max_voxel.y && t_max_voxel.x < t_max_voxel.z) {
                    t_hit = t_max_voxel.x;
                    p_voxel.x = p_voxel.x + step_chunk.x;
                    t_max_voxel.x = t_max_voxel.x + t_delta_voxel.x;
                    hit_axis = 0;
                    if (p_voxel.x < 0 || p_voxel.x >= vsid_mip) {
                        break;
                    }
                } else if (t_max_voxel.y < t_max_voxel.z) {
                    t_hit = t_max_voxel.y;
                    p_voxel.y = p_voxel.y + step_chunk.y;
                    t_max_voxel.y = t_max_voxel.y + t_delta_voxel.y;
                    hit_axis = 1;
                    if (p_voxel.y < 0 || p_voxel.y >= vsid_mip) {
                        break;
                    }
                } else {
                    t_hit = t_max_voxel.z;
                    p_voxel.z = p_voxel.z + step_chunk.z;
                    t_max_voxel.z = t_max_voxel.z + t_delta_voxel.z;
                    hit_axis = 2;
                    if (p_voxel.z < 0 || p_voxel.z >= cz_mip) {
                        break;
                    }
                }
            }
        }

        // GPU.13.1 — over an empty chunk, climb the occupancy pyramid
        // to the highest level whose block is provably empty. Inside
        // that block the incremental steps below run WITHOUT the
        // per-chunk slot/occupancy reads (and the whole block costs
        // ONE outer step of the `max_outer_steps` budget). The block
        // test is pure integer (`p_chunk >> lvl` leaves `block_id`),
        // so occupied chunks are still entered through the exact same
        // incremental `t_max_chunk` sums — render output is
        // byte-identical, only the control flow over empty space
        // changes.
        var skip_lvl: u32 = 0u;
        if (payload < 0) { prev_solid = false; }
        if (payload < 0 && occ_levels > 0u) {
            loop {
                if (skip_lvl >= occ_levels) { break; }
                if (!chunk_block_empty(g, pool_dims, skip_lvl + 1u, p_chunk)) { break; }
                skip_lvl = skip_lvl + 1u;
            }
        }
        let block_id = p_chunk >> vec3<u32>(skip_lvl);

        // Advance at least one chunk; while a skip level is active,
        // keep stepping (read-free) until the ray leaves the block.
        // Bound: a 2^4 block crosses at most 3·16 boundaries; 64 is
        // a safe anti-hang guard.
        for (var sstep: u32 = 0u; sstep < 64u; sstep = sstep + 1u) {
            if (t_max_chunk.x < t_max_chunk.y && t_max_chunk.x < t_max_chunk.z) {
                t_enter = t_max_chunk.x;
                p_chunk.x = p_chunk.x + step_chunk.x;
                t_max_chunk.x = t_max_chunk.x + t_delta_chunk.x;
                entry_axis = 0;
            } else if (t_max_chunk.y < t_max_chunk.z) {
                t_enter = t_max_chunk.y;
                p_chunk.y = p_chunk.y + step_chunk.y;
                t_max_chunk.y = t_max_chunk.y + t_delta_chunk.y;
                entry_axis = 1;
            } else {
                t_enter = t_max_chunk.z;
                p_chunk.z = p_chunk.z + step_chunk.z;
                t_max_chunk.z = t_max_chunk.z + t_delta_chunk.z;
                entry_axis = 2;
            }
            if (skip_lvl == 0u) { break; }
            if (any((p_chunk >> vec3<u32>(skip_lvl)) != block_id)) { break; }
            if (t_enter > best_t) { break; }
        }
    }
    return out;
}

struct Layer { t: f32, rgb: vec3<f32>, trans: f32, dim_t: f32, grid: u32 };

// The layers of all grids on one ray, and the nearest opaque cell behind them.
struct Layers {
    best: GridHit,
    best_grid: u32,
    near: array<Layer, MAX_LAYERED_GRIDS>, // nearest first
    count: u32,
    solid_t: f32, // where the layers get too dense to see through
};

// Grids are ordered by their nearest layer, and each grid's layers blend as
// one. So the layers of two grids don't interleave: panes A, B, A blend as
// A, A, B.
fn march_layers(ray: vec2<f32>, world_dir: vec3<f32>) -> Layers {
    var out: Layers;
    out.best.t = T_INF;
    // The opaque cell can turn out to be in front of an earlier grid's
    // layers. Then march again, with its distance known.
    for (var pass_index = 0u; pass_index < 2u; pass_index = pass_index + 1u) {
        var layer_end = 0.0;
        out.count = 0u;
        out.solid_t = T_INF;
        for (var g: u32 = 0u; g < u.grid_count; g = g + 1u) {
            let hit = march_grid(g, grid_cameras[g].pos, grid_ray(g, ray), out.best.t, world_dir, true, MIN_TRANS);
            if (hit.hit && hit.t < out.best.t) {
                out.best = hit;
                out.best_grid = g;
            }
            if (hit.layer_t >= T_INF) { continue; }
            layer_end = max(layer_end, hit.layer_end);
            if (!hit.hit) { out.solid_t = min(out.solid_t, hit.t); }
            var layer = Layer(hit.layer_t, hit.rgb, hit.trans, hit.dim_t, g);
            for (var i: u32 = 0u; i < out.count; i = i + 1u) {
                if (layer.t < out.near[i].t) {
                    let farther = out.near[i];
                    out.near[i] = layer;
                    layer = farther;
                }
            }
            if (out.count < MAX_LAYERED_GRIDS) {
                out.near[out.count] = layer;
                out.count = out.count + 1u;
            } else {
                // Out of room: put the farthest one behind the last.
                let last = out.near[out.count - 1u];
                out.near[out.count - 1u] =
                    Layer(last.t, last.rgb + last.trans * layer.rgb, last.trans * layer.trans,
                          max(last.dim_t, layer.dim_t), last.grid);
            }
        }
        if (layer_end <= out.best.t) { break; }
    }
    // Layers of several grids can be too dense only together. March the grid
    // where that happens again, with the light that the nearer ones let through.
    var trans = 1.0;
    var dim_t = 0.0;
    for (var i: u32 = 0u; i < out.count; i = i + 1u) {
        let layer = out.near[i];
        dim_t = max(dim_t, layer.dim_t);
        if (trans * layer.trans < MIN_TRANS) {
            if (i > 0u) {
                let g = layer.grid;
                let hit = march_grid(g, grid_cameras[g].pos, grid_ray(g, ray), out.best.t, world_dir,
                                     true, MIN_TRANS / trans);
                // Grids without room of their own are not in this march. They
                // are too dense at the latest where the last layer starts.
                dim_t = select(dim_t, min(dim_t, hit.t), !hit.hit);
            }
            out.solid_t = min(out.solid_t, dim_t);
            break;
        }
        trans *= layer.trans;
    }
    return out;
}

// The pixel's unit ray in the frame of grid `g`.
fn grid_ray(g: u32, ray: vec2<f32>) -> vec3<f32> {
    let cam = grid_cameras[g];
    return normalize(cam.forward + ray.x * cam.right - ray.y * cam.down);
}

struct Cell { packed: u32, material: Mat };

fn fetch_cell(g: u32, at: GridHit) -> Cell {
    var cell = Cell(0u, Mat(1.0, 0u, 0.0, 0u));
    if (at.hit) {
        cell.packed = voxel_packed_in(g, at.surface.payload, at.surface.mip, at.surface.voxel);
        if (u.terrain_map_count != 0u) {
            cell.material = materials_pal[terrain_material_id(cell.packed)];
        }
    }
    return cell;
}

@compute @workgroup_size(8, 8)
fn render_scene(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.screen_size.x || gid.y >= u.screen_size.y) {
        return;
    }

    let ray = pixel_slope(gid.xy);
    // The world ray, valid even without grids. It samples the sky and fog.
    let world_dir = normalize(
        u.sky_cam.forward + ray.x * u.sky_cam.right - ray.y * u.sky_cam.down
    );

    // Most rays end at the first solid cell, even in scenes with glass. Fetch
    // its material after the march: neighbours hit on different iterations,
    // and in the loop they would wait for each other's fetches.
    var best: GridHit;
    best.t = T_INF;
    var best_grid = 0u;
    for (var g: u32 = 0u; g < u.grid_count; g = g + 1u) {
        let hit = march_grid(g, grid_cameras[g].pos, grid_ray(g, ray), best.t, world_dir, false, MIN_TRANS);
        if (hit.hit && hit.t < best.t) {
            best = hit;
            best_grid = g;
        }
    }
    var cell = fetch_cell(best_grid, best);

    var layers: Layers;
    if (LAYERED_MARCH && cell.material.mode != 0u) {
        layers = march_layers(ray, world_dir);
        best = layers.best;
        best_grid = layers.best_grid;
        cell = fetch_cell(best_grid, best);
    }

    // Light the cell after the marches for the same reason.
    var color: vec3<f32>;
    if (best.hit) {
        color = surface_color(best_grid, grid_cameras[best_grid].pos, grid_ray(best_grid, ray),
                              world_dir, best.t, best.surface, cell.packed, cell.material);
    } else {
        color = sky_color(world_dir);
    }
    var depth = best.t;
    if (LAYERED_MARCH && layers.count > 0u) {
        for (var i = layers.count; i > 0u; i = i - 1u) {
            let layer = layers.near[i - 1u];
            color = layer.rgb + layer.trans * color;
        }
        // Later passes test against this depth. Layers over the sky keep a
        // large finite one, and dense layers count as a surface.
        depth = min(min(depth, layers.solid_t), 1.0e29);
    }

    let pix_idx = gid.y * u.screen_size.x + gid.x;
    output[pix_idx] = pack4x8unorm(vec4<f32>(color, 1.0));
    if (u.write_depth != 0u) {
        depth_buffer[pix_idx] = bitcast<u32>(depth);
    }
}
