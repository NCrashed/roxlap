// GPU.10.1 — instanced KV6 sprites as DDA-marched voxel models.
//
// Each pixel finds its nearest opaque voxel across all sprite models and
// terrain. Only translucent layers in front of this surface contribute.

struct ModelMeta {
    occupancy_offset: u32,
    colors_offset: u32,
    color_offsets_offset: u32,
    occ_words_per_col: u32,
    dims: vec3<u32>,
    has_vox_materials: u32, // TV.3: 1 ⇒ use per-voxel `materials_vox`
    pivot: vec3<f32>,
    voxel_world_size: f32, // GPU.10.4 LOD: world size of one voxel
    occupied_min: vec3<u32>,
    occupied_max: vec3<u32>, // exclusive, original dims remain the storage strides
};
struct Instance {
    inv_rot0: vec4<f32>,
    inv_rot1: vec4<f32>,
    inv_rot2: vec4<f32>,
    pos: vec3<f32>,
    model_id: u32,
    material: u32,    // TV: id into the material palette
    alpha_mul: f32,   // TV: per-instance alpha multiplier (0..1)
    flags: u32,       // XS.4: shadow bits (4=NO_CAST, 5=NO_RECEIVE); 0 = both
    tint: u32,        // per-instance RGB tint, packed 0x00RRGGBB (white = no-op)
};
// TV: one global-palette material (binding 12). `mode` is the
// BlendMode discriminant: 0 = Opaque, 1 = AlphaBlend, 2 = Additive.
// EV — `emissive` is the pre-scaled full-bright factor (0.0 = none);
// an emissive voxel outranks both the lit and flat/kv6colmul paths
// (gated per hit on `u.has_emissive` so an emissive-free palette
// never touches the palette in the opaque marcher).
struct Mat {
    alpha: f32,
    mode: u32,
    emissive: f32,
    _pad: u32,
};
struct Uniform {
    cam_pos: vec3<f32>, _p0: f32,
    cam_right: vec3<f32>, _p1: f32,
    cam_down: vec3<f32>, _p2: f32,
    cam_forward: vec3<f32>, _p3: f32,
    fog_color: vec4<f32>, // rgb + fog_near in w
    screen_size: vec2<u32>,
    instance_count: u32,
    fog_far: f32,
    fov_y_rad: f32,
    tiles_x: u32,    // GPU.10.3 screen-tile grid width
    tile_size: u32,  // GPU.10.3 tile edge in pixels
    has_translucent: u32, // TV: 1 ⇒ run the accumulate path
    // ── DL.4 — dynamic lighting for sprites (world space) ──
    sun_dir: vec4<f32>,     // xyz = world dir TO sun
    sun_color: vec4<f32>,   // rgb + intensity in w
    ambient_color: vec4<f32>, // rgb ambient multiplier on albedo
    sun_flags: u32,         // bit0 sun enabled, bit2 dynamic lighting active
    point_light_count: u32,
    has_emissive: u32,      // EV: 1 ⇒ consult the material palette per opaque hit
    volume_distance: f32,
    // ── DL.6 — stylized lighting for sprites (cel + ramp + flat per voxel) ──
    shadow_tint: vec4<f32>, // rgb = cool unlit end of the sun ramp
    style_bands: u32,       // 0 = smooth; ≥1 = quantize + gradient-map
    // ── XS.4.2 — sprite-shadow (receive) ABI, mirroring scene_dda. The
    // shadowed shader variant's terrain occupancy march reads these. ──
    occ_num_pages: u32,
    occ_page_words: u32,
    grid_count: u32,
    max_outer_steps: u32,
    shadow_max_steps: u32,
    shadow_bias: f32,
    shadow_max_dist: f32,
    shadow_strength: f32,    // in_shadow = 1 - this
    _pad_xs0: u32,
    _pad_xs1: u32,
    _pad_xs2: u32,
    water: vec4<f32>,
    caustic_color: vec4<f32>,
    aerial: array<vec4<f32>, 6>,
};
// DL.4 — world-space point light (std430, 64 bytes — four vec4). Mirrors
// GpuPointLight. SL added the spot (cone) fields; `cos_outer == -1.0` marks
// an omnidirectional point light (the cone mask is skipped).
struct PointLight {
    pos: vec3<f32>,
    radius: f32,
    color: vec3<f32>,
    intensity: f32,
    spot_dir: vec3<f32>,
    cos_outer: f32,
    cos_inner: f32,
    casts_shadow: u32,
    _p0: u32,
    _p1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniform;
@group(0) @binding(1) var<storage, read> occupancy: array<u32>;
@group(0) @binding(2) var<storage, read> colors: array<u32>;
@group(0) @binding(3) var<storage, read> color_offsets: array<u32>;
@group(0) @binding(4) var<storage, read> models: array<ModelMeta>;
@group(0) @binding(5) var<storage, read> instances: array<Instance>;
@group(0) @binding(6) var<storage, read> depth_buffer: array<u32>;
// Framebuffer as a storage BUFFER (packed `rgba8unorm`), shared with
// the scene pass — see the note in `scene_dda.wgsl`.
@group(0) @binding(7) var<storage, read_write> output: array<u32>;
// GPU.10.3 — screen-tile binning: per-tile (offset,count) into the
// flat grouped index list, so each pixel loops only its tile's sprites.
@group(0) @binding(8) var<storage, read> tile_ranges: array<u32>;
@group(0) @binding(9) var<storage, read> tile_instances: array<u32>;
// Per-voxel surface-normal index, parallel to `colors`.
@group(0) @binding(10) var<storage, read> dirs: array<u32>;
// Per-visible-instance voxlap kv6colmul[256] tables: two u32 per u64
// entry (lanes 0|1, then 2|3), 512 u32 per instance, packed in the
// same order as `instances`. Indexed `colmul[inst*512u + dir*2u + n]`.
@group(0) @binding(11) var<storage, read> colmul: array<u32>;
// TV: global voxel-material palette (256 entries), indexed by an
// instance's `material` id (or a per-voxel id from `materials_vox`).
@group(0) @binding(12) var<storage, read> materials: array<Mat>;
// TV.3: per-voxel material id, parallel to `colors` (one u32 per voxel).
// Only read when the model's `has_vox_materials` is set.
@group(0) @binding(13) var<storage, read> materials_vox: array<u32>;
// DL.7 — world-space point lights for the sprite pass. (Binding 14 was the
// voxlap univec normal table; dropped — sprite lighting uses the DDA hit-face
// normal now, like terrain + CPU, for robustness + the flat-per-voxel look.)
@group(0) @binding(15) var<storage, read> point_lights: array<PointLight>;

// ── XS.4.2 — sprites RECEIVE terrain shadows. This stub keeps GPU sprites
// unshadowed (the default / capability-fallback path). On sprite-shadow-capable
// devices the renderer SPLICES sprite_terrain_shadow.wgsl over the whole marker
// block below (terrain occupancy bindings 16..23 + the real cross-grid
// marcher), so shade_sprite_lit's call to shadow_occluded_world becomes a real
// terrain shadow test. The splice keys on the marker comment lines, so they
// must appear ONLY here (not in prose). ──
//XS4_STUB_BEGIN
fn shadow_occluded_world(origin_w: vec3<f32>, dir_w: vec3<f32>, max_t: f32) -> bool {
    return false;
}
//XS4_STUB_END

fn model_solid(m: ModelMeta, p: vec3<i32>) -> bool {
    let col = u32(p.x) + u32(p.y) * m.dims.x;
    let base = m.occupancy_offset + col * m.occ_words_per_col;
    let zw = u32(p.z) >> 5u;
    let zb = u32(p.z) & 31u;
    return (occupancy[base + zw] & (1u << zb)) != 0u;
}

// Resolve the voxel at `p`, then shade it with this instance's
// kv6colmul table indexed by the voxel's surface normal — the same
// per-channel `_mm_mulhi_epu16` modulation the CPU rasteriser applies
// (voxlap `drawboundcubesse`): `out[c] = min(255, (rgb[c] * mul[c]) >> 8)`.
// Returns linear-ish 0..1 RGB (the marcher composites + fogs afterward).
// Flat index of voxel `p` into the shared `colors`/`dirs`/`materials_vox`
// arrays (popcount-rank within the column + the model's base offset).
fn voxel_index(m: ModelMeta, p: vec3<i32>) -> u32 {
    let col = u32(p.x) + u32(p.y) * m.dims.x;
    let base = m.occupancy_offset + col * m.occ_words_per_col;
    let zw = u32(p.z) >> 5u;
    let zb = u32(p.z) & 31u;
    var rank: u32 = 0u;
    for (var w: u32 = 0u; w < zw; w = w + 1u) {
        rank = rank + countOneBits(occupancy[base + w]);
    }
    var mask: u32 = 0u;
    if (zb > 0u) { mask = (1u << zb) - 1u; }
    rank = rank + countOneBits(occupancy[base + zw] & mask);
    let local_off = color_offsets[m.color_offsets_offset + col];
    return m.colors_offset + local_off + rank;
}

// TV.3: the material id for voxel `p` — per-voxel when the model has them,
// else the instance's uniform material.
fn voxel_material(m: ModelMeta, vidx: u32, inst_material: u32) -> u32 {
    if (m.has_vox_materials == 1u) {
        return materials_vox[vidx] & 0xffu;
    }
    return inst_material;
}

// PF.3 — takes the pre-computed `vidx` (`voxel_index` is a popcount rank
// scan): the hit sites compute it exactly once and share it with the
// material lookup / lit path.
fn model_color(m: ModelMeta, vidx: u32, inst_idx: u32) -> vec3<f32> {
    let packed = colors[vidx];
    let dir = dirs[vidx] & 0xffu;

    // kv6colmul[dir] for this instance: lanes (B,G) in lo, (R,A) in hi.
    let cbase = inst_idx * 512u + dir * 2u;
    let lo = colmul[cbase];
    let hi = colmul[cbase + 1u];
    let r = min(255u, (((packed >> 16u) & 0xffu) * (hi & 0xffffu)) >> 8u);
    let g = min(255u, (((packed >> 8u) & 0xffu) * (lo >> 16u)) >> 8u);
    let b = min(255u, ((packed & 0xffu) * (lo & 0xffffu)) >> 8u);
    return vec3<f32>(f32(r), f32(g), f32(b)) / 255.0;
}

// Per-instance RGB tint: multiply a 0..1 colour by `tint`'s channels
// (0x00RRGGBB / 255). White (0x00FFFFFF) is a no-op. Mirrors the CPU
// `tint_packed`.
fn apply_tint(c: vec3<f32>, tint: u32) -> vec3<f32> {
    let t = vec3<f32>(
        f32((tint >> 16u) & 0xffu),
        f32((tint >> 8u) & 0xffu),
        f32(tint & 0xffu),
    ) / 255.0;
    return c * t;
}

// Inverse of a non-singular matrix (the cull drops singular sprites).
fn inverse3(a: mat3x3<f32>) -> mat3x3<f32> {
    let r0 = cross(a[1], a[2]);
    let r1 = cross(a[2], a[0]);
    let r2 = cross(a[0], a[1]);
    return transpose(mat3x3<f32>(r0, r1, r2)) * (1.0 / dot(a[0], r0));
}

// DL.4/DL.6/DL.7 — dynamic-lighting shade for an opaque sprite voxel: raw
// albedo × (ambient + sun + point lights), using the DDA hit-FACE normal
// (`n_model`, model-local) rotated to world. Two looks, matching the terrain:
// **smooth** (`style_bands == 0`) and **stylized** (`≥ 1`): the sun key +
// point factors quantize (cel) and the banded sun key gradient-maps
// `shadow_tint` (cool) → sun colour (warm), sampled **flat per voxel** (at the
// world voxel centre). No kv6colmul in this path and no sprite shadows
// (deferred). Used only when `sun_flags` bit 2 is set; else the marcher keeps
// `model_color` (flat / kv6colmul), unchanged.
// PF.3 — `vidx` is pre-computed by the hit site (single rank scan per hit).
fn shade_sprite_lit(m: ModelMeta, vidx: u32, p: vec3<i32>, inst: Instance, ray_dir: vec3<f32>, t_hit: f32, n_model: vec3<f32>) -> vec3<f32> {
    let packed = colors[vidx];
    let albedo = vec3<f32>(
        f32((packed >> 16u) & 0xffu),
        f32((packed >> 8u) & 0xffu),
        f32(packed & 0xffu),
    ) / 255.0;
    // BB.2b — per-instance billboard lighting mode (flags bits 6/7).
    //   both bits = full-bright (emissive); bit7 = ambient-only; bit6 = world-up.
    let lm_world_up = (inst.flags & 64u) != 0u;
    let lm_ambient = (inst.flags & 128u) != 0u;
    if (lm_ambient) {
        if (lm_world_up) {
            return albedo; // full-bright: the colour at full intensity
        }
        return albedo * u.ambient_color.rgb; // ambient-only flat cutout
    }
    // Surface normal from the DDA hit FACE (model-local), rotated to world.
    // `inv` is world→model and may carry the sprite's scale, so points use
    // its real inverse and normals its transpose, renormalised. The face
    // normal is robust (no dependence on the model's per-voxel `dir` table,
    // which procedural/clip kv6 may not populate) and matches the terrain +
    // CPU paths — flat per voxel-face (the retro look).
    let inv = mat3x3<f32>(inst.inv_rot0.xyz, inst.inv_rot1.xyz, inst.inv_rot2.xyz);
    let m2w = inverse3(inv);
    var n_world = normalize(transpose(inv) * n_model);
    // World-up (bit6 only): a fixed normal so a camera-facing billboard's
    // shading doesn't track the camera as it orbits.
    if (lm_world_up) {
        n_world = vec3<f32>(0.0, 0.0, -1.0);
    }
    let styled = u.style_bands > 0u;

    // Sample point for point lights: world voxel centre (flat per voxel) when
    // stylized; the per-pixel hit otherwise. Model voxel centre → world via
    // `inst.pos + m2w * ((centre - pivot) * voxel_world_size)`.
    let hit_world = u.cam_pos + t_hit * ray_dir;
    let vox_center = inst.pos + m2w * ((vec3<f32>(p) + vec3<f32>(0.5) - m.pivot) * m.voxel_world_size);
    let sample = select(hit_world, vox_center, styled);

    // XS.4.2 — this sprite receives shadows unless flagged NO_SHADOW_RECEIVE
    // (bit5). The shadow ray is world-space (sprites are world-space); biased
    // off the surface to avoid acne. `shadow_occluded_world` is the real
    // terrain march on capable devices, else the stub (always unshadowed).
    let recv = !SIMPLE_MARCH && (inst.flags & 32u) == 0u;
    // The bias is in voxels, so scale it by this voxel's world size.
    let voxel_size = length(m2w * n_model) * m.voxel_world_size;
    let shadow_origin_w = sample + n_world * (u.shadow_bias * voxel_size);
    let in_shadow = 1.0 - u.shadow_strength;

    // Sun key (0..1): N·L × shadow factor.
    var sun_key = 0.0;
    if ((u.sun_flags & 1u) != 0u) {
        let ndl = max(0.0, dot(n_world, u.sun_dir.xyz));
        if (ndl > 0.0) {
            var sh = 1.0;
            if (recv && (u.sun_flags & 2u) != 0u
                && shadow_occluded_world(shadow_origin_w, u.sun_dir.xyz, u.shadow_max_dist)) {
                sh = in_shadow;
            }
            sun_key = ndl * sh;
        }
    }

    var lit: vec3<f32>;
    if (styled) {
        let key = cel_band(sun_key, u.style_bands);
        let warm = u.sun_color.rgb * u.sun_color.w;
        lit = albedo * mix(u.shadow_tint.rgb, warm, key);
    } else {
        lit = albedo * u.ambient_color.rgb + albedo * u.sun_color.rgb * u.sun_color.w * sun_key;
    }
    if (u.caustic_color.w > 0.0) {
        lit += caustic_light(sample, n_world.z / max(length(n_world), 1e-6),
                              albedo, u.water, u.caustic_color.rgb);
    }

    for (var i: u32 = 0u; i < u.point_light_count; i = i + 1u) {
        // PF.3 (G5) — cheap radius reject first: read only pos+radius (16 B,
        // not the whole 64-B light), squared-distance compare (no sqrt).
        let lpos = point_lights[i].pos;
        let lrad = point_lights[i].radius;
        let d3 = lpos - sample;
        let d2 = dot(d3, d3);
        if (d2 < lrad * lrad && d2 > 1e-8) {
            let pl = point_lights[i];
            let dist = sqrt(d2);
            let l = d3 / dist;
            let ndl = max(0.0, dot(n_world, l));
            // SL — spot cone mask (1.0 for a pure point light); computed
            // before the shadow march so an off-cone spot skips it.
            let cone = spot_cone(l, pl.spot_dir, pl.cos_inner, pl.cos_outer);
            if (ndl > 0.0 && cone > 0.0) {
                var sh = 1.0;
                if (recv && pl.casts_shadow != 0u) {
                    // PF.3 — `origin + t·(to_light/dist)` lands exactly on the
                    // light at `t == dist`, so `dist` replaces the old
                    // `length(to_light)` (one sqrt saved per caster).
                    let to_light = lpos - shadow_origin_w;
                    if (shadow_occluded_world(shadow_origin_w, to_light / dist, dist)) {
                        sh = in_shadow;
                    }
                }
                var f = ndl * point_falloff(dist, lrad) * cone * sh;
                if (styled) { f = cel_band(f, u.style_bands); }
                lit = lit + albedo * pl.color * pl.intensity * f;
            }
        }
    }
    return lit;
}

// Both passes use the same DDA, including the entry face and tie breaks.
// The first pass finds an opaque surface even behind glass in the same
// model. The second composites only layers closer than the global cutoff.
struct SpriteRay {
    rgb: vec3<f32>,
    trans: f32,
    opaque_t: f32,
    layer_t: f32,
};
fn march_instance(inst: Instance, inst_idx: u32, ray_dir: vec3<f32>, limit: f32, layers: bool) -> SpriteRay {
    var res = SpriteRay(vec3<f32>(0.0), 1.0, limit, limit);
    let m = models[inst.model_id];
    let inv = mat3x3<f32>(inst.inv_rot0.xyz, inst.inv_rot1.xyz, inst.inv_rot2.xyz);
    // Scale both origin and direction so t stays in world units at any LOD.
    let s = m.voxel_world_size;
    let o = inv * (u.cam_pos - inst.pos) / s + m.pivot;
    let d = inv * ray_dir / s;
    // Local ray length per `t` unit — converts a cell's `t` span to its path
    // length in voxel units for the Volumetric Beer–Lambert weight.
    let d_len = length(d);

    let interval = sprite_interval(o, d, m.occupied_min, m.occupied_max);
    let inv_d = interval.inv_d;
    let tlo = interval.near;
    let t_enter = interval.enter;
    if (interval.exit < t_enter || t_enter >= limit) { return res; }

    let entry = o + t_enter * d;
    let lower = vec3<i32>(m.occupied_min);
    let upper = vec3<i32>(m.occupied_max);
    var p = clamp(vec3<i32>(floor(entry)), lower, upper - vec3<i32>(1));
    let step = vec3<i32>(sign(d));
    let t_delta = abs(inv_d);
    let next_b = vec3<f32>(
        select(f32(p.x), f32(p.x + 1), step.x > 0),
        select(f32(p.y), f32(p.y + 1), step.y > 0),
        select(f32(p.z), f32(p.z + 1), step.z > 0),
    );
    var t_max = shield_parallel((next_b - o) * inv_d, d);
    var t_hit = t_enter;
    let max_steps = m.dims.x + m.dims.y + m.dims.z + 3u;
    // Seed the lit face normal with the AABB entry axis.
    var hit_axis: i32 = 2;
    if (tlo.x > tlo.y && tlo.x > tlo.z) {
        hit_axis = 0;
    } else if (tlo.y > tlo.z) {
        hit_axis = 1;
    }

    var prev_solid = false;
    var prev_mat = 0u;

    for (var i: u32 = 0u; i < max_steps; i = i + 1u) {
        if (t_hit >= limit) { break; }
        let solid_here = model_solid(m, p);
        if (solid_here) {
            let vidx = voxel_index(m, p);
            // A plain opaque palette needs no material lookup.
            var mat_id = 0u;
            var mm: Mat;
            if (u.has_translucent != 0u || u.has_emissive != 0u) {
                mat_id = voxel_material(m, vidx, inst.material);
                mm = materials[mat_id];
            }
            if (!layers && mm.mode != 0u) {
                res.layer_t = min(res.layer_t, t_hit);
                // Only a per-voxel map can hide an opaque hit farther in.
                if (m.has_vox_materials == 0u) { break; }
            } else {
                if (layers && mm.mode == 0u) { break; }
                var lc: vec3<f32>;
                if (mm.emissive > 0.0) {
                    let packed = colors[vidx];
                    let albedo = vec3<f32>(
                        f32((packed >> 16u) & 0xffu),
                        f32((packed >> 8u) & 0xffu),
                        f32(packed & 0xffu),
                    ) / 255.0;
                    lc = min(albedo * mm.emissive, vec3<f32>(1.0));
                } else if ((u.sun_flags & 4u) != 0u) {
                    var n_model = vec3<f32>(0.0);
                    if (hit_axis == 0) { n_model.x = -f32(step.x); }
                    else if (hit_axis == 1) { n_model.y = -f32(step.y); }
                    else { n_model.z = -f32(step.z); }
                    lc = shade_sprite_lit(m, vidx, p, inst, ray_dir, t_hit, n_model);
                } else {
                    lc = model_color(m, vidx, inst_idx);
                }
                lc = apply_tint(lc, inst.tint);
                if (!layers) {
                    res.opaque_t = t_hit;
                    res.rgb = lc;
                    break;
                }
                let a = clamp(mm.alpha * inst.alpha_mul, 0.0, 1.0);
                if (mm.mode == 3u) {
                    // Volumetric (Beer–Lambert): per-cell opacity weighted by the
                    // ray's path length (voxel units) through this voxel; occludes.
                    let t_exit = min(t_max.x, min(t_max.y, t_max.z));
                    let seg_len = max(min(t_exit, limit) - t_hit, 0.0) * d_len;
                    let eff_a = 1.0 - pow(1.0 - a, seg_len);
                    res.rgb = res.rgb + res.trans * eff_a * lc;
                    res.trans = res.trans * (1.0 - eff_a);
                    prev_mat = mat_id;
                    if (res.trans < (1.0 / 256.0)) { break; }
                } else if (!prev_solid || mat_id != prev_mat) {
                    res.rgb = res.rgb + res.trans * a * lc;
                    if (mm.mode != 2u) { // AlphaBlend occludes; Additive does not.
                        res.trans = res.trans * (1.0 - a);
                    }
                    prev_mat = mat_id;
                    if (res.trans < (1.0 / 256.0)) { break; }
                }
            }
        }
        prev_solid = solid_here;
        if (t_max.x < t_max.y && t_max.x < t_max.z) {
            t_hit = t_max.x; p.x = p.x + step.x; t_max.x = t_max.x + t_delta.x;
            hit_axis = 0;
            if (p.x < lower.x || p.x >= upper.x) { break; }
        } else if (t_max.y < t_max.z) {
            t_hit = t_max.y; p.y = p.y + step.y; t_max.y = t_max.y + t_delta.y;
            hit_axis = 1;
            if (p.y < lower.y || p.y >= upper.y) { break; }
        } else {
            t_hit = t_max.z; p.z = p.z + step.z; t_max.z = t_max.z + t_delta.z;
            hit_axis = 2;
            if (p.z < lower.z || p.z >= upper.z) { break; }
        }
    }
    return res;
}

// Alpha is otherwise always 1. Carry the opaque sprite distance to the
// scattering pass here, leaving terrain depth intact for picking and lines.
fn sprite_depth_alpha(t: f32) -> f32 {
    if (u.volume_distance <= 0.0) { return 1.0; }
    return min(t / u.volume_distance, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn march(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.screen_size.x || gid.y >= u.screen_size.y) { return; }
    let pix = gid.y * u.screen_size.x + gid.x;

    let aspect = f32(u.screen_size.x) / f32(u.screen_size.y);
    let half_h = tan(u.fov_y_rad * 0.5);
    let half_w = half_h * aspect;
    let ndc_x = (f32(gid.x) + 0.5) / f32(u.screen_size.x) * 2.0 - 1.0;
    let ndc_y_top = 1.0 - (f32(gid.y) + 0.5) / f32(u.screen_size.y) * 2.0;
    let ray_dir = normalize(
        u.cam_forward + ndc_x * half_w * u.cam_right - ndc_y_top * half_h * u.cam_down
    );

    // GPU.10.3 — loop only the instances binned to this pixel's tile.
    let tile = (gid.y / u.tile_size) * u.tiles_x + (gid.x / u.tile_size);
    let offset = tile_ranges[2u * tile];
    let count = tile_ranges[2u * tile + 1u];

    // A material map does not make the entire model translucent. Resolve
    // colour and depth together, independent of the order in the tile.
    let terrain_t = bitcast<f32>(depth_buffer[pix]);
    var best_t = terrain_t;
    var best_color = vec3<f32>(0.0);
    var layer_t = terrain_t;
    for (var k: u32 = 0u; k < count; k = k + 1u) {
        let idx = tile_instances[offset + k];
        let h = march_instance(instances[idx], idx, ray_dir, best_t, false);
        layer_t = min(layer_t, h.layer_t);
        if (h.opaque_t < best_t) {
            best_t = h.opaque_t;
            best_color = h.rgb;
        }
    }

    let opaque = best_t < terrain_t;
    if (!opaque && layer_t >= best_t) { return; }
    var comp: vec3<f32>;
    if (opaque) {
        comp = apply_fog(best_color, best_t, ray_dir, u.cam_pos.z);
    } else {
        comp = unpack4x8unorm(output[pix]).rgb;
    }

    // Skip the second sweep for opaque pixels, including glass hidden
    // behind a nearer surface. Overlapping translucent models still blend
    // in tile order, but none can overwrite a nearer opaque voxel.
    if (layer_t < best_t) {
        for (var k: u32 = 0u; k < count; k = k + 1u) {
            let idx = tile_instances[offset + k];
            let inst = instances[idx];
            if (models[inst.model_id].has_vox_materials != 0u || materials[inst.material].mode != 0u) {
                let lyr = march_instance(inst, idx, ray_dir, best_t, true);
                comp = lyr.rgb + lyr.trans * comp;
            }
        }
    }

    // Transparent-only pixels leave the terrain depth to the volume pass.
    let opaque_t = select(u.volume_distance, best_t, opaque);
    output[pix] = pack4x8unorm(vec4<f32>(comp, sprite_depth_alpha(opaque_t)));
}
