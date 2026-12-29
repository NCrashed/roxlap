// Draws KV6 sprites as marched voxel models.
//
// Each pixel finds its nearest opaque voxel across all sprite models and
// terrain. Only translucent layers in front of this surface contribute.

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
    mip_scan_dist: f32,
    _pad_xs1: u32,
    _pad_xs2: u32,
    water: vec4<f32>,
    caustic_color: vec4<f32>,
    aerial: array<vec4<f32>, 6>,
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
// Point lights in world space.
@group(0) @binding(15) var<storage, read> point_lights: array<PointLight>;

// Sprites receive terrain shadows. On devices with enough storage buffers
// `sprite_terrain_shadow.wgsl` replaces this stub.
//XS4_STUB_BEGIN
fn shadow_occluded_world(origin_w: vec3<f32>, dir_w: vec3<f32>, max_t: f32) -> bool {
    return false;
}
//XS4_STUB_END

fn model_solid(m: ModelMeta, p: vec3<i32>) -> bool {
    return (occupancy[model_word(m, p)] & (1u << (u32(p.z) & 31u))) != 0u;
}

// Index of voxel `p` in `colors`, `dirs` and `materials_vox`: they hold only
// solid voxels, so it takes counting the ones above it in the column.
fn voxel_index(m: ModelMeta, p: vec3<i32>) -> u32 {
    let word = model_word(m, p);
    var rank = countOneBits(occupancy[word] & ((1u << (u32(p.z) & 31u)) - 1u));
    for (var w = word - (u32(p.z) >> 5u); w < word; w++) {
        rank += countOneBits(occupancy[w]);
    }
    let col = u32(p.x) + u32(p.y) * m.dims.x;
    return m.colors_offset + color_offsets[m.color_offsets_offset + col] + rank;
}

// A voxel's own material if the model has them, or the instance's.
fn voxel_material(m: ModelMeta, vidx: u32, inst_material: u32) -> u32 {
    if (m.has_vox_materials == 1u) {
        return materials_vox[vidx] & 0xffu;
    }
    return inst_material;
}

// The voxel's colour without dynamic lights: scaled by the instance's voxlap
// table for its normal, the way the CPU does (`(rgb * mul) >> 8`).
fn model_color(m: ModelMeta, vidx: u32, inst_idx: u32) -> vec3<f32> {
    let packed = colors[vidx];
    let dir = dirs[vidx] & 0xffu;

    // Lanes (B, G) in `lo` and (R, A) in `hi`.
    let cbase = inst_idx * 512u + dir * 2u;
    let lo = colmul[cbase];
    let hi = colmul[cbase + 1u];
    let r = min(255u, (((packed >> 16u) & 0xffu) * (hi & 0xffffu)) >> 8u);
    let g = min(255u, (((packed >> 8u) & 0xffu) * (lo >> 16u)) >> 8u);
    let b = min(255u, ((packed & 0xffu) * (lo & 0xffffu)) >> 8u);
    return vec3<f32>(f32(r), f32(g), f32(b)) / 255.0;
}

// Inverse of a non-singular matrix (the cull drops singular sprites).
fn inverse3(a: mat3x3<f32>) -> mat3x3<f32> {
    let r0 = cross(a[1], a[2]);
    let r1 = cross(a[2], a[0]);
    let r2 = cross(a[0], a[1]);
    return transpose(mat3x3<f32>(r0, r1, r2)) * (1.0 / dot(a[0], r0));
}

// Light an opaque voxel: ambient, sun and point lights. The normal is that of
// the hit face, as for terrain, since generated models often have no normal
// table. With `style_bands`, light comes in steps, from `shadow_tint` to the
// sun's colour, and is constant across a voxel.
fn shade_sprite_lit(m: ModelMeta, vidx: u32, p: vec3<i32>, inst: Instance, ray_dir: vec3<f32>, t_hit: f32, n_model: vec3<f32>) -> vec3<f32> {
    let albedo = channels(colors[vidx]) / 255.0;
    let lm_world_up = (inst.flags & 64u) != 0u;
    let lm_ambient = (inst.flags & 128u) != 0u;
    if (lm_ambient) {
        if (lm_world_up) {
            return albedo; // full-bright: the colour at full intensity
        }
        return albedo * u.ambient_color.rgb; // ambient-only flat cutout
    }
    // `inv` may be scaled: points go to world through its inverse, normals
    // through its transpose, renormalised.
    let inv = world_to_model(inst);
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

// The colour of a visible voxel before fog.
fn sprite_color(inst: Instance, inst_idx: u32, m: ModelMeta, vidx: u32, mm: Mat,
                cell: vec3<i32>, normal: vec3<f32>, t: f32, ray_dir: vec3<f32>) -> vec3<f32> {
    var c: vec3<f32>;
    if (mm.emissive > 0.0) {
        let albedo = channels(colors[vidx]) / 255.0;
        c = min(albedo * mm.emissive, vec3<f32>(1.0));
    } else if ((u.sun_flags & 4u) != 0u) {
        c = shade_sprite_lit(m, vidx, cell, inst, ray_dir, t, normal);
    } else {
        c = model_color(m, vidx, inst_idx);
    }
    return c * (channels(inst.tint) / 255.0);
}

// The nearest solid voxel, or with `layers` the nearest opaque one and the
// translucent layers before it.
struct SpriteHit {
    hit: bool,
    t: f32,
    inst_idx: u32,
    cell: vec3<i32>,
    normal: vec3<f32>, // of the face, in the model's frame
    rgb: vec3<f32>,
    trans: f32,
    layer_end: f32, // 0 without layers
};

fn march_instance(inst_idx: u32, ray_dir: vec3<f32>, limit: f32, layers: bool) -> SpriteHit {
    var res: SpriteHit;
    res.t = limit;
    res.inst_idx = inst_idx;
    res.trans = 1.0;
    let inst = instances[inst_idx];
    let m = models[inst.model_id];
    var r = model_ray(inst, m, u.cam_pos, ray_dir, limit);
    if (!r.hits_box) { return res; }
    let voxels_per_t = length(r.dir);

    var prev_solid = false;
    var prev_mat = 0u;

    for (var i: u32 = 0u; i < model_steps(m); i++) {
        if (r.t >= limit) { break; }
        let solid_here = model_solid(m, r.cell);
        if (solid_here) {
            let normal = select(vec3<f32>(0.0), -vec3<f32>(r.step),
                                vec3<i32>(r.axis) == vec3<i32>(0, 1, 2));
            var vidx = 0u;
            var mat_id = 0u;
            var mm = Mat(1.0, 0u, 0.0, 0u);
            if (layers) {
                vidx = voxel_index(m, r.cell);
                mat_id = voxel_material(m, vidx, inst.material);
                mm = materials[mat_id];
            }
            if (mm.mode == 0u) {
                res.hit = true;
                res.t = r.t;
                res.cell = r.cell;
                res.normal = normal;
                break;
            }
            // Layers behind dense ones don't show, but an opaque voxel there
            // still ends the volumetric light.
            if (res.trans >= 1.0 / 256.0 && (mm.mode == 3u || !prev_solid || mat_id != prev_mat)) {
                var a = clamp(mm.alpha * inst.alpha_mul, 0.0, 1.0);
                // A surface at the same distance hides the layer.
                res.layer_end = r.t * 1.000001 + 1e-30; // above 0 at 0
                if (mm.mode == 3u) {
                    // Volumetric (Beer-Lambert): opacity grows with the ray's
                    // path through the voxel, in voxels.
                    let t_exit = min(r.t_max.x, min(r.t_max.y, r.t_max.z));
                    res.layer_end = t_exit;
                    a = 1.0 - pow(1.0 - a, max(min(t_exit, limit) - r.t, 0.0) * voxels_per_t);
                }
                var color = sprite_color(inst, inst_idx, m, vidx, mm, r.cell, normal, r.t, ray_dir);
                // A volume has no depth write. Its contribution must fade
                // into the same air as the opaque surface behind it.
                if (mm.mode == 3u) {
                    color = apply_fog(color, r.t, ray_dir, u.cam_pos.z);
                }
                res.rgb += res.trans * a * color;
                if (mm.mode != 2u) { res.trans *= 1.0 - a; } // a glow hides nothing
                prev_mat = mat_id;
            }
        }
        prev_solid = solid_here;
        if (!model_step(&r)) { break; }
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

    let slope = pixel_slope(gid.xy);
    let ray_dir = normalize(
        u.cam_forward + slope.x * u.cam_right - slope.y * u.cam_down
    );

    // GPU.10.3 — loop only the instances binned to this pixel's tile.
    let tile = (gid.y / u.tile_size) * u.tiles_x + (gid.x / u.tile_size);
    let offset = tile_ranges[2u * tile];
    let count = tile_ranges[2u * tile + 1u];

    // Find the nearest voxel of all sprites, and light only that one. Unless
    // it is translucent, nothing is in front of it.
    let terrain_t = bitcast<f32>(depth_buffer[pix]);
    var best: SpriteHit;
    best.t = terrain_t;
    for (var k: u32 = 0u; k < count; k = k + 1u) {
        let h = march_instance(tile_instances[offset + k], ray_dir, best.t, false);
        if (h.hit) { best = h; }
    }
    if (!best.hit) { return; }

    var inst = instances[best.inst_idx];
    var m = models[inst.model_id];
    var vidx = voxel_index(m, best.cell);
    var mm = Mat(1.0, 0u, 0.0, 0u);
    if (u.has_translucent != 0u || u.has_emissive != 0u) {
        mm = materials[voxel_material(m, vidx, inst.material)];
    }

    // Sprites blend in the order of the tile, whatever their distance.
    var layers = vec3<f32>(0.0);
    var trans = 1.0;
    if (mm.mode != 0u) {
        best.hit = false;
        best.t = terrain_t;
        // An opaque voxel can turn out to be in front of an earlier sprite's
        // layers. Then march again, with its distance known.
        for (var attempt = 0u; attempt < 2u; attempt++) {
            var layer_end = 0.0;
            layers = vec3<f32>(0.0);
            trans = 1.0;
            for (var k: u32 = 0u; k < count; k = k + 1u) {
                let h = march_instance(tile_instances[offset + k], ray_dir, best.t, true);
                layers = h.rgb + h.trans * layers;
                trans *= h.trans;
                layer_end = max(layer_end, h.layer_end);
                if (h.hit) { best = h; }
            }
            if (layer_end <= best.t) { break; }
        }
        if (best.hit) {
            inst = instances[best.inst_idx];
            m = models[inst.model_id];
            vidx = voxel_index(m, best.cell);
            mm = materials[voxel_material(m, vidx, inst.material)];
        }
    }

    let opaque = best.hit;
    var comp: vec3<f32>;
    if (opaque) {
        let color = sprite_color(inst, best.inst_idx, m, vidx, mm, best.cell, best.normal, best.t, ray_dir);
        comp = apply_fog(color, best.t, ray_dir, u.cam_pos.z);
    } else {
        comp = unpack4x8unorm(output[pix]).rgb;
    }
    comp = layers + trans * comp;

    // Transparent-only pixels leave the terrain depth to the volume pass.
    let opaque_t = select(u.volume_distance, best.t, opaque);
    output[pix] = pack4x8unorm(vec4<f32>(comp, sprite_depth_alpha(opaque_t)));
}
