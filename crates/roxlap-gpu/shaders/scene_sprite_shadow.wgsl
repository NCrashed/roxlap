// XS.4.3 — sprite-cast shadow march for the scene pass (sprites CAST onto
// terrain). SNIPPET, not a standalone module: the renderer splices it into
// `scene_dda.wgsl` (replacing the `sprites_occlude` stub) only on
// sprite-shadow-capable devices, so it relies on that shader's `u` uniform and
// `shield_parallel`. It binds the sprite registry's instances / model meta /
// occupancy (bindings 19..21) and
// walks a world-space BVH in binding 23. Only a hit leaf needs the full
// voxel march. Each node stores the index beyond its subtree.
struct SpriteModelMetaS {
    occupancy_offset: u32,
    colors_offset: u32,
    color_offsets_offset: u32,
    occ_words_per_col: u32,
    dims: vec3<u32>,
    has_vox_materials: u32,
    pivot: vec3<f32>,
    voxel_world_size: f32,
    occupied_min: vec3<u32>,
    occupied_max: vec3<u32>, // exclusive, original dims remain the storage strides
};
struct SpriteInstanceS {
    inv_rot0: vec4<f32>,
    inv_rot1: vec4<f32>,
    inv_rot2: vec4<f32>,
    pos: vec3<f32>,
    model_id: u32,
    material: u32,
    alpha_mul: f32,
    flags: u32,
    _pad1: u32,
};
@group(0) @binding(19) var<storage, read> sprite_instances: array<SpriteInstanceS>;
@group(0) @binding(20) var<storage, read> sprite_models: array<SpriteModelMetaS>;
@group(0) @binding(21) var<storage, read> sprite_occupancy: array<u32>;

struct CasterNode {
    lo: vec3<f32>,
    end: u32,
    hi: vec3<f32>,
    instance: u32,
};
@group(0) @binding(23) var<storage, read> caster_nodes: array<CasterNode>;

fn sprite_model_solid(m: SpriteModelMetaS, p: vec3<i32>) -> bool {
    let col = u32(p.x) + u32(p.y) * m.dims.x;
    let base = m.occupancy_offset + col * m.occ_words_per_col;
    let zw = u32(p.z) >> 5u;
    let zb = u32(p.z) & 31u;
    return (sprite_occupancy[base + zw] & (1u << zb)) != 0u;
}

// True if any casting sprite blocks the world-space ray within `max_t`.
fn sprites_occlude(origin_w: vec3<f32>, dir_w: vec3<f32>, max_t: f32) -> bool {
    let parallel = dir_w == vec3<f32>(0.0);
    let rcp = 1.0 / select(dir_w, vec3<f32>(1.0), parallel);
    var index = 0u;
    while (index < u.sprite_cast_count) {
        let node = caster_nodes[index];
        let a = (node.lo - origin_w) * rcp;
        let b = (node.hi - origin_w) * rcp;
        let near = select(min(a, b), vec3<f32>(0.0), parallel);
        let far = select(max(a, b), vec3<f32>(max_t), parallel);
        let enter = max(max(near.x, near.y), max(near.z, 0.0));
        let exit = min(min(far.x, far.y), min(far.z, max_t));
        if (exit < enter || any(parallel & ((origin_w < node.lo) | (origin_w > node.hi)))) {
            index = node.end;
            continue;
        }
        index += 1u;
        if (node.instance == 0xffffffffu) { continue; }
        let inst = sprite_instances[node.instance];
        let m = sprite_models[inst.model_id];
        let inv = mat3x3<f32>(inst.inv_rot0.xyz, inst.inv_rot1.xyz, inst.inv_rot2.xyz);
        let s = m.voxel_world_size;
        // World → model-local. `d` includes the 1/s so the ray parameter `t`
        // stays in world units (== the caller's `max_t`).
        let o = inv * (origin_w - inst.pos) / s + m.pivot;
        let d = inv * dir_w / s;
        let interval = sprite_interval(o, d, m.occupied_min, m.occupied_max);
        let inv_d = interval.inv_d;
        let t_enter = interval.enter;
        if (interval.exit < t_enter || t_enter >= max_t) { continue; }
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
        for (var k: u32 = 0u; k < max_steps; k = k + 1u) {
            if (t_hit >= max_t) { break; }
            if (sprite_model_solid(m, p)) { return true; }
            if (t_max.x < t_max.y && t_max.x < t_max.z) {
                t_hit = t_max.x; p.x = p.x + step.x; t_max.x = t_max.x + t_delta.x;
                if (p.x < lower.x || p.x >= upper.x) { break; }
            } else if (t_max.y < t_max.z) {
                t_hit = t_max.y; p.y = p.y + step.y; t_max.y = t_max.y + t_delta.y;
                if (p.y < lower.y || p.y >= upper.y) { break; }
            } else {
                t_hit = t_max.z; p.z = p.z + step.z; t_max.z = t_max.z + t_delta.z;
                if (p.z < lower.z || p.z >= upper.z) { break; }
            }
        }
    }
    return false;
}
