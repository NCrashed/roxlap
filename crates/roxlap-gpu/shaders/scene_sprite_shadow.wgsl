// Sprites cast shadows onto terrain. On devices with enough storage buffers
// this replaces the stub `sprites_occlude` in `scene_dda.wgsl`.
@group(0) @binding(19) var<storage, read> sprite_instances: array<Instance>;
@group(0) @binding(20) var<storage, read> sprite_models: array<ModelMeta>;
@group(0) @binding(21) var<storage, read> sprite_occupancy: array<u32>;

// A node of the BVH over the casting sprites, in world space.
struct CasterNode {
    lo: vec3<f32>,
    end: u32, // the node after this subtree
    hi: vec3<f32>,
    instance: u32, // 0xffffffff in inner nodes
};
@group(0) @binding(23) var<storage, read> caster_nodes: array<CasterNode>;

// Whether a sprite blocks the world ray before `max_t`.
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
        var r = model_ray(inst, m, origin_w, dir_w, max_t);
        if (!r.hits_box) { continue; }
        for (var k = 0u; k < model_steps(m); k++) {
            if (r.t >= max_t) { break; }
            if ((sprite_occupancy[model_word(m, r.cell)] & (1u << (u32(r.cell.z) & 31u))) != 0u) {
                return true;
            }
            if (!model_step(&r)) { break; }
        }
    }
    return false;
}
