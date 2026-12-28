// Sprite models as both marchers see them: the sprite pass draws them, and
// the terrain pass finds the shadows they cast.

// Mirrors `SpriteModelMeta`.
struct ModelMeta {
    occupancy_offset: u32,
    colors_offset: u32,
    color_offsets_offset: u32,
    occ_words_per_col: u32,
    dims: vec3<u32>,
    has_vox_materials: u32, // 1: each voxel has its own material
    pivot: vec3<f32>,
    voxel_world_size: f32, // grows with each LOD level
    // The box that holds all voxels, `occupied_max` exclusive.
    occupied_min: vec3<u32>,
    occupied_max: vec3<u32>,
};

struct Instance {
    // World to model, in rows.
    inv_rot0: vec4<f32>,
    inv_rot1: vec4<f32>,
    inv_rot2: vec4<f32>,
    pos: vec3<f32>,
    model_id: u32,
    material: u32,
    alpha_mul: f32,
    // Bit 4: casts no shadow, 5: receives none, 6: lit as if facing up,
    // 7: ambient light only, 6 and 7: full-bright.
    flags: u32,
    tint: u32, // 0x00RRGGBB, white changes nothing
};

fn world_to_model(inst: Instance) -> mat3x3<f32> {
    return mat3x3<f32>(inst.inv_rot0.xyz, inst.inv_rot1.xyz, inst.inv_rot2.xyz);
}

// The occupancy word that holds voxel `p`, as bit `p.z & 31`.
fn model_word(m: ModelMeta, p: vec3<i32>) -> u32 {
    let col = u32(p.x) + u32(p.y) * m.dims.x;
    return m.occupancy_offset + col * m.occ_words_per_col + (u32(p.z) >> 5u);
}

// A ray on its way through the cells of a model. Every `t` is a world
// distance, whatever the scale and LOD of the model.
struct ModelRay {
    hits_box: bool,
    dir: vec3<f32>, // in voxels per unit of `t`
    cell: vec3<i32>,
    t: f32, // where the ray enters `cell`
    axis: i32, // of the face it enters through
    step: vec3<i32>,
    t_max: vec3<f32>,
    t_delta: vec3<f32>,
    lower: vec3<i32>,
    upper: vec3<i32>,
};

fn model_ray(inst: Instance, m: ModelMeta, origin: vec3<f32>, dir: vec3<f32>, limit: f32) -> ModelRay {
    var r: ModelRay;
    let inv = world_to_model(inst);
    let o = inv * (origin - inst.pos) / m.voxel_world_size + m.pivot;
    let d = inv * dir / m.voxel_world_size;
    r.dir = d;

    // The box is half-open: a ray along one of its faces is inside only on
    // the lower one. `select` avoids 0 * infinity there.
    let lo = vec3<f32>(m.occupied_min);
    let hi = vec3<f32>(m.occupied_max);
    let parallel = d == vec3<f32>(0.0);
    let inv_d = 1.0 / select(d, vec3<f32>(1.0), parallel);
    let t0 = (lo - o) * inv_d;
    let t1 = (hi - o) * inv_d;
    let near = select(min(t0, t1), vec3<f32>(-T_INF), parallel);
    let far = select(max(t0, t1), vec3<f32>(T_INF), parallel);
    r.t = max(max(near.x, near.y), max(near.z, 0.0));
    let outside = any(parallel & ((o < lo) | (o >= hi)));
    let exit = select(min(far.x, min(far.y, far.z)), -1.0, outside);
    r.hits_box = exit >= r.t && r.t < limit;
    if (!r.hits_box) { return r; }

    r.axis = 2;
    if (near.x > near.y && near.x > near.z) {
        r.axis = 0;
    } else if (near.y > near.z) {
        r.axis = 1;
    }
    r.lower = vec3<i32>(m.occupied_min);
    r.upper = vec3<i32>(m.occupied_max);
    r.cell = clamp(vec3<i32>(floor(o + r.t * d)), r.lower, r.upper - vec3<i32>(1));
    r.step = vec3<i32>(sign(d));
    let next = vec3<f32>(select(r.cell, r.cell + vec3<i32>(1), r.step > vec3<i32>(0)));
    r.t_max = shield_parallel((next - o) * inv_d, d);
    r.t_delta = abs(inv_d);
    return r;
}

// Step to the next cell. False once the ray has left the box.
fn model_step(r: ptr<function, ModelRay>) -> bool {
    let t = (*r).t_max;
    if (t.x < t.y && t.x < t.z) {
        (*r).t = t.x;
        (*r).axis = 0;
        (*r).cell.x += (*r).step.x;
        (*r).t_max.x += (*r).t_delta.x;
        return (*r).cell.x >= (*r).lower.x && (*r).cell.x < (*r).upper.x;
    }
    if (t.y < t.z) {
        (*r).t = t.y;
        (*r).axis = 1;
        (*r).cell.y += (*r).step.y;
        (*r).t_max.y += (*r).t_delta.y;
        return (*r).cell.y >= (*r).lower.y && (*r).cell.y < (*r).upper.y;
    }
    (*r).t = t.z;
    (*r).axis = 2;
    (*r).cell.z += (*r).step.z;
    (*r).t_max.z += (*r).t_delta.z;
    return (*r).cell.z >= (*r).lower.z && (*r).cell.z < (*r).upper.z;
}

// More steps than any ray can take through the model.
fn model_steps(m: ModelMeta) -> u32 {
    return m.dims.x + m.dims.y + m.dims.z + 3u;
}
