// QE.8 — helpers shared VERBATIM by the two DDA marchers
// (`scene_dda.wgsl` + `sprite_model_dda.wgsl`). Prepended to both by
// `shader_src.rs` (WGSL module scope is order-independent), so the
// bodies exist exactly once — the pre-QE.8 copies had already drifted
// in names/comments. Everything here may reference only the `u`
// uniform fields both shaders declare identically (`fog_color`,
// `fog_far`).

// Selected per frame. The simple variant still shades dynamic lights,
// but never casts shadow rays or needs a terrain material lookup.
override SIMPLE_MARCH: bool = false;

const T_INF: f32 = 1.0e30;

// Ray/DDA guard: axes the ray is parallel to never advance (their
// next-boundary t stays at infinity).
fn shield_parallel(t_max: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    var t = t_max;
    if (dir.x == 0.0) { t.x = T_INF; }
    if (dir.y == 0.0) { t.y = T_INF; }
    if (dir.z == 0.0) { t.z = T_INF; }
    return t;
}

// GPU.8 fog blend. `t` is the world-space hit distance; below
// `fog_near` (packed in `fog_color.w`) the hit shows through fully;
// above `fog_far` only the fog colour shows. Linear ramp (not
// smoothstep) to match the CPU / DDA fog
// `clamp((t - near) / (far - near))` — smoothstep's S-curve gave
// visibly weaker mid-distance fog than the DDA renderer.
fn apply_fog(hit_color: vec3<f32>, t: f32) -> vec3<f32> {
    let fog_near = u.fog_color.w;
    let factor = clamp((t - fog_near) / max(u.fog_far - fog_near, 1e-6), 0.0, 1.0);
    return mix(hit_color, u.fog_color.rgb, factor);
}

// DL.4 — point-light distance falloff: smooth quadratic from 1 at the
// light to 0 at `radius` (hard cut).
fn point_falloff(d: f32, radius: f32) -> f32 {
    let x = clamp(1.0 - d / radius, 0.0, 1.0);
    return x * x;
}

// SL — spot (cone) angular mask. `ldir` = unit dir from surface TO
// light; `axis` = cone axis. 1.0 for a pure point light
// (`cos_outer <= -0.999`); else soft smoothstep outer→inner, hard
// `step` when the angles coincide (WGSL smoothstep is undefined for
// equal edges).
fn spot_cone(ldir: vec3<f32>, axis: vec3<f32>, cos_inner: f32, cos_outer: f32) -> f32 {
    if (cos_outer <= -0.999) { return 1.0; }
    let cd = dot(-ldir, axis);
    if (cos_inner <= cos_outer) { return step(cos_outer, cd); }
    return smoothstep(cos_outer, cos_inner, cd);
}

// DL.6 — cel quantization: snap a 0..1 factor to `bands + 1` discrete
// levels.
fn cel_band(x: f32, bands: u32) -> f32 {
    let b = f32(bands);
    return clamp(round(x * b) / b, 0.0, 1.0);
}

// Mirror of roxlap-core/caustics.rs. Project from the surface onto the
// actual receiver, before fog, so a moving camera never drags the pattern.
fn caustic_light(world: vec3<f32>, normal_z: f32, albedo: vec3<f32>,
                  water: vec4<f32>, color: vec3<f32>) -> vec3<f32> {
    let depth = world.z - water.x;
    let facing = clamp(0.54 - 0.54 * normal_z, 0.0, 1.0);
    if (depth <= 0.0 || facing <= 0.0) { return vec3<f32>(0.0); }
    let t = water.z;
    let p = (world.xy + vec2<f32>(0.32, -0.24) * depth) * water.y;
    let ripple = sin(5.3 * p.x + 3.1 * p.y - 1.29 * t);
    let q = p + vec2<f32>(
        0.18 * sin(3.4 * p.y + 0.83 * t) + 0.08 * ripple,
        0.18 * sin(3.7 * p.x - 0.71 * t) + 0.08 * sin(4.9 * p.y - 3.7 * p.x + 1.87 * t)
    );
    let base = floor(q);
    var nearest = 8.0;
    var second = 8.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let cell = base + vec2<f32>(f32(x), f32(y));
            let phase = dot(cell, vec2<f32>(17.37, 43.11));
            let jitter = sin(vec2<f32>(phase * 1.337 + 0.57 * t, phase - 0.46 * t));
            let delta = cell + vec2<f32>(0.5) + 0.26 * jitter - q;
            let d = dot(delta, delta);
            second = min(second, max(nearest, d));
            nearest = min(nearest, d);
        }
    }
    let gap = sqrt(second) - sqrt(nearest);
    let fringe = max(0.0, 1.0 - 3.6 * gap);
    let core = max(0.0, 1.0 - 9.0 * gap);
    let folds = 0.25 * fringe * fringe + 0.75 * core * core;
    let energy = facing * min(depth * water.y, 1.0) / (1.0 + depth * water.w);
    return color * (energy * folds * (0.74 + 0.26 * ripple)) * (albedo * 0.75 + vec3<f32>(0.2));
}
