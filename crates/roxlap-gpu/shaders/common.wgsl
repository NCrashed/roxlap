// Shared by the two marchers, `scene_dda.wgsl` and `sprite_model_dda.wgsl`.
// Their uniforms differ, so only fields that both have may be read here.

// Shadow rays and terrain compositing specialize independently. Opaque
// glow still needs a material lookup in the shadowless pipeline.
override SIMPLE_MARCH: bool = false;
override LAYERED_MARCH: bool = false;

const T_INF: f32 = 1.0e30;

// Mirrors `MaterialGpu`. `mode` is 0 = opaque, 1 = alpha blend, 2 = additive,
// 3 = volumetric. `emissive` is the brightness of a glowing voxel, or 0.
struct Mat {
    alpha: f32,
    mode: u32,
    emissive: f32,
    _pad: u32,
};

// Mirrors `GpuPointLight`: in the grid's frame for terrain, in the world's for
// sprites. A plain point light has `cos_outer` = -1.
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

// The channels of a packed 0x__RRGGBB colour, 0 to 255.
fn channels(packed: u32) -> vec3<f32> {
    return vec3<f32>(
        f32((packed >> 16u) & 0xffu),
        f32((packed >> 8u) & 0xffu),
        f32(packed & 0xffu),
    );
}

// The ray through the middle of `pixel`, as multiples of the camera's right
// and up vectors next to one of forward.
fn pixel_slope(pixel: vec2<u32>) -> vec2<f32> {
    let half_h = tan(u.fov_y_rad * 0.5);
    let half_w = half_h * (f32(u.screen_size.x) / f32(u.screen_size.y));
    let ndc_x = (f32(pixel.x) + 0.5) / f32(u.screen_size.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - (f32(pixel.y) + 0.5) / f32(u.screen_size.y) * 2.0;
    return vec2<f32>(ndc_x * half_w, ndc_y * half_h);
}

// Ray/DDA guard: axes the ray is parallel to never advance (their
// next-boundary t stays at infinity).
fn shield_parallel(t_max: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    var t = t_max;
    if (dir.x == 0.0) { t.x = T_INF; }
    if (dir.y == 0.0) { t.y = T_INF; }
    if (dir.z == 0.0) { t.z = T_INF; }
    return t;
}

// Blend `hit_color` at world distance `t` into the fog. The ramp from
// `fog_near` (in `fog_color.w`) to `fog_far` is linear, as on the CPU.
fn apply_fog(hit_color: vec3<f32>, t: f32, dir: vec3<f32>, eye_z: f32) -> vec3<f32> {
    let fog_near = u.fog_color.w;
    let factor = clamp((t - fog_near) / max(u.fog_far - fog_near, 1e-6), 0.0, 1.0);
    if (u.aerial[3].w == 0.0) {
        return mix(hit_color, u.fog_color.rgb, factor);
    }
    // The altitude belongs to the world hit, including on rotated grids.
    // Thin air keeps the high masonry visible above a denser bank.
    let height = (u.aerial[0].w - eye_z - t * dir.z) * u.aerial[1].w;
    let bank = 1.0 - smoothstep(0.0, 1.0, height);
    let path = min(1.0, factor * (1.0 + u.aerial[2].w * bank));
    let opacity = path * (0.25 + 0.75 * path);
    let h = -dir.z * 6.25;
    var air = mix(u.fog_color.rgb, u.aerial[0].rgb, smoothstep(-0.65, 0.0, h));
    air = mix(air, u.aerial[1].rgb, saturate(h));
    air = mix(air, u.aerial[2].rgb, saturate(h - 1.0));
    air = mix(air, u.aerial[3].rgb, saturate(h - 2.0));
    // Broad forward scattering; the opaque limit recovers the diffuse sky.
    let facing = max(0.0, dot(dir, u.aerial[4].xyz));
    let halo = u.aerial[4].w * pow(facing, 8.0) * (1.0 - opacity);
    return mix(hit_color, mix(air, u.aerial[5].rgb, halo), opacity);
}

// Falls from 1 at the light to 0 at `radius`.
fn point_falloff(d: f32, radius: f32) -> f32 {
    let x = clamp(1.0 - d / radius, 0.0, 1.0);
    return x * x;
}

// How much of a spot light reaches the surface. `ldir` points to the light.
// Always 1 for a plain point light. Equal angles give a hard edge, for which
// `smoothstep` is undefined.
fn spot_cone(ldir: vec3<f32>, axis: vec3<f32>, cos_inner: f32, cos_outer: f32) -> f32 {
    if (cos_outer <= -0.999) { return 1.0; }
    let cd = dot(-ldir, axis);
    if (cos_inner <= cos_outer) { return step(cos_outer, cd); }
    return smoothstep(cos_outer, cos_inner, cd);
}

// Snap a factor from 0 to 1 to `bands + 1` levels.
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
