
// Additive, single scattering in homogeneous air. Appended to scene_dda
// for its camera, packed lights and exact same cross-grid shadow queries.
// Each 24x24 tile evaluates 4x4 view rays at 8-pixel intervals. Neighbours
// share the same border rays. Prefix integrals stay in workgroup memory
// (16 columns x 49 boundaries x 16 bytes), no extra screen-sized volume.
const COLUMN_STRIDE: u32 = 49u;
var<workgroup> farthest_hit: atomic<u32>;
var<workgroup> scatter_field: array<vec3<f32>, 784>;

// Grid zero supplies a common local frame for both camera and lights.
// Lift each shadow ray to world space so rotated/scaled grids participate.
fn incident(p: vec3<f32>, t: f32) -> vec3<f32> {
    let world = grid_local_to_world(0u, p);
    var radiance = vec3<f32>(0.0);
    // Iteration zero is the sun. Only shadow casters contribute, so fill
    // lights don't make haze and the existing caster budget still applies.
    for (var i = 0u; i <= u.point_light_count; i++) {
        var dir: vec3<f32>;
        var distance_to_light: f32;
        var source: vec3<f32>;
        if (i == 0u) {
            if ((u.sun_flags & 2u) == 0u || u.sun_color.w <= 0.0) { continue; }
            dir = grid_cameras[0].sun_dir.xyz;
            if (dot(dir, dir) < 1e-8) { continue; }
            distance_to_light = u.shadow_max_dist;
            source = u.sun_color.rgb * u.sun_color.w;
        } else {
            let pl = grid_point_lights[i - 1u];
            if (pl.casts_shadow == 0u || pl.intensity <= 0.0) { continue; }
            let delta = pl.pos - p;
            let d2 = dot(delta, delta);
            if (d2 >= pl.radius * pl.radius || d2 <= 1e-8) { continue; }
            distance_to_light = sqrt(d2);
            dir = delta / distance_to_light;
            let cone = spot_cone(dir, pl.spot_dir, pl.cos_inner, pl.cos_outer);
            if (cone <= 0.0) { continue; }
            source = pl.color * pl.intensity * cone * point_falloff(distance_to_light, pl.radius);
        }
        if (!shadow_occluded_world(world, grid_dir_to_world(0u, dir), distance_to_light, t)) {
            radiance += source;
        }
    }
    return radiance;
}

fn integrated(column: u32, slice: u32, fraction: f32) -> vec3<f32> {
    let i = column * COLUMN_STRIDE + slice;
    return mix(scatter_field[i], scatter_field[i + 1u], fraction);
}

@compute @workgroup_size(8, 8)
fn scatter(@builtin(workgroup_id) tile: vec3<u32>,
           @builtin(local_invocation_index) lane: u32,
           @builtin(local_invocation_id) local: vec3<u32>) {
    let origin = tile.xy * 24u;
    // Stop tracing once the entire tile is behind terrain. Non-negative
    // world-t values have the same ordering as their unsigned bit patterns.
    var far = 0u;
    for (var y = 0u; y < 3u; y++) {
        for (var x = 0u; x < 3u; x++) {
            let pixel = origin + vec2<u32>(x, y) * 8u + local.xy;
            if (all(pixel < u.screen_size)) {
                far = max(far, depth_buffer[pixel.y * u.screen_size.x + pixel.x]);
            }
        }
    }
    atomicMax(&farthest_hit, far);
    workgroupBarrier();

    let column = lane % 16u;
    let corner = origin + vec2<u32>(column % 4u, column / 4u) * 8u;
    let cam = grid_cameras[0];
    let plane = (2.0 * vec2<f32>(corner) - vec2<f32>(u.screen_size))
                * (tan(0.5 * u.fov_y_rad) / f32(u.screen_size.y));
    let ray = normalize(cam.forward + plane.x * cam.right + plane.y * cam.down);
    let step_len = u.volume_distance / f32(u.volume_steps);
    let tile_depth = min(bitcast<f32>(atomicLoad(&farthest_hit)), u.volume_distance);
    let slices = min(u.volume_steps, u32(ceil(tile_depth / step_len)));
    let opacity = 1.0 - exp(-u.volume_density * step_len);
    let base = column * COLUMN_STRIDE;
    // Stagger adjacent rays to soften coherent bands without temporal noise.
    let jitter = fract(dot(vec2<f32>(corner / 8u), vec2<f32>(0.75488, 0.56984)));
    // Four lanes per view ray evaluate independent depth slices in parallel.
    for (var z = lane / 16u; z < slices; z += 4u) {
        let start = f32(z) * step_len;
        let t = start + (0.32 + 0.36 * jitter) * step_len;
        let weight = exp(-u.volume_density * start) * opacity;
        scatter_field[base + z + 1u] = incident(cam.pos + t * ray, t) * weight;
    }
    workgroupBarrier();

    if (lane < 16u) {
        var sum = vec3<f32>(0.0);
        scatter_field[base] = sum;
        for (var z = 1u; z <= slices; z++) {
            sum += scatter_field[base + z];
            scatter_field[base + z] = sum;
        }
    }
    workgroupBarrier();

    // Reconstruct to each pixel's own opaque depth, including the partial
    // final slice. Sky integrates the full range. Restore opaque alpha.
    let f = (vec2<f32>(local.xy) + 0.5) / 8.0;
    for (var y = 0u; y < 3u; y++) {
        for (var x = 0u; x < 3u; x++) {
            let pixel = origin + vec2<u32>(x, y) * 8u + local.xy;
            if (any(pixel >= u.screen_size)) { continue; }
            let i = pixel.y * u.screen_size.x + pixel.x;
            let color = unpack4x8unorm(output[i]);
            let depth = min(bitcast<f32>(depth_buffer[i]), color.a * u.volume_distance);
            let stop = clamp(depth / step_len, 0.0, f32(u.volume_steps));
            let z = min(u32(stop), u.volume_steps - 1u);
            let a = stop - f32(z);
            let c = y * 4u + x;
            let top = mix(integrated(c, z, a), integrated(c + 1u, z, a), f.x);
            let bottom = mix(integrated(c + 4u, z, a), integrated(c + 5u, z, a), f.x);
            output[i] = pack4x8unorm(vec4<f32>(color.rgb + mix(top, bottom, f.y), 1.0));
        }
    }
}
