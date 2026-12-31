// One filtered gas field. Walk only the portion of the current transparent
// interval that crosses the field. No gas cells enter the sprite event queue.
@group(0) @binding(14) var density_grid: texture_3d<f32>;
@group(0) @binding(25) var density_sampler: sampler;

fn attenuate(b: ptr<function, Blend>, medium: vec4<f32>, distance: f32) {
    if (medium.a > 0.0) {
        let through = exp2(-medium.a * distance);
        (*b).rgb += (*b).trans * ((1.0 - through) / medium.a) * medium.rgb;
        (*b).trans *= through;
    }
}

fn through_field(b: ptr<function, Blend>, dir: vec3<f32>, start: f32, end: f32) {
    let origin = u.cam_pos - u.density.xyz;
    let cell = u.density.w;
    let extent = cell * vec3<f32>(textureDimensions(density_grid, 0));
    let parallel = dir == vec3<f32>(0.0);
    let inv = 1.0 / select(dir, vec3<f32>(1.0), parallel);
    let t0 = -origin * inv;
    let t1 = (extent - origin) * inv;
    let near = select(min(t0, t1), vec3<f32>(-T_INF), parallel);
    let far = select(max(t0, t1), vec3<f32>(T_INF), parallel);
    let enter = max(start, max(near.x, max(near.y, near.z)));
    let leave = min(end, min(far.x, min(far.y, far.z)));
    let outside = any(parallel & ((origin < vec3<f32>(0.0)) | (origin >= extent)));
    if (outside || enter >= leave) {
        attenuate(b, (*b).medium, end - start);
        return;
    }

    attenuate(b, (*b).medium, enter - start);
    let steps = clamp(ceil(1.5 * (leave - enter) / cell), 1.0, 192.0);
    let ds = (leave - enter) / steps;
    for (var i = 0u; i < u32(steps); i++) {
        if ((*b).trans < 0.0001) { return; }
        let t = enter + (f32(i) + 0.5) * ds;
        let uvw = (origin + dir * t) / extent;
        let px = textureSampleLevel(density_grid, density_sampler, uvw, 0.0);
        // Add optical depths when smoke shares space with another medium.
        let density = -log2(max(1.0 - px.a, 1e-7)) / cell;
        let rgb = apply_fog(px.rgb / max(px.a, 1e-7), t, dir, u.cam_pos.z);
        attenuate(b, (*b).medium + vec4<f32>(rgb, 1.0) * density, ds);
    }
    attenuate(b, (*b).medium, end - leave);
}
