// Shared by the overlays drawn over the finished frame, `line.wgsl` and
// `image.wgsl`. Their vertices are projected on the CPU. Each fragment is
// tested against the marched depth, as the window has no depth buffer.

// Mirrors `OverlayParams`.
struct Params {
    // The window, which `clip.xy` ranges over.
    screen: vec2<u32>,
    depth_bias: f32,
    no_depth: u32, // 1: there is no marched depth to test against
    // The marched depth is stored unflipped, so the lookup is mirrored.
    flip_x: u32,
    // The size the scene was marched at. Two scalars, as in Rust.
    depth_w: u32,
    depth_h: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> depth_buf: array<u32>;

// `cam.z` as `w` makes the rasterizer interpolate perspective-correctly.
// There is no depth attachment, so z = 0 just keeps the vertex in range.
fn clip_position(ndc: vec2<f32>, cam: vec3<f32>) -> vec4<f32> {
    return vec4<f32>(ndc * cam.z, 0.0, cam.z);
}

// Whether the marched scene hides camera-space point `cam` at pixel `clip`.
// The length of `cam` is its world distance, which the depth buffer holds.
fn hidden_by_scene(clip: vec2<f32>, cam: vec3<f32>) -> bool {
    let pixel = vec2<u32>(clip);
    if (params.no_depth != 0u || any(pixel >= params.screen)) { return false; }
    let size = vec2<u32>(params.depth_w, params.depth_h);
    var at = min(pixel * size / params.screen, size - 1u);
    if (params.flip_x != 0u) { at.x = size.x - 1u - at.x; }
    let scene_t = bitcast<f32>(depth_buf[at.y * size.x + at.x]);
    return length(cam) > scene_t + params.depth_bias;
}
