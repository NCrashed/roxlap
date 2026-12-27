// roxlap-gpu line.wgsl — depth-tested 3D debug lines (L3.2).
//
// Editor gizmos / debug overlays (bounding boxes, floor grids, axes)
// drawn over the marched frame. Geometry is expanded to screen-space
// quads CPU-side (`build_line_vertices`); each vertex carries:
//   - NDC position (the quad corner),
//   - its source endpoint in camera space,
//   - an alpha-blended colour, and
//   - a per-vertex depth-test flag.
//
// The fragment shader compares the length of the interpolated point (world
// distance from the camera, the marcher's `best_t` metric) against
// the scene-DDA depth buffer (`best_t`, smaller = closer; `T_INF` for
// sky) so terrain in front occludes a line behind it. `depth_test = 0`
// lines (e.g. a hover highlight) skip the test and always draw on top.
// Alpha blending is the pipeline's job (src-alpha over the loaded frame).

struct Params {
    // Target (swapchain) size — the range of the fragment's `clip.xy`.
    screen_w: u32,
    screen_h: u32,
    depth_bias: f32,
    // 1 = no scene depth buffer bound (sprite-only / empty scene) →
    // skip the test so the dummy 1-word buffer is never indexed.
    no_depth: u32,
    // 1 = viewport flip on. The depth buffer is stored unflipped (the blit
    // mirrors at read time), but our vertices carry the flipped NDC X, so
    // the fragment must mirror its lookup back to the unflipped column.
    flip_x: u32,
    // RP.0 — the render (logical) size the depth buffer is stored at. The
    // fragment scales its swapchain `clip.xy` into this grid for the lookup.
    // Equal to `screen_*` under `Native`.
    depth_w: u32,
    depth_h: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> depth_buf: array<u32>;

struct VsIn {
    @location(0) ndc: vec2<f32>,
    @location(1) cam: vec3<f32>, // right, down, forward
    @location(2) depth_test: f32,
    @location(3) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) cam: vec3<f32>,
    @location(2) depth_test: f32,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var o: VsOut;
    // `w` makes the rasterizer interpolate `cam` perspective-correctly.
    o.clip = vec4<f32>(in.ndc * in.cam.z, 0.0, in.cam.z);
    o.color = in.color;
    o.cam = in.cam;
    o.depth_test = in.depth_test;
    return o;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (in.depth_test > 0.5 && params.no_depth == 0u) {
        // `clip` is the swapchain pixel coordinate in the fragment stage
        // (origin top-left). Scale it into the render-grid the depth buffer
        // is stored at (RP.0; identity under `Native`).
        let px = u32(in.clip.x);
        let py = u32(in.clip.y);
        if (px < params.screen_w && py < params.screen_h) {
            var dx = (px * params.depth_w) / params.screen_w;
            var dy = (py * params.depth_h) / params.screen_h;
            dx = min(dx, params.depth_w - 1u);
            dy = min(dy, params.depth_h - 1u);
            // Mirror back to the unflipped column the marcher wrote.
            if (params.flip_x != 0u) {
                dx = params.depth_w - 1u - dx;
            }
            let scene_t = bitcast<f32>(depth_buf[dy * params.depth_w + dx]);
            if (length(in.cam) > scene_t + params.depth_bias) {
                discard;
            }
        }
    }
    return in.color;
}
