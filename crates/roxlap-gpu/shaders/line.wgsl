// Depth-tested 3D lines, such as editor gizmos. `build_line_vertices` expands
// each one to a quad on the screen.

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
    @location(2) depth_test: f32, // 0: always on top
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    return VsOut(clip_position(in.ndc, in.cam), in.color, in.cam, in.depth_test);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (in.depth_test > 0.5 && hidden_by_scene(in.clip.xy, in.cam)) {
        discard;
    }
    return in.color;
}
