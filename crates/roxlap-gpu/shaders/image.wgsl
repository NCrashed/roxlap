// Depth-tested image quads in the world, such as decals and reference
// images. `build_image_vertices` projects them and clips them at the near
// plane.

@group(0) @binding(2) var img_tex: texture_2d<f32>;
@group(0) @binding(3) var img_samp: sampler;

struct VsIn {
    @location(0) ndc: vec2<f32>,
    @location(1) cam: vec3<f32>, // right, down, forward
    @location(2) depth_test: f32,
    @location(3) cutoff: f32,
    @location(4) uv: vec2<f32>,
    @location(5) tint: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint: vec4<f32>,
    @location(2) cam: vec3<f32>,
    @location(3) depth_test: f32, // 0: always on top
    @location(4) cutoff: f32,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    let clip = clip_position(in.ndc, in.cam);
    return VsOut(clip, in.uv, in.tint, in.cam, in.depth_test, in.cutoff);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (in.depth_test > 0.5 && hidden_by_scene(in.clip.xy, in.cam)) {
        discard;
    }
    let texel = textureSample(img_tex, img_samp, in.uv);
    // Dropping faint texels keeps the edges of pixel art crisp.
    if (texel.a < in.cutoff) {
        discard;
    }
    return texel * in.tint; // blended by the pipeline, straight alpha
}
