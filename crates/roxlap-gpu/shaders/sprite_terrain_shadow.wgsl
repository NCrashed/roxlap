// Sprites receive terrain shadows. On devices with enough storage buffers this
// replaces the stub `shadow_occluded_world` in `sprite_model_dda.wgsl`, and
// `grid_march.wgsl` supplies the march.
@group(0) @binding(16) var<storage, read> occ_page0: array<u32>;
@group(0) @binding(17) var<storage, read> occ_page1: array<u32>;
@group(0) @binding(18) var<storage, read> occ_page2: array<u32>;
@group(0) @binding(19) var<storage, read> occ_page3: array<u32>;
@group(0) @binding(20) var<storage, read> all_chunk_occupancy: array<u32>;
@group(0) @binding(21) var<storage, read> all_slot_chunk_idx: array<vec4<i32>>;
@group(0) @binding(22) var<storage, read> grid_static_meta: array<GridStaticMeta>;
@group(0) @binding(23) var<storage, read> grid_cameras: array<PerGridCamera>;
@group(0) @binding(24) var<storage, read> fog_mask: array<u32>;

// The mip follows the distance from the sprite, not from the camera. A coarse
// cell of the ground would otherwise swallow the feet standing on it.
fn shadow_occluded_world(origin_w: vec3<f32>, dir_w: vec3<f32>, max_t: f32) -> bool {
    for (var g: u32 = 0u; g < u.grid_count; g = g + 1u) {
        let o = world_to_grid_local(g, origin_w);
        let d = world_dir_to_grid_local(g, dir_w);
        if (shadow_occluded(g, o, d, max_t, 0.0)) { return true; }
    }
    return false;
}
