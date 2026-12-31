//! Puts the marchers' WGSL together from shared files. WGSL has no includes,
//! and the order of declarations doesn't matter.

/// Shading helpers of both marchers.
const COMMON: &str = include_str!("../shaders/common.wgsl");
/// The march through a grid's chunks, for rays that meet terrain.
const GRID_MARCH: &str = include_str!("../shaders/grid_march.wgsl");
/// The march through one sprite model.
const SPRITE_MODEL: &str = include_str!("../shaders/sprite_model.wgsl");

/// `source` with the block between the `//<name>_BEGIN` and `//<name>_END`
/// lines replaced.
fn replace_stub(source: &str, name: &str, with: &str) -> String {
    let (before, rest) = source
        .split_once(&format!("//{name}_BEGIN"))
        .expect("shader stub start");
    let (_, after) = rest
        .split_once(&format!("//{name}_END"))
        .expect("shader stub end");
    [before, with, after].concat()
}

/// The sprite pass. `capable` devices have room for the terrain's bindings,
/// so that sprites receive its shadows.
pub(crate) fn sprite_shader_source(capable: bool) -> String {
    let base = include_str!("../shaders/sprite_model_dda.wgsl");
    let density = include_str!("../shaders/density.wgsl");
    if !capable {
        return [COMMON, SPRITE_MODEL, base, density].join("\n");
    }
    let shadows = include_str!("../shaders/sprite_terrain_shadow.wgsl");
    let base = replace_stub(base, "XS4_STUB", shadows);
    [COMMON, SPRITE_MODEL, GRID_MARCH, &base, density].join("\n")
}

/// The terrain pass. `capable` devices have room for the sprites' bindings,
/// so that terrain receives their shadows.
pub(crate) fn scene_shader_source(capable: bool) -> String {
    let base = include_str!("../shaders/scene_dda.wgsl");
    if !capable {
        return [COMMON, GRID_MARCH, base].join("\n");
    }
    let shadows = include_str!("../shaders/scene_sprite_shadow.wgsl");
    let base = replace_stub(base, "XS4C_STUB", shadows);
    [COMMON, GRID_MARCH, SPRITE_MODEL, &base].join("\n")
}

pub(crate) fn line_shader_source() -> String {
    overlay_shader_source(include_str!("../shaders/line.wgsl"))
}

pub(crate) fn image_shader_source() -> String {
    overlay_shader_source(include_str!("../shaders/image.wgsl"))
}

fn overlay_shader_source(base: &str) -> String {
    [include_str!("../shaders/overlay.wgsl"), base].join("\n")
}

#[cfg(test)]
mod tests {
    /// Check every shader as it is put together with naga, which wgpu runs
    /// too, so mistakes show up without a GPU.
    #[test]
    fn wgsl_shaders_validate() {
        use super::*;
        use crate::volume;

        let plain = |source: &str| source.to_owned();
        let shaders = [
            ("sprites", sprite_shader_source(false)),
            ("sprites, shadowed", sprite_shader_source(true)),
            ("scene", scene_shader_source(false)),
            ("scene, sprite shadows", scene_shader_source(true)),
            ("volume", volume::shader_source(false)),
            ("volume, sprite shadows", volume::shader_source(true)),
            ("line", line_shader_source()),
            ("image", image_shader_source()),
            (
                "scene_resolve",
                plain(include_str!("../shaders/scene_resolve.wgsl")),
            ),
            (
                "scene_blit",
                plain(include_str!("../shaders/scene_blit.wgsl")),
            ),
            (
                "debug_read",
                plain(include_str!("../shaders/debug_read.wgsl")),
            ),
            // Of the `probe` example.
            ("probe", plain(include_str!("../shaders/probe.wgsl"))),
            ("blit", plain(include_str!("../shaders/blit.wgsl"))),
        ];
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        for (name, source) in &shaders {
            let module = naga::front::wgsl::parse_str(source)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(source)));
        }
    }
}
