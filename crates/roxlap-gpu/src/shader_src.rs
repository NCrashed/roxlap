//! Puts the marchers' WGSL together from shared files. WGSL has no includes,
//! and the order of declarations doesn't matter.

/// Shading helpers of both marchers.
const COMMON: &str = include_str!("../shaders/common.wgsl");
/// The march through a grid's chunks, for rays that meet terrain.
const GRID_MARCH: &str = include_str!("../shaders/grid_march.wgsl");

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
    if !capable {
        return [COMMON, base].join("\n");
    }
    let shadows = include_str!("../shaders/sprite_terrain_shadow.wgsl");
    let base = replace_stub(base, "XS4_STUB", shadows);
    [COMMON, GRID_MARCH, &base].join("\n")
}

/// The terrain pass. `capable` devices have room for the sprites' bindings,
/// so that terrain receives their shadows.
pub(crate) fn scene_shader_source(capable: bool) -> String {
    let base = include_str!("../shaders/scene_dda.wgsl");
    let shadows = include_str!("../shaders/scene_sprite_shadow.wgsl");
    let base = if capable {
        replace_stub(base, "XS4C_STUB", shadows)
    } else {
        base.to_owned()
    };
    [COMMON, GRID_MARCH, &base].join("\n")
}

#[cfg(test)]
mod tests {
    /// Statically validate every WGSL shader with naga (the same
    /// front-end + validator wgpu runs at pipeline creation), so shader
    /// edits — e.g. the GPU.10 sprite lighting bindings — are caught in
    /// CI without needing a GPU device.
    #[test]
    fn wgsl_shaders_validate() {
        // QE.8 — the two DDA marchers validate as ASSEMBLED (common
        // snippet prepended), in their stub variants here; the two
        // capable spliced variants follow below. The raw base files are
        // deliberately not standalone-valid any more.
        let sprite_stub = super::sprite_shader_source(false);
        let scene_stub = super::scene_shader_source(false);
        let shaders: &[(&str, &str)] = &[
            ("volume.wgsl (stub)", &crate::volume::shader_source(false)),
            ("volume.wgsl (capable)", &crate::volume::shader_source(true)),
            ("sprite_model_dda.wgsl (stub)", &sprite_stub),
            ("scene_dda.wgsl (stub)", &scene_stub),
            ("blit.wgsl", include_str!("../shaders/blit.wgsl")),
            (
                "scene_blit.wgsl",
                include_str!("../shaders/scene_blit.wgsl"),
            ),
            (
                "scene_resolve.wgsl",
                include_str!("../shaders/scene_resolve.wgsl"),
            ),
            ("line.wgsl", include_str!("../shaders/line.wgsl")),
            ("image.wgsl", include_str!("../shaders/image.wgsl")),
        ];
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        for (name, src) in shaders {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| {
                panic!("{name}: WGSL parse failed:\n{}", e.emit_to_string(src))
            });
            validator
                .validate(&module)
                .unwrap_or_else(|e| panic!("{name}: WGSL validation failed: {e:?}"));
        }
        // The raw `sprite_model_dda.wgsl` above is the unshadowed STUB
        // variant; also validate the sprite-shadow-CAPABLE spliced variant (the
        // terrain-shadow snippet injected) that capable devices build.
        let capable = super::sprite_shader_source(true);
        let module = naga::front::wgsl::parse_str(&capable).unwrap_or_else(|e| {
            panic!(
                "sprite_model_dda.wgsl (capable): parse failed:\n{}",
                e.emit_to_string(&capable)
            )
        });
        validator.validate(&module).unwrap_or_else(|e| {
            panic!("sprite_model_dda.wgsl (capable): validation failed: {e:?}")
        });
        // The capable scene variant (sprite-cast snippet spliced in).
        let scene_cap = super::scene_shader_source(true);
        let module = naga::front::wgsl::parse_str(&scene_cap).unwrap_or_else(|e| {
            panic!(
                "scene_dda.wgsl (capable): parse failed:\n{}",
                e.emit_to_string(&scene_cap)
            )
        });
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("scene_dda.wgsl (capable): validation failed: {e:?}"));
    }
}
