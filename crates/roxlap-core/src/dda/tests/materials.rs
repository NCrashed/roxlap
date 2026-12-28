//! Translucent and emissive terrain.

use super::*;

/// TV terrain transparency: a glass-coloured voxel slab in front of an
/// opaque floor. With no terrain material map the glass is an opaque first
/// hit; with the map it becomes translucent and the floor tints through.
#[test]
fn terrain_glass_tints_floor_behind() {
    let glass = VoxColor(0x80_40_C0_E0); // cyan
    let floor = VoxColor(0x80_C0_40_40); // red
    let vxl = roxlap_formats::vxl::Vxl::from_dense(16, |_, _, z| {
        if z == 4 {
            Some(glass)
        } else if z >= 10 {
            Some(floor)
        } else {
            None
        }
    });
    let grid = GridView::from_single_vxl(&vxl);
    // Camera above the grid looking straight down (+z), centred.
    let cam = cam_down([8.0, 8.0, 0.0]);
    let (w, h) = (32u32, 32u32);
    let centre = (h / 2 * w + w / 2) as usize;

    // Opaque: the glass voxel stops the ray (no terrain materials).
    let (fb_op, _) = render_brickmap(grid, &cam, w, h);
    assert_eq!(
        fb_op[centre] & 0x00ff_ffff,
        0x0040_C0E0,
        "opaque glass first-hit"
    );

    // Translucent: glass colour → material 1 (alpha-blend).
    let mut table = MaterialTable::new();
    table.set(1, Material::alpha_blend(128));
    let env = DdaEnv {
        materials: Some(&table),
        terrain_materials: &[(glass.rgb_part(), 1)],
        lights: CpuLights::default(),
        ..DdaEnv::default()
    };
    let (fb_tr, _) = render_brickmap_env(grid, &cam, w, h, &env);
    assert_ne!(
        fb_tr[centre], fb_op[centre],
        "glass should composite over the floor, not stay opaque"
    );
    let r_op = (fb_op[centre] >> 16) & 0xff; // glass red ≈ 0x40
    let r_tr = (fb_tr[centre] >> 16) & 0xff; // + floor red bleeds in
    assert!(
        r_tr > r_op,
        "floor red tints through the glass (op={r_op:02x} tr={r_tr:02x})"
    );
}

/// EV.1 — an emissive terrain voxel renders at over-bright albedo,
/// ignoring the baked brightness byte, per-face side shades and the
/// dynamic light rig.
#[test]
fn terrain_emissive_ignores_lighting() {
    let crystal = VoxColor(0x40_20_60_80); // deliberately DIM baked byte 0x40
    let vxl = roxlap_formats::vxl::Vxl::from_dense(
        16,
        |_, _, z| if z >= 4 { Some(crystal) } else { None },
    );
    let grid = GridView::from_single_vxl(&vxl);
    let cam = cam_down([8.0, 8.0, 0.0]);
    let (w, h) = (32u32, 32u32);
    let centre = (h / 2 * w + w / 2) as usize;

    // Control: the baked 0x40 byte halves the albedo.
    let (fb_dim, _) = render_brickmap(grid, &cam, w, h);
    assert_eq!(
        fb_dim[centre] & 0x00ff_ffff,
        0x0010_3040,
        "baked byte 0x40 = albedo/2"
    );

    // Emissive: glow(255) ⇒ ×255/128 over-bright, per-channel clamp.
    let mut table = MaterialTable::new();
    table.set(1, Material::glow(255));
    let base = DdaEnv {
        materials: Some(&table),
        terrain_materials: &[(crystal.rgb_part(), 1)],
        ..DdaEnv::default()
    };
    let (fb_em, _) = render_brickmap_env(grid, &cam, w, h, &base);
    assert_eq!(
        fb_em[centre] & 0x00ff_ffff,
        0x003f_bfff,
        "glow(255) ≈ 2× albedo (0x20,0x60,0x80 → 0x3f,0xbf,0xff)"
    );

    // Max side shades: a normal voxel darkens, an emissive one must not.
    let shaded_env = DdaEnv {
        side_shades: [64; 6],
        ..DdaEnv::default()
    };
    let (fb_ss_plain, _) = render_brickmap_env(grid, &cam, w, h, &shaded_env);
    assert_ne!(
        fb_ss_plain[centre], fb_dim[centre],
        "control: side shades darken a non-emissive voxel"
    );
    let em_ss = DdaEnv {
        side_shades: [64; 6],
        ..base
    };
    let (fb_em_ss, _) = render_brickmap_env(grid, &cam, w, h, &em_ss);
    assert_eq!(
        fb_em_ss[centre], fb_em[centre],
        "side shades must not touch an emissive voxel"
    );

    // Dynamic rig active (no sun, zero ambient ⇒ a normal voxel goes
    // black): the emissive voxel is rig-independent.
    let em_rig = DdaEnv {
        lights: CpuLights {
            enabled: true,
            ..CpuLights::default()
        },
        ..base
    };
    let (fb_em_rig, _) = render_brickmap_env(grid, &cam, w, h, &em_rig);
    assert_eq!(
        fb_em_rig[centre], fb_em[centre],
        "the dynamic rig must not touch an emissive voxel"
    );
}

/// TV terrain Volumetric: a **filled** grey smoke volume over a red floor.
/// Beer–Lambert opacity grows with the ray's path length, so a deeper smoke
/// column shows more of its own colour (green channel rises toward the
/// smoke grey) — thickness-dependent, unlike per-span AlphaBlend.
#[test]
fn terrain_volumetric_thickness_deepens_opacity() {
    let smoke = VoxColor(0x80_90_90_90); // grey
    let floor = VoxColor(0x80_C0_20_20); // red (low green)
    // Centre green channel for a smoke column `depth` voxels deep (filled),
    // floor at z>=12, camera looking straight down.
    let green_at = |depth: u32| -> u32 {
        let vxl = roxlap_formats::vxl::Vxl::from_dense(16, |_, _, z| {
            if (4..4 + depth).contains(&z) {
                Some(smoke)
            } else if z >= 12 {
                Some(floor)
            } else {
                None
            }
        });
        let grid = GridView::from_single_vxl(&vxl);
        let cam = cam_down([8.0, 8.0, 0.0]);
        let (w, h) = (32u32, 32u32);
        let mut table = MaterialTable::new();
        table.set(1, Material::volumetric(80));
        let env = DdaEnv {
            materials: Some(&table),
            terrain_materials: &[(smoke.rgb_part(), 1)],
            lights: CpuLights::default(),
            ..DdaEnv::default()
        };
        let (fb, _) = render_brickmap_env(grid, &cam, w, h, &env);
        (fb[(h / 2 * w + w / 2) as usize] >> 8) & 0xff
    };
    let shallow = green_at(1);
    let deep = green_at(7);
    assert!(
        deep > shallow,
        "deeper Volumetric smoke shows more of its grey (deep g={deep:02x} > shallow g={shallow:02x})"
    );
}
