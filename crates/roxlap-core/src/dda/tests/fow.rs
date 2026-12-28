//! Fog of war styling.

use std::sync::atomic::{AtomicU32, Ordering};

use super::*;

#[test]
fn fow_style_dims_and_desaturates() {
    // Identity when dim=1, desat=0.
    assert_eq!(fow_style(0x80_40_80_C0, 1.0, 0.0), 0x80_40_80_C0);
    // Half dim halves each channel, high byte preserved.
    assert_eq!(fow_style(0x80_40_80_C0, 0.5, 0.0), 0x80_20_40_60);
    // Full desaturate → all channels equal the luma.
    let g = fow_style(0x80_40_80_C0, 1.0, 1.0);
    assert_eq!((g >> 16) & 0xff, g & 0xff);
    assert_eq!((g >> 8) & 0xff, g & 0xff);
    assert_eq!(g & 0xff00_0000, 0x8000_0000);
}

/// A flat floor; camera looking down. The three stylers exercise the
/// hit path.
fn floor_scene() -> (roxlap_formats::vxl::Vxl, Camera, u32, u32) {
    let vxl = roxlap_formats::vxl::Vxl::from_dense(32, |_, _, z| {
        (z >= 20).then_some(VoxColor(0x80_40_80_C0))
    });
    let cam = cam_down([16.0, 16.0, 5.0]);
    (vxl, cam, 48, 48)
}

#[test]
fn fow_hide_makes_geometry_vanish() {
    let (vxl, cam, w, h) = floor_scene();
    let grid = GridView::from_single_vxl(&vxl);
    let (base, _) = render_brickmap(grid, &cam, w, h);
    assert!(base.iter().any(|&p| p != 0), "baseline must draw the floor");

    let styler = FixedStyler(FowVerdict::Hide);
    let env = DdaEnv {
        fow: Some(&styler),
        ..DdaEnv::default()
    };
    let (hidden, _) = render_brickmap_env(grid, &cam, w, h, &env);
    assert!(
        hidden.iter().all(|&p| p == 0),
        "every Hide cell must read as air (sky)"
    );
}

#[test]
fn fow_dim_desaturate_matches_helper() {
    let (vxl, cam, w, h) = floor_scene();
    let grid = GridView::from_single_vxl(&vxl);
    let (base, _) = render_brickmap(grid, &cam, w, h);

    let styler = FixedStyler(FowVerdict::Show {
        dynamic: true,
        dim: 0.5,
        desaturate: 0.4,
    });
    let env = DdaEnv {
        fow: Some(&styler),
        ..DdaEnv::default()
    };
    let (styled, _) = render_brickmap_env(grid, &cam, w, h, &env);
    for k in 0..(w * h) as usize {
        if base[k] != 0 {
            assert_eq!(styled[k], fow_style(base[k], 0.5, 0.4), "pixel {k}");
        }
    }
}

/// A `dynamic: false` verdict (memory) must render the BAKED look
/// even with a dynamic sun in the rig — a live light never relights
/// a remembered room.
#[test]
fn fow_memory_skips_dynamic_lights() {
    let (vxl, cam, w, h) = floor_scene();
    let grid = GridView::from_single_vxl(&vxl);
    // A red point light just above the floor → an obvious red tint
    // the baked look does not have.
    let pt = [CpuPointLight {
        pos: [16.0, 16.0, 18.0],
        color: [1.0, 0.0, 0.0],
        intensity: 5.0,
        radius: 40.0,
        casts_shadow: false,
        spot_dir: [0.0, 0.0, 0.0],
        cos_inner: -1.0,
        cos_outer: -1.0,
    }];
    let lights = CpuLights {
        enabled: true,
        points: &pt,
        ..CpuLights::default()
    };
    // Baked (no rig) reference.
    let (baked, _) = render_brickmap(grid, &cam, w, h);
    // Lit reference — the rig changes the floor colour.
    let lit_env = DdaEnv {
        lights,
        ..DdaEnv::default()
    };
    let (lit, _) = render_brickmap_env(grid, &cam, w, h, &lit_env);
    assert_ne!(lit, baked, "the sun rig must change the floor");

    // Memory styler + the same rig → the baked look, not the lit one.
    let styler = FixedStyler(FowVerdict::Show {
        dynamic: false,
        dim: 1.0,
        desaturate: 0.0,
    });
    let mem_env = DdaEnv {
        lights,
        fow: Some(&styler),
        ..DdaEnv::default()
    };
    let (mem, _) = render_brickmap_env(grid, &cam, w, h, &mem_env);
    assert_eq!(mem, baked, "memory must skip the dynamic rig (baked look)");
}

/// Styler that hides one column `(x)` (an "unseen wall") and shows
/// everything else — for the shadow-leak test.
struct HideColumnStyler {
    wall_x: i32,
}

impl FowStyler for HideColumnStyler {
    fn verdict(&self, x: i32, _y: i32, _z: i32) -> FowVerdict {
        if x == self.wall_x {
            FowVerdict::Hide
        } else {
            FowVerdict::LIVE
        }
    }
}

/// Review #1 — an unseen (Hide) wall must cast NO shadow. With a
/// sun rig the wall shadows a strip of floor; hiding the wall via the
/// fog must both remove the wall AND its shadow (else the silhouette
/// leaks).
#[test]
fn fow_hidden_wall_casts_no_shadow() {
    const FLOOR: VoxColor = VoxColor(0x80_80_80_80);
    const WALL: VoxColor = VoxColor(0x80_40_40_40);
    let wall_x = 16;
    // Floor at z=30; a tall wall column standing up from the floor.
    let world = |with_wall: bool| {
        roxlap_formats::vxl::Vxl::from_dense(32, move |x, y, z| {
            if z >= 30 {
                Some(FLOOR)
            } else if with_wall && x as i32 == wall_x && y == 16 && (18..30).contains(&z) {
                Some(WALL)
            } else {
                None
            }
        })
    };
    let (vxl, bare) = (world(true), world(false));
    let grid = GridView::from_single_vxl(&vxl);
    let cam = cam_down([16.0, 16.0, 4.0]);
    // Sun slanted along +x so the wall shadows floor at x > wall_x.
    let lights = CpuLights {
        enabled: true,
        sun: true,
        sun_dir: [-0.7, 0.0, -0.7],
        sun_color: [1.0, 1.0, 1.0],
        sun_intensity: 1.0,
        sun_casts_shadow: true,
        shadow_strength: 1.0,
        shadow_bias: 1.5,
        shadow_max_dist: 64.0,
        ..CpuLights::default()
    };
    let (w, h) = (48u32, 48u32);
    // A: wall present, all-LIVE (its shadow lands on the floor).
    let live = HideColumnStyler { wall_x: -999 };
    let env_a = DdaEnv {
        lights,
        fow: Some(&live),
        ..DdaEnv::default()
    };
    let (fb_a, _) = render_brickmap_env(grid, &cam, w, h, &env_a);
    // B: the wall is Hidden by fog → gone, and casts no shadow.
    let hide = HideColumnStyler { wall_x };
    let env_b = DdaEnv {
        lights,
        fow: Some(&hide),
        ..DdaEnv::default()
    };
    let (fb_b, _) = render_brickmap_env(grid, &cam, w, h, &env_b);

    let bare = GridView::from_single_vxl(&bare);
    // The fog hides the floor in that column too, so keep it on.
    let (without_wall, _) = render_brickmap_env(bare, &cam, w, h, &env_b);
    assert_ne!(fb_a, without_wall, "the wall must show");
    assert_eq!(fb_b, without_wall, "a hidden wall must leave no trace");
}

/// Review #6 — an emissive material is INTRINSIC and survives in
/// memory: a remembered glowing crystal renders glowing (dimmed),
/// not as dark baked rock. `dynamic: false` (memory) only suppresses
/// the dynamic light rig, never the emissive full-bright.
#[test]
fn fow_memory_keeps_emissive() {
    const GLOW: VoxColor = VoxColor(0x80_20_FF_80);
    let vxl = roxlap_formats::vxl::Vxl::from_dense(32, |_, _, z| (z >= 20).then_some(GLOW));
    let grid = GridView::from_single_vxl(&vxl);
    let cam = cam_down([16.0, 16.0, 5.0]);
    let mut table = MaterialTable::new();
    table.set(1, roxlap_formats::material::Material::glow(255));
    let terrain = [(GLOW.rgb_part(), 1u8)];
    let (w, h) = (48u32, 48u32);

    // Live (visible) emissive.
    let live = FixedStyler(FowVerdict::LIVE);
    let env_live = DdaEnv {
        materials: Some(&table),
        terrain_materials: &terrain,
        fow: Some(&live),
        ..DdaEnv::default()
    };
    let (fb_live, _) = render_brickmap_env(grid, &cam, w, h, &env_live);
    // Memory (dynamic off, dim 1, desat 0) — must ALSO glow.
    let mem = FixedStyler(FowVerdict::Show {
        dynamic: false,
        dim: 1.0,
        desaturate: 0.0,
    });
    let env_mem = DdaEnv {
        materials: Some(&table),
        terrain_materials: &terrain,
        fow: Some(&mem),
        ..DdaEnv::default()
    };
    let (fb_mem, _) = render_brickmap_env(grid, &cam, w, h, &env_mem);
    assert_eq!(
        fb_mem, fb_live,
        "memory must keep the emissive glow (dim 1 == the live emissive look)"
    );
    // And that glow is brighter than the plain baked look (emissive
    // actually did something).
    let baked = FixedStyler(FowVerdict::Show {
        dynamic: false,
        dim: 1.0,
        desaturate: 0.0,
    });
    let env_baked = DdaEnv {
        fow: Some(&baked),
        ..DdaEnv::default()
    };
    let (fb_baked, _) = render_brickmap_env(grid, &cam, w, h, &env_baked);
    let centre = (24 * 48 + 24) as usize;
    assert!(
        lum(fb_mem[centre]) > lum(fb_baked[centre]),
        "emissive memory ({:08x}) must be brighter than baked ({:08x})",
        fb_mem[centre],
        fb_baked[centre]
    );
}

/// A fully visible cell looks exactly as without fog of war.
#[test]
fn fow_live_changes_nothing() {
    let (vxl, cam, w, h) = floor_scene();
    let grid = GridView::from_single_vxl(&vxl);
    let (base, _) = render_brickmap(grid, &cam, w, h);
    let styler = FixedStyler(FowVerdict::LIVE);
    let env = DdaEnv {
        fow: Some(&styler),
        ..DdaEnv::default()
    };
    let (live, _) = render_brickmap_env(grid, &cam, w, h, &env);
    assert_eq!(live, base, "a fully-visible cell must be bit-identical");
}

/// Shows everything and counts how often it is asked.
struct CountingStyler {
    accepts_air: bool,
    calls: AtomicU32,
}

impl FowStyler for CountingStyler {
    fn verdict(&self, _x: i32, _y: i32, _z: i32) -> FowVerdict {
        self.calls.fetch_add(1, Ordering::Relaxed);
        FowVerdict::LIVE
    }

    fn accepts_air(&self) -> bool {
        self.accepts_air
    }
}

/// A styler hears about air only if it asked for that, and the picture is
/// the same either way.
#[test]
fn fow_verdict_is_asked_once_per_hit() {
    let vxl = roxlap_formats::vxl::Vxl::from_dense(32, |_, _, z| {
        (z >= 20).then_some(VoxColor(0x80_80_80_80))
    });
    let grid = GridView::from_single_vxl(&vxl);
    let cam = cam_down([16.0, 16.0, 4.0]);
    let draw = |accepts_air| {
        let styler = CountingStyler {
            accepts_air,
            calls: AtomicU32::new(0),
        };
        let env = DdaEnv {
            fow: Some(&styler),
            ..DdaEnv::default()
        };
        let frame = render_brickmap_env(grid, &cam, 48, 48, &env);
        (frame, styler.calls.into_inner())
    };
    let (frame, calls) = draw(false);
    let hits = frame.1.iter().filter(|z| z.is_finite()).count();
    assert!(hits > 0, "the floor must show");
    assert_eq!(calls as usize, hits);
    let (early, early_calls) = draw(true);
    assert_eq!(early, frame);
    assert!(early_calls > calls);
}
