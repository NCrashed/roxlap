//! The view cutout.

use super::*;

/// OC.1 — render with only a view cutout set (rest of the env
/// default).
fn render_cutout(
    grid: GridView<'_>,
    camera: &Camera,
    w: u32,
    h: u32,
    cutout: Option<CpuCutout>,
) -> (Vec<u32>, Vec<f32>) {
    let env = DdaEnv {
        cutout,
        ..DdaEnv::default()
    };
    render_brickmap_env(grid, camera, w, h, &env)
}

/// OC.1 — the wall-between-camera-and-focus fixture: a front wall
/// at y=20 and a room back wall at y=48, camera at y=4 looking +y.
const CUT_WALL: VoxColor = VoxColor(0x80_C0_40_40);

const CUT_BACK: VoxColor = VoxColor(0x80_40_C0_40);

fn keyhole_fixture() -> roxlap_formats::vxl::Vxl {
    roxlap_formats::vxl::Vxl::from_dense(64, |_, y, _| match y {
        20 => Some(CUT_WALL),
        48 => Some(CUT_BACK),
        _ => None,
    })
}

fn keyhole_camera() -> Camera {
    Camera {
        pos: [32.0, 4.0, 128.0],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, 1.0, 0.0],
    }
}

/// OC.1 golden — the keyhole reveals the room behind the front
/// wall for cells inside the view cone; outside the cone the wall
/// column is intact; cells at/below the focus plane stay even
/// inside the cone (the floor rule).
#[test]
fn cutout_reveals_wall_inside_window_only() {
    let vxl = keyhole_fixture();
    let grid = GridView::from_single_vxl(&vxl);
    let cam = keyhole_camera();
    let (w, h) = (32u32, 32u32);
    let centre = (h / 2 * w + w / 2) as usize;
    // Cone straight down the +y view axis (focus ahead of the
    // wall), hard edge, reveal past the wall (dist ≈ 16.5) but
    // short of the back wall (≈ 44.5); focus plane below the
    // whole wall span the centre ray crosses (z ≈ 128).
    let cut = CpuCutout {
        focus_local: [32.0, 30.0, 128.0],
        tan_outer: 0.25,
        tan_inner: 0.25,
        margin: 2.0,
        focus_z: 200,
    };
    let (fb, zb) = render_cutout(grid, &cam, w, h, Some(cut));
    assert_eq!(
        fb[centre], CUT_BACK.0,
        "cone centre must see through the wall, got {:08x}",
        fb[centre]
    );
    assert!(
        (zb[centre] - 44.0).abs() < 1.0,
        "revealed depth {} not ≈ 44 (the back wall)",
        zb[centre]
    );
    // Outside the cone (pixel (2,16) hits wall cells ~14 voxels
    // off-axis: tan ≈ 0.85 > 0.25): the wall is untouched.
    let outside = (h / 2 * w + 2) as usize;
    assert_eq!(
        fb[outside], CUT_WALL.0,
        "outside the cone the wall must stay, got {:08x}",
        fb[outside]
    );
    assert!((zb[outside] - 16.0).abs() < 1.0);
    // Focus plane above the centre ray's z (128 ≮ 100): the wall
    // stays even inside the cone — the floor-in-front rule.
    let below = CpuCutout {
        focus_z: 100,
        ..cut
    };
    let (fb, zb) = render_cutout(grid, &cam, w, h, Some(below));
    assert_eq!(
        fb[centre], CUT_WALL.0,
        "cells at/below the focus plane must stay, got {:08x}",
        fb[centre]
    );
    assert!((zb[centre] - 16.0).abs() < 1.0);
}

/// OC.1 — the feather tapers the REVEAL DISTANCE across the cone
/// band (visual-pass redesign — no dither): the cut edge is
/// spatially COHERENT (per screen row, the revealed pixels form
/// one contiguous run — no teeth), deterministic frame-to-frame,
/// and strictly narrower than the same cone with a hard edge
/// (pinning that the taper really scales the reveal down).
#[test]
fn cutout_feather_tapers_reveal_radially() {
    let vxl = keyhole_fixture();
    let grid = GridView::from_single_vxl(&vxl);
    let cam = keyhole_camera();
    let (w, h) = (64u32, 64u32);
    let tapered = CpuCutout {
        focus_local: [32.0, 30.0, 128.0],
        tan_outer: 0.9,
        tan_inner: 0.3,
        margin: 2.0,
        focus_z: 200,
    };
    let (fb, _) = render_cutout(grid, &cam, w, h, Some(tapered));
    let (fb2, _) = render_cutout(grid, &cam, w, h, Some(tapered));
    assert_eq!(fb, fb2, "the feather taper must be deterministic");
    // Per-row coherence on the axis row: BACK pixels form ONE
    // contiguous run (whole-cell classification — the ragged
    // per-pixel teeth the redesign removed would break this).
    let row = (h / 2) as usize * w as usize;
    let flags: Vec<bool> = (0..w as usize)
        .map(|px| fb[row + px] == CUT_BACK.0)
        .collect();
    let first = flags.iter().position(|&b| b);
    let last = flags.iter().rposition(|&b| b);
    let (Some(first), Some(last)) = (first, last) else {
        panic!("axis row must contain revealed pixels");
    };
    assert!(
        flags[first..=last].iter().all(|&b| b),
        "revealed run must be contiguous (no teeth): {flags:?}"
    );
    assert!(
        flags.iter().any(|&b| !b),
        "the taper must keep wall pixels on the axis row"
    );
    // The taper cuts a strictly SMALLER hole than a hard edge at
    // the same outer cone.
    let hard = CpuCutout {
        tan_inner: 0.9,
        ..tapered
    };
    let (fb_hard, _) = render_cutout(grid, &cam, w, h, Some(hard));
    let count = |fb: &[u32]| fb.iter().filter(|&&p| p == CUT_BACK.0).count();
    let (n_taper, n_hard) = (count(&fb), count(&fb_hard));
    assert!(
        0 < n_taper && n_taper < n_hard,
        "taper must shrink the hole: tapered {n_taper} vs hard {n_hard}"
    );
}

/// OC.1 — the reveal surface hugs the character COLUMN (the
/// visual-pass round-4 rule): a full-height pillar the character
/// stands right behind is cut in its ENTIRETY, boots to head — a
/// fixed eye-distance sphere through the chest (the previous rule)
/// kept the pillar's below-chest cells, which sit FARTHER from the
/// elevated eye than the chest itself, leaving a waist-high stump
/// hiding the character.
#[test]
fn cutout_pillar_in_front_cuts_down_to_the_feet() {
    const PILLAR: VoxColor = VoxColor(0x80_C0_C0_20);
    const FLOOR: VoxColor = VoxColor(0x80_60_60_60);
    let vxl = roxlap_formats::vxl::Vxl::from_dense(64, |x, y, z| {
        if z >= 132 {
            Some(FLOOR)
        } else if (31..=33).contains(&x) && (24..=25).contains(&y) && (120..130).contains(&z) {
            // A body-height pillar right in front of the focus (one
            // voxel OFF the floor: resting on it would merge the
            // runs, and the cut face under the footprint would
            // legitimately show the run-top = pillar colour).
            Some(PILLAR)
        } else {
            None
        }
    });
    let grid = GridView::from_single_vxl(&vxl);
    // Elevated shoulder eye behind; the character column ahead at
    // (32, 30), feet on the floor (plane 132), head at 120.
    let cam = Camera {
        pos: [32.0, 4.0, 112.0],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, 1.0, 0.0],
    };
    let cut = CpuCutout {
        focus_local: [32.0, 30.0, 126.0],
        tan_outer: 1.0,
        tan_inner: 1.0,
        margin: 2.0,
        focus_z: 132,
    };
    let (w, h) = (64u32, 64u32);
    let count = |fb: &[u32], c: VoxColor| fb.iter().filter(|&&p| p == c.0).count();
    // Uncut: the pillar is visible.
    let (fb, _) = render_cutout(grid, &cam, w, h, None);
    assert!(count(&fb, PILLAR) > 0, "uncut pillar must be visible");
    // Cut: the WHOLE pillar melts (no waist-high stump), while the
    // floor at/below the plane stays.
    let (fb, _) = render_cutout(grid, &cam, w, h, Some(cut));
    assert_eq!(
        count(&fb, PILLAR),
        0,
        "the pillar must cut down to the feet, not stop at the chest"
    );
    assert!(count(&fb, FLOOR) > 0, "the floor must survive the cut");
}

/// OC.1 — the focus plane compares the grid-local ABSOLUTE voxel z
/// on stacked-chz grids (the CA.1 absolute-z pin, cutout edition):
/// a focus plane inside chz=1 hides the wall span above it there.
#[test]
fn cutout_focus_plane_is_absolute_z_on_stacked_chunks() {
    // chz=0 empty; chz=1 carries the wall pair (abs z 256..512).
    let upper = roxlap_formats::vxl::Vxl::from_dense(32, |_, _, _| None);
    let lower = roxlap_formats::vxl::Vxl::from_dense(32, |_, y, _| match y {
        20 => Some(CUT_WALL),
        28 => Some(CUT_BACK),
        _ => None,
    });
    let v_up = GridView::from_single_vxl(&upper);
    let v_lo = GridView::from_single_vxl(&lower);
    let chunks = [Some(v_up), Some(v_lo)];
    let cg = crate::ChunkGrid {
        chunks: &chunks,
        origin_chunk_xy: [0, 0],
        origin_chunk_z: 0,
        chunks_x: 1,
        chunks_y: 1,
        chunks_z: 2,
    };
    let grid = GridView::from_chunk_grid(&cg, 32);
    let cam = Camera {
        pos: [16.0, 4.0, 300.0],
        right: [1.0, 0.0, 0.0],
        down: [0.0, 0.0, 1.0],
        forward: [0.0, 1.0, 0.0],
    };
    let (w, h) = (32u32, 32u32);
    let centre = (h / 2 * w + w / 2) as usize;
    let cut = CpuCutout {
        focus_local: [16.0, 25.0, 300.0],
        tan_outer: 1.0,
        tan_inner: 1.0,
        margin: 2.0,
        focus_z: 320, // abs voxel z inside chz=1
    };
    let (fb, zb) = render_cutout(grid, &cam, w, h, Some(cut));
    assert_eq!(
        fb[centre], CUT_BACK.0,
        "abs-z focus plane must hide the chz=1 wall, got {:08x}",
        fb[centre]
    );
    assert!((zb[centre] - 24.0).abs() < 1.0);
    // Plane above the ray's abs z (300 ≮ 280): nothing hides. An
    // in-chunk-z bug (300 & 255 = 44 < 280) would still cut here.
    let above = CpuCutout {
        focus_z: 280,
        ..cut
    };
    let (fb, _) = render_cutout(grid, &cam, w, h, Some(above));
    assert_eq!(
        fb[centre], CUT_WALL.0,
        "focus plane above the ray must keep the wall, got {:08x}",
        fb[centre]
    );
}

/// OC.1 — pins the mip formula `focus_z >> mip` (floor), the CA.1
/// formula verbatim: at mip 1 with `focus_z = 101` the plane
/// rounds DOWN to mip-cell 50 (voxels 100..102), so the surface at
/// z=100 stays visible — the accepted coarse-mip bleed. CPU and
/// GPU must share this exact formula (the OC.2 parity gate).
#[test]
fn cutout_focus_plane_mip_formula_floors() {
    let mut vxl = roxlap_formats::vxl::Vxl::from_dense(64, |_, _, z| {
        (z >= 100).then_some(VoxColor(0x80_80_80_80))
    });
    vxl.generate_mips(2);
    assert!(vxl.mip_count() >= 2, "need mip 1 built");
    let grid = GridView::from_single_vxl(&vxl);
    let cam = cam_down([32.0, 32.0, 10.0]);
    let (w, h) = (32u32, 32u32);
    let centre = (h / 2 * w + w / 2) as usize;
    let env = DdaEnv {
        cutout: Some(CpuCutout {
            focus_local: [32.0, 32.0, 120.0],
            tan_outer: 4.0, // whole frustum inside the cone
            tan_inner: 4.0,
            margin: 0.0,
            focus_z: 101,
        }),
        ..DdaEnv::default()
    };
    let (fb, zb) = render_mip(grid, &cam, w, h, &env, 1);
    assert_ne!(fb[centre], 0, "mip-1 cut surface must still hit");
    assert!(
        (zb[centre] - 90.0).abs() < 1.5,
        "mip-cell 50 (voxel z=100) must stay visible (floor \
         formula); depth {} not ≈ 90",
        zb[centre]
    );
}

/// OC.1 standing gate — a zero-radius window and a zero-reveal cutout
/// are byte-identical to the plain render (pins both "off" folds).
#[test]
fn cutout_that_hides_nothing_changes_nothing() {
    let vxl = roxlap_formats::vxl::Vxl::from_dense(64, |x, y, z| {
        let surf = 28 + ((x / 4 + y / 6) % 13);
        (z >= surf).then_some(VoxColor(0x80_40_60_80 + (x ^ y) % 0x30))
    });
    let grid = GridView::from_single_vxl(&vxl);
    let cam = Camera::orbit(0.8, 0.55, 100.0, [32.0, 32.0, 40.0]);
    let (w, h) = (96u32, 96u32);
    let (fb_base, zb_base) = render_brickmap(grid, &cam, w, h);
    // Zero-width cone: no cell centre is ever inside it.
    let no_cone = CpuCutout {
        focus_local: [32.0, 32.0, 40.0],
        tan_outer: 0.0,
        tan_inner: 0.0,
        margin: 0.0,
        focus_z: i32::MAX,
    };
    let (fb, zb) = render_cutout(grid, &cam, w, h, Some(no_cone));
    assert_eq!(fb_base, fb, "a zero cone must not change a pixel");
    assert_eq!(zb_base, zb);
    // Zero reveal (the facade's behind-camera fold): cell
    // distances are non-negative, so nothing hides.
    let no_reveal = CpuCutout {
        focus_local: [32.0, 32.0, 40.0],
        tan_outer: 10.0,
        tan_inner: 10.0,
        margin: 1.0e6,
        focus_z: i32::MAX,
    };
    let (fb, zb) = render_cutout(grid, &cam, w, h, Some(no_reveal));
    assert_eq!(fb_base, fb, "zero reveal must not change a pixel");
    assert_eq!(zb_base, zb);
}

/// OC.1 — the cutout is a VIEW aid, not world removal (non-goal in
/// the entry doc): a roof hidden by the keyhole still casts its
/// sun shadow onto the floor below — the exact opposite of the CA
/// clip's "world as if removed" gate above.
#[test]
fn cutout_hidden_roof_still_casts_shadows() {
    const ROOF: VoxColor = VoxColor(0x80_A0_50_20);
    const FLOOR: VoxColor = VoxColor(0x80_80_80_80);
    let roofed = roxlap_formats::vxl::Vxl::from_dense(64, |_, _, z| {
        if z == 20 {
            Some(ROOF)
        } else if z >= 60 {
            Some(FLOOR)
        } else {
            None
        }
    });
    let roofless = roxlap_formats::vxl::Vxl::from_dense(64, |_, _, z| (z >= 60).then_some(FLOOR));
    let g_roofed = GridView::from_single_vxl(&roofed);
    let g_roofless = GridView::from_single_vxl(&roofless);
    let cam = cam_down([32.0, 32.0, 6.0]);
    let inv = 1.0f32 / 2.0f32.sqrt();
    let lights = CpuLights {
        enabled: true,
        sun: true,
        sun_dir: [inv, 0.0, -inv],
        sun_color: [1.0; 3],
        sun_intensity: 1.0,
        sun_casts_shadow: true,
        ambient: [0.25; 3],
        shadow_strength: 0.8,
        shadow_bias: 1.5,
        shadow_max_dist: 128.0,
        ..CpuLights::default()
    };
    let (w, h) = (64u32, 64u32);
    // Cone over the whole frustum; reveal past the farthest roof
    // cell (corner distance ≈ 47) but short of the floor's z-gate
    // anyway (floor z=60 ≥ plane 50 keeps it); plane between them.
    let cut = CpuCutout {
        focus_local: [32.0, 32.0, 46.0],
        tan_outer: 10.0,
        tan_inner: 10.0,
        margin: 1.0,
        focus_z: 50,
    };
    let env_cut = DdaEnv {
        lights,
        cutout: Some(cut),
        ..DdaEnv::default()
    };
    let env_plain = DdaEnv {
        lights,
        ..DdaEnv::default()
    };
    let (fb_cut, zb_cut) = render_brickmap_env(g_roofed, &cam, w, h, &env_cut);
    let (fb_ref, zb_ref) = render_brickmap_env(g_roofless, &cam, w, h, &env_plain);
    // Same geometry visible (the floor)…
    assert_eq!(zb_cut, zb_ref, "the cutout must reveal the same floor");
    // …but the hidden roof still shadows it: the cut render is
    // strictly darker than the roofless reference.
    let sum: fn(&[u32]) -> u64 = |fb| {
        fb.iter()
            .map(|&p| u64::from((p & 0xff) + ((p >> 8) & 0xff) + ((p >> 16) & 0xff)))
            .sum()
    };
    let (dark, light) = (sum(&fb_cut), sum(&fb_ref));
    assert!(
        dark < light,
        "hidden roof must keep shadowing the floor: cut={dark} roofless={light}"
    );
}
