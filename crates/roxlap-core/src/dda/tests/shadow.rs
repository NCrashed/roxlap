//! Shadow rays inside one grid.

use super::*;

/// Open, flat ground has nothing to cast a shadow on it, at any mip.
#[test]
fn flat_ground_never_shadows_itself() {
    let ground = |_, _, z| (z >= 96).then_some(VoxColor(0x80_80_80_80));
    let mut vxl = roxlap_formats::vxl::Vxl::from_dense(64, ground);
    vxl.generate_mips(4);
    assert_eq!(vxl.mip_count(), 4);
    let grid = GridView::from_single_vxl(&vxl);
    for mip in 0..4 {
        for degrees in [10.0f32, 30.0, 60.0] {
            let (s, c) = degrees.to_radians().sin_cos();
            let render = |sun_casts_shadow| {
                let env = DdaEnv {
                    lights: CpuLights {
                        enabled: true,
                        sun: true,
                        sun_dir: [c, 0.0, -s],
                        sun_color: [1.0; 3],
                        sun_intensity: 1.0,
                        sun_casts_shadow,
                        shadow_strength: 1.0,
                        shadow_bias: 1.5,
                        shadow_max_dist: 200.0,
                        ..CpuLights::default()
                    },
                    ..DdaEnv::default()
                };
                render_mip(grid, &cam_down([32.0, 32.0, 40.0]), 32, 32, &env, mip).0
            };
            let lit = render(false);
            assert!(lum(lit[16 * 32 + 16]) > 0);
            assert!(render(true) == lit, "mip {mip}, sun at {degrees} degrees");
        }
    }
}

/// CPU.2 — the actual [`SamplerShadow`] march casts a sun shadow through
/// the grid: a wall on a floor, lit by a grazing sun, darkens the floor
/// in the wall's shadow. Total scene luminance with shadows enabled is
/// strictly less than with them off (shadows only ever subtract), and
/// the gap is non-trivial (a real shadow, not FP noise).
#[test]
fn sampler_shadow_march_casts_sun_shadow() {
    // Floor at z>=60; a thin wall at x==32 rising from the floor (z 30..60).
    let vxl = roxlap_formats::vxl::Vxl::from_dense(64, |x, _y, z| {
        if z >= 60 {
            Some(VoxColor(0x80_80_80_80)) // floor
        } else if x == 32 && (30..60).contains(&z) {
            Some(VoxColor(0x80_70_70_70)) // wall (distinct so it's not a dead branch)
        } else {
            None
        }
    });
    let grid = GridView::from_single_vxl(&vxl);
    // Straight-down camera over the floor (voxlap z-down: forward = +z).
    let cam = cam_down([32.0, 32.0, 6.0]);
    // Sun grazing from +x and above ⇒ the wall shadows the floor at x<32.
    let inv = 1.0f32 / 2.0f32.sqrt();
    let base = CpuLights {
        enabled: true,
        sun: true,
        sun_dir: [inv, 0.0, -inv],
        sun_color: [1.0; 3],
        sun_intensity: 1.0,
        ambient: [0.25; 3],
        shadow_strength: 0.8,
        shadow_bias: 1.5,
        shadow_max_dist: 128.0,
        ..CpuLights::default()
    };
    let (w, h) = (96u32, 96u32);
    let lit_env = DdaEnv {
        lights: CpuLights {
            sun_casts_shadow: false,
            ..base
        },
        ..DdaEnv::default()
    };
    let shadow_env = DdaEnv {
        lights: CpuLights {
            sun_casts_shadow: true,
            ..base
        },
        ..DdaEnv::default()
    };
    let (fb_lit, _) = render_brickmap_env(grid, &cam, w, h, &lit_env);
    let (fb_sh, _) = render_brickmap_env(grid, &cam, w, h, &shadow_env);
    let sum: fn(&[u32]) -> u64 = |fb| fb.iter().map(|&p| u64::from(lum(p))).sum();
    let lit_sum = sum(&fb_lit);
    let sh_sum = sum(&fb_sh);
    assert!(
        sh_sum < lit_sum,
        "the wall's shadow must darken the floor: shadow_sum={sh_sum} lit_sum={lit_sum}",
    );
    // Non-trivial: at least a few % of the lit total was removed.
    assert!(
        (lit_sum - sh_sum) * 50 > lit_sum,
        "shadow should remove >2% of total luminance: lit={lit_sum} shadow={sh_sum}",
    );
}
