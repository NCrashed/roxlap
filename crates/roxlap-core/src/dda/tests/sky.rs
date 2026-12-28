//! The sky panorama behind the terrain.

use super::*;
use crate::dda::sky::sample_sky;

/// DDA.5: with a textured sky, miss pixels are filled from the sky
/// panorama (direction-dependent) instead of left at the pre-fill.
#[test]
fn textured_sky_fills_misses() {
    let sky = crate::sky::Sky::blue_gradient();
    let vxl = roxlap_formats::vxl::Vxl::empty(32); // all air → all miss
    let grid = GridView::from_single_vxl(&vxl);
    let env = DdaEnv {
        sky: Some(&sky),
        ..DdaEnv::default()
    };
    let cam = Camera::from_yaw_pitch([16.0, 16.0, 128.0], 0.3, -0.4);
    let (w, h) = (48u32, 48u32);
    let (fb, _) = render_brickmap_env(grid, &cam, w, h, &env);
    assert!(fb.iter().all(|&c| c >> 24 == 0x80), "all misses sky-filled");
    let top = fb[0];
    let bottom = fb[(h - 1) as usize * w as usize];
    assert_ne!(top, bottom, "sky gradient should vary with elevation");
}

/// Sky elevation orientation matches the GPU `sky_color` (acos(-z)/π):
/// looking **up** (−z) samples panorama column 0 (zenith), looking
/// **down** (+z) samples the last column (nadir). Regression for the
/// CPU up/down inversion.
#[test]
fn sky_elevation_zenith_at_column_zero() {
    let mut pixels = vec![0i32; 8];
    pixels[0] = 0x0011_1111; // zenith marker
    pixels[7] = 0x0099_9999; // nadir marker
    let sky = crate::sky::Sky::from_pixels(pixels, 8, 1);
    let up = sample_sky(&sky, [0.0, 0.0, -1.0]); // −z is up
    let down = sample_sky(&sky, [0.0, 0.0, 1.0]); // +z is down
    assert_eq!(
        up & 0x00ff_ffff,
        0x0011_1111,
        "looking up → column 0 (zenith)"
    );
    assert_eq!(
        down & 0x00ff_ffff,
        0x0099_9999,
        "looking down → last column (nadir)"
    );
}

/// `render_sky_fill` paints the panorama for a **gridless** view — the
/// same per-pixel sky sample the miss-ray path uses, with no grid present
/// (the CPU empty-scene background, matching the GPU).
#[test]
fn sky_fill_paints_panorama_gridless() {
    let sky = crate::sky::Sky::blue_gradient();
    let cam = Camera::from_yaw_pitch([0.0, 0.0, 0.0], 0.3, -0.4);
    let (w, h) = (48u32, 48u32);
    let cs = crate::camera_math::derive(&cam, w, h, 24.0, 24.0, 24.0);
    let settings = crate::opticast::OpticastSettings::for_oracle_framebuffer(w, h);
    let mut fb = vec![0u32; (w * h) as usize];
    // All-background z-buffer (+∞) → every pixel gets the sky.
    let zb = vec![f32::INFINITY; (w * h) as usize];
    render_sky_fill(&mut fb, &zb, w as usize, w, h, &cs, &settings, &sky);
    assert!(
        fb.iter().all(|&c| c >> 24 == 0x80),
        "every pixel sky-filled with the brightness byte set"
    );
    let top = fb[0];
    let bottom = fb[(h - 1) as usize * w as usize];
    assert_ne!(top, bottom, "sky gradient should vary with elevation");
    // A finite-z (terrain) pixel is left untouched.
    let mut fb2 = vec![0x1234_5678u32; (w * h) as usize];
    let mut zb2 = vec![f32::INFINITY; (w * h) as usize];
    zb2[0] = 10.0; // pretend a terrain hit at pixel 0
    render_sky_fill(&mut fb2, &zb2, w as usize, w, h, &cs, &settings, &sky);
    assert_eq!(fb2[0], 0x1234_5678, "finite-z pixel is not overwritten");
}
