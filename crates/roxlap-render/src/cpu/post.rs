//! From the marched frame to the window: mirror, downfilter, tint, posterize
//! and upscale.
use crate::{DitherMode, PosterizeConfig, RenderResolution};
use rayon::prelude::*;

/// The settings may change before a frame is presented. `finish` uses those
/// of the moment, except for the supersampling the frame was drawn with.
pub(super) struct Post {
    /// The scene is drawn at this size and scaled to the window.
    pub(super) resolution: RenderResolution,
    /// March at `logical x ssaa` and average back down. `1` is off.
    pub(super) ssaa: u32,
    /// `ssaa` of the last drawn frame.
    pub(super) drawn_ssaa: u32,
    /// Full-screen tint in the form of [`crate::Tint::quantized`], applied
    /// before `posterize`.
    pub(super) tint: Option<(u32, u8)>,
    pub(super) posterize: Option<PosterizeConfig>,
    /// Mirror the scene, but not the UI painted over it.
    pub(super) flip_x: bool,
    /// Whether the last drawn frame is mirrored yet. It may be shown twice.
    pub(super) flipped: bool,
    pub(super) capture_next: bool,
    pub(super) captured: Option<(Vec<u32>, u32, u32)>,
    /// The averaged, tinted and posterized scene. Unused without those.
    resolved: Vec<u32>,
    /// The scene scaled to the window. Unused if the sizes match.
    upscaled: Vec<u32>,
}

impl Default for Post {
    fn default() -> Self {
        Self {
            resolution: RenderResolution::Native,
            ssaa: 1,
            drawn_ssaa: 1,
            tint: None,
            posterize: None,
            flip_x: false,
            flipped: false,
            capture_next: false,
            captured: None,
            resolved: Vec::new(),
            upscaled: Vec::new(),
        }
    }
}

impl Post {
    /// Turn the marched `frame` of size `drawn` into a window-sized picture,
    /// ready to be shown or painted over. `None` if nothing was drawn.
    pub(super) fn finish<'a>(
        &'a mut self,
        frame: &'a mut [u32],
        drawn: (u32, u32),
        window: (u32, u32),
    ) -> Option<&'a mut [u32]> {
        let march_width = drawn.0 as usize;
        let frame = frame.get_mut(..march_width * drawn.1 as usize)?;
        if frame.is_empty() {
            return None;
        }
        if self.flip_x != self.flipped {
            self.flipped = self.flip_x;
            frame.par_chunks_mut(march_width).for_each(<[u32]>::reverse);
        }
        let logical = (drawn.0 / self.drawn_ssaa, drawn.1 / self.drawn_ssaa);
        let resolve = self.drawn_ssaa > 1 || self.posterize.is_some() || self.tint.is_some();
        let picture = if resolve {
            self.resolve(frame, march_width, logical);
            &mut self.resolved[..]
        } else {
            frame
        };
        // Captures have the scene's own size and no UI, like on the GPU.
        if std::mem::take(&mut self.capture_next) {
            self.captured = Some((picture.to_vec(), logical.0, logical.1));
        }
        if logical == window {
            return Some(picture);
        }
        upscale(picture, logical, &mut self.upscaled, window);
        Some(&mut self.upscaled)
    }

    fn resolve(&mut self, frame: &[u32], march_width: usize, (width, height): (u32, u32)) {
        let ssaa = self.drawn_ssaa as usize;
        // The tint is the same for every pixel, so look its blends up.
        let tint_luts = self.tint.map(|(color, strength)| {
            [16, 8, 0].map(|shift| {
                let tint = (color >> shift) & 0xff;
                std::array::from_fn::<_, 256, _>(|c| {
                    tint_channel(c as u32, tint, u32::from(strength))
                })
            })
        });
        let width = width as usize;
        self.resolved.resize(width * height as usize, 0);
        let rows = self.resolved.par_chunks_mut(width).enumerate();
        let posterize = self.posterize;
        rows.for_each(|(y, row)| {
            for (x, out) in row.iter_mut().enumerate() {
                let mut px = downfilter_pixel(frame, march_width, x, y, ssaa);
                if let Some([r, g, b]) = &tint_luts {
                    px = r[(px >> 16 & 0xff) as usize] << 16
                        | g[(px >> 8 & 0xff) as usize] << 8
                        | b[(px & 0xff) as usize];
                }
                *out = match posterize {
                    Some(cfg) => posterize_pixel(px, x, y, cfg),
                    None => px,
                };
            }
        });
    }
}

/// Nearest-neighbour, for hard pixels.
fn upscale(src: &[u32], from: (u32, u32), dst: &mut Vec<u32>, to: (u32, u32)) {
    let [src_w, src_h, dst_w, dst_h] = [from.0, from.1, to.0, to.1].map(|n| n as usize);
    dst.resize(dst_w * dst_h, 0);
    dst.par_chunks_mut(dst_w).enumerate().for_each(|(y, row)| {
        let src = &src[y * src_h / dst_h * src_w..][..src_w];
        for (x, out) in row.iter_mut().enumerate() {
            *out = src[x * src_w / dst_w];
        }
    });
}

/// RP.1 — box-average one `s × s` march block into a single logical pixel.
/// `fb` is the march framebuffer (`0x00RRGGBB`, row stride `march_w`); the
/// block's top-left is `(lx·s, ly·s)`. Per-channel round-to-nearest via integer
/// `(sum + n/2) / n` (matches round-half-away-from-zero). `s == 1` is the
/// identity (returns the source pixel unchanged).
fn downfilter_pixel(fb: &[u32], march_w: usize, lx: usize, ly: usize, s: usize) -> u32 {
    let (mut ar, mut ag, mut ab) = (0u32, 0u32, 0u32);
    for j in 0..s {
        let row = (ly * s + j) * march_w;
        for i in 0..s {
            let px = fb[row + lx * s + i];
            ar += (px >> 16) & 0xff;
            ag += (px >> 8) & 0xff;
            ab += px & 0xff;
        }
    }
    let n = (s * s) as u32;
    let half = n / 2;
    (((ar + half) / n) << 16) | (((ag + half) / n) << 8) | ((ab + half) / n)
}

/// RP.2 — dither threshold in `[0, 1)` for the logical pixel `(x, y)`.
/// [`DitherMode::None`] returns `0.5` so `floor(scaled + 0.5)` is a plain
/// round-to-nearest. Bayer is the classic `4×4` ordered matrix; `BlueNoise`
/// is interleaved-gradient noise (texture-free, non-repeating).
fn dither_offset(mode: DitherMode, x: usize, y: usize) -> f32 {
    match mode {
        DitherMode::None => 0.5,
        DitherMode::Bayer4x4 => {
            const B: [u8; 16] = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
            (f32::from(B[(y % 4) * 4 + (x % 4)]) + 0.5) / 16.0
        }
        DitherMode::BlueNoise => {
            // Jimenez interleaved-gradient noise.
            let f = (x as f32) * 0.067_110_56 + (y as f32) * 0.005_837_15;
            (52.982_918 * f.fract()).fract()
        }
    }
}

/// RP.2 — quantize one `0..=255` channel to `levels` evenly-spaced steps with
/// the given dither `offset` (`[0, 1)`). `levels <= 1` leaves it untouched.
fn quantize_channel(c: u32, levels: u8, offset: f32) -> u32 {
    if levels <= 1 {
        return c;
    }
    let m = f32::from(levels - 1);
    let scaled = (c as f32 / 255.0) * m;
    let q = (scaled + offset).floor().clamp(0.0, m);
    (q / m * 255.0).round() as u32
}

/// WT.2 — one channel of the tint blend, INTEGER on purpose:
/// `(c·(255−s₈) + t·s₈ + 127) / 255`. The GPU resolve runs this same
/// integer expression (`scene_resolve.wgsl`), so tinted frames are
/// bit-exact across backends regardless of driver float contraction —
/// an f32 lerp + round pair provably drifts ±1 from WGSL `mix` +
/// `pack4x8unorm` on ~2.5% of byte pairs. NB the workspace has two
/// OTHER rgb lerps with different rounding (`particles::lerp_tint`
/// truncates, cavegen's rounds via f32) — do not substitute either.
fn tint_channel(c: u32, t: u32, s8: u32) -> u32 {
    (c * (255 - s8) + t * s8 + 127) / 255
}

/// WT.2 — [`tint_channel`] over a packed `0x00RRGGBB` pixel. The
/// resolve loop uses per-channel LUTs built from the same function;
/// this scalar form is the reference (and the test surface).
#[cfg(test)]
fn tint_pixel(rgb: u32, tint: u32, s8: u32) -> u32 {
    let mut out = 0u32;
    for shift in [16, 8, 0] {
        out |= tint_channel((rgb >> shift) & 0xff, (tint >> shift) & 0xff, s8) << shift;
    }
    out
}

/// RP.2 — posterize one `0x00RRGGBB` logical pixel: per-channel quantization
/// with a per-pixel dither threshold (so banding becomes a stable pattern).
fn posterize_pixel(rgb: u32, x: usize, y: usize, cfg: PosterizeConfig) -> u32 {
    let off = dither_offset(cfg.dither, x, y);
    let r = quantize_channel((rgb >> 16) & 0xff, cfg.levels_r, off);
    let g = quantize_channel((rgb >> 8) & 0xff, cfg.levels_g, off);
    let b = quantize_channel(rgb & 0xff, cfg.levels_b, off);
    (r << 16) | (g << 8) | b
}

#[cfg(test)]
mod posterize_tests {
    use super::*;
    use crate::{DitherMode, PosterizeConfig};

    /// `levels <= 1` leaves a channel untouched (the byte-identical guard).
    #[test]
    fn levels_one_is_identity() {
        for c in [0, 1, 127, 128, 200, 255] {
            assert_eq!(quantize_channel(c, 1, 0.5), c);
            assert_eq!(quantize_channel(c, 0, 0.5), c);
        }
    }

    /// 2-level, no-dither quantization snaps to black/white at the midpoint.
    #[test]
    fn two_levels_round_to_nearest() {
        assert_eq!(quantize_channel(0, 2, 0.5), 0);
        assert_eq!(quantize_channel(127, 2, 0.5), 0);
        assert_eq!(quantize_channel(128, 2, 0.5), 255);
        assert_eq!(quantize_channel(255, 2, 0.5), 255);
    }

    /// 4 levels map to the evenly-spaced palette {0, 85, 170, 255}.
    #[test]
    fn four_levels_palette() {
        let p = |c| quantize_channel(c, 4, 0.5);
        assert_eq!(p(0), 0);
        assert_eq!(p(255), 255);
        assert_eq!(p(85), 85);
        assert_eq!(p(170), 170);
        // Every output is one of the 4 levels.
        for c in 0..=255u32 {
            assert!(matches!(p(c), 0 | 85 | 170 | 255), "c={c} → {}", p(c));
        }
    }

    /// `None` posterize round-trips the whole pixel unchanged (per channel
    /// `levels == 1`), and a uniform config touches every channel.
    #[test]
    fn posterize_pixel_per_channel() {
        let cfg = PosterizeConfig::uniform(2, DitherMode::None);
        // r=200→255, g=10→0, b=130→255.
        assert_eq!(posterize_pixel(0x00_c8_0a_82, 0, 0, cfg), 0x00_ff_00_ff);
    }

    // ---- WT.2: tint ----
    //
    // Cross-backend parity is STRUCTURAL, not tested: both backends run
    // the same integer expression (`tint_channel` here; the identical
    // u32 arithmetic in scene_resolve.wgsl), so there is no float
    // rounding to diverge — a previous f32 version provably drifted ±1
    // from WGSL `mix` + `pack4x8unorm` on ~2.5% of byte pairs, and its
    // "GPU emulation" test used the CPU's own formula (a tautology).
    // These tests pin the integer blend's PROPERTIES instead.

    /// s₈ = 0 is a byte-exact identity, s₈ = 255 paints the tint
    /// colour flat — for EVERY byte pair (brute force).
    #[test]
    fn tint_channel_endpoints_exact() {
        for c in 0..=255u32 {
            for t in 0..=255u32 {
                assert_eq!(super::tint_channel(c, t, 0), c);
                assert_eq!(super::tint_channel(c, t, 255), t);
            }
        }
    }

    /// The blend never leaves the [min(c,t), max(c,t)] interval and is
    /// monotone in the strength (brute force over a value lattice).
    #[test]
    fn tint_channel_bounded_and_monotone() {
        for &c in &[0u32, 1, 7, 100, 128, 254, 255] {
            for &t in &[0u32, 2, 64, 127, 200, 255] {
                let mut prev = super::tint_channel(c, t, 0);
                for s8 in 1..=255u32 {
                    let v = super::tint_channel(c, t, s8);
                    assert!(v >= c.min(t) && v <= c.max(t), "c={c} t={t} s8={s8}");
                    if t >= c {
                        assert!(v >= prev, "not monotone up: c={c} t={t} s8={s8}");
                    } else {
                        assert!(v <= prev, "not monotone down: c={c} t={t} s8={s8}");
                    }
                    prev = v;
                }
            }
        }
    }

    /// Hand-checked values + the packed per-channel form.
    #[test]
    fn tint_pixel_hand_checked() {
        // s8=128: 0→255 blends to (0·127 + 255·128 + 127)/255 = 128.
        assert_eq!(super::tint_channel(0, 255, 128), 128);
        // The reviewer's old ±1 witness pair, now exact by definition:
        // c=7, t=2, s8=26 (≈0.1): (7·229 + 2·26 + 127)/255 = 6.
        assert_eq!(super::tint_channel(7, 2, 26), 6);
        // Packed: r 200→100 s8=128 ⇒ (200·127+100·128+127)/255 = 150.
        assert_eq!(
            super::tint_pixel(0x00c8_0040, 0x0064_ff40, 128),
            0x0096_8040
        );
    }

    /// Dither pushes a near-boundary value across the threshold for some
    /// pixels but not others (so a flat ramp breaks into a stable pattern).
    #[test]
    fn dither_varies_by_pixel() {
        let cfg = PosterizeConfig::uniform(2, DitherMode::Bayer4x4);
        // Mid-grey 0x80 sits right at the 2-level boundary; Bayer must yield
        // both black and white across the 4×4 tile.
        let mut blacks = 0;
        let mut whites = 0;
        for y in 0..4 {
            for x in 0..4 {
                match posterize_pixel(0x00_80_80_80, x, y, cfg) & 0xff {
                    0 => blacks += 1,
                    255 => whites += 1,
                    other => panic!("unexpected {other}"),
                }
            }
        }
        assert!(blacks > 0 && whites > 0, "blacks={blacks} whites={whites}");
    }
}

#[cfg(test)]
mod downfilter_tests {
    use super::downfilter_pixel;

    /// `ssaa == 1` is the identity — every source pixel passes through
    /// unchanged (the byte-identical guarantee for the non-SSAA path).
    #[test]
    fn ssaa1_is_identity() {
        let fb = [0x00_12_34_56, 0x00_ab_cd_ef, 0x00_00_00_00, 0x00_ff_ff_ff];
        for (i, &px) in fb.iter().enumerate() {
            assert_eq!(downfilter_pixel(&fb, 2, i % 2, i / 2, 1), px);
        }
    }

    /// A uniform `s × s` block resolves to that exact colour (no drift).
    #[test]
    fn uniform_block_is_exact() {
        let fb = vec![0x00_40_80_c0_u32; 16]; // 4×4 march
        assert_eq!(downfilter_pixel(&fb, 4, 0, 0, 2), 0x00_40_80_c0);
        assert_eq!(downfilter_pixel(&fb, 4, 1, 1, 2), 0x00_40_80_c0);
    }

    /// 2×2 average with round-to-nearest, per channel independently.
    #[test]
    fn averages_with_rounding() {
        // Red: 0,0,0,2 → 2/4 = 0.5 → 1. Green: 10,10,10,10 → 10.
        // Blue: 0,1,2,3 → 6/4 = 1.5 → 2.
        let fb = [0x00_00_0a_00, 0x00_00_0a_01, 0x00_00_0a_02, 0x00_02_0a_03];
        assert_eq!(downfilter_pixel(&fb, 2, 0, 0, 2), 0x00_01_0a_02);
    }
}

#[cfg(test)]
mod finish_tests {
    use super::Post;

    #[test]
    fn a_full_tint_replaces_the_colour() {
        let mut post = Post {
            tint: Some((0x0012_3456, 255)),
            ..Default::default()
        };
        let mut frame = [0x00ab_cdef; 4];
        let picture = post.finish(&mut frame, (2, 2), (2, 2)).unwrap();
        assert_eq!(picture, [0x0012_3456; 4]);
    }

    #[test]
    fn a_capture_is_taken_once_and_before_scaling() {
        let mut post = Post {
            capture_next: true,
            ..Default::default()
        };
        let mut frame = [1, 2];
        let picture = post.finish(&mut frame, (1, 2), (1, 4)).unwrap();
        assert_eq!(picture, [1, 1, 2, 2]);
        assert_eq!(post.captured.take(), Some((vec![1, 2], 1, 2)));
        post.finish(&mut frame, (1, 2), (1, 4)).unwrap();
        assert_eq!(post.captured, None);
    }
}
