//! Import an animated GIF into a [`VoxelClip`](crate::voxel_clip::VoxelClip) of flat, camera-facing
//! voxel **slabs** — the authoring bridge for Doom/Build-style billboard
//! sprites (stage **BB**; see `PORTING-BILLBOARD.md`). Feature-gated behind
//! the `gif` feature.
//!
//! Each GIF frame becomes one [`VoxelFrame`](crate::voxel_clip::VoxelFrame) slab of dims
//! `[W, thickness, H]`: every non-transparent pixel becomes a voxel, every
//! transparent pixel is air (a 1-bit cutout — GIF carries only a single
//! transparent palette index). The slab is 1 voxel thick by default
//! (`thickness`), so a camera-facing instance reads as flat pixel art while
//! still being a real voxel volume that casts + receives shadows.
//!
//! ## Axis convention
//!
//! Image **column → local +x** (right), image **row → local +z** (up; the
//! top image row maps to the highest `z`), and **local +y → depth** (the
//! `thickness` axis, the slab's normal). A `Cylindrical` billboard then
//! orients `forward = +y` toward the camera, `up = +z = world up`. Pixel
//! colours are packed voxlap-style `0x80RRGGBB` (neutral brightness byte);
//! a pure-black pixel is nudged to `0x010101` because `rgb == 0` is the
//! engine's air/empty sentinel.
//!
//! ## What this does NOT do
//!
//! Material assignment (e.g. an additive glow for fire) is **not** part of
//! the importer: a `VoxelClip` carries geometry + colour only. A whole-clip
//! glow is a per-instance concern — define an additive `Material` and set it
//! on the clip instance (`set_sprite_instance_material`) — so the importer
//! stays a pure geometry bridge.

use crate::slab;
use crate::voxel_clip::{LoopMode, VoxelClip};

/// Re-exported from `crate::slab` — where the clip's pivot sits in the slab.
pub use crate::slab::Pivot;

/// Options for [`voxel_clip_from_gif`].
#[derive(Debug, Clone)]
pub struct GifImportOpts {
    /// World size of one pixel-voxel (forwarded to the clip).
    pub voxel_world_size: f32,
    /// Slab depth in voxels (the silhouette is extruded along +y). `1` is a
    /// flat card; `> 1` gives a thicker shadow body. Clamped to `>= 1`.
    pub thickness: u32,
    /// Where the pivot sits (maps to the instance's world position).
    pub pivot: Pivot,
    /// Playback loop mode for the produced clip (GIFs loop by default).
    pub loop_mode: LoopMode,
    /// Frame duration (ms) used when a GIF frame's delay is `0`.
    pub default_frame_ms: u32,
    /// `max_keyframe_gap` forwarded to [`VoxelClip::from_frames_auto`].
    pub keyframe_gap: u32,
    /// Reject GIFs larger than this slab bounding box (no silent downscale).
    /// `None` ⇒ no limit.
    pub max_dims: Option<[u32; 3]>,
}

impl Default for GifImportOpts {
    fn default() -> Self {
        Self {
            voxel_world_size: 1.0,
            thickness: 1,
            pivot: Pivot::BottomCenter,
            loop_mode: LoopMode::Loop,
            default_frame_ms: 100,
            keyframe_gap: 8,
            // QE.6b - default cap: a hostile GIF can declare u16-max
            // dimensions (a ~16 GiB RGBA canvas). 4096 square covers any
            // real billboard sprite; opt out with None if you truly
            // want unbounded (no silent downscale either way).
            max_dims: Some([4096, 4096, 4096]),
        }
    }
}

/// Failure modes of [`voxel_clip_from_gif`].
#[derive(Debug)]
pub enum GifImportError {
    /// The `gif` decoder rejected the input.
    Decode(String),
    /// No frames decoded (empty / zero-sized GIF).
    Empty,
    /// The slab bounding box exceeds [`GifImportOpts::max_dims`].
    TooLarge {
        /// The would-be slab dimensions, in voxels (x, y, z).
        dims: [u32; 3],
        /// The configured [`GifImportOpts::max_dims`] cap it exceeded.
        max: [u32; 3],
    },
}

impl core::fmt::Display for GifImportError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Decode(e) => write!(f, "GIF decode failed: {e}"),
            Self::Empty => write!(f, "GIF has no frames"),
            Self::TooLarge { dims, max } => {
                write!(f, "GIF slab {dims:?} exceeds max_dims {max:?}")
            }
        }
    }
}

impl std::error::Error for GifImportError {}

/// Decode an animated GIF into a [`VoxelClip`] of flat voxel slabs.
///
/// Per-frame GIF delays (centiseconds) become clip durations (ms; a `0`
/// delay falls back to [`GifImportOpts::default_frame_ms`]). Frame
/// disposal methods (`Background` / `Previous`) are honoured so partial
/// frames composite correctly onto a persistent canvas before voxelization.
///
/// # Errors
/// [`GifImportError::Decode`] on a malformed GIF, [`GifImportError::Empty`]
/// if no frames decode, or [`GifImportError::TooLarge`] if the slab exceeds
/// `opts.max_dims`.
pub fn voxel_clip_from_gif(
    bytes: &[u8],
    opts: &GifImportOpts,
) -> Result<VoxelClip, GifImportError> {
    let decode_error = |e: gif::DecodingError| GifImportError::Decode(e.to_string());
    let mut decoder = gif::DecodeOptions::new();
    decoder.set_color_output(gif::ColorOutput::RGBA);
    let mut reader = decoder.read_info(bytes).map_err(decode_error)?;
    let size = [u32::from(reader.width()), u32::from(reader.height())];
    if size.contains(&0) {
        return Err(GifImportError::Empty);
    }
    let dims = slab::checked_dims(size, opts.thickness, opts.max_dims)
        .map_err(|slab::TooLarge { dims, max }| GifImportError::TooLarge { dims, max })?;

    // GIF has binary alpha. Any non-transparent pixel is solid.
    let mut canvas = slab::Canvas::new(dims, 1);
    let mut frames = Vec::new();
    let mut durations = Vec::new();
    while let Some(frame) = reader.read_next_frame().map_err(decode_error)? {
        frames.push(canvas.render(&slab::Frame::from(frame)));
        durations.push(match frame.delay {
            0 => opts.default_frame_ms,
            cs => u32::from(cs) * 10,
        });
    }
    if frames.is_empty() {
        return Err(GifImportError::Empty);
    }
    Ok(slab::assemble_clip(
        dims,
        opts.pivot,
        opts.voxel_world_size,
        opts.loop_mode,
        &frames,
        &durations,
        opts.default_frame_ms,
        opts.keyframe_gap,
    ))
}

impl<'a> From<&'a gif::Frame<'_>> for slab::Frame<'a> {
    fn from(frame: &'a gif::Frame<'_>) -> Self {
        Self {
            rgba: &frame.buffer,
            offset: [u32::from(frame.left), u32::from(frame.top)],
            size: [u32::from(frame.width), u32::from(frame.height)],
            blend: slab::Blend::Over,
            dispose: match frame.dispose {
                gif::DisposalMethod::Any | gif::DisposalMethod::Keep => slab::Disposal::Keep,
                gif::DisposalMethod::Background => slab::Disposal::Background,
                gif::DisposalMethod::Previous => slab::Disposal::Previous,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel_clip::VoxelFrame;

    /// Encode a sequence of RGBA frames into in-memory GIF bytes for tests.
    /// `frames` are `(rgba, delay_cs)`; each is `w×h` RGBA (alpha 0 = transparent).
    fn encode_gif(w: u16, h: u16, frames: &[(Vec<u8>, u16)]) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut enc = gif::Encoder::new(&mut out, w, h, &[]).unwrap();
            enc.set_repeat(gif::Repeat::Infinite).unwrap();
            for (rgba, delay) in frames {
                let mut buf = rgba.clone();
                let mut frame = gif::Frame::from_rgba(w, h, &mut buf);
                frame.delay = *delay;
                enc.write_frame(&frame).unwrap();
            }
        }
        out
    }

    /// Total solid voxels in a decoded clip frame (= colour-run length).
    fn solid(frame: &VoxelFrame) -> usize {
        frame.colors.len()
    }

    fn px(r: u8, g: u8, b: u8, a: u8) -> [u8; 4] {
        [r, g, b, a]
    }

    fn make_rgba(w: usize, h: usize, pixels: &[[u8; 4]]) -> Vec<u8> {
        assert_eq!(pixels.len(), w * h);
        pixels.iter().flat_map(|p| p.iter().copied()).collect()
    }

    #[test]
    fn imports_frames_dims_durations_and_cutout() {
        // 2×2. Frame 0: top-left red opaque, rest transparent (1 voxel).
        // Frame 1: top row green opaque, bottom transparent (2 voxels).
        let t = px(0, 0, 0, 0);
        let f0 = make_rgba(2, 2, &[px(255, 0, 0, 255), t, t, t]);
        let f1 = make_rgba(2, 2, &[px(0, 255, 0, 255), px(0, 255, 0, 255), t, t]);
        let bytes = encode_gif(2, 2, &[(f0, 5), (f1, 10)]);

        let clip = voxel_clip_from_gif(&bytes, &GifImportOpts::default()).unwrap();
        assert_eq!(clip.dims, [2, 1, 2]);
        let dec = clip.decode().unwrap();
        assert_eq!(dec.frame_count(), 2);
        assert_eq!(dec.durations, vec![50, 100]); // 5cs→50ms, 10cs→100ms
        assert_eq!(solid(&dec.frames[0]), 1);
        assert_eq!(solid(&dec.frames[1]), 2);
        // Colour is packed 0x80RRGGBB with the neutral brightness byte.
        assert_eq!(dec.frames[0].colors[0] >> 24, 0x80);
        assert_eq!(dec.frames[0].colors[0] & 0x00ff_ffff, 0x00ff_0000); // red
    }

    #[test]
    fn clipped_gif_frames_dispose_only_their_visible_rectangle() {
        use gif::DisposalMethod::{Any, Background, Keep, Previous};
        let mut bytes = Vec::new();
        {
            let palette = [0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255];
            let mut enc = gif::Encoder::new(&mut bytes, 3, 2, &palette).unwrap();
            for (left, top, width, height, dispose, pixels) in [
                (0, 0, 3, 1, Keep, &[1, 1, 1][..]),
                (1, 0, 2, 1, Previous, &[2, 0]),
                // The second row still starts at source column zero after clipping.
                (2, 0, 3, 2, Background, &[2, 1, 1, 3, 1, 1]),
                (1, 1, 1, 2, Any, &[3, 2]),
                (4, 0, 1, 1, Background, &[2]),
            ] {
                let mut frame = gif::Frame::from_indexed_pixels(width, height, pixels, Some(0));
                frame.left = left;
                frame.top = top;
                frame.dispose = dispose;
                enc.write_frame(&frame).unwrap();
            }
        }
        let opts = GifImportOpts {
            default_frame_ms: 37,
            thickness: 0,
            max_dims: Some([3, 1, 2]),
            ..Default::default()
        };
        let clip = voxel_clip_from_gif(&bytes, &opts).unwrap();
        assert_eq!(clip.dims, [3, 1, 2]);
        assert_eq!(clip.durations, [37; 5]);
        let frames = clip.decode().unwrap().frames;
        let (red, green, blue) = (0x80ff_0000, 0x8000_ff00, 0x8000_00ff);
        assert_eq!(frames[0].colors, [red, red, red]);
        assert_eq!(frames[1].colors, [red, green, red]);
        assert_eq!(frames[2].colors, [red, red, blue, green]);
        assert_eq!(frames[3].colors, [red, blue, red]);
        assert_eq!(frames[4], frames[3]);
    }

    #[test]
    fn gif_errors_distinguish_bad_input_and_empty_screens() {
        let opts = GifImportOpts::default();
        let err = voxel_clip_from_gif(b"bad", &opts).unwrap_err();
        assert!(err.to_string().starts_with("GIF decode failed: "));
        for axis in [6, 8] {
            let mut bytes = encode_gif(1, 1, &[(vec![255; 4], 1)]);
            bytes[axis] = 0;
            assert_eq!(
                voxel_clip_from_gif(&bytes, &opts).unwrap_err().to_string(),
                "GIF has no frames"
            );
        }
    }

    #[test]
    fn thickness_extrudes_voxel_count() {
        let f0 = make_rgba(2, 1, &[px(10, 20, 30, 255), px(40, 50, 60, 255)]);
        let bytes = encode_gif(2, 1, &[(f0, 5)]);
        let opts = GifImportOpts {
            thickness: 3,
            ..Default::default()
        };
        let clip = voxel_clip_from_gif(&bytes, &opts).unwrap();
        assert_eq!(clip.dims, [2, 3, 1]);
        let dec = clip.decode().unwrap();
        // 2 opaque pixels × 3 depth layers.
        assert_eq!(solid(&dec.frames[0]), 6);
    }

    #[test]
    fn black_pixel_is_not_swallowed_by_air_sentinel() {
        let f0 = make_rgba(1, 1, &[px(0, 0, 0, 255)]);
        let bytes = encode_gif(1, 1, &[(f0, 5)]);
        let clip = voxel_clip_from_gif(&bytes, &GifImportOpts::default()).unwrap();
        let dec = clip.decode().unwrap();
        assert_eq!(solid(&dec.frames[0]), 1);
        assert_ne!(dec.frames[0].colors[0] & 0x00ff_ffff, 0); // nudged off sentinel
    }

    #[test]
    fn rejects_oversize() {
        let f0 = make_rgba(2, 2, &[px(1, 2, 3, 255); 4]);
        let bytes = encode_gif(2, 2, &[(f0, 5)]);
        let opts = GifImportOpts {
            max_dims: Some([1, 1, 1]),
            ..Default::default()
        };
        let err = voxel_clip_from_gif(&bytes, &opts).unwrap_err();
        assert!(matches!(err, GifImportError::TooLarge { .. }));
        assert_eq!(
            err.to_string(),
            "GIF slab [2, 1, 2] exceeds max_dims [1, 1, 1]"
        );
    }

    #[test]
    fn pivot_bottom_center_sits_at_feet() {
        let f0 = make_rgba(2, 4, &[px(9, 9, 9, 255); 8]);
        let bytes = encode_gif(2, 4, &[(f0, 5)]);
        let clip = voxel_clip_from_gif(&bytes, &GifImportOpts::default()).unwrap();
        assert_eq!(clip.pivot, [1.0, 0.5, 0.0]); // [w/2, thickness/2, 0]
    }
}
