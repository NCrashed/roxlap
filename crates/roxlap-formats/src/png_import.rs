//! Import PNG sequences and animated PNG (APNG) into a
//! [`VoxelClip`](crate::voxel_clip::VoxelClip) of flat,
//! camera-facing voxel **slabs** — the truecolor counterpart of
//! [`crate::gif_import`] for Doom/Build-style billboard sprites (stage BB).
//! Feature-gated behind the `png` feature.
//!
//! Two entry points:
//! - [`voxel_clip_from_png_frames`](crate::png_import::voxel_clip_from_png_frames) —
//!   N independent PNG files, each a full
//!   frame (a "frame_000.png … frame_023.png" export), all the same size.
//! - [`voxel_clip_from_apng`](crate::png_import::voxel_clip_from_apng) — a
//!   single animated PNG (frames + per-frame
//!   delays + APNG dispose/blend compositing). A plain (non-animated) PNG is a
//!   1-frame clip.
//!
//! PNG carries real 8-bit alpha, but a [`VoxelClip`](crate::voxel_clip::VoxelClip) is RGB-only, so alpha is
//! resolved as a **cutout** at
//! [`PngImportOpts::alpha_cutoff`](crate::png_import::PngImportOpts::alpha_cutoff) (a pixel becomes
//! a voxel iff `alpha >= cutoff`). Per-pixel translucency is not preserved; for
//! a uniform fade use a translucent instance material + `alpha_mul`. See
//! the crate-internal `slab` module for the axis convention.

use crate::slab::{self, Pivot};
use crate::voxel_clip::{LoopMode, VoxelClip, VoxelFrame};

/// Options for the PNG importers.
#[derive(Debug, Clone)]
pub struct PngImportOpts {
    /// World size of one pixel-voxel.
    pub voxel_world_size: f32,
    /// Slab depth in voxels (extruded along +y). Clamped to `>= 1`.
    pub thickness: u32,
    /// Where the pivot sits (maps to the instance's world position).
    pub pivot: Pivot,
    /// Produced clip's loop mode.
    pub loop_mode: LoopMode,
    /// Frame duration (ms) for the sequence path / when an APNG delay is 0.
    pub default_frame_ms: u32,
    /// `max_keyframe_gap` forwarded to [`VoxelClip::from_frames_auto`].
    pub keyframe_gap: u32,
    /// Reject slabs larger than this bounding box (no silent downscale).
    pub max_dims: Option<[u32; 3]>,
    /// Minimum alpha (0..=255) for a pixel to become a voxel (cutout).
    /// Default 128.
    pub alpha_cutoff: u8,
}

impl Default for PngImportOpts {
    fn default() -> Self {
        Self {
            voxel_world_size: 1.0,
            thickness: 1,
            pivot: Pivot::BottomCenter,
            loop_mode: LoopMode::Loop,
            default_frame_ms: 100,
            keyframe_gap: 8,
            // QE.6b - default cap (mirrors GifImportOpts): opt out with
            // None for truly unbounded imports.
            max_dims: Some([4096, 4096, 4096]),
            alpha_cutoff: 128,
        }
    }
}

/// Failure modes of the PNG importers.
#[derive(Debug)]
pub enum PngImportError {
    /// The `png` decoder rejected the input (or an unsupported pixel format).
    Decode(String),
    /// No frames.
    Empty,
    /// Frames in a sequence disagree on size.
    SizeMismatch {
        /// Pixel size (width, height) of the first frame.
        expected: [u32; 2],
        /// Pixel size of the frame that disagreed.
        got: [u32; 2],
    },
    /// `durations_ms` length didn't match the frame count.
    DurationsLen,
    /// The slab bounding box exceeds [`PngImportOpts::max_dims`].
    TooLarge {
        /// The would-be slab dimensions, in voxels (x, y, z).
        dims: [u32; 3],
        /// The configured [`PngImportOpts::max_dims`] cap it exceeded.
        max: [u32; 3],
    },
}

impl core::fmt::Display for PngImportError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Decode(e) => write!(f, "PNG decode failed: {e}"),
            Self::Empty => write!(f, "no PNG frames"),
            Self::SizeMismatch { expected, got } => {
                write!(f, "PNG frame size {got:?} != expected {expected:?}")
            }
            Self::DurationsLen => write!(f, "durations length must match the frame count"),
            Self::TooLarge { dims, max } => {
                write!(f, "PNG slab {dims:?} exceeds max_dims {max:?}")
            }
        }
    }
}

impl std::error::Error for PngImportError {}

type Reader<'a> = png::Reader<std::io::Cursor<&'a [u8]>>;

struct Image {
    size: [u32; 2],
    rgba: Vec<u8>,
}

/// Expand palettes, sub-8-bit grayscale and tRNS before widening to RGBA.
fn open_png(bytes: &[u8]) -> Result<Reader<'_>, PngImportError> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND);
    decoder
        .read_info()
        .map_err(|e| PngImportError::Decode(e.to_string()))
}

fn decode_png(bytes: &[u8]) -> Result<Image, PngImportError> {
    next_image(&mut open_png(bytes)?)
}

fn next_image(reader: &mut Reader<'_>) -> Result<Image, PngImportError> {
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| PngImportError::Decode("image too large".into()))?;
    let mut buf = vec![0; size];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| PngImportError::Decode(e.to_string()))?;
    if info.bit_depth != png::BitDepth::Eight {
        return Err(PngImportError::Decode(format!(
            "unsupported bit depth {:?} (use 8-bit)",
            info.bit_depth
        )));
    }
    // png 0.18 expands Adam7 passes with the canvas stride. Pack narrow
    // subframes in place before discarding the unused part of the buffer.
    let canvas = reader.info();
    if canvas.interlaced && info.width < canvas.width {
        let stride = size / canvas.height as usize;
        for row in 1..info.height as usize {
            let start = row * stride;
            buf.copy_within(start..start + info.line_size, row * info.line_size);
        }
    }
    buf.truncate(info.buffer_size());
    Ok(Image {
        size: [info.width, info.height],
        rgba: widen_to_rgba(buf, info.color_type).map_err(PngImportError::Decode)?,
    })
}

/// Widen an 8-bit decoded scanline buffer of `ct` to RGBA8.
fn widen_to_rgba(src: Vec<u8>, ct: png::ColorType) -> Result<Vec<u8>, String> {
    let rgba = match ct {
        png::ColorType::Rgba => src,
        png::ColorType::Rgb => src
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[1], c[2], 255])
            .collect(),
        png::ColorType::GrayscaleAlpha => src
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[0], c[0], c[1]])
            .collect(),
        png::ColorType::Grayscale => src
            .as_chunks::<1>()
            .0
            .iter()
            .flat_map(|c| [c[0], c[0], c[0], 255])
            .collect(),
        png::ColorType::Indexed => {
            return Err("indexed PNG not expanded — re-export as RGBA".into());
        }
    };
    Ok(rgba)
}

/// Import a sequence of independent PNG frames (all the same size) into a clip.
/// `durations_ms` is either empty (uniform [`PngImportOpts::default_frame_ms`])
/// or one entry per frame.
///
/// # Errors
/// [`PngImportError::Empty`] / [`PngImportError::DurationsLen`] /
/// [`PngImportError::SizeMismatch`] / [`PngImportError::Decode`] /
/// [`PngImportError::TooLarge`].
pub fn voxel_clip_from_png_frames(
    frames: &[&[u8]],
    durations_ms: &[u32],
    opts: &PngImportOpts,
) -> Result<VoxelClip, PngImportError> {
    let (first, rest) = frames.split_first().ok_or(PngImportError::Empty)?;
    if !durations_ms.is_empty() && durations_ms.len() != frames.len() {
        return Err(PngImportError::DurationsLen);
    }

    let first = decode_png(first)?;
    let expected = first.size;
    let dims = opts.checked_dims(expected)?;
    let mut slabs = Vec::with_capacity(frames.len());
    slabs.push(first.into_slab(dims, opts.alpha_cutoff));
    for bytes in rest {
        let image = decode_png(bytes)?;
        if image.size != expected {
            return Err(PngImportError::SizeMismatch {
                expected,
                got: image.size,
            });
        }
        slabs.push(image.into_slab(dims, opts.alpha_cutoff));
    }
    Ok(opts.assemble(dims, &slabs, durations_ms))
}

impl PngImportOpts {
    fn checked_dims(&self, size: [u32; 2]) -> Result<[u32; 3], PngImportError> {
        slab::checked_dims(size, self.thickness, self.max_dims)
            .map_err(|slab::TooLarge { dims, max }| PngImportError::TooLarge { dims, max })
    }

    fn assemble(&self, dims: [u32; 3], frames: &[VoxelFrame], durations: &[u32]) -> VoxelClip {
        slab::assemble_clip(
            dims,
            self.pivot,
            self.voxel_world_size,
            self.loop_mode,
            frames,
            durations,
            self.default_frame_ms,
            self.keyframe_gap,
        )
    }
}

/// Import an animated PNG (APNG) into a clip — frames + per-frame delays, with
/// APNG dispose/blend compositing onto a persistent canvas (so sub-region
/// frames compose correctly). A non-animated PNG yields a 1-frame clip.
///
/// # Errors
/// As [`voxel_clip_from_png_frames`] (minus the sequence-only variants).
pub fn voxel_clip_from_apng(
    bytes: &[u8],
    opts: &PngImportOpts,
) -> Result<VoxelClip, PngImportError> {
    let mut reader = open_png(bytes)?;
    let info = reader.info();
    let dims = opts.checked_dims([info.width, info.height])?;
    let count = info.animation_control().map_or(1, |a| a.num_frames);
    // Without a frame control before its data, the first image is only a
    // fallback for viewers that can't animate. The count leaves it out.
    let fallback = info.animation_control().is_some() && info.frame_control().is_none();
    let mut canvas = slab::Canvas::new(dims, opts.alpha_cutoff);
    let mut frames = Vec::new();
    let mut durations = Vec::new();
    if fallback {
        next_image(&mut reader)?;
    }
    for _ in 0..count {
        let image = next_image(&mut reader)?;
        // A plain PNG replaces the full canvas and uses the caller's delay.
        let control = reader
            .info()
            .frame_control()
            .copied()
            .unwrap_or(png::FrameControl {
                delay_num: 0,
                ..Default::default()
            });
        frames.push(canvas.render(&image.frame(&control)));
        durations.push(delay_ms(&control, opts.default_frame_ms));
    }
    Ok(opts.assemble(dims, &frames, &durations))
}

impl Image {
    fn into_slab(self, dims: [u32; 3], cutoff: u8) -> VoxelFrame {
        slab::voxelize_rgba(&self.rgba, dims, cutoff)
    }

    fn frame(&self, control: &png::FrameControl) -> slab::Frame<'_> {
        slab::Frame {
            rgba: &self.rgba,
            size: self.size,
            offset: [control.x_offset, control.y_offset],
            blend: match control.blend_op {
                png::BlendOp::Source => slab::Blend::Source,
                png::BlendOp::Over => slab::Blend::Over,
            },
            dispose: match control.dispose_op {
                png::DisposeOp::None => slab::Disposal::Keep,
                png::DisposeOp::Background => slab::Disposal::Background,
                png::DisposeOp::Previous => slab::Disposal::Previous,
            },
        }
    }
}

fn delay_ms(c: &png::FrameControl, default_ms: u32) -> u32 {
    // APNG specifies hundredths of a second when the denominator is zero.
    let denominator = match c.delay_den {
        0 => 100,
        n => u32::from(n),
    };
    match u32::from(c.delay_num) * 1000 / denominator {
        0 => default_ms,
        ms => ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn px(r: u8, g: u8, b: u8, a: u8) -> [u8; 4] {
        [r, g, b, a]
    }
    fn make_rgba(w: usize, h: usize, pixels: &[[u8; 4]]) -> Vec<u8> {
        assert_eq!(pixels.len(), w * h);
        pixels.iter().flat_map(|p| p.iter().copied()).collect()
    }
    fn encode_png(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
        encode_pixels(w, h, png::ColorType::Rgba, png::BitDepth::Eight, rgba)
    }

    fn encode_pixels(
        w: u32,
        h: u32,
        color: png::ColorType,
        depth: png::BitDepth,
        pixels: &[u8],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut out, w, h);
            enc.set_color(color);
            enc.set_depth(depth);
            let mut writer = enc.write_header().unwrap();
            writer.write_image_data(pixels).unwrap();
        }
        out
    }
    fn solid(frame: &crate::voxel_clip::VoxelFrame) -> usize {
        frame.colors.len()
    }

    #[test]
    fn png_sequence_imports_frames_dims_and_cutout() {
        let t = px(0, 0, 0, 0);
        let f0 = make_rgba(2, 2, &[px(255, 0, 0, 255), t, t, t]); // 1 opaque
        let f1 = make_rgba(2, 2, &[px(0, 255, 0, 255), px(0, 255, 0, 255), t, t]); // 2 opaque
        let p0 = encode_png(2, 2, &f0);
        let p1 = encode_png(2, 2, &f1);
        let clip =
            voxel_clip_from_png_frames(&[&p0, &p1], &[60, 120], &PngImportOpts::default()).unwrap();
        assert_eq!(clip.dims, [2, 1, 2]);
        let dec = clip.decode().unwrap();
        assert_eq!(dec.frame_count(), 2);
        assert_eq!(dec.durations, vec![60, 120]);
        assert_eq!(solid(&dec.frames[0]), 1);
        assert_eq!(solid(&dec.frames[1]), 2);
        assert_eq!(dec.frames[0].colors[0] & 0x00ff_ffff, 0x00ff_0000); // truecolor red
    }

    #[test]
    fn png_alpha_cutoff_thresholds_voxels() {
        // One pixel at alpha 100.
        let img = make_rgba(1, 1, &[px(200, 200, 200, 100)]);
        let p = encode_png(1, 1, &img);
        // Default cutoff 128 ⇒ dropped (air).
        let dec = voxel_clip_from_png_frames(&[&p], &[], &PngImportOpts::default())
            .unwrap()
            .decode()
            .unwrap();
        assert_eq!(solid(&dec.frames[0]), 0);
        // Cutoff 50 ⇒ kept.
        let opts = PngImportOpts {
            alpha_cutoff: 50,
            ..Default::default()
        };
        let dec = voxel_clip_from_png_frames(&[&p], &[], &opts)
            .unwrap()
            .decode()
            .unwrap();
        assert_eq!(solid(&dec.frames[0]), 1);
    }

    #[test]
    fn png_sequence_size_mismatch_is_rejected() {
        let a = encode_png(2, 2, &make_rgba(2, 2, &[px(1, 2, 3, 255); 4]));
        let b = encode_png(3, 1, &make_rgba(3, 1, &[px(1, 2, 3, 255); 3]));
        let opts = PngImportOpts {
            max_dims: Some([2, 1, 2]),
            ..Default::default()
        };
        let err = voxel_clip_from_png_frames(&[&a, &b], &[], &opts).unwrap_err();
        assert!(matches!(
            err,
            PngImportError::SizeMismatch {
                expected: [2, 2],
                got: [3, 1]
            }
        ));
        assert_eq!(err.to_string(), "PNG frame size [3, 1] != expected [2, 2]");
        for result in [
            voxel_clip_from_png_frames(&[&b], &[], &opts),
            voxel_clip_from_apng(&b, &opts),
        ] {
            let err = result.unwrap_err();
            assert!(matches!(err, PngImportError::TooLarge { .. }));
            assert_eq!(
                err.to_string(),
                "PNG slab [3, 1, 1] exceeds max_dims [2, 1, 2]"
            );
        }
    }

    #[test]
    fn png_sequence_checks_count_before_decoding() {
        let opts = PngImportOpts::default();
        let err = voxel_clip_from_png_frames(&[], &[1], &opts).unwrap_err();
        assert_eq!(err.to_string(), "no PNG frames");
        let err = voxel_clip_from_png_frames(&[b"bad"], &[1, 2], &opts).unwrap_err();
        assert_eq!(
            err.to_string(),
            "durations length must match the frame count"
        );
        let err = voxel_clip_from_png_frames(&[b"bad"], &[], &opts).unwrap_err();
        assert!(err.to_string().starts_with("PNG decode failed: "));
    }

    #[test]
    fn single_png_matches_an_animation_with_default_timing() {
        use png::ColorType::{Grayscale, GrayscaleAlpha, Rgb};
        let opts = PngImportOpts {
            thickness: 0,
            default_frame_ms: 43,
            ..Default::default()
        };
        for (color, pixels, expected) in [
            (Rgb, &[1, 2, 3][..], 0x8001_0203),
            (Grayscale, &[29], 0x801d_1d1d),
            (GrayscaleAlpha, &[17, 128], 0x8011_1111),
        ] {
            let bytes = encode_pixels(1, 1, color, png::BitDepth::Eight, pixels);
            let clip = voxel_clip_from_apng(&bytes, &opts).unwrap();
            assert_eq!(clip.dims, [1, 1, 1]);
            assert_eq!(clip.durations, [43]);
            assert_eq!(clip.decode().unwrap().frames[0].colors, [expected]);
            assert_eq!(
                clip,
                voxel_clip_from_png_frames(&[&bytes], &[43], &opts).unwrap()
            );
        }
        let bytes = encode_pixels(1, 1, Grayscale, png::BitDepth::Sixteen, &[1, 2]);
        for result in [
            voxel_clip_from_apng(&bytes, &opts),
            voxel_clip_from_png_frames(&[&bytes], &[], &opts),
        ] {
            assert!(
                matches!(result, Err(PngImportError::Decode(msg)) if msg.contains("unsupported bit depth"))
            );
        }
    }

    #[test]
    fn apng_blends_before_disposal_and_respects_frame_offsets() {
        use png::BlendOp::{Over, Source};
        use png::DisposeOp::{Background, Previous};
        let mut bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut bytes, 2, 2);
            enc.set_color(png::ColorType::Rgba);
            enc.set_animated(5, 0).unwrap();
            enc.set_frame_delay(1, 0).unwrap();
            let mut writer = enc.write_header().unwrap();
            writer
                .write_image_data(&[255, 0, 0, 255].repeat(4))
                .unwrap();
            writer.set_frame_dimension(1, 1).unwrap();
            for (x, y, delay, blend, dispose, pixel) in [
                (1, 1, 1, Over, Previous, [0, 0, 255, 128]),
                (0, 1, 0, Source, png::DisposeOp::None, [0; 4]),
                (1, 0, 1, Over, Background, [0, 255, 0, 255]),
                (0, 0, 0, Over, png::DisposeOp::None, [0; 4]),
            ] {
                writer.set_frame_position(x, y).unwrap();
                writer.set_frame_delay(delay, 3).unwrap();
                writer.set_blend_op(blend).unwrap();
                writer.set_dispose_op(dispose).unwrap();
                writer.write_image_data(&pixel).unwrap();
            }
        }
        let opts = PngImportOpts {
            default_frame_ms: 17,
            ..Default::default()
        };
        let clip = voxel_clip_from_apng(&bytes, &opts).unwrap();
        assert_eq!(clip.durations, [10, 333, 17, 333, 17]);
        let frames = clip.decode().unwrap().frames;
        let red = 0x80ff_0000;
        assert_eq!(frames[0].colors, [red; 4]);
        assert_eq!(frames[1].colors, [red, red, 0x807f_0080, red]);
        assert_eq!(frames[2].colors, [red; 3]);
        assert_eq!(frames[3].colors, [red, red, 0x8000_ff00]);
        assert_eq!(frames[4].occupancy, [2, 1]);
        assert_eq!(frames[4].colors, [red; 2]);
    }

    #[test]
    fn apng_applies_cutoff_after_accumulating_partial_alpha() {
        let mut bytes = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut bytes, 2, 1);
            enc.set_color(png::ColorType::Rgba);
            enc.set_animated(2, 0).unwrap();
            let mut writer = enc.write_header().unwrap();
            writer
                .write_image_data(&[156, 109, 16, 100, 255, 0, 0, 255])
                .unwrap();
            writer.set_blend_op(png::BlendOp::Over).unwrap();
            writer
                .write_image_data(&[61, 99, 220, 61, 0, 0, 0, 1])
                .unwrap();
        }
        // The first pixel reaches alpha 61 + floor(100 * 194 / 255) = 137.
        let opts = PngImportOpts {
            alpha_cutoff: 137,
            ..Default::default()
        };
        let frames = voxel_clip_from_apng(&bytes, &opts)
            .unwrap()
            .decode()
            .unwrap()
            .frames;
        assert_eq!(frames[0].colors, [0x80ff_0000]);
        assert_eq!(frames[1].colors, [0x8085_6a40, 0x80fe_0000]);
    }

    #[test]
    fn narrow_apng_frames_keep_every_row_with_and_without_interlacing() {
        // The png encoder writes sequential rows. The Adam7 fixture encodes
        // the same red canvas and the same green-over-blue right column.
        let adam7 = include_bytes!("../tests/fixtures/adam7-subframe.png");
        let mut sequential = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut sequential, 2, 2);
            enc.set_color(png::ColorType::Rgba);
            enc.set_animated(2, 0).unwrap();
            let mut writer = enc.write_header().unwrap();
            writer
                .write_image_data(&[255, 0, 0, 255].repeat(4))
                .unwrap();
            writer.set_frame_dimension(1, 2).unwrap();
            writer.set_frame_position(1, 0).unwrap();
            writer
                .write_image_data(&[0, 255, 0, 255, 0, 0, 255, 255])
                .unwrap();
        }
        for bytes in [adam7.as_slice(), &sequential] {
            let clip = voxel_clip_from_apng(bytes, &PngImportOpts::default()).unwrap();
            let frames = clip.decode().unwrap().frames;
            let red = 0x80ff_0000;
            assert_eq!(frames[0].colors, [red; 4]);
            assert_eq!(frames[1].colors, [red, red, 0x8000_00ff, 0x8000_ff00]);
        }
    }

    #[test]
    fn apng_imports_animated_frames() {
        // 2-frame full-canvas APNG (the encoder's default Source/None frames).
        let f0 = make_rgba(2, 1, &[px(255, 0, 0, 255), px(0, 0, 0, 0)]);
        let f1 = make_rgba(2, 1, &[px(0, 255, 0, 255), px(0, 0, 255, 255)]);
        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut out, 2, 1);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            enc.set_animated(2, 0).unwrap();
            enc.set_frame_delay(5, 100).unwrap(); // 50 ms
            let mut writer = enc.write_header().unwrap();
            writer.write_image_data(&f0).unwrap();
            writer.write_image_data(&f1).unwrap();
        }
        let dec = voxel_clip_from_apng(&out, &PngImportOpts::default())
            .unwrap()
            .decode()
            .unwrap();
        assert_eq!(dec.frame_count(), 2);
        assert_eq!(dec.dims, [2, 1, 1]);
        assert_eq!(solid(&dec.frames[0]), 1); // one opaque pixel
        assert_eq!(solid(&dec.frames[1]), 2);
        assert!(dec.durations.iter().all(|&d| d == 50));
    }

    /// The default image can be a fallback that is not a frame.
    #[test]
    fn apng_skips_a_separate_default_image() {
        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut out, 1, 1);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            enc.set_animated(2, 0).unwrap();
            enc.set_sep_def_img(true).unwrap();
            enc.set_frame_delay(5, 100).unwrap();
            let mut writer = enc.write_header().unwrap();
            for pixel in [[9, 0, 0, 255], [0, 9, 0, 255], [0, 0, 9, 255]] {
                writer.write_image_data(&pixel).unwrap();
            }
        }
        let clip = voxel_clip_from_apng(&out, &PngImportOpts::default())
            .unwrap()
            .decode()
            .unwrap();
        let colors: Vec<_> = clip.frames.iter().map(|f| f.colors[0]).collect();
        assert_eq!(colors, [0x8000_0900, 0x8000_0009]);
        assert_eq!(clip.durations, [50, 50]);
    }
}
