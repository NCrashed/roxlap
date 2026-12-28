//! Conversions between asset files.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use roxlap_formats::gif_import::{GifImportOpts, voxel_clip_from_gif};
use roxlap_formats::kv6::{self, Kv6};
use roxlap_formats::png_import::{PngImportOpts, voxel_clip_from_apng, voxel_clip_from_png_frames};
use roxlap_formats::vox;
use roxlap_formats::voxel_clip::{LoopMode, VoxelClip};

use crate::{in_file, is_same_file, read, write};

fn parse_vox_models(bytes: &[u8]) -> Result<Vec<Kv6>, String> {
    let f = vox::parse(bytes).map_err(|e| e.to_string())?;
    let models = f.to_kv6_models();
    if models.is_empty() {
        return Err("the .vox file contains no models".to_string());
    }
    Ok(models)
}

pub fn vox2kv6(input: &Path, output: &Path) -> Result<(), String> {
    let models = parse_vox_models(&read(input)?).map_err(in_file(input))?;
    if models.len() == 1 {
        return write(output, &kv6::serialize(&models[0]));
    }
    // Multi-model: out.kv6 → out_0.kv6, out_1.kv6, …
    let stem = output.file_stem().unwrap_or(OsStr::new("out"));
    let ext = output.extension().unwrap_or(OsStr::new("kv6"));
    let numbered = |i| {
        let mut name = stem.to_os_string();
        name.push(format!("_{i}."));
        name.push(ext);
        output.with_file_name(name)
    };
    let outputs: Vec<PathBuf> = (0..models.len()).map(numbered).collect();
    // Before writing any of them.
    if let Some(clash) = outputs.iter().find(|path| is_same_file(input, path)) {
        return Err(format!("the output {} is also the input", clash.display()));
    }
    for (path, model) in outputs.iter().zip(&models) {
        write(path, &kv6::serialize(model))?;
    }
    Ok(())
}

pub fn vox2rvc(input: &Path, output: &Path, frame_ms: u32) -> Result<(), String> {
    let clip = vox_to_clip(&read(input)?, frame_ms).map_err(in_file(input))?;
    write(output, &clip.serialize())
}

/// The conversion core, fs-free for tests: every `.vox` model becomes
/// one clip frame (auto keyframe/delta encoding, looping).
fn vox_to_clip(bytes: &[u8], frame_ms: u32) -> Result<VoxelClip, String> {
    let models = parse_vox_models(bytes)?;
    VoxelClip::from_kv6_frames_auto(&models, 1.0, LoopMode::Loop, &[], frame_ms, 0)
        .map_err(|e| format!("building the clip: {e:?} (all models must share one size)"))
}

pub fn kv62vox(input: &Path, output: &Path) -> Result<(), String> {
    let kv6 = kv6::parse(&read(input)?).map_err(in_file(input))?;
    write(output, &kv6_to_vox(&kv6).map_err(in_file(input))?)
}

pub fn kv6_to_vox(kv6: &Kv6) -> Result<Vec<u8>, String> {
    let file = vox::VoxFile::try_from_kv6(kv6).map_err(|e| match e {
        vox::ExportError::BadModelSize { x, y, z } => {
            format!("a {x}x{y}x{z} model doesn't fit a .vox, which holds 1 to 256 voxels per side")
        }
        other => other.to_string(),
    })?;
    Ok(vox::serialize(&file))
}

pub fn gif2rvc(input: &Path, output: &Path, thickness: u32) -> Result<(), String> {
    let opts = GifImportOpts {
        thickness,
        ..GifImportOpts::default()
    };
    let clip = voxel_clip_from_gif(&read(input)?, &opts).map_err(in_file(input))?;
    write(output, &clip.serialize())
}

pub fn png2rvc_apng(input: &Path, output: &Path, thickness: u32) -> Result<(), String> {
    let opts = PngImportOpts {
        thickness,
        ..PngImportOpts::default()
    };
    let clip = voxel_clip_from_apng(&read(input)?, &opts).map_err(in_file(input))?;
    write(output, &clip.serialize())
}

pub fn png2rvc_frames(inputs: &[&Path], output: &Path) -> Result<(), String> {
    let bytes: Vec<Vec<u8>> = inputs.iter().map(|p| read(p)).collect::<Result<_, _>>()?;
    let frames: Vec<&[u8]> = bytes.iter().map(Vec::as_slice).collect();
    // Uniform default timing; per-frame delays belong to the APNG form.
    let clip = voxel_clip_from_png_frames(&frames, &[], &PngImportOpts::default())
        .map_err(|e| e.to_string())?;
    write(output, &clip.serialize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{scratch, test_vox};

    /// Encode RGBA frames as in-memory GIF bytes (mirror of the
    /// `roxlap-formats` gif_import test helper).
    fn encode_gif(w: u16, h: u16, frames: &[(Vec<u8>, u16)]) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut enc = gif::Encoder::new(&mut out, w, h, &[]).expect("gif encoder");
            enc.set_repeat(gif::Repeat::Infinite).expect("repeat");
            for (rgba, delay) in frames {
                let mut buf = rgba.clone();
                let mut frame = gif::Frame::from_rgba(w, h, &mut buf);
                frame.delay = *delay;
                enc.write_frame(&frame).expect("write frame");
            }
        }
        out
    }

    /// Encode one RGBA image as in-memory PNG bytes.
    fn encode_png(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut out, w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().expect("png header");
            writer.write_image_data(rgba).expect("png data");
        }
        out
    }

    #[test]
    fn vox_to_clip_uses_models_as_frames() {
        let clip = vox_to_clip(&test_vox(3), 120).expect("uniform dims");
        assert_eq!(clip.frames.len(), 3);
        assert_eq!(clip.dims, [3, 3, 3]);
        // Round-trip through the .rvc wire format.
        let reparsed = VoxelClip::parse(&clip.serialize()).expect("self-authored rvc");
        assert_eq!(reparsed.decode().expect("decodes").frame_count(), 3);
    }

    #[test]
    fn a_kv6_with_a_voxel_outside_is_not_exported() {
        let mut kv6 = Kv6::solid_cube(1, roxlap_formats::VoxColor(0x80ff_0000));
        kv6.voxels[0].z = 1;
        kv6_to_vox(&kv6).expect_err("z = 1 in a model one voxel high");
    }

    #[test]
    fn kv6_to_vox_export_chain() {
        // vox → kv6 → vox: the reverse trip stays parseable
        // and keeps the voxel count.
        let kv6 = &parse_vox_models(&test_vox(1)).expect("one model")[0];
        let bytes = vox::serialize(&vox::VoxFile::from_kv6(kv6));
        let file = vox::parse(&bytes).expect("re-exported vox parses");
        assert_eq!(file.models.len(), 1);
        let m = &file.models[0];
        assert_eq!((m.size_x, m.size_y, m.size_z), (3, 3, 3));
        assert_eq!(m.voxels.len(), 1);
    }

    /// `vox2kv6`'s file contract: one model writes `output` verbatim,
    /// a multi-model file fans out to `stem_0.ext`, `stem_1.ext`, …
    /// (and does NOT write the plain `output` path).
    #[test]
    fn vox2kv6_single_and_multi_model_files() {
        let d = scratch("vox2kv6");
        let single = d.join("one.vox");
        std::fs::write(&single, test_vox(1)).expect("write fixture");
        let out = d.join("out.kv6");
        vox2kv6(&single, &out).expect("single-model conversion");
        kv6::parse(&std::fs::read(&out).expect("read out.kv6")).expect("out.kv6 parses");

        let multi = d.join("two.vox");
        std::fs::write(&multi, test_vox(2)).expect("write fixture");
        let out2 = d.join("mm.kv6");
        vox2kv6(&multi, &out2).expect("multi-model conversion");
        assert!(!out2.exists(), "multi-model must write numbered files only");
        for i in 0..2 {
            let p = d.join(format!("mm_{i}.kv6"));
            kv6::parse(&std::fs::read(&p).unwrap_or_else(|e| panic!("read {p:?}: {e}")))
                .expect("numbered kv6 parses");
        }
    }

    #[test]
    fn a_numbered_output_never_overwrites_the_input() {
        let d = scratch("vox2kv6-linked");
        let input = d.join("multi.vox");
        std::fs::write(&input, test_vox(2)).expect("write fixture");
        std::fs::hard_link(&input, d.join("multi_1.kv6")).expect("link");
        vox2kv6(&input, &d.join("multi.kv6")).expect_err("the second output is the input");
        assert_eq!(std::fs::read(&input).expect("read input"), test_vox(2));
        assert!(!d.join("multi_0.kv6").exists(), "nothing is written");
    }

    /// `vox2rvc` + `kv62vox` end-to-end through the filesystem: the
    /// written `.rvc` / `.vox` reparse with the expected content.
    #[test]
    fn vox2rvc_and_kv62vox_file_roundtrip() {
        let d = scratch("file-roundtrip");
        let vox_in = d.join("anim.vox");
        std::fs::write(&vox_in, test_vox(3)).expect("write fixture");
        let rvc_out = d.join("anim.rvc");
        vox2rvc(&vox_in, &rvc_out, 120).expect("vox2rvc");
        let clip = VoxelClip::parse(&std::fs::read(&rvc_out).expect("read rvc"))
            .expect("written rvc parses");
        assert_eq!(clip.frames.len(), 3);
        assert_eq!(clip.decode().expect("decodes").durations, vec![120; 3]);

        let kv6_in = d.join("model.kv6");
        let model = &parse_vox_models(&test_vox(1)).expect("one model")[0];
        std::fs::write(&kv6_in, kv6::serialize(model)).expect("write fixture");
        let vox_out = d.join("model.vox");
        kv62vox(&kv6_in, &vox_out).expect("kv62vox");
        let f = vox::parse(&std::fs::read(&vox_out).expect("read vox")).expect("written vox");
        assert_eq!(f.models[0].voxels.len(), 1);
    }

    /// `gif2rvc` honours the thickness argument and the GIF's frame
    /// timing (centiseconds → ms) through the written `.rvc`.
    #[test]
    fn gif2rvc_thickness_and_timing() {
        let d = scratch("gif2rvc");
        let t = [0u8, 0, 0, 0];
        let opaque = [255u8, 0, 0, 255];
        let f0: Vec<u8> = [opaque, t, t, t].concat();
        let f1: Vec<u8> = [opaque, opaque, t, t].concat();
        let gif_in = d.join("anim.gif");
        std::fs::write(&gif_in, encode_gif(2, 2, &[(f0, 5), (f1, 10)])).expect("write gif");
        let out = d.join("anim.rvc");
        gif2rvc(&gif_in, &out, 3).expect("gif2rvc");
        let clip = VoxelClip::parse(&std::fs::read(&out).expect("read rvc")).expect("parses");
        assert_eq!(clip.dims, [2, 3, 2], "thickness extrudes the slab");
        let dec = clip.decode().expect("decodes");
        assert_eq!(dec.frame_count(), 2);
        assert_eq!(dec.durations, vec![50, 100]);
        assert_eq!(dec.frames[0].colors.len(), 3, "1 opaque px × 3 layers");
    }

    /// `png2rvc` both ways: a numbered frame sequence and a single
    /// still (the APNG path's degenerate case).
    #[test]
    fn png2rvc_sequence_and_still() {
        let d = scratch("png2rvc");
        let t = [0u8, 0, 0, 0];
        let opaque = [0u8, 255, 0, 255];
        let p0 = d.join("f0.png");
        let p1 = d.join("f1.png");
        std::fs::write(&p0, encode_png(2, 2, &[opaque, t, t, t].concat())).expect("write f0");
        std::fs::write(&p1, encode_png(2, 2, &[opaque, opaque, t, t].concat())).expect("f1");
        let out = d.join("seq.rvc");
        png2rvc_frames(&[&p0, &p1], &out).expect("png2rvc frames");
        let clip = VoxelClip::parse(&std::fs::read(&out).expect("read rvc")).expect("parses");
        assert_eq!(clip.decode().expect("decodes").frame_count(), 2);

        let still_out = d.join("still.rvc");
        png2rvc_apng(&p0, &still_out, 2).expect("png2rvc still");
        let clip = VoxelClip::parse(&std::fs::read(&still_out).expect("read rvc")).expect("ok");
        assert_eq!(clip.dims, [2, 2, 2], "thickness 2 slab");
        assert_eq!(clip.decode().expect("decodes").frame_count(), 1);
    }
}
