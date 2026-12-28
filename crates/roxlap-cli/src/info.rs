//! `info`: identify a file and summarise it.

use std::fmt::Write as _;
use std::path::Path;

use roxlap_formats::voxel_clip::VoxelClip;
use roxlap_formats::{character, kfa, kv6, kvx, vox, vxl};
use roxlap_scene::Scene;
use roxlap_scene::snapshot::SNAPSHOT_MAGIC;

use crate::{extension, in_file, print, read};

/// What the magic bytes (or, failing that, the extension) say a file is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Vox,
    Kv6,
    Kvx,
    Vxl,
    Kfa,
    Rvc,
    Rkc,
    Snapshot,
}

/// Sniff the format. Magic bytes win (`.vox`/`.kv6`/`.kfa`/`.rvc`/
/// `.rkc`/`.vxl`/snapshots all carry one); `.kvx` has none, so it falls
/// back to the file extension.
fn sniff(path: &Path, bytes: &[u8]) -> Option<Kind> {
    match bytes.first_chunk() {
        Some(b"VOX ") => return Some(Kind::Vox),
        Some(b"Kvxl") => return Some(Kind::Kv6),
        Some(b"Kwlk") => return Some(Kind::Kfa),
        Some(b"RVCL") => return Some(Kind::Rvc),
        Some(b"RKCH") => return Some(Kind::Rkc),
        Some([0x00, 0x20, 0x07, 0x09]) => return Some(Kind::Vxl),
        Some(m) if *m == SNAPSHOT_MAGIC => return Some(Kind::Snapshot),
        _ => {}
    }
    match extension(path).as_deref() {
        Some("kvx") => Some(Kind::Kvx),
        Some("vxl") => Some(Kind::Vxl),
        _ => None,
    }
}

pub fn info(path: &Path) -> Result<(), String> {
    let bytes = read(path)?;
    let kind = sniff(path, &bytes).ok_or_else(|| {
        format!(
            "{}: unrecognised format (no known magic; .kvx is \
             detected by extension)",
            path.display()
        )
    })?;
    print(&summarize(kind, &bytes).map_err(in_file(path))?)
}

/// Parse `bytes` as `kind` and render the human summary. Separated
/// from [`info`] so tests can drive it without touching the fs.
fn summarize(kind: Kind, bytes: &[u8]) -> Result<String, String> {
    Ok(match kind {
        Kind::Vox => {
            let f = vox::parse(bytes).map_err(|e| e.to_string())?;
            let mut out = format!("MagicaVoxel .vox: {} model(s)\n", f.models.len());
            for (i, m) in f.models.iter().enumerate() {
                let (x, y, z) = (m.size_x, m.size_y, m.size_z);
                let _ = writeln!(out, "  model {i}: {x}x{y}x{z}, {} voxels", m.voxels.len());
            }
            out
        }
        Kind::Kv6 => {
            let m = kv6::parse(bytes).map_err(|e| e.to_string())?;
            format!(
                "kv6 sprite model: {}x{}x{}, {} voxels, pivot ({}, {}, {})\n",
                m.xsiz,
                m.ysiz,
                m.zsiz,
                m.voxels.len(),
                m.xpiv,
                m.ypiv,
                m.zpiv
            )
        }
        Kind::Kvx => {
            let m = kvx::parse(bytes).map_err(|e| e.to_string())?;
            format!("kvx (Build) model: {}x{}x{}\n", m.xsiz, m.ysiz, m.zsiz)
        }
        Kind::Vxl => {
            let m = vxl::parse(bytes).map_err(|e| e.to_string())?;
            let [x, y, z] = m.ipo;
            format!(
                "vxl world: {0}x{0} columns, camera at ({x:.1}, {y:.1}, {z:.1})\n",
                m.vsid
            )
        }
        Kind::Kfa => {
            let m = kfa::parse(bytes).map_err(|e| e.to_string())?;
            format!(
                "kfa animation rig: for {:?}, {} hinge(s), {} frame(s), {} sequence step(s)\n",
                String::from_utf8_lossy(&m.kv6_name),
                m.hinges.len(),
                m.frmval.len(),
                m.seq.len()
            )
        }
        Kind::Rvc => {
            // `voxel_clip::ParseError` is Debug-only (no Display).
            let c = VoxelClip::parse(bytes).map_err(|e| format!("{e:?}"))?;
            let total_ms: u64 = if c.durations.is_empty() {
                u64::from(c.default_frame_ms) * c.frames.len() as u64
            } else {
                c.durations.iter().map(|&ms| u64::from(ms)).sum()
            };
            let [x, y, z] = c.dims;
            format!(
                "rvc voxel clip: {x}x{y}x{z}, {} frame(s), {total_ms} ms total, {:?}\n",
                c.frames.len(),
                c.loop_mode
            )
        }
        Kind::Rkc => {
            let c = character::parse(bytes).map_err(|e| e.to_string())?;
            format!(
                "rkc character {:?}: {} mesh(es), {} bone(s), {} clip(s), {} voxel clip(s)\n",
                c.name,
                c.meshes.len(),
                c.bones.len(),
                c.clips.len(),
                c.voxel_clips.len()
            )
        }
        Kind::Snapshot => {
            let scene = Scene::load_snapshot(bytes).map_err(|e| e.to_string())?;
            let mut out = format!("scene snapshot: {} grid(s)\n", scene.grid_count());
            for (id, g) in scene.grids() {
                let edited = g.chunk_versions().values().filter(|&&v| v != 0).count();
                let origin = g.transform.origin;
                let _ = writeln!(
                    out,
                    "  grid #{}: name {:?}, {} chunk(s) ({edited} edited), origin ({:.1}, {:.1}, {:.1})",
                    id.raw(),
                    g.name.as_deref().unwrap_or("-"),
                    g.chunk_count(),
                    origin.x,
                    origin.y,
                    origin.z
                );
            }
            out
        }
    })
}

#[cfg(test)]
mod tests {
    use glam::{DVec3, IVec3};
    use roxlap_scene::{GridTransform, VoxColor};

    use super::*;
    use crate::fixtures::{scratch, test_vox};

    #[test]
    fn sniffs_by_magic_and_extension() {
        let vox = test_vox(1);
        assert_eq!(sniff(Path::new("noext"), &vox), Some(Kind::Vox));
        let kv6 = kv6::serialize(&vox::parse(&vox).expect("valid vox").to_kv6_models()[0]);
        assert_eq!(sniff(Path::new("m.bin"), &kv6), Some(Kind::Kv6));
        // No magic ⇒ extension decides; unknown ⇒ None.
        assert_eq!(sniff(Path::new("w.vxl"), &[0; 8]), Some(Kind::Vxl));
        assert_eq!(sniff(Path::new("w.dat"), &[0; 8]), None);
    }

    #[test]
    fn vox_summary_counts_models() {
        let s = summarize(Kind::Vox, &test_vox(2)).expect("valid vox");
        assert!(s.contains("2 model(s)"), "got: {s}");
        assert!(s.contains("3x3x3, 1 voxels"), "got: {s}");
    }

    /// `info` succeeds on a real asset and reports unreadable /
    /// unrecognised inputs as errors that name the problem.
    #[test]
    fn info_reads_assets_and_reports_errors() {
        let d = scratch("info");
        let vox_in = d.join("m.vox");
        std::fs::write(&vox_in, test_vox(1)).expect("write fixture");
        info(&vox_in).expect("info on a valid .vox");

        let missing = info(Path::new("definitely/not/here.vox")).expect_err("missing file");
        assert!(
            missing.contains("not/here.vox"),
            "names the path: {missing}"
        );

        let junk = d.join("junk.dat");
        std::fs::write(&junk, [0u8; 16]).expect("write junk");
        let unrecognised = info(&junk).expect_err("unrecognised bytes");
        assert!(
            unrecognised.contains("unrecognised") || unrecognised.contains("unknown"),
            "explains the failure: {unrecognised}"
        );
    }

    #[test]
    fn snapshot_summary_lists_grids() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::at(DVec3::new(4.0, 0.0, 0.0)));
        let g = scene.grid_mut(id).expect("just added");
        g.name = Some("ground".to_string());
        g.set_voxel(IVec3::new(0, 0, 200), Some(VoxColor(0x80_40_40_40)));
        let s = summarize(Kind::Snapshot, &scene.save_snapshot()).expect("valid snapshot");
        assert!(s.contains("1 grid(s)"), "got: {s}");
        assert!(s.contains("\"ground\", 1 chunk(s) (1 edited)"), "got: {s}");
    }
}
