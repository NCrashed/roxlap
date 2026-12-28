//! `chunks` and `extract`: look inside a scene snapshot.

use std::fmt::Write as _;
use std::path::Path;

use glam::IVec3;
use roxlap_formats::kv6::{self, Kv6};
use roxlap_formats::vxl::{self, Vxl};
use roxlap_scene::{Grid, Scene};

use crate::convert::kv6_to_vox;
use crate::{extension, print, read, write};

/// `"chx,chy,chz"` → chunk index.
pub fn parse_chunk_idx(s: &str) -> Option<IVec3> {
    let mut parts = s.split(',').map(|part| part.trim().parse().ok());
    let index = IVec3::new(parts.next()??, parts.next()??, parts.next()??);
    parts.next().is_none().then_some(index)
}

fn load_scene(path: &Path) -> Result<Scene, String> {
    Scene::load_snapshot(&read(path)?)
        .map_err(|e| format!("{}: not a readable scene snapshot: {e}", path.display()))
}

/// Find a grid by the raw id `info` prints.
fn grid_by_raw(scene: &Scene, raw: u32) -> Result<&Grid, String> {
    scene
        .grids()
        .find(|(id, _)| id.raw() == raw)
        .map(|(_, g)| g)
        .ok_or_else(|| {
            let have: Vec<String> = scene.grids().map(|(id, _)| id.raw().to_string()).collect();
            format!("no grid {raw} in the snapshot (grids: {})", have.join(", "))
        })
}

pub fn list_chunks(snap: &Path, grid_raw: u32) -> Result<(), String> {
    let scene = load_scene(snap)?;
    let grid = grid_by_raw(&scene, grid_raw)?;
    print(&chunk_table(grid_raw, grid))
}

fn chunk_table(grid_raw: u32, grid: &Grid) -> String {
    // Not `chunk_versions`: it leaves out chunks that were never edited.
    let mut chunks: Vec<IVec3> = grid.chunk_indices().copied().collect();
    chunks.sort_unstable_by_key(|i| (i.z, i.y, i.x));
    let mut out = format!(
        "grid {grid_raw} ({}): {} chunk(s)\n",
        grid.name.as_deref().unwrap_or("-"),
        chunks.len()
    );
    for i in chunks {
        let _ = match grid.chunk_version(i) {
            0 => writeln!(out, "  ({}, {}, {}) pristine", i.x, i.y, i.z),
            v => writeln!(out, "  ({}, {}, {}) edited v{v}", i.x, i.y, i.z),
        };
    }
    out
}

/// The chunk as a kv6 model: every voxel of the chunk except the
/// voxlap bedrock placeholder plane (chunk-local `z = 255` — format
/// bookkeeping, not content; the demos render it as air too).
fn chunk_to_kv6(chunk: &Vxl) -> Kv6 {
    let vsid = chunk.vsid;
    Kv6::from_fn(vsid, vsid, 255, |x, y, z| chunk.voxel_color(x, y, z))
}

pub fn extract(snap: &Path, grid_raw: u32, idx: IVec3, out: &Path) -> Result<(), String> {
    let scene = load_scene(snap)?;
    let bytes = extract_chunk_bytes(&scene, grid_raw, idx, out)?;
    write(out, &bytes)
}

/// The conversion core, fs-free for tests: chunk → bytes in the
/// format `out`'s extension names.
fn extract_chunk_bytes(
    scene: &Scene,
    grid_raw: u32,
    idx: IVec3,
    out: &Path,
) -> Result<Vec<u8>, String> {
    let grid = grid_by_raw(scene, grid_raw)?;
    let chunk = grid.chunk(idx).ok_or_else(|| {
        format!(
            "grid {grid_raw} has no chunk ({}, {}, {}) — `roxlap-cli chunks` lists them",
            idx.x, idx.y, idx.z
        )
    })?;
    match extension(out).as_deref() {
        Some("vxl") => Ok(vxl::serialize(chunk)),
        Some("kv6") => Ok(kv6::serialize(&chunk_to_kv6(chunk))),
        Some("vox") => kv6_to_vox(&chunk_to_kv6(chunk)),
        other => Err(format!(
            "unsupported output extension {other:?} (use .vxl, .kv6 or .vox)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use glam::DVec3;
    use roxlap_scene::{GridTransform, VoxColor};

    use super::*;

    /// CT.8 — extracting a carved-through chunk: empty-sentinel and
    /// air-terminal columns export cleanly in every format (no phantom
    /// bedrock voxels reappear on the way out).
    #[test]
    fn extract_carved_through_chunk() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::at(DVec3::ZERO));
        let g = scene.grid_mut(id).expect("just added");
        g.set_rect(
            IVec3::new(0, 0, 250),
            IVec3::new(3, 3, 255),
            Some(VoxColor(0x80_aa_bb_00)),
        );
        // One column emptied entirely, one dug through from z=252.
        g.set_rect(IVec3::new(1, 1, 0), IVec3::new(1, 1, 255), None);
        g.set_rect(IVec3::new(2, 2, 252), IVec3::new(2, 2, 255), None);
        let raw = id.raw();
        let idx = IVec3::ZERO;

        let vxl_bytes = extract_chunk_bytes(&scene, raw, idx, Path::new("c.vxl")).expect("vxl");
        let reparsed = vxl::parse(&vxl_bytes).expect("carved vxl parses");
        assert_eq!(reparsed.voxel_color(1, 1, 255), None, "emptied column");
        assert_eq!(reparsed.voxel_color(2, 2, 255), None, "dug-through floor");
        assert!(reparsed.voxel_color(2, 2, 251).is_some(), "survivor kept");

        let kv6_bytes = extract_chunk_bytes(&scene, raw, idx, Path::new("c.kv6")).expect("kv6");
        let model = kv6::parse(&kv6_bytes).expect("carved kv6 parses");
        // Walk the column-major voxel stream via the ylen tables: the
        // emptied column (1,1) exports zero voxels, the dug-through
        // column (2,2) nothing at z >= 252.
        let mut cursor = 0usize;
        for (x, row) in model.ylen.iter().enumerate() {
            for (y, &n) in row.iter().enumerate() {
                let col = &model.voxels[cursor..cursor + n as usize];
                cursor += n as usize;
                if (x, y) == (1, 1) {
                    assert!(col.is_empty(), "emptied column must export nothing");
                }
                if (x, y) == (2, 2) {
                    assert!(
                        col.iter().all(|v| v.z < 252),
                        "dug-through column must export nothing below the carve"
                    );
                }
            }
        }

        let vox_bytes = extract_chunk_bytes(&scene, raw, idx, Path::new("c.vox")).expect("vox");
        roxlap_formats::vox::parse(&vox_bytes).expect("carved vox parses");
    }

    /// Snapshot → chunk → every export format round-trips: `.vxl`
    /// reparses as the same chunk, `.kv6`/`.vox` carry the edited
    /// voxels (minus the bedrock placeholder plane, dropped by
    /// design).
    #[test]
    fn extract_chunk_all_formats() {
        let mut scene = Scene::new();
        let id = scene.add_grid(GridTransform::at(DVec3::ZERO));
        let g = scene.grid_mut(id).expect("just added");
        g.set_voxel(IVec3::new(3, 4, 100), Some(VoxColor(0x80_aa_bb_cc)));
        g.set_voxel(IVec3::new(3, 5, 100), Some(VoxColor(0x80_11_22_33)));
        let raw = id.raw();
        let idx = IVec3::ZERO;

        // .vxl: byte round-trip through the raw chunk serializer.
        let vxl_bytes = extract_chunk_bytes(&scene, raw, idx, Path::new("c.vxl")).expect("vxl");
        let reparsed = vxl::parse(&vxl_bytes).expect("self-authored vxl");
        assert_eq!(reparsed.vsid, 128);
        assert_eq!(
            reparsed.voxel_color(3, 4, 100),
            Some(VoxColor(0x80_aa_bb_cc))
        );

        // .kv6: the two edited voxels, WITHOUT the bedrock plane.
        let kv6_bytes = extract_chunk_bytes(&scene, raw, idx, Path::new("c.kv6")).expect("kv6");
        let model = kv6::parse(&kv6_bytes).expect("self-authored kv6");
        assert_eq!((model.xsiz, model.ysiz, model.zsiz), (128, 128, 255));
        assert_eq!(model.voxels.len(), 2, "bedrock plane dropped");

        // .vox: same voxel count through the MagicaVoxel exporter.
        let vox_bytes = extract_chunk_bytes(&scene, raw, idx, Path::new("c.vox")).expect("vox");
        let f = roxlap_formats::vox::parse(&vox_bytes).expect("self-authored vox");
        assert_eq!(f.models[0].voxels.len(), 2);

        // Error paths name the problem.
        assert!(
            extract_chunk_bytes(&scene, raw, idx, Path::new("c.png"))
                .unwrap_err()
                .contains("unsupported output extension")
        );
        assert!(
            extract_chunk_bytes(&scene, raw, IVec3::new(9, 9, 0), Path::new("c.vxl"))
                .unwrap_err()
                .contains("has no chunk")
        );
        assert!(
            extract_chunk_bytes(&scene, 77, idx, Path::new("c.vxl"))
                .unwrap_err()
                .contains("no grid 77")
        );
        // And the arg parser.
        assert_eq!(parse_chunk_idx("1,-2, 3"), Some(IVec3::new(1, -2, 3)));
        assert_eq!(parse_chunk_idx("1,2"), None);
        assert_eq!(parse_chunk_idx("a,b,c"), None);
    }
}
