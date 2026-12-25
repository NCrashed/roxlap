---
[package]
edition = "2024"
[dependencies]
rapier3d-f64 = "=0.36.1"
roxlap-core = { path = "../../../crates/roxlap-core" }
roxlap-scene = { path = "../../../crates/roxlap-scene" }
---
//! Geometry cost model for I Stand Here snapshots, with Trial's water colour mask.
//! Counts per-grid occupancy, so overlapping grids contribute independently.
//! Run on trusted compact .rxs files. See PORTING-PHYSICS.md for limitations.
use rapier3d_f64::{
    parry::shape::Voxels,
    prelude::{IVector, Pose, SharedShape, Vector},
};
use roxlap_core::{
    GridView,
    world_query::{Cube, getcube},
};
use roxlap_scene::Scene;
use std::time::Instant;

// Merge half-open Z runs across X, then identical X ranges across Y.
// Keeping the merge local to a chunk makes a replacement independent of its neighbours.
type Run = (i32, i32, u32, u32);
fn boxes(mut runs: Vec<Run>, size: f64, expected_cells: usize) -> (usize, SharedShape) {
    runs.sort_unstable();
    let mut rows: Vec<(i32, i32, u32, u32, u32)> = vec![];
    for (a, b, y, x) in runs {
        if let Some(last) = rows.last_mut()
            && (last.0, last.1, last.2, last.4) == (a, b, y, x)
        {
            last.4 += 1;
        } else {
            rows.push((a, b, y, x, x + 1));
        }
    }
    rows.sort_unstable_by_key(|&(a, b, y, x, end)| (a, b, x, end, y));
    let mut bounds: Vec<(IVector, IVector)> = vec![];
    for (a, b, y, x, end) in rows {
        let lo = IVector::new(x.into(), y.into(), a.into());
        let hi = IVector::new(end.into(), i64::from(y) + 1, b.into());
        if let Some((l, h)) = bounds.last_mut()
            && l.x == lo.x
            && l.z == lo.z
            && h.x == hi.x
            && h.z == hi.z
            && h.y == lo.y
        {
            h.y = hi.y;
        } else {
            bounds.push((lo, hi));
        }
    }
    let mut volume = 0;
    let mut parts = vec![];
    for (lo, hi) in bounds {
        let d = hi - lo;
        volume += d.x * d.y * d.z;
        let half = d.as_dvec3() * (size * 0.5);
        let center = (hi + lo).as_dvec3() * (size * 0.5);
        parts.push((
            Pose::from_translation(center),
            SharedShape::cuboid(half.x, half.y, half.z),
        ));
    }
    assert_eq!(volume as usize, expected_cells);
    (parts.len(), SharedShape::compound(parts))
}

fn main() {
    for name in std::env::args().skip(1) {
        let scene = Scene::load_snapshot_compact(&std::fs::read(&name).unwrap()).unwrap();
        let mut occupied = 0;
        let mut columns = 0;
        let mut shape_bytes = 0;
        let mut blocks = 0;
        let mut counts = vec![];
        let mut box_times = vec![];
        let mut extraction = 0.;
        let mut times = vec![];
        let mut max_blocks = 0;
        let mut max_cells = 0;
        for (_, g) in scene.query_grids() {
            for c in g.chunks.values() {
                let begin = Instant::now();
                let view = GridView::from_single_vxl(c);
                let mut runs = Vec::new();
                let mut coords = Vec::new();
                for y in 0..c.vsid {
                    for x in 0..c.vsid {
                        view.for_each_run(x, y, |a, b| {
                            let mut top = a;
                            for z in a..b.min(255) {
                                let cube = getcube(
                                    &c.data,
                                    &c.column_offset,
                                    c.vsid,
                                    x as i32,
                                    y as i32,
                                    z,
                                );
                                // Same exposed water tag as the Trial character in I Stand Here.
                                if matches!(cube, Cube::Color(rgb) if rgb & 0x070707 == 0x020503)
                                    || matches!(cube, Cube::Air)
                                {
                                    if top < z {
                                        runs.push((top, z, y, x));
                                    }
                                    top = z + 1;
                                } else {
                                    coords.push(IVector::new(x.into(), y.into(), z.into()));
                                }
                            }
                            if top < b.min(255) {
                                runs.push((top, b.min(255), y, x));
                            }
                        });
                    }
                }
                extraction += begin.elapsed().as_secs_f64() * 1000.;
                if coords.is_empty() {
                    continue;
                }
                occupied += coords.len();
                max_cells = max_cells.max(coords.len());
                columns += runs.len();
                let start = Instant::now();
                let (num, compound) = boxes(runs, g.transform.voxel_world_size / 14., coords.len());
                box_times.push(start.elapsed().as_secs_f64() * 1000.);
                drop(std::hint::black_box(compound));
                blocks += num;
                max_blocks = max_blocks.max(num);
                counts.push(num);
                let start = Instant::now();
                let shape = Voxels::new(Vector::splat(g.transform.voxel_world_size / 14.), &coords);
                times.push(start.elapsed().as_secs_f64() * 1000.);
                shape_bytes += shape.total_memory_size();
            }
        }
        times.sort_by(f64::total_cmp);
        box_times.sort_by(f64::total_cmp);
        counts.sort_unstable();
        let n = counts.len();
        if n > 0 {
            let p95 = (n * 95).div_ceil(100) - 1;
            println!(
                "{name} nonempty={n} cells={occupied} max_cells={max_cells} runs={columns} boxes={blocks} boxes_p50={} boxes_p95={} boxes_max={max_blocks} bytes={shape_bytes} ms_sum={:.2} ms_p95={:.2} ms_max={:.2} boxes_ms_sum={:.2} boxes_ms_p95={:.2} extraction_ms={extraction:.2}",
                counts[n / 2],
                counts[p95],
                times.iter().sum::<f64>(),
                times[p95],
                times[n - 1],
                box_times.iter().sum::<f64>(),
                box_times[p95]
            );
        }
    }
}
